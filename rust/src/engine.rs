//! Secondary non-main game-engine thread: fixed 120 Hz sparse-set ECS simulation publishing
//! RenderSnapshots to the renderer through a lock-free triple buffer.
use crate::ecs::{Entity, World};
use crate::input_state::InputBridge;
use crate::triple_buffer::{Consumer, Producer, TripleBuffer};
use crate::ecs::NONE;
use crate::scene::{Camera, CameraSnapshot, DirectionalLight, GlobalIllumination, LightSnapshot, MaterialGpu, PbrMaterial, Skybox, MAX_LIGHTS};
use glam::Quat;
use crate::scheduler::{BatchPool, Scheduler, TickContext};
use crate::tap_queue::{tap_queue, Ray, TapConsumer, TapProducer};
use crate::inspector::{apply_field_edit, field_edit_queue, spawn_inspector_canvas, FieldEdit, FieldEditConsumer, FieldEditProducer, KeyboardEditRequest, KeyboardRequestMailbox};
use crate::ui::{collect_ui_instances, pointer_queue, srgb_to_linear, PointerConsumer, PointerEvent, PointerProducer, UiHitTarget, UiInstance};
#[cfg(test)]
use glam::Mat4;
use glam::{Vec3, Vec3A};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

pub const PLAYER_START: glam::Vec3 = glam::Vec3::new(0.0, 0.0, 4.4);
pub const TICK_HZ: f64 = 120.0;
/// Exact physical & visual Floor dimensions in meters (1 world unit = 1 meter).
pub const FLOOR_SIZE_M: f32 = 100.0;
pub const FLOOR_HALF_EXTENT_M: f32 = FLOOR_SIZE_M * 0.5;
pub const FLOOR_THICKNESS_M: f32 = 0.20;
pub const FLOOR_TOP_Y: f32 = -1.54;
pub const PROP_SCALE: f32 = 0.64;
/// Center Y for a `PROP_SCALE` cube resting flush on `FLOOR_TOP_Y`.
pub const PROP_CENTER_Y: f32 = FLOOR_TOP_Y + PROP_SCALE * crate::mesh::CUBE_HALF;

/// Per-instance GPU data: model matrix + morph factor (0 = beveled cube, 1 = 8-face diamond).
#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct InstanceData {
    pub model: [[f32; 4]; 4],
    pub morph: f32,
    pub pad: [f32; 3],
    /// v10: this entity's own PbrMaterial.
    pub material: MaterialGpu,
}
impl Default for InstanceData {
    fn default() -> Self { InstanceData { model: glam::Mat4::IDENTITY.to_cols_array_2d(), morph: 0.0, pad: [0.0; 3], material: MaterialGpu::default() } }
}

#[derive(Clone, Debug)]
pub struct RenderSnapshot {
    pub instances: Vec<InstanceData>,
    pub tick_hz: f32,
    pub tick_count: u64,
    pub entity_count: u32,
    pub engine_tid: u64,
    pub camera: CameraSnapshot,
    pub skybox: Skybox,
    pub gi: GlobalIllumination,
    pub lights: [LightSnapshot; MAX_LIGHTS],
    pub light_count: u32,
    pub ui_instances: Vec<UiInstance>,
    pub ui_hit_targets: Vec<UiHitTarget>,
    pub locomotion_mode: u8,
}
impl Default for RenderSnapshot {
    fn default() -> Self {
        RenderSnapshot {
            instances: Vec::with_capacity(64), tick_hz: 0.0, tick_count: 0, entity_count: 0, engine_tid: 0,
            camera: CameraSnapshot { pos: PLAYER_START, rot: Quat::IDENTITY, camera: Camera::default() },
            skybox: Skybox::default(), gi: GlobalIllumination::default(), lights: [LightSnapshot::default(); MAX_LIGHTS], light_count: 0, ui_instances: Vec::with_capacity(256), ui_hit_targets: Vec::with_capacity(16), locomotion_mode: 0,
        }
    }
}

fn current_tid() -> u64 {
    #[cfg(any(target_os = "android", target_os = "linux"))]
    unsafe { libc::syscall(libc::SYS_gettid) as u64 }
    #[cfg(not(any(target_os = "android", target_os = "linux")))]
    { 0 }
}

pub struct EngineHandle {
    join: Option<JoinHandle<()>>,
    running: Arc<AtomicBool>,
    paused: Arc<AtomicBool>,
    pub consumer: Consumer<RenderSnapshot>,
    taps: TapProducer,
    pointer: PointerProducer,
    field_edits: FieldEditProducer,
    kbd_mailbox: Arc<KeyboardRequestMailbox>,
    pub input: Arc<InputBridge>,
}

impl EngineHandle {
    /// Queue a world-space tap ray for the engine thread (lock-free).
    pub fn push_tap(&self, ray: Ray) -> bool { self.taps.push(ray) }
    /// Queue a world-space UI pointer event (Down / Drag / Up) (lock-free).
    pub fn push_pointer(&self, ev: PointerEvent) -> bool { self.pointer.push(ev) }
    /// Queue a parsed float/int edit from the Android keyboard (lock-free).
    pub fn push_field_edit(&self, edit: FieldEdit) -> bool { self.field_edits.push(edit) }
    /// Poll for a pending keyboard edit request (single atomic load when idle).
    pub fn poll_keyboard_request(&self) -> Option<KeyboardEditRequest> { self.kbd_mailbox.take_pending() }
}

impl EngineHandle {
    pub fn start() -> Self {
        let (producer, consumer) = TripleBuffer::<RenderSnapshot>::new_with(
            || RenderSnapshot { instances: Vec::with_capacity(1024), ..Default::default() },
            || RenderSnapshot { instances: Vec::with_capacity(1024), ..Default::default() },
            || RenderSnapshot { instances: Vec::with_capacity(1024), ..Default::default() },
        );
        let running = Arc::new(AtomicBool::new(true));
        let paused = Arc::new(AtomicBool::new(false));
        let (r, p) = (running.clone(), paused.clone());
        let (tap_tx, tap_rx) = tap_queue();
        let (ptr_tx, ptr_rx) = pointer_queue();
        let (edit_tx, edit_rx) = field_edit_queue();
        let kbd_mailbox = Arc::new(KeyboardRequestMailbox::new());
        let kbd_c = kbd_mailbox.clone();
        let input = Arc::new(InputBridge::new());
        let input2 = input.clone();
        let join = std::thread::Builder::new()
            .name("ecs-engine".into())
            .spawn(move || {
                if let Err(err) = crate::logging::guard_boundary("ecs_engine_thread", std::panic::AssertUnwindSafe(move || {
                    engine_main(EngineThreadInputs {
                        producer, taps: tap_rx, ptr_rx, edit_rx, kbd_mailbox: kbd_c, input: input2, running: r, paused: p,
                    });
                })) {
                    log::error!("ecs-engine thread terminated with error: {err}");
                }
            })
            .expect("spawn ecs-engine thread");
        EngineHandle {
            join: Some(join), running, paused, consumer,
            taps: tap_tx, pointer: ptr_tx, field_edits: edit_tx, kbd_mailbox, input,
        }
    }
    pub fn set_paused(&self, paused: bool) { self.paused.store(paused, Ordering::Release); }
    pub fn shutdown(&mut self) {
        self.running.store(false, Ordering::Release);
        if let Some(j) = self.join.take() { let _ = j.join(); }
    }
}
impl Drop for EngineHandle {
    fn drop(&mut self) { self.shutdown(); }
}

/// Scene entities created by spawn_scene.
#[derive(Clone, Copy, Debug)]
pub struct SceneEntities {
    pub main_cube: Entity,
    pub child_cube: Entity,
    pub floor: Entity,
    pub test_objects: [Entity; 8],
    pub player: Entity,
    pub inspector_canvas: Entity,
    pub skybox: Entity,
    pub gi: Entity,
    pub key_light: Entity,
    pub fill_light: Entity,
    pub rim_light: Entity,
}

/// Default scene: spinning main cube (3D button), a smaller child cube parented to it that spins on its
/// own local axis and orbits with the parent, and the free-fly player camera.
pub fn spawn_scene(world: &mut World) -> SceneEntities {
    use crate::ecs::{Button, CharacterController, Spinner, Transform};
    use crate::locomotion::LocomotionController;
    use crate::physics::{BoxCollider, CapsuleCollider};
    // The rotating cube: origin, unit scale, oblique spin axis so every face catches the studio lights.
    let cube = world.spawn();
    world.insert_name(cube, "Main Cube");
    world.insert_transform(cube, Transform::default());
    world.insert_spinner(cube, Spinner { axis: Vec3A::new(0.35, 1.0, 0.22).normalize(), speed: 1.1 });
    // The cube is a 3D button: starts as beveled cube (toggled = 0, morph = 0).
    world.insert_button(cube, Button::default());
    world.insert_renderable(cube, 0);
    world.insert_material(cube, PbrMaterial::default());
    world.insert_box_collider(cube, BoxCollider::for_cube_mesh());
    world.main_cube = cube;
    // Second cube: child of the main cube, offset in the parent's local space, spinning on its own axis.
    let child = world.spawn();
    world.insert_name(child, "Child Cube");
    world.insert_transform(child, Transform { pos: Vec3A::new(1.65, 0.0, 0.0), scale: Vec3A::splat(0.42), ..Default::default() });
    world.insert_spinner(child, Spinner { axis: Vec3A::new(-0.2, 1.0, 0.5).normalize(), speed: 2.4 });
    // Its own Button: tapping it morphs only this cube. Hit sphere scaled to the small cube.
    world.insert_button(child, Button { hit_radius: 1.0, ..Default::default() });
    world.insert_renderable(child, 0);
    world.insert_material(child, PbrMaterial::default());
    world.insert_box_collider(child, BoxCollider::for_cube_mesh());
    world.set_parent(child, cube).expect("child cube parents to main cube");
    // 100m x 100m physical PBR floor slab (x, z in [-50, +50], top y = -1.54) with exact mesh-matched collider.
    let floor = world.spawn();
    world.insert_name(floor, "Floor");
    world.insert_transform(floor, Transform {
        pos: Vec3A::new(0.0, FLOOR_TOP_Y - FLOOR_THICKNESS_M * 0.5, 0.0),
        rot: Quat::IDENTITY,
        scale: Vec3A::new(
            FLOOR_HALF_EXTENT_M / crate::mesh::CUBE_HALF,
            (FLOOR_THICKNESS_M * 0.5) / crate::mesh::CUBE_HALF,
            FLOOR_HALF_EXTENT_M / crate::mesh::CUBE_HALF,
        ),
    });
    world.insert_renderable(floor, 0);
    world.insert_box_collider(floor, BoxCollider::for_cube_mesh());
    world.insert_material(floor, PbrMaterial {
        base_color: [0.38, 0.40, 0.44].map(srgb_to_linear),
        hue: 220.0,
        metallic: 0.08,
        roughness: 0.32,
        clearcoat: 0.15,
        clearcoat_roughness: 0.20,
        ior: 1.5,
        ..Default::default()
    });
    // 8 diverse PBR & emissive test cubes resting flush on the 100x100m Floor (top y = -1.54).
    let spawn_prop = |world: &mut World, name: &str, pos: Vec3, yaw: f32, mat: PbrMaterial| {
        let e = world.spawn();
        world.insert_name(e, name);
        world.insert_transform(e, Transform {
            pos: pos.into(),
            rot: Quat::from_rotation_y(yaw),
            scale: Vec3A::splat(PROP_SCALE),
        });
        world.insert_button(e, Button { hit_radius: 0.9, ..Default::default() });
        world.insert_renderable(e, 0);
        world.insert_box_collider(e, BoxCollider::for_cube_mesh());
        world.insert_material(e, mat);
        e
    };
    // 8 diverse BSDF test objects arranged cleanly on the 100x100m Floor, completely clear of the Inspector Canvas.
    let test_objects = [
        spawn_prop(world, "Mirror Chrome", Vec3::new(-2.10, PROP_CENTER_Y, -1.60), 0.35, PbrMaterial {
            base_color: [0.95, 0.96, 0.98].map(srgb_to_linear), hue: 210.0,
            metallic: 1.0, roughness: 0.05, ..Default::default()
        }),
        spawn_prop(world, "Brushed Copper", Vec3::new(-0.75, PROP_CENTER_Y, -2.25), -0.25, PbrMaterial {
            base_color: [0.92, 0.48, 0.34].map(srgb_to_linear), hue: 14.0,
            metallic: 1.0, roughness: 0.28, anisotropy: 0.78, anisotropy_rotation: 30.0, ..Default::default()
        }),
        spawn_prop(world, "Rough Gunmetal", Vec3::new(0.75, PROP_CENTER_Y, -2.25), 0.40, PbrMaterial {
            base_color: [0.38, 0.40, 0.44].map(srgb_to_linear), hue: 220.0,
            metallic: 0.95, roughness: 0.62, ..Default::default()
        }),
        spawn_prop(world, "Clearcoat Ruby", Vec3::new(2.10, PROP_CENTER_Y, -1.60), -0.35, PbrMaterial {
            base_color: [0.78, 0.06, 0.08].map(srgb_to_linear), hue: 358.0,
            metallic: 0.0, roughness: 0.42, clearcoat: 1.0, clearcoat_roughness: 0.06, clearcoat_ior: 1.65,
            subsurface: 0.35, subsurface_color: [0.95, 0.12, 0.08], ..Default::default()
        }),
        spawn_prop(world, "Matte Ceramic", Vec3::new(-1.40, PROP_CENTER_Y, 1.75), 0.20, PbrMaterial {
            base_color: [0.85, 0.78, 0.68].map(srgb_to_linear), hue: 35.0,
            metallic: 0.0, roughness: 0.88, ..Default::default()
        }),
        spawn_prop(world, "Emissive Beacon", Vec3::new(0.45, PROP_CENTER_Y, 1.90), -0.20, PbrMaterial {
            base_color: [0.12, 0.75, 0.95].map(srgb_to_linear), hue: 194.0,
            metallic: 0.0, roughness: 0.35, emissive: [0.35, 3.2, 4.5], ..Default::default()
        }),
        spawn_prop(world, "Iridescent Titanium", Vec3::new(-2.60, PROP_CENTER_Y, 0.15), 0.45, PbrMaterial {
            base_color: [0.74, 0.76, 0.80].map(srgb_to_linear), hue: 215.0,
            metallic: 0.95, roughness: 0.18,
            iridescence: 1.0, iridescence_ior: 1.6, iridescence_thickness_nm: 420.0, ..Default::default()
        }),
        spawn_prop(world, "Velvet Plum", Vec3::new(1.95, PROP_CENTER_Y, 1.95), -0.45, PbrMaterial {
            base_color: [0.22, 0.06, 0.28], hue: 290.0,
            metallic: 0.0, roughness: 0.85,
            sheen_color: [0.95, 0.55, 0.90], sheen_roughness: 0.35, ..Default::default()
        }),
    ];
    // Player camera entity: eye height at Transform.pos.y, capsule feet 1.30 m below eye so Player
    // drops gently onto the Floor (top y = -1.54) in Walk mode and collides cleanly with all props.
    let player = world.spawn();
    world.insert_name(player, "Player");
    world.insert_transform(player, Transform { pos: PLAYER_START.into(), ..Default::default() });
    world.insert_user_input(player);
    world.insert_controller(player, CharacterController::default());
    world.insert_locomotion(player, LocomotionController::default());
    world.insert_capsule_collider(player, CapsuleCollider {
        center: [0.0, -0.55, 0.0],
        radius: 0.30,
        half_height: 0.45,
        ..Default::default()
    });
    world.insert_camera(player, Camera::default());
    world.player = player;
    // Skybox: the procedural studio environment (background + PBR image-based lighting).
    let skybox = world.spawn();
    world.insert_name(skybox, "Skybox");
    world.insert_transform(skybox, Transform::default());
    world.insert_skybox(skybox, Skybox::default());
    world.skybox = skybox;
    // Global Illumination: 4-part hybrid diffuse + specular GI settings.
    let gi = world.spawn();
    world.insert_name(gi, "Global Illumination");
    world.insert_transform(gi, Transform::default());
    world.insert_gi(gi, GlobalIllumination::default());
    world.gi_entity = gi;
    // Directional lights. Direction TO the light = the entity's local +Z axis (rotate it in the Inspector).
    let spawn_light = |world: &mut World, name: &str, dir: Vec3, color: [f32; 3], intensity: f32| {
        let e = world.spawn();
        world.insert_name(e, name);
        world.insert_transform(e, Transform { rot: crate::scene::rotation_facing(dir), ..Default::default() });
        world.insert_light(e, DirectionalLight { color, intensity });
        e
    };
    let key_light = spawn_light(world, "Key Light", crate::scene::az_el_to_dir(crate::ui::KEY_LIGHT_AZIMUTH_DEG, crate::ui::KEY_LIGHT_ELEVATION_DEG), crate::ui::kelvin_to_rgb(crate::ui::KEY_LIGHT_KELVIN), 3.0);
    world.key_light = key_light;
    // Fill and rim reproduce v9's derived studio lights (rim evaluated for a camera looking down -Z).
    let fill_light = spawn_light(world, "Fill Light", Vec3::new(-0.5217025, 0.4155714, -0.7450684), [0.55, 0.65, 0.85], 0.35);
    let rim_light = spawn_light(world, "Rim Light", Vec3::new(-0.4277464, -0.0416542, -0.9029385), [0.8, 0.85, 1.0], 0.6);
    let inspector_canvas = spawn_inspector_canvas(world, cube);
    SceneEntities { main_cube: cube, child_cube: child, floor, test_objects, player, inspector_canvas, skybox, gi, key_light, fill_light, rim_light }
}

/// Channels and shared flags handed to the `ecs-engine` thread at startup.
struct EngineThreadInputs {
    producer: Producer<RenderSnapshot>,
    taps: TapConsumer,
    ptr_rx: PointerConsumer,
    edit_rx: FieldEditConsumer,
    kbd_mailbox: Arc<KeyboardRequestMailbox>,
    input: Arc<InputBridge>,
    running: Arc<AtomicBool>,
    paused: Arc<AtomicBool>,
}

fn engine_main(inputs: EngineThreadInputs) {
    let EngineThreadInputs { mut producer, taps, ptr_rx, edit_rx, kbd_mailbox, input, running, paused } = inputs;
    let tid = current_tid();
    let mut world = World::default();
    // Persistent execution engine: worker pool + system DAG scheduler, owned by this thread.
    let mut pool = BatchPool::new();
    let sched = Scheduler::engine_default();
    let mut ctx = TickContext::new(pool.num_workers());
    log::info!("ecs-engine: BatchPool with {} workers, order {:?}", pool.num_workers(), sched.order_names());
    let _scene = spawn_scene(&mut world);
    let mut rays: Vec<Ray> = Vec::with_capacity(64);
    let mut ptr_events: Vec<PointerEvent> = Vec::with_capacity(64);
    let mut field_edits: Vec<FieldEdit> = Vec::with_capacity(32);
    // initial matrices
    world.tick(0.0, &pool, &sched, &mut ctx);

    let step = Duration::from_secs_f64(1.0 / TICK_HZ);
    let dt = (1.0 / TICK_HZ) as f32;
    let mut next = Instant::now() + step;
    let mut tick_count: u64 = 0;
    let mut hz = TICK_HZ as f32;
    let mut window_start = Instant::now();
    let mut window_ticks = 0u32;

    // publish initial state
    publish(&mut producer, &world, hz, tick_count, tid);

    while running.load(Ordering::Acquire) {
        if paused.load(Ordering::Acquire) {
            input.clear();
            std::thread::sleep(Duration::from_millis(16));
            next = Instant::now() + step;
            window_start = Instant::now();
            window_ticks = 0;
            continue;
        }
        taps.drain(&mut rays);
        ptr_rx.drain(&mut ptr_events);
        edit_rx.drain(&mut field_edits);
        if !field_edits.is_empty() {
            for fe in &field_edits {
                if apply_field_edit(&mut world, fe.id, fe.value) {
                    world.inspector.refresh_tick = 7; // refresh displayed text immediately next tick
                }
            }
        }
        let frame = input.drain();
        if frame.reset { reset_player(&mut world); }
        ctx.input = frame;
        // SAFETY: rays & ptr_events are not mutated or moved during world.tick; cleared to &[] immediately after.
        ctx.rays = unsafe { std::slice::from_raw_parts(rays.as_ptr(), rays.len()) };
        ctx.pointer_events = unsafe { std::slice::from_raw_parts(ptr_events.as_ptr(), ptr_events.len()) };
        ctx.button_hits = 0;
        world.tick(dt, &pool, &sched, &mut ctx);
        ctx.rays = &[];
        ctx.pointer_events = &[];
        if let Some(req) = world.inspector.pending_keyboard_request.take() {
            kbd_mailbox.publish(req);
        }
        if !rays.is_empty() {
            log::info!("ecs-engine: {} tap ray(s), {} button hit(s)", rays.len(), ctx.button_hits);
        }
        tick_count += 1;
        window_ticks += 1;
        let el = window_start.elapsed().as_secs_f32();
        if el >= 0.5 {
            hz = window_ticks as f32 / el;
            window_ticks = 0;
            window_start = Instant::now();
        }
        publish(&mut producer, &world, hz, tick_count, tid);

        let now = Instant::now();
        if next > now {
            std::thread::sleep(next - now);
            next += step;
        } else {
            // fell behind: resync rather than spiral
            next = now + step;
        }
    }
    pool.shutdown(); // joins all ecs-worker threads: no leaks
    log::info!("ecs-engine thread exiting after {tick_count} ticks");
}

fn publish(producer: &mut Producer<RenderSnapshot>, world: &World, hz: f32, ticks: u64, tid: u64) {
    let slot = producer.write_slot();
    fill_snapshot(slot, world, hz, ticks, tid);
    producer.publish();
}

/// Copy the ECS world (instances + per-entity PbrMaterial, Camera, Skybox, DirectionalLights, UI) into a snapshot.
pub fn fill_snapshot(slot: &mut RenderSnapshot, world: &World, hz: f32, ticks: u64, tid: u64) {
    slot.instances.clear(); // keeps capacity: no allocation on the hot path
    let ts = world.transforms();
    // Only entities with a Renderable component are drawn (never the player camera entity).
    let rs = world.renderables();
    for i in 0..rs.len() {
        let td = rs.transform_dense[i];
        if td == NONE || td as usize >= ts.len() { continue; }
        let td = td as usize;
        let e = Entity { index: rs.dense_entities[i], generation: world.entities.generations[rs.dense_entities[i] as usize] };
        let material = world.materials().get(e).map(|m| MaterialGpu::from(&m)).unwrap_or_default();
        slot.instances.push(InstanceData {
            model: ts.world_mat[td].to_cols_array_2d(),
            morph: world.buttons().morph_for_transform_entity(ts.dense_entities[td]),
            pad: [0.0; 3],
            material,
        });
    }
    if let Some(t) = ts.get(world.player) {
        slot.camera.pos = t.pos.into();
        slot.camera.rot = t.rot;
    }
    slot.camera.camera = crate::ui::active_camera_entity(world).and_then(|c| world.cameras().get(c)).unwrap_or_default();
    // Skybox: the "Skybox" entity if alive, else the first Skybox component, else defaults.
    slot.skybox = world.skyboxes().dense_of(world.skybox).map(|d| world.skyboxes().data[d])
        .or_else(|| world.skyboxes().data.first().copied()).unwrap_or_default();
    slot.gi = world.gi().dense_of(world.gi_entity).map(|d| world.gi().data[d])
        .or_else(|| world.gi().data.first().copied()).unwrap_or_default();
    // Directional lights in dense order (direction = the light's local +Z axis).
    let mut n = 0usize;
    for d in 0..world.lights().len() {
        if n >= MAX_LIGHTS { break; }
        let idx = world.lights().dense_entities[d];
        let Some(td) = ts.dense_of(Entity { index: idx, generation: 0 }) else { continue };
        let dir = (ts.rot[td] * Vec3::Z).normalize_or_zero();
        if dir.length_squared() < 0.5 { continue; }
        slot.lights[n] = LightSnapshot { dir_to_light: dir.to_array(), intensity: world.lights().intensity[d], color: world.lights().color[d] };
        n += 1;
    }
    slot.light_count = n as u32;
    collect_ui_instances(world, &mut slot.ui_instances, &mut slot.ui_hit_targets);
    slot.tick_hz = hz;
    slot.tick_count = ticks;
    slot.entity_count = world.entities.alive_count;
    slot.engine_tid = tid;
    slot.locomotion_mode = world.locomotions().get(world.player).map(|l| l.mode).unwrap_or(0);
}

fn reset_player(world: &mut World) {
    let p = world.player;
    if let Some(d) = world.transforms().dense_of(p) {
        world.transforms_mut().pos[d]  = PLAYER_START.into();
        world.transforms_mut().rot[d]  = Quat::IDENTITY;
    }
    if let Some(d) = world.controllers().dense_of(p) {
        world.controllers_mut().yaw[d]  = 0.0;
        world.controllers_mut().pitch[d]  = 0.0;
        world.controllers_mut().velocity[d]  = glam::Vec3A::ZERO;
    }
    if let Some(d) = world.locomotions().dense_of(p) {
        world.locomotions_mut().velocity[d]  = [0.0; 3];
        world.locomotions_mut().grounded[d]  = false;
        world.locomotions_mut().coyote_timer[d]  = 0.0;
        world.locomotions_mut().jump_buffer_timer[d]  = 0.0;
    }
    if let Some(d) = world.inputs().dense_of(p) {
        world.inputs_mut().look_delta[d]  = glam::Vec2::ZERO;
        world.inputs_mut().jump[d]  = false;
        world.inputs_mut().cycle_mode[d]  = false;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn engine_thread_runs_pauses_and_joins() {
        let mut e = EngineHandle::start();
        std::thread::sleep(Duration::from_millis(300));
        e.consumer.update();
        let s = e.consumer.read().clone();
        assert!(s.entity_count > 10, "cubes + player + material editor canvas UI");
        assert_eq!(s.instances.len(), 11);
        assert!(!s.ui_instances.is_empty(), "in-world UI instances published");
        assert!(!s.ui_hit_targets.is_empty(), "inspector interactive targets");
        assert!(s.tick_count > 5, "ticks {}", s.tick_count);
        assert!(s.engine_tid != 0);
        assert_ne!(s.instances[0].model, Mat4::IDENTITY.to_cols_array_2d(), "cube should have rotated");
        assert_eq!(s.instances[0].morph, 0.0);
        e.set_paused(true);
        std::thread::sleep(Duration::from_millis(100));
        e.consumer.update();
        let a = e.consumer.read().tick_count;
        std::thread::sleep(Duration::from_millis(150));
        e.consumer.update();
        let b = e.consumer.read().tick_count;
        assert_eq!(a, b, "paused engine must not tick");
        e.set_paused(false);
        std::thread::sleep(Duration::from_millis(100));
        e.consumer.update();
        assert!(e.consumer.read().tick_count > b);
        let hz = e.consumer.read().tick_hz;
        println!("engine tick_hz ~ {hz:.1}, tid {}", s.engine_tid);
        e.shutdown();
    }
}
