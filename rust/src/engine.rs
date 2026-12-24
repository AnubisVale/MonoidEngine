//! Secondary non-main game-engine thread: fixed 120 Hz sparse-set ECS simulation publishing
//! RenderSnapshots to the renderer through a lock-free triple buffer.
use crate::ecs::{Entity, World};
use crate::input_state::InputBridge;
use glam::Quat;

use crate::triple_buffer::{Consumer, Producer, TripleBuffer};
use crate::ecs::{NONE};
use crate::scheduler::{BatchPool, Scheduler, TickContext};
use crate::tap_queue::{tap_queue, Ray, TapConsumer, TapProducer};
#[cfg(test)]
use glam::Mat4;
use glam::{Vec3, Vec3A};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

pub const PLAYER_START: glam::Vec3 = glam::Vec3::new(0.0, 0.0, 4.2);
pub const TICK_HZ: f64 = 120.0;

/// Per-instance GPU data: model matrix + morph factor (0 = beveled cube, 1 = 8-face diamond).
#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct InstanceData {
    pub model: [[f32; 4]; 4],
    pub morph: f32,
    pub pad: [f32; 3],
}

#[derive(Clone, Debug)]
pub struct RenderSnapshot {
    pub instances: Vec<InstanceData>,
    pub tick_hz: f32,
    pub tick_count: u64,
    pub entity_count: u32,
    pub engine_tid: u64,
    pub camera_pos: Vec3,
    pub camera_rot: Quat,
}
impl Default for RenderSnapshot {
    fn default() -> Self {
        RenderSnapshot { instances: Vec::with_capacity(64), tick_hz: 0.0, tick_count: 0, entity_count: 0, engine_tid: 0, camera_pos: Vec3::new(0.0, 0.0, 4.2), camera_rot: Quat::IDENTITY }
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
    pub input: Arc<InputBridge>,
}

impl EngineHandle {
    /// Queue a world-space tap ray for the engine thread (lock-free).
    pub fn push_tap(&self, ray: Ray) -> bool { self.taps.push(ray) }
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
        let input = Arc::new(InputBridge::new());
        let input2 = input.clone();
        let join = std::thread::Builder::new()
            .name("ecs-engine".into())
            .spawn(move || engine_main(producer, tap_rx, input2, r, p))
            .expect("spawn ecs-engine thread");
        EngineHandle { join: Some(join), running, paused, consumer, taps: tap_tx, input }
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
    pub player: Entity,
}

/// Default scene: spinning main cube (3D button), a smaller child cube parented to it that spins on its
/// own local axis and orbits with the parent, and the free-fly player camera.
pub fn spawn_scene(world: &mut World) -> SceneEntities {
    use crate::ecs::{Button, CharacterController, Spinner, Transform};
    // The rotating cube: origin, unit scale, oblique spin axis so every face catches the studio lights.
    let cube = world.spawn();
    world.insert_transform(cube, Transform::default());
    world.insert_spinner(cube, Spinner { axis: Vec3A::new(0.35, 1.0, 0.22).normalize(), speed: 1.1 });
    // The cube is a 3D button: starts as beveled cube (toggled = 0, morph = 0).
    world.insert_button(cube, Button::default());
    world.insert_renderable(cube, 0);
    // Second cube: child of the main cube, offset in the parent's local space, spinning on its own axis.
    let child = world.spawn();
    world.insert_transform(child, Transform { pos: Vec3A::new(1.65, 0.0, 0.0), scale: Vec3A::splat(0.42), ..Default::default() });
    world.insert_spinner(child, Spinner { axis: Vec3A::new(-0.2, 1.0, 0.5).normalize(), speed: 2.4 });
    // Its own Button: tapping it morphs only this cube. Hit sphere scaled to the small cube.
    world.insert_button(child, Button { hit_radius: 1.0, ..Default::default() });
    world.insert_renderable(child, 0);
    world.set_parent(child, cube).expect("child cube parents to main cube");
    // Player camera entity: at (0, 0, 4.2) looking down -Z so both cubes are in frame. Free-fly, no gravity.
    let player = world.spawn();
    world.insert_transform(player, Transform { pos: PLAYER_START.into(), ..Default::default() });
    world.insert_user_input(player);
    world.insert_controller(player, CharacterController::default());
    world.player = player;
    SceneEntities { main_cube: cube, child_cube: child, player }
}

fn engine_main(mut producer: Producer<RenderSnapshot>, taps: TapConsumer, input: Arc<InputBridge>, running: Arc<AtomicBool>, paused: Arc<AtomicBool>) {
    let tid = current_tid();
    let mut world = World::default();
    // Persistent execution engine: worker pool + system DAG scheduler, owned by this thread.
    let mut pool = BatchPool::new();
    let sched = Scheduler::engine_default();
    let mut ctx = TickContext::new(pool.num_workers());
    log::info!("ecs-engine: BatchPool with {} workers, order {:?}", pool.num_workers(), sched.order_names());
    let _scene = spawn_scene(&mut world);
    let mut rays: Vec<Ray> = Vec::with_capacity(64);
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
        let frame = input.drain();
        if frame.reset { reset_player(&mut world); }
        ctx.input = frame;
        // SAFETY: rays is not mutated or moved while ctx.rays points at it; cleared to &[] before the next drain.
        ctx.rays = unsafe { std::slice::from_raw_parts(rays.as_ptr(), rays.len()) };
        ctx.button_hits = 0;
        world.tick(dt, &pool, &sched, &mut ctx);
        ctx.rays = &[];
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
    slot.instances.clear(); // keeps capacity: no allocation on the hot path
    let ts = &world.transforms;
    // Only entities with a Renderable component are drawn (never the player camera entity).
    let rs = &world.renderables;
    for i in 0..rs.len() {
        let td = rs.transform_dense[i];
        if td == NONE || td as usize >= ts.len() { continue; }
        let td = td as usize;
        slot.instances.push(InstanceData {
            model: ts.world_mat[td].to_cols_array_2d(),
            morph: world.buttons.morph_for_transform_entity(ts.dense_entities[td]),
            pad: [0.0; 3],
        });
    }
    if let Some(t) = ts.get(world.player) {
        slot.camera_pos = t.pos.into();
        slot.camera_rot = t.rot;
    }
    slot.tick_hz = hz;
    slot.tick_count = ticks;
    slot.entity_count = world.entities.alive_count;
    slot.engine_tid = tid;
    producer.publish();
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
        assert_eq!(s.entity_count, 3, "main cube + child cube + player");
        assert_eq!(s.instances.len(), 2);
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

fn reset_player(world: &mut World) {
    let p = world.player;
    if let Some(d) = world.transforms.dense_of(p) {
        world.transforms.pos[d] = PLAYER_START.into();
        world.transforms.rot[d] = Quat::IDENTITY;
    }
    if let Some(d) = world.controllers.dense_of(p) {
        world.controllers.yaw[d] = 0.0;
        world.controllers.pitch[d] = 0.0;
        world.controllers.velocity[d] = glam::Vec3A::ZERO;
    }
    if let Some(d) = world.inputs.dense_of(p) {
        world.inputs.look_delta[d] = glam::Vec2::ZERO;
    }
}
