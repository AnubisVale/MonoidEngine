//! ecs-engine thread body: fixed 120 Hz simulation loop, input/tap/edit ingestion, and snapshot publishing.

use super::scene::spawn_scene;
use super::*;

pub(super) fn current_tid() -> u64 {
    #[cfg(any(target_os = "android", target_os = "linux"))]
    unsafe {
        libc::syscall(libc::SYS_gettid) as u64
    }
    #[cfg(not(any(target_os = "android", target_os = "linux")))]
    {
        0
    }
}

/// Channels and shared flags handed to the `ecs-engine` thread at startup.
pub(super) struct EngineThreadInputs {
    pub(super) producer: Producer<RenderSnapshot>,
    pub(super) taps: TapConsumer,
    pub(super) ptr_rx: PointerConsumer,
    pub(super) edit_rx: FieldEditConsumer,
    pub(super) kbd_mailbox: Arc<KeyboardRequestMailbox>,
    pub(super) input: Arc<InputBridge>,
    pub(super) running: Arc<AtomicBool>,
    pub(super) paused: Arc<AtomicBool>,
}

pub(super) fn engine_main(inputs: EngineThreadInputs) {
    let EngineThreadInputs {
        mut producer,
        taps,
        ptr_rx,
        edit_rx,
        kbd_mailbox,
        input,
        running,
        paused,
    } = inputs;
    let tid = current_tid();
    let mut world = World::default();
    let mut pool = BatchPool::new();
    let sched = Scheduler::engine_default();
    let mut ctx = TickContext::new(pool.num_workers());
    log::info!(
        "ecs-engine: BatchPool with {} workers, order {:?}",
        pool.num_workers(),
        sched.order_names()
    );
    let _scene = spawn_scene(&mut world);
    let mut rays: Vec<Ray> = Vec::with_capacity(64);
    let mut ptr_events: Vec<PointerEvent> = Vec::with_capacity(64);
    let mut field_edits: Vec<FieldEdit> = Vec::with_capacity(32);
    world.tick(0.0, &pool, &sched, &mut ctx);

    let step = Duration::from_secs_f64(1.0 / TICK_HZ);
    let dt = (1.0 / TICK_HZ) as f32;
    let mut next = Instant::now() + step;
    let mut tick_count: u64 = 0;
    let mut hz = TICK_HZ as f32;
    let mut window_start = Instant::now();
    let mut window_ticks = 0u32;

    publish(&mut producer, &mut world, hz, tick_count, tid);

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
                    world.inspector.refresh_tick = 7;
                }
            }
        }
        let frame = input.drain();
        if frame.reset {
            reset_player(&mut world);
        }
        ctx.input = frame;
        // SAFETY: rays & ptr_events are not mutated or moved during world.tick; cleared to &[] immediately after.
        ctx.rays = unsafe { std::slice::from_raw_parts(rays.as_ptr(), rays.len()) };
        ctx.pointer_events =
            unsafe { std::slice::from_raw_parts(ptr_events.as_ptr(), ptr_events.len()) };
        ctx.button_hits = 0;
        world.tick(dt, &pool, &sched, &mut ctx);
        ctx.rays = &[];
        ctx.pointer_events = &[];
        if let Some(req) = world.inspector.pending_keyboard_request.take() {
            kbd_mailbox.publish(req);
        }
        if !rays.is_empty() {
            log::info!(
                "ecs-engine: {} tap ray(s), {} button hit(s)",
                rays.len(),
                ctx.button_hits
            );
        }
        tick_count += 1;
        window_ticks += 1;
        let el = window_start.elapsed().as_secs_f32();
        if el >= 0.5 {
            hz = window_ticks as f32 / el;
            window_ticks = 0;
            window_start = Instant::now();
        }
        publish(&mut producer, &mut world, hz, tick_count, tid);

        let now = Instant::now();
        if now < next {
            let rem = next - now;
            if rem > Duration::from_millis(2) {
                std::thread::sleep(rem - Duration::from_millis(1));
            }
            while Instant::now() < next {
                std::hint::spin_loop();
            }
            next += step;
        } else {
            next = now + step;
        }
    }
    pool.shutdown();
    log::info!("ecs-engine thread exiting cleanly after {tick_count} ticks");
}

fn publish(
    producer: &mut Producer<RenderSnapshot>,
    world: &mut World,
    hz: f32,
    ticks: u64,
    tid: u64,
) {
    // Refresh cached Arc<MeshTableSnapshot> only if MeshAssets::revision() changed (zero vertex copy).
    let _ = world.meshes.snapshot();
    let slot = producer.write_slot();
    fill_snapshot(slot, world, hz, ticks, tid);
    producer.publish();
}

/// Populate a RenderSnapshot directly from a World (also used by headless tests).
pub fn fill_snapshot(slot: &mut RenderSnapshot, world: &World, hz: f32, ticks: u64, tid: u64) {
    slot.instances.clear();
    slot.instance_meshes.clear();
    slot.draw_batches.clear();
    if slot.mesh_table.revision != world.meshes.revision() {
        slot.mesh_table = world.meshes.snapshot_ref();
    }

    let ts = world.transforms();
    let mrs = world.mesh_renderers();

    // Group visible entities by MeshHandle while preserving first-seen mesh order
    // (so Main Cube stays instances[0] and all pure Box parkour blocks batch into one draw call).
    let mut mesh_order: Vec<MeshHandle> = Vec::with_capacity(8);
    let mut grouped: Vec<Vec<InstanceData>> = Vec::with_capacity(8);

    for i in 0..mrs.len() {
        if !mrs.visible[i] {
            continue;
        }
        let handle = mrs.mesh[i];
        if world.meshes.get(handle).is_none() {
            continue;
        }
        let idx = mrs.dense_entities[i];
        let e = Entity {
            index: idx,
            generation: world.entities.generations[idx as usize],
        };
        let Some(td) = ts.dense_of(e) else { continue };
        let material = world
            .materials()
            .get(e)
            .map(|m| MaterialGpu::from(&m))
            .unwrap_or_default();
        let inst = InstanceData {
            model: ts.world_mat[td].to_cols_array_2d(),
            morph: world
                .buttons()
                .morph_for_transform_entity(ts.dense_entities[td]),
            pad: [0.0; 3],
            material,
        };
        if let Some(pos) = mesh_order.iter().position(|&h| h == handle) {
            grouped[pos].push(inst);
        } else {
            mesh_order.push(handle);
            grouped.push(vec![inst]);
        }
    }

    for (handle, list) in mesh_order.into_iter().zip(grouped) {
        let first_instance = slot.instances.len() as u32;
        let instance_count = list.len() as u32;
        slot.instances.extend(list);
        for _ in 0..instance_count {
            slot.instance_meshes.push(handle);
        }
        slot.draw_batches.push(MeshDrawBatch {
            mesh: handle,
            first_instance,
            instance_count,
        });
    }

    slot.camera.camera = crate::ui::active_camera_entity(world)
        .and_then(|c| world.cameras().get(c))
        .unwrap_or_default();
    if let Some(t) = ts.get(world.player) {
        // Feet-pivot rig: eye = feet + world_up * eye_height, independent of look yaw/pitch,
        // so rotating the view never swings the camera around an offset near the eyes.
        slot.camera.pos = crate::scene::camera_eye_from_feet_pivot(
            t.pos.into(),
            t.rot,
            slot.camera.camera.eye_height,
        );
        slot.camera.rot = t.rot;
        slot.camera.player_scale = crate::scene::player_scale_from_transform(t.scale.into());
    }
    slot.skybox = world
        .skyboxes()
        .dense_of(world.skybox)
        .map(|d| world.skyboxes().data[d])
        .or_else(|| world.skyboxes().data.first().copied())
        .unwrap_or_default();
    slot.gi = world
        .gi()
        .dense_of(world.gi_entity)
        .map(|d| world.gi().data[d])
        .or_else(|| world.gi().data.first().copied())
        .unwrap_or_default();

    let mut n = 0usize;
    for d in 0..world.lights().len() {
        if n >= MAX_LIGHTS {
            break;
        }
        let idx = world.lights().dense_entities[d];
        let Some(td) = ts.dense_of(Entity {
            index: idx,
            generation: 0,
        }) else {
            continue;
        };
        let dir = (ts.rot[td] * Vec3::Z).normalize_or_zero();
        if dir.length_squared() < 0.5 {
            continue;
        }
        slot.lights[n] = LightSnapshot {
            dir_to_light: dir.to_array(),
            intensity: world.lights().intensity[d],
            color: world.lights().color[d],
        };
        n += 1;
    }
    slot.light_count = n as u32;

    slot.local_lights.clear();
    let lls = world.local_lights();
    for d in 0..lls.len() {
        if slot.local_lights.len() >= MAX_LOCAL_LIGHTS {
            break;
        }
        if !lls.enabled[d] || lls.intensity[d] <= 0.0 {
            continue;
        }
        let idx = lls.dense_entities[d];
        let Some(td) = ts.dense_of(Entity {
            index: idx,
            generation: 0,
        }) else {
            continue;
        };
        let wm = ts.world_mat[td];
        let world_pos = wm.w_axis.truncate();
        let world_dir = wm.z_axis.truncate().normalize_or_zero();
        let ll = LocalLight {
            color: lls.color[d],
            intensity: lls.intensity[d],
            range: lls.range[d],
            is_spot: lls.is_spot[d],
            inner_cone_deg: lls.inner_cone_deg[d],
            outer_cone_deg: lls.outer_cone_deg[d],
            enabled: lls.enabled[d],
        };
        slot.local_lights.push(ll.to_gpu(world_pos, world_dir));
    }
    collect_ui_instances(world, &mut slot.ui_instances, &mut slot.ui_hit_targets);
    slot.tick_hz = hz;
    slot.tick_count = ticks;
    slot.entity_count = world.entities.alive_count;
    slot.engine_tid = tid;
    slot.locomotion_mode = world
        .locomotions()
        .get(world.player)
        .map(|l| l.mode)
        .unwrap_or(0);
}

pub(super) fn reset_player(world: &mut World) {
    let p = world.player;
    if let Some(d) = world.transforms().dense_of(p) {
        world.transforms_mut().pos[d] = PLAYER_START.into();
        world.transforms_mut().rot[d] = Quat::IDENTITY;
    }
    if let Some(d) = world.controllers().dense_of(p) {
        world.controllers_mut().yaw[d] = 0.0;
        world.controllers_mut().pitch[d] = 0.0;
        world.controllers_mut().velocity[d] = glam::Vec3A::ZERO;
    }
    if let Some(d) = world.locomotions().dense_of(p) {
        world.locomotions_mut().velocity[d] = [0.0; 3];
        world.locomotions_mut().grounded[d] = false;
        world.locomotions_mut().coyote_timer[d] = 0.0;
        world.locomotions_mut().jump_buffer_timer[d] = 0.0;
    }
    if let Some(d) = world.inputs().dense_of(p) {
        world.inputs_mut().look_delta[d] = glam::Vec2::ZERO;
        world.inputs_mut().jump[d] = false;
        world.inputs_mut().cycle_mode[d] = false;
    }
}
