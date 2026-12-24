//! End-to-end integration tests exercising cross-module workflows through
//! MonoidEngine's public API (ECS + Scheduler + Physics + Locomotion + Inspector
//! + UI + RenderGraph + CPU Renderer + Logging + thiserror + WGSL validation).

use std::fs;
use std::path::PathBuf;
use std::time::Duration;

use glam::{Vec2, Vec3};
use pbrviz::ecs::{Entity, World};
use pbrviz::engine::{fill_snapshot, spawn_scene, EngineHandle, RenderSnapshot};
use pbrviz::error::{EcsError, EngineError, PhysicsError, RendererError};
use pbrviz::inspector::{
    focus_breadcrumb_chain, inspect_entity, read_field_value, rebuild_inspector_ui,
    try_apply_field_edit, FieldId, FieldValue,
};
use pbrviz::locomotion::LocomotionMode;
use pbrviz::logging::{
    flush_logs, format_recent_logs, guard_boundary, init_logging, now_epoch_ms,
    write_crash_dump_to, LogConfig,
};
use pbrviz::mesh::{morph_mesh, sd_chamfered_cube};
use pbrviz::physics::{
    validate_box_collider, validate_capsule_collider, validate_sphere_collider, BoxCollider,
    CapsuleCollider, SphereCollider,
};
use pbrviz::render_graph::{build_engine_frame_graph, FramePassKey};
use pbrviz::renderer::{build_uniforms, Renderer};
use pbrviz::scheduler::{BatchPool, Scheduler, TickContext};
use pbrviz::ui::{collect_ui_instances, hit_test_targets, ui_pointer_system, PointerEvent};

#[test]
fn end_to_end_simulation_physics_locomotion_inspector_and_snapshot() {
    let mut world = World::default();
    let scene = spawn_scene(&mut world);
    let mut pool = BatchPool::new();
    let sched = Scheduler::engine_default();
    let mut ctx = TickContext::new(pool.num_workers());

    // Simulate 30 ticks so player settles onto the Floor BoxCollider under gravity
    for _ in 0..30 {
        world.tick(1.0 / 60.0, &pool, &sched, &mut ctx);
    }
    let loco = world.locomotions().get(world.player).expect("player locomotion");
    assert!(loco.grounded, "player should be grounded on Floor");

    // Jump and walk forward
    let id = world.inputs().dense_of(world.player).unwrap();
    world.inputs_mut().move_axes[id]  = Vec2::new(0.0, 1.0);
    world.inputs_mut().jump[id]  = true;
    world.tick(1.0 / 60.0, &pool, &sched, &mut ctx);
    world.inputs_mut().jump[id]  = false;
    assert!(world.locomotions().get(world.player).unwrap().velocity[1] > 3.0);

    // Switch LocomotionController mode via Inspector typed edit (Walk -> Flight -> Noclip -> ZeroG)
    for mode in [1i32, 2, 3, 0] {
        let fid = FieldId {
            entity: scene.player,
            component: pbrviz::ecs::BuiltinIds::DEFAULT.locomotion_controller,
            field_idx: 0,
        };
        try_apply_field_edit(&mut world, fid, FieldValue::Int(mode)).expect("edit mode");
        assert_eq!(world.locomotions().get(scene.player).unwrap().mode, mode as u8);
        assert!(!LocomotionMode::from_u8(mode as u8).name().is_empty());
    }

    // Edit PbrMaterial, Camera, Skybox, GlobalIllumination, DirectionalLight via Inspector
    let targets = [
        scene.main_cube,
        scene.player,
        scene.skybox,
        scene.gi,
        scene.key_light,
        scene.floor,
        scene.inspector_canvas,
    ];
    for e in targets {
        for comp in inspect_entity(&world, e) {
            for field in comp.fields {
                if field.editable {
                    let cur = read_field_value(&world, field.id).expect("read field");
                    try_apply_field_edit(&mut world, field.id, cur).expect("roundtrip edit");
                }
            }
        }
    }

    // Verify breadcrumb focus drill-down & UI collection
    world.inspector.focus_root = Some(scene.main_cube);
    assert_eq!(focus_breadcrumb_chain(&world), vec![scene.main_cube]);
    rebuild_inspector_ui(&mut world);
    world.tick(1.0 / 60.0, &pool, &sched, &mut ctx);

    let mut snap = RenderSnapshot::default();
    fill_snapshot(&mut snap, &world, 60.0, 42, 7);
    assert!(!snap.instances.is_empty());
    assert!(!snap.ui_instances.is_empty());
    assert!(!snap.ui_hit_targets.is_empty());

    // Build GPU uniforms from snapshot & verify CPU Renderer lifecycle
    let ud = build_uniforms(&snap, 1920, 1080, 7, 1.25, 42, false);
    assert!(ud.view_proj.determinant().is_finite());
    let mut renderer = Renderer::new();
    assert_eq!(
        renderer.attach(std::ptr::null_mut(), 1920, 1080),
        Err(RendererError::NullNativeWindow)
    );
    let (ro, rd) = renderer.screen_ray(960.0, 540.0);
    let _ = hit_test_targets((ro, rd), &snap.ui_hit_targets);
    ui_pointer_system(&[PointerEvent::Down((ro, rd)), PointerEvent::Up], &mut world);

    let mut ui_inst = Vec::new();
    let mut ui_hits = Vec::new();
    collect_ui_instances(&world, &mut ui_inst, &mut ui_hits);
    assert!(!ui_inst.is_empty());

    pool.shutdown();
}

#[test]
fn end_to_end_engine_handle_mesh_render_graph_and_error_logging() {
    // 1. Live EngineHandle background thread lifecycle
    let mut engine = EngineHandle::start();
    engine.input.set_move_axes(0.2, 0.8);
    engine.input.add_look_delta(0.05, -0.02);
    engine.input.request_jump();
    std::thread::sleep(Duration::from_millis(120));
    engine.consumer.update();
    let snap = engine.consumer.read().clone();
    assert!(snap.tick_count > 0);
    assert!(snap.entity_count >= 10);
    engine.set_paused(true);
    engine.set_paused(false);
    engine.shutdown();

    // 2. Mesh geometry + SDF invariant
    let mesh = morph_mesh();
    assert!(!mesh.verts.is_empty() && mesh.idx.len() % 3 == 0);
    assert!(sd_chamfered_cube(Vec3::ZERO, 1.0, 0.1) < 0.0);

    // 3. RenderGraph GI-on vs GI-off compilation
    let g_on = build_engine_frame_graph(1280, 720, true).expect("gi on");
    let g_off = build_engine_frame_graph(1280, 720, false).expect("gi off");
    assert!(g_on.execution_order.iter().any(|p| p.key == FramePassKey::GiResolve));
    assert!(!g_off.culled_passes.is_empty());

    // 4. Typed thiserror validation across ECS + Physics
    let mut w = World::default();
    let e = w.spawn();
    assert_eq!(w.try_set_parent(e, e), Err(EcsError::SelfParent(e)));
    assert!(validate_box_collider(&BoxCollider::default()).is_ok());
    assert!(validate_sphere_collider(&SphereCollider::default()).is_ok());
    assert!(validate_capsule_collider(&CapsuleCollider::default()).is_ok());
    assert!(matches!(
        validate_sphere_collider(&SphereCollider { radius: -2.0, ..Default::default() }),
        Err(PhysicsError::InvalidShape { .. })
    ));

    // 5. Logging + file sink + panic boundary + crash dump
    let dir: PathBuf = std::env::temp_dir().join(format!(
        "monoid_int_log_{}_{}",
        std::process::id(),
        now_epoch_ms()
    ));
    let _ = fs::remove_dir_all(&dir);
    init_logging(LogConfig {
        level: log::LevelFilter::Info,
        log_dir: Some(dir.clone()),
        stderr_enabled: false,
        ..Default::default()
    })
    .expect("init integration logging");
    log::info!("integration logging verification");
    flush_logs();
    assert!(format_recent_logs(16).contains("integration logging verification"));

    let panic_err = guard_boundary("integration_boundary", || panic!("test panic")).unwrap_err();
    assert!(matches!(panic_err, EngineError::Panic { context: "integration_boundary", .. }));
    let dump = write_crash_dump_to(&dir, "integration_ctx", "fatal", None, "tail").expect("dump");
    assert!(dump.exists());
    let _ = fs::remove_dir_all(&dir);
    let _ = Entity::NULL;
}


#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CustomBeacon {
    range: f32,
    active: bool,
    pings: i32,
}

pbrviz::define_soa_store!(
    CustomBeaconStore,
    CustomBeacon,
    {
        range: f32,
        active: bool,
        pings: i32,
    },
    reflect("CustomBeacon") {
        "range": pbrviz::ecs::FieldKind::Float { min: 0.5, max: 500.0 } =>
            get(|s, d| pbrviz::ecs::FieldValue::Float(s.range[d])),
            set(|s, d, v| { s.range[d] = v.as_f32().clamp(0.5, 500.0); }),
        "active": pbrviz::ecs::FieldKind::Bool =>
            get(|s, d| pbrviz::ecs::FieldValue::Int(i32::from(s.active[d]))),
            set(|s, d, v| { s.active[d] = v.as_i32() != 0; }),
        "pings": readonly(pbrviz::ecs::FieldKind::Int { min: 0, max: i32::MAX }) =>
            get(|s, d| pbrviz::ecs::FieldValue::Int(s.pings[d])),
    }
);

#[test]
fn runtime_plugin_component_end_to_end_inspector_scheduler_and_despawn() {
    use pbrviz::ecs::{ComponentMask, Transform, World};
    use pbrviz::inspector::{
        apply_field_edit, field_edit_queue, inspect_entity, inspector_tick_system, read_field_value,
        spawn_inspector_canvas, FieldEdit, FieldId, FieldValue,
    };
    use pbrviz::scheduler::{BatchPool, Scheduler, SystemAccess, SystemId, TickContext};

    let mut w = World::default();
    let beacon_id = w.register_store(CustomBeaconStore::new());
    let e = w.spawn();
    w.insert_name(e, "PluginBeacon");
    w.insert_transform(e, Transform::default());
    assert!(w.insert_component::<CustomBeaconStore>(e, |s| {
        s.insert(e, CustomBeacon { range: 25.0, active: true, pings: 0 });
    }));

    // Generic Inspector canvas & reflection discover the plugin component automatically
    let _canvas = spawn_inspector_canvas(&mut w, e);
    w.inspector.dirty = true;
    inspector_tick_system(&mut w);
    let inspected = inspect_entity(&w, e);
    let comp = inspected.iter().find(|c| c.component == beacon_id).expect("CustomBeacon present");
    assert_eq!(comp.name, "CustomBeacon");
    assert_eq!(w.store::<CustomBeaconStore>().get(e).unwrap().range, 25.0);
    assert_eq!(comp.fields.len(), 3);

    // Edit generically through FieldEdit queue + apply_field_edit
    let (tx, rx) = field_edit_queue();
    assert!(tx.push(FieldEdit {
        id: FieldId { entity: e, component: beacon_id, field_idx: 0 },
        value: FieldValue::Float(120.0),
    }));
    let mut drained = Vec::new();
    rx.drain(&mut drained);
    for edit in drained {
        assert!(apply_field_edit(&mut w, edit.id, edit.value));
    }
    assert_eq!(
        read_field_value(&w, FieldId { entity: e, component: beacon_id, field_idx: 0 }),
        Some(FieldValue::Float(120.0))
    );

    // Schedule a plugin system with ComponentMask::from_id(beacon_id)
    let sched = Scheduler::build(vec![
        (
            SystemId::Custom(7),
            "beacon_ping",
            SystemAccess::new(ComponentMask::TRANSFORM, ComponentMask::from_id(beacon_id)),
        ),
    ])
    .expect("valid plugin DAG");
    let pool = BatchPool::new();
    let mut ctx = TickContext::new(pool.num_workers());
    sched.run_tick_with(&mut w, &pool, &mut ctx, &mut |id, world, _, _| {
        if id == 7 {
            let store = world.store_by_id_as_mut::<CustomBeaconStore>(beacon_id);
            for p in &mut store.pings {
                *p += 1;
            }
        }
    });
    assert_eq!(
        read_field_value(&w, FieldId { entity: e, component: beacon_id, field_idx: 2 }),
        Some(FieldValue::Int(1))
    );

    // Targeted bitset despawn cleans up the plugin component
    assert!(w.despawn(e));
    assert!(w.store::<CustomBeaconStore>().is_empty());
}
