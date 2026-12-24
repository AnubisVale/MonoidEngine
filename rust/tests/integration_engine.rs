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
    let loco = world
        .locomotions()
        .get(world.player)
        .expect("player locomotion");
    assert!(loco.grounded, "player should be grounded on Floor");

    // Jump and walk forward
    let id = world.inputs().dense_of(world.player).unwrap();
    world.inputs_mut().move_axes[id] = Vec2::new(0.0, 1.0);
    world.inputs_mut().jump[id] = true;
    world.tick(1.0 / 60.0, &pool, &sched, &mut ctx);
    world.inputs_mut().jump[id] = false;
    assert!(world.locomotions().get(world.player).unwrap().velocity[1] > 3.0);

    // Switch LocomotionController mode via Inspector typed edit (Walk -> Flight -> Noclip -> ZeroG)
    for mode in [1i32, 2, 3, 0] {
        let fid = FieldId {
            entity: scene.player,
            component: pbrviz::ecs::BuiltinIds::DEFAULT.locomotion_controller,
            field_idx: 0,
        };
        try_apply_field_edit(&mut world, fid, FieldValue::Int(mode)).expect("edit mode");
        assert_eq!(
            world.locomotions().get(scene.player).unwrap().mode,
            mode as u8
        );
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
    ui_pointer_system(
        &[PointerEvent::Down((ro, rd)), PointerEvent::Up],
        &mut world,
    );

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
    assert!(g_on
        .execution_order
        .iter()
        .any(|p| p.key == FramePassKey::GiResolve));
    assert!(!g_off.culled_passes.is_empty());

    // 4. Typed thiserror validation across ECS + Physics
    let mut w = World::default();
    let e = w.spawn();
    assert_eq!(w.try_set_parent(e, e), Err(EcsError::SelfParent(e)));
    assert!(validate_box_collider(&BoxCollider::default()).is_ok());
    assert!(validate_sphere_collider(&SphereCollider::default()).is_ok());
    assert!(validate_capsule_collider(&CapsuleCollider::default()).is_ok());
    assert!(matches!(
        validate_sphere_collider(&SphereCollider {
            radius: -2.0,
            ..Default::default()
        }),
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
    assert!(matches!(
        panic_err,
        EngineError::Panic {
            context: "integration_boundary",
            ..
        }
    ));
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
        apply_field_edit, field_edit_queue, inspect_entity, inspector_tick_system,
        read_field_value, spawn_inspector_canvas, FieldEdit, FieldId, FieldValue,
    };
    use pbrviz::scheduler::{BatchPool, Scheduler, SystemAccess, SystemId, TickContext};

    let mut w = World::default();
    let beacon_id = w.register_store(CustomBeaconStore::new());
    let e = w.spawn();
    w.insert_name(e, "PluginBeacon");
    w.insert_transform(e, Transform::default());
    assert!(w.insert_component::<CustomBeaconStore>(e, |s| {
        s.insert(
            e,
            CustomBeacon {
                range: 25.0,
                active: true,
                pings: 0,
            },
        );
    }));

    // Generic Inspector canvas & reflection discover the plugin component automatically
    let _canvas = spawn_inspector_canvas(&mut w, e);
    w.inspector.dirty = true;
    inspector_tick_system(&mut w);
    let inspected = inspect_entity(&w, e);
    let comp = inspected
        .iter()
        .find(|c| c.component == beacon_id)
        .expect("CustomBeacon present");
    assert_eq!(comp.name, "CustomBeacon");
    assert_eq!(w.store::<CustomBeaconStore>().get(e).unwrap().range, 25.0);
    assert_eq!(comp.fields.len(), 3);

    // Edit generically through FieldEdit queue + apply_field_edit
    let (tx, rx) = field_edit_queue();
    assert!(tx.push(FieldEdit {
        id: FieldId {
            entity: e,
            component: beacon_id,
            field_idx: 0
        },
        value: FieldValue::Float(120.0),
    }));
    let mut drained = Vec::new();
    rx.drain(&mut drained);
    for edit in drained {
        assert!(apply_field_edit(&mut w, edit.id, edit.value));
    }
    assert_eq!(
        read_field_value(
            &w,
            FieldId {
                entity: e,
                component: beacon_id,
                field_idx: 0
            }
        ),
        Some(FieldValue::Float(120.0))
    );

    // Schedule a plugin system with ComponentMask::from_id(beacon_id)
    let sched = Scheduler::build(vec![(
        SystemId::Custom(7),
        "beacon_ping",
        SystemAccess::new(ComponentMask::TRANSFORM, ComponentMask::from_id(beacon_id)),
    )])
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
        read_field_value(
            &w,
            FieldId {
                entity: e,
                component: beacon_id,
                field_idx: 2
            }
        ),
        Some(FieldValue::Int(1))
    );

    // Targeted bitset despawn cleans up the plugin component
    assert!(w.despawn(e));
    assert!(w.store::<CustomBeaconStore>().is_empty());
}

#[test]
fn floor_is_100x100m_and_matches_visual_mesh_bounds_exactly() {
    use pbrviz::ecs::{Transform, World};
    use pbrviz::engine::{spawn_scene, FLOOR_HALF_EXTENT_M, FLOOR_THICKNESS_M, FLOOR_TOP_Y};
    use pbrviz::mesh::generate_box;
    use pbrviz::physics::ConvexShape;

    let mut w = World::default();
    let s = spawn_scene(&mut w);
    let tf: Transform = w.transforms().get(s.floor).expect("Floor transform");
    let bc = w.box_colliders().get(s.floor).expect("Floor BoxCollider");

    // Compute exact visual world AABB from the pure unit Box mesh vertices transformed by Floor's Transform.
    let mesh = generate_box(Vec3::splat(0.5));
    let mut vis_min = Vec3::splat(f32::INFINITY);
    let mut vis_max = Vec3::splat(f32::NEG_INFINITY);
    let pos = Vec3::from(tf.pos);
    let scale = Vec3::from(tf.scale);
    for v in &mesh.verts {
        let wp = pos + tf.rot * (Vec3::from(v.pos_a) * scale);
        vis_min = vis_min.min(wp);
        vis_max = vis_max.max(wp);
    }

    // Visual mesh must be exactly 100m x 100m ([-50, +50] in X and Z), top at FLOOR_TOP_Y.
    assert!(
        (vis_min.x - (-FLOOR_HALF_EXTENT_M)).abs() < 1e-4,
        "vis_min.x={}",
        vis_min.x
    );
    assert!(
        (vis_max.x - FLOOR_HALF_EXTENT_M).abs() < 1e-4,
        "vis_max.x={}",
        vis_max.x
    );
    assert!(
        (vis_min.z - (-FLOOR_HALF_EXTENT_M)).abs() < 1e-4,
        "vis_min.z={}",
        vis_min.z
    );
    assert!(
        (vis_max.z - FLOOR_HALF_EXTENT_M).abs() < 1e-4,
        "vis_max.z={}",
        vis_max.z
    );
    assert!(
        (vis_max.y - FLOOR_TOP_Y).abs() < 1e-4,
        "vis_max.y={}",
        vis_max.y
    );
    assert!(((vis_max.y - vis_min.y) - FLOOR_THICKNESS_M).abs() < 1e-4);

    // Collider world AABB must match visual mesh bounds to < 1e-4 m on all 6 faces.
    let col_aabb = ConvexShape::from_box(&bc, pos, tf.rot, scale).world_aabb();
    assert!(
        (col_aabb.min - vis_min).abs().max_element() < 1e-4,
        "min mismatch: col={:?} vis={:?}",
        col_aabb.min,
        vis_min
    );
    assert!(
        (col_aabb.max - vis_max).abs().max_element() < 1e-4,
        "max mismatch: col={:?} vis={:?}",
        col_aabb.max,
        vis_max
    );

    // Verify every static prop cube also has exact mesh-to-collider alignment and rests flush on Floor.
    for &prop in &s.test_objects {
        let ptf = w.transforms().get(prop).unwrap();
        let pbc = w.box_colliders().get(prop).unwrap();
        let col = ConvexShape::from_box(&pbc, Vec3::from(ptf.pos), ptf.rot, Vec3::from(ptf.scale))
            .world_aabb();
        let mut pmin = Vec3::splat(f32::INFINITY);
        let mut pmax = Vec3::splat(f32::NEG_INFINITY);
        for v in &mesh.verts {
            let wp = Vec3::from(ptf.pos) + ptf.rot * (Vec3::from(v.pos_a) * Vec3::from(ptf.scale));
            pmin = pmin.min(wp);
            pmax = pmax.max(wp);
        }
        assert!(
            (col.min.y - FLOOR_TOP_Y).abs() < 1e-4,
            "prop bottom must rest flush on floor: {}",
            col.min.y
        );
        assert!((col.min.y - pmin.y).abs() < 1e-4 && (col.max.y - pmax.y).abs() < 1e-4);
    }
}

#[test]
fn floor_100x100m_supports_player_near_edges_and_drops_outside() {
    use glam::Vec3A;
    use pbrviz::ecs::World;
    use pbrviz::engine::{spawn_scene, FLOOR_TOP_Y};
    use pbrviz::scheduler::{BatchPool, Scheduler, TickContext};

    let pool = BatchPool::new();
    let sched = Scheduler::engine_default();
    let mut ctx = TickContext::new(pool.num_workers());

    // Supported positions inside [-50, +50]
    for &(x, z) in &[(0.0f32, 0.0f32), (49.5, 0.0), (-49.5, 49.5)] {
        let mut w = World::default();
        let s = spawn_scene(&mut w);
        let td = w.transforms().dense_of(s.player).unwrap();
        w.transforms_mut().pos[td] = Vec3A::new(x, FLOOR_TOP_Y + 1.35, z);
        for _ in 0..120 {
            w.tick(1.0 / 120.0, &pool, &sched, &mut ctx);
        }
        let loco = w.locomotions().get(s.player).unwrap();
        let p = w.transforms().get(s.player).unwrap().pos;
        assert!(
            loco.grounded,
            "player should stay grounded at ({x}, {z}), y={}",
            p.y
        );
        assert!(
            (p.y - (FLOOR_TOP_Y + 1.30)).abs() < 0.05,
            "unexpected y={} at ({x}, {z})",
            p.y
        );
    }

    // Stepping past +-50.5m falls off the 100x100m floor
    let mut w = World::default();
    let s = spawn_scene(&mut w);
    let td = w.transforms().dense_of(s.player).unwrap();
    w.transforms_mut().pos[td] = Vec3A::new(50.5, FLOOR_TOP_Y + 1.35, 0.0);
    for _ in 0..120 {
        w.tick(1.0 / 120.0, &pool, &sched, &mut ctx);
    }
    let loco = w.locomotions().get(s.player).unwrap();
    let p = w.transforms().get(s.player).unwrap().pos;
    assert!(!loco.grounded, "player past x=50.5 should fall off floor");
    assert!(
        p.y < FLOOR_TOP_Y,
        "player should have fallen below floor top, y={}",
        p.y
    );
}

#[test]
fn standing_on_static_cube_center_edge_and_looking_down_has_zero_sliding() {
    use glam::{Quat, Vec3A};
    use pbrviz::ecs::World;
    use pbrviz::engine::{spawn_scene, FLOOR_TOP_Y, PROP_SCALE};
    use pbrviz::scheduler::{BatchPool, Scheduler, TickContext};

    let pool = BatchPool::new();
    let sched = Scheduler::engine_default();
    let mut ctx = TickContext::new(pool.num_workers());

    let prop_half = PROP_SCALE * 0.5; // 0.32 m (pure unit Box half-extent = 0.5)
    let prop_top_y = FLOOR_TOP_Y + 2.0 * prop_half; // -0.6184 m

    // Test 1: center of static prop cube ("Mirror Chrome"), plus camera pitched 60 deg downward!
    // Test 2: near the top edge (0.15 m inside the edge along rotated local +X), plus camera pitched down!
    for &(label, local_x_offset) in &[
        ("center", 0.0f32),
        ("near_edge", prop_half - 0.15),
        ("overhang_edge", prop_half + 0.10),
    ] {
        let mut w = World::default();
        let s = spawn_scene(&mut w);
        let prop_tf = w.transforms().get(s.test_objects[0]).unwrap();
        let prop_pos = Vec3::from(prop_tf.pos);
        let start_xz = prop_pos + prop_tf.rot * Vec3::new(local_x_offset, 0.0, 0.0);

        let td = w.transforms().dense_of(s.player).unwrap();
        w.transforms_mut().pos[td] = Vec3A::new(start_xz.x, prop_top_y + 1.32, start_xz.z);
        // Pitch camera 60 degrees down at the cube to verify capsule stays upright and never swings off!
        w.transforms_mut().rot[td] = Quat::from_rotation_x(-60.0f32.to_radians());
        if let Some(cd) = w.controllers().dense_of(s.player) {
            w.controllers_mut().pitch[cd] = -60.0f32.to_radians();
        }

        // Let player land and stand for 180 ticks (1.5 seconds) with zero input.
        for _ in 0..180 {
            w.tick(1.0 / 120.0, &pool, &sched, &mut ctx);
        }

        let final_pos = Vec3::from(w.transforms().get(s.player).unwrap().pos);
        let loco = w.locomotions().get(s.player).unwrap();
        let horiz_drift =
            ((final_pos.x - start_xz.x).powi(2) + (final_pos.z - start_xz.z).powi(2)).sqrt();

        assert!(
            loco.grounded,
            "{label}: player must remain grounded on static cube"
        );
        assert!(
            (final_pos.y - (prop_top_y + 1.30)).abs() < 0.04,
            "{label}: player must stay on top of cube (y={}, expected ~{})",
            final_pos.y,
            prop_top_y + 1.30
        );
        assert!(
            horiz_drift < 1e-3,
            "{label}: player slid horizontally on static cube! drift={horiz_drift:.6} m"
        );
    }
}

// ---------------- v21: Procedural Mesh Engine, MeshRenderer Reflection & Parkour Course ----------------

#[test]
fn mesh_renderer_reflection_inspector_edit_and_snapshot_batching() {
    use pbrviz::ecs::{BuiltinIds, FieldValue, MeshRenderer, Transform, World};
    use pbrviz::engine::{fill_snapshot, RenderSnapshot};
    use pbrviz::inspector::{apply_field_edit, inspect_entity, FieldId};
    use pbrviz::mesh::{generate_mesh, ProceduralMesh};

    let mut w = World::default();
    let e = w.spawn();
    w.insert_name(e, "TestProp");
    w.insert_transform(e, Transform::default());
    let builtins = w.meshes.builtins;
    w.insert_mesh_renderer(e, MeshRenderer::new(builtins.unit_box));

    // Verify MeshRenderer appears in generic Inspector reflection with 3 fields
    let comps = inspect_entity(&w, e);
    let mr_comp = comps
        .iter()
        .find(|c| c.component == BuiltinIds::DEFAULT.mesh_renderer)
        .expect("MeshRenderer must be inspectable");
    assert_eq!(mr_comp.name, "MeshRenderer");
    assert_eq!(mr_comp.fields.len(), 3);

    // Edit mesh_index -> sphere slot (3), visible -> false, cast_shadows -> false
    assert!(apply_field_edit(
        &mut w,
        FieldId {
            entity: e,
            component: BuiltinIds::DEFAULT.mesh_renderer,
            field_idx: 0
        },
        FieldValue::Int(builtins.sphere.index as i32),
    ));
    assert_eq!(
        w.mesh_renderers().get(e).unwrap().mesh.index,
        builtins.sphere.index
    );

    assert!(apply_field_edit(
        &mut w,
        FieldId {
            entity: e,
            component: BuiltinIds::DEFAULT.mesh_renderer,
            field_idx: 1
        },
        FieldValue::Int(0),
    ));
    assert!(!w.mesh_renderers().get(e).unwrap().visible);

    assert!(apply_field_edit(
        &mut w,
        FieldId {
            entity: e,
            component: BuiltinIds::DEFAULT.mesh_renderer,
            field_idx: 2
        },
        FieldValue::Int(0),
    ));
    assert!(!w.mesh_renderers().get(e).unwrap().cast_shadows);

    // Hidden MeshRenderer must not appear in RenderSnapshot
    let mut snap = RenderSnapshot::default();
    fill_snapshot(&mut snap, &w, 120.0, 1, 0);
    assert_eq!(snap.instances.len(), 0);

    // Re-enable visibility -> appears with sphere MeshHandle & zero-copy cached MeshTableSnapshot
    assert!(apply_field_edit(
        &mut w,
        FieldId {
            entity: e,
            component: BuiltinIds::DEFAULT.mesh_renderer,
            field_idx: 1
        },
        FieldValue::Int(1),
    ));
    let _ = w.meshes.snapshot();
    fill_snapshot(&mut snap, &w, 120.0, 2, 0);
    assert_eq!(snap.instances.len(), 1);
    assert_eq!(snap.draw_batches.len(), 1);
    assert_eq!(snap.draw_batches[0].mesh, builtins.sphere);
    let table_ptr = std::sync::Arc::as_ptr(&snap.mesh_table);

    // Second snapshot with unchanged MeshAssets::revision() reuses exact same Arc<MeshTableSnapshot>
    fill_snapshot(&mut snap, &w, 120.0, 3, 0);
    assert_eq!(std::sync::Arc::as_ptr(&snap.mesh_table), table_ptr);

    // Replacing a custom mesh bumps revision; removing it makes stale handle safely skipped
    let custom = w.meshes.insert_procedural(
        "CustomCyl",
        ProceduralMesh::Cylinder {
            radius: 0.4,
            height: 1.5,
            segments: 16,
        },
    );
    w.insert_mesh_renderer(e, MeshRenderer::new(custom));
    let rev_before = w.meshes.revision();
    let new_desc = ProceduralMesh::Cylinder {
        radius: 0.6,
        height: 2.0,
        segments: 20,
    };
    assert!(w.meshes.replace(custom, new_desc, generate_mesh(new_desc)));
    assert!(w.meshes.revision() > rev_before);
    fill_snapshot(&mut snap, &w, 120.0, 4, 0);
    assert_eq!(snap.mesh_table.revision, w.meshes.revision());
    assert_eq!(snap.instances.len(), 1);

    assert!(w.meshes.remove(custom));
    fill_snapshot(&mut snap, &w, 120.0, 5, 0);
    assert_eq!(
        snap.instances.len(),
        0,
        "stale MeshHandle must be skipped safely"
    );
}

#[test]
fn parkour_course_pure_box_colliders_no_overlap_and_mathematically_jumpable() {
    use pbrviz::ecs::World;
    use pbrviz::engine::{spawn_scene, FLOOR_TOP_Y};
    use pbrviz::locomotion::LocomotionController;
    use pbrviz::physics::ConvexShape;
    use pbrviz::scheduler::{BatchPool, Scheduler, TickContext};

    let pool = BatchPool::new();
    let sched = Scheduler::engine_default();
    let mut ctx = TickContext::new(pool.num_workers());
    let mut w = World::default();
    let s = spawn_scene(&mut w);
    w.tick(0.0, &pool, &sched, &mut ctx);

    let builtins = w.meshes.builtins;
    assert!(
        s.parkour_blocks.len() >= 15,
        "expected substantial parkour course"
    );

    // Inspector Canvas world AABB
    let cd = w.canvases().dense_of(s.inspector_canvas).unwrap();
    let td = w.transforms().dense_of(s.inspector_canvas).unwrap();
    let wm = w.transforms().world_mat[td];
    let half_w = (w.canvases().width_px[cd] / w.canvases().pixels_per_unit[cd]) * 0.5;
    let half_h = (w.canvases().height_px[cd] / w.canvases().pixels_per_unit[cd]) * 0.5;
    let mut c_min = Vec3::splat(f32::INFINITY);
    let mut c_max = Vec3::splat(f32::NEG_INFINITY);
    for sx in [-1.0f32, 1.0] {
        for sy in [-1.0f32, 1.0] {
            for sz in [-0.15f32, 0.15] {
                let p = wm.transform_point3(Vec3::new(sx * half_w, sy * half_h, sz));
                c_min = c_min.min(p);
                c_max = c_max.max(p);
            }
        }
    }

    // 1. Verify every parkour block + beacon uses pure unit Box mesh, no Button morph, exact BoxCollider, no Inspector overlap
    let mut all_parkour = s.parkour_blocks.clone();
    all_parkour.push(s.parkour_beacon);
    for &e in &all_parkour {
        let mr = w
            .mesh_renderers()
            .get(e)
            .expect("parkour block has MeshRenderer");
        assert_eq!(
            mr.mesh,
            builtins.unit_box,
            "parkour block {:?} must use pure Box mesh",
            w.names().get(e)
        );
        assert!(
            w.buttons().dense_of(e).is_none(),
            "parkour block {:?} must not morph",
            w.names().get(e)
        );
        let bc = w
            .box_colliders()
            .get(e)
            .expect("parkour block has BoxCollider");
        assert_eq!(
            bc.half_extents,
            [0.5, 0.5, 0.5],
            "exact unit Box half_extents"
        );
        let tf = w.transforms().get(e).unwrap();
        let aabb = ConvexShape::from_box(&bc, Vec3::from(tf.pos), tf.rot, Vec3::from(tf.scale))
            .world_aabb();
        let overlap = aabb.min.x <= c_max.x
            && aabb.max.x >= c_min.x
            && aabb.min.y <= c_max.y
            && aabb.max.y >= c_min.y
            && aabb.min.z <= c_max.z
            && aabb.max.z >= c_min.z;
        assert!(
            !overlap,
            "parkour block {:?} overlaps Inspector",
            w.names().get(e)
        );
    }

    // 2. Verify every consecutive jump in parkour_blocks is mathematically reachable with LocomotionController::default()
    let loco = LocomotionController::default();
    let g = -loco.gravity[1] * loco.gravity_scale; // 9.81 m/s^2
    let v0 = loco.jump_speed; // 5.2 m/s
    let max_jump_height = (v0 * v0) / (2.0 * g); // ~1.378 m
    let capsule_radius = w.capsule_colliders().get(s.player).unwrap().radius;

    // Entry step must be reachable from the Floor
    let first_tf = w.transforms().get(s.parkour_blocks[0]).unwrap();
    let first_top = first_tf.pos.y + first_tf.scale.y * 0.5;
    assert!(
        first_top - FLOOR_TOP_Y < max_jump_height - 0.15,
        "first step height {} exceeds comfortable jump apex {}",
        first_top - FLOOR_TOP_Y,
        max_jump_height
    );

    for pair in s.parkour_blocks.windows(2) {
        let a_tf = w.transforms().get(pair[0]).unwrap();
        let b_tf = w.transforms().get(pair[1]).unwrap();
        let a_top = a_tf.pos.y + a_tf.scale.y * 0.5;
        let b_top = b_tf.pos.y + b_tf.scale.y * 0.5;
        let dy = b_top - a_top;
        assert!(
            dy < max_jump_height - 0.15,
            "jump {:?} -> {:?} dy={dy:.3}m exceeds comfortable jump height {max_jump_height:.3}m",
            w.names().get(pair[0]),
            w.names().get(pair[1])
        );
        // Horizontal edge-to-edge clearance between AABB footprints in XZ
        let dx = ((b_tf.pos.x - a_tf.pos.x).abs() - (a_tf.scale.x + b_tf.scale.x) * 0.5).max(0.0);
        let dz = ((b_tf.pos.z - a_tf.pos.z).abs() - (a_tf.scale.z + b_tf.scale.z) * 0.5).max(0.0);
        let edge_gap = (dx * dx + dz * dz).sqrt();
        // Air time to land at height delta dy
        let disc = (v0 * v0 - 2.0 * g * dy).max(0.0);
        let t_air = (v0 + disc.sqrt()) / g;
        // Reachable edge gap at walk speed (plus capsule radius edge forgiveness)
        let walk_reach = loco.walk_speed * t_air + capsule_radius;
        assert!(
            edge_gap < walk_reach - 0.25,
            "jump {:?} -> {:?} gap={edge_gap:.3}m exceeds walk reach {walk_reach:.3}m (dy={dy:.3}m)",
            w.names().get(pair[0]), w.names().get(pair[1])
        );
    }

    // 3. Verify Procedural Mesh Showcase (Cylinder, Sphere, Capsule, Quad)
    let expected_handles = [
        builtins.cylinder,
        builtins.sphere,
        builtins.capsule,
        builtins.quad,
    ];
    for (&e, &exp_h) in s.showcase_meshes.iter().zip(expected_handles.iter()) {
        assert_eq!(w.mesh_renderers().get(e).unwrap().mesh, exp_h);
    }
}

#[test]
fn cornell_box_vxgi_enclosure_uses_pure_boxes_matte_materials_inside_vxgi_and_no_overlap() {
    use pbrviz::ecs::World;
    use pbrviz::engine::spawn_scene;
    use pbrviz::physics::ConvexShape;
    use pbrviz::scheduler::{BatchPool, Scheduler, TickContext};

    let pool = BatchPool::new();
    let sched = Scheduler::engine_default();
    let mut ctx = TickContext::new(pool.num_workers());
    let mut w = World::default();
    let s = spawn_scene(&mut w);
    w.tick(0.0, &pool, &sched, &mut ctx);

    let builtins = w.meshes.builtins;
    assert_eq!(w.names().get(s.cornell_box), Some("Cornell Box"));
    assert_eq!(s.cornell_box_parts.len(), 8);

    // VXGI default half-extent around origin (voxel_world_extent = 12.0 -> [-6, +6]^3)
    let gi_half = w.gi().get(s.gi).unwrap().voxel_world_extent * 0.5;

    // Inspector Canvas world AABB
    let cd = w.canvases().dense_of(s.inspector_canvas).unwrap();
    let td = w.transforms().dense_of(s.inspector_canvas).unwrap();
    let wm = w.transforms().world_mat[td];
    let half_w = (w.canvases().width_px[cd] / w.canvases().pixels_per_unit[cd]) * 0.5;
    let half_h = (w.canvases().height_px[cd] / w.canvases().pixels_per_unit[cd]) * 0.5;
    let mut c_min = Vec3::splat(f32::INFINITY);
    let mut c_max = Vec3::splat(f32::NEG_INFINITY);
    for sx in [-1.0f32, 1.0] {
        for sy in [-1.0f32, 1.0] {
            for sz in [-0.15f32, 0.15] {
                let p = wm.transform_point3(Vec3::new(sx * half_w, sy * half_h, sz));
                c_min = c_min.min(p);
                c_max = c_max.max(p);
            }
        }
    }

    let mut has_emissive_light = false;
    let mut has_red_wall = false;
    let mut has_green_wall = false;

    for &part in &s.cornell_box_parts {
        // Parented cleanly under Cornell Box root
        assert_eq!(w.parent_of(part), Some(s.cornell_box));
        // Pure sharp Box procedural mesh + exact matching BoxCollider
        assert_eq!(
            w.mesh_renderers().get(part).unwrap().mesh,
            builtins.unit_box
        );
        let bc = w
            .box_colliders()
            .get(part)
            .expect("Cornell part has BoxCollider");
        assert_eq!(bc.half_extents, [0.5, 0.5, 0.5]);
        // Matte material (roughness >= 0.85, metallic == 0.0) so SSR never dominates VXGI
        let mat = w
            .materials()
            .get(part)
            .expect("Cornell part has PbrMaterial");
        assert!(
            mat.roughness >= 0.85,
            "Cornell part {:?} roughness {} < 0.85",
            w.names().get(part),
            mat.roughness
        );
        assert!(
            mat.metallic.abs() < 1e-4,
            "Cornell part {:?} metallic must be 0",
            w.names().get(part)
        );
        if mat.emissive[0] > 4.0 && mat.emissive[1] > 4.0 && mat.emissive[2] > 4.0 {
            has_emissive_light = true;
        }
        if mat.base_color[0] > 0.4 && mat.base_color[1] < 0.05 && mat.base_color[2] < 0.05 {
            has_red_wall = true;
        }
        if mat.base_color[1] > 0.3 && mat.base_color[0] < 0.05 && mat.base_color[2] < 0.05 {
            has_green_wall = true;
        }

        // Compute world AABB from world_mat and verify strictly inside VXGI voxel bounds [-6, +6]^3
        let ptd = w.transforms().dense_of(part).unwrap();
        let pwm = w.transforms().world_mat[ptd];
        let (scale, rot, pos) = pwm.to_scale_rotation_translation();
        let aabb = ConvexShape::from_box(&bc, pos, rot, scale).world_aabb();
        assert!(
            aabb.min.x >= -gi_half
                && aabb.max.x <= gi_half
                && aabb.min.y >= -gi_half
                && aabb.max.y <= gi_half
                && aabb.min.z >= -gi_half
                && aabb.max.z <= gi_half,
            "Cornell part {:?} ({:?}..{:?}) outside VXGI bounds [-{gi_half}, +{gi_half}]^3",
            w.names().get(part),
            aabb.min,
            aabb.max
        );

        // Zero overlap with Inspector Canvas
        let insp_overlap = aabb.min.x <= c_max.x
            && aabb.max.x >= c_min.x
            && aabb.min.y <= c_max.y
            && aabb.max.y >= c_min.y
            && aabb.min.z <= c_max.z
            && aabb.max.z >= c_min.z;
        assert!(
            !insp_overlap,
            "Cornell part {:?} overlaps Inspector",
            w.names().get(part)
        );

        // Zero overlap with any parkour block
        for &pk in &s.parkour_blocks {
            let ptf = w.transforms().get(pk).unwrap();
            let pbc = w.box_colliders().get(pk).unwrap();
            let paabb =
                ConvexShape::from_box(&pbc, Vec3::from(ptf.pos), ptf.rot, Vec3::from(ptf.scale))
                    .world_aabb();
            let pk_overlap = aabb.min.x <= paabb.max.x
                && aabb.max.x >= paabb.min.x
                && aabb.min.y <= paabb.max.y
                && aabb.max.y >= paabb.min.y
                && aabb.min.z <= paabb.max.z
                && aabb.max.z >= paabb.min.z;
            assert!(
                !pk_overlap,
                "Cornell part {:?} overlaps parkour block {:?}",
                w.names().get(part),
                w.names().get(pk)
            );
        }
    }

    assert!(
        has_emissive_light,
        "Cornell Box must have bright emissive ceiling light"
    );
    assert!(has_red_wall, "Cornell Box must have matte red left wall");
    assert!(
        has_green_wall,
        "Cornell Box must have matte green right wall"
    );
}
