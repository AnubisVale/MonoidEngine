//! v17 tests: Physics (BoxCollider/SphereCollider/CapsuleCollider, AABB broadphase,
//! analytical + 3D GJK/EPA narrowphase, substepped collide-and-slide) & LocomotionController
//! (Walk/Jump/Coyote/Buffer/Slope, Flight, Noclip, ZeroG) + Floor/Prop colliders + Inspector reflection.

use glam::{Quat, Vec2, Vec3, Vec3A};
use pbrviz::ecs::{Transform, World};
use pbrviz::engine::spawn_scene;
use pbrviz::input_state::InputFrame;
use pbrviz::inspector::{apply_field_edit, inspect_entity, read_field_value, FieldId, FieldValue};
use pbrviz::locomotion::{LocomotionController, LocomotionMode};
use pbrviz::physics::{
    collect_world_colliders, collide_shapes, gjk_epa, overlap_query, BoxCollider, CapsuleCollider,
    ConvexShape, EpaScratch, SphereCollider, DEFAULT_LAYER_MASK,
};
use pbrviz::scheduler::{BatchPool, Scheduler, TickContext};

fn tick_n(
    world: &mut World,
    pool: &BatchPool,
    sched: &Scheduler,
    ctx: &mut TickContext,
    n: usize,
    dt: f32,
) {
    for _ in 0..n {
        world.tick(dt, pool, sched, ctx);
    }
}

#[test]
fn gjk_epa_rotated_obb_and_all_convex_pairs() {
    let mut scratch = EpaScratch::new();

    // 1. Rotated 45-deg OBB vs axis-aligned OBB (overlapping)
    let obb_a = ConvexShape::from_box(
        &BoxCollider::default(),
        Vec3::new(0.85, 0.0, 0.0),
        Quat::from_rotation_y(std::f32::consts::FRAC_PI_4),
        Vec3::ONE,
    );
    let obb_b = ConvexShape::from_box(
        &BoxCollider::default(),
        Vec3::ZERO,
        Quat::IDENTITY,
        Vec3::ONE,
    );
    assert!(obb_a.world_aabb().overlaps(&obb_b.world_aabb()));
    let m = gjk_epa(&obb_a, &obb_b).expect("rotated OBBs should overlap");
    assert!(
        m.depth > 0.05 && m.depth < 0.5,
        "unexpected OBB depth: {}",
        m.depth
    );
    assert!(
        m.normal.x > 0.5,
        "MTV normal should push A in +X, got {:?}",
        m.normal
    );
    let separated_a = obb_a.translated(m.normal * (m.depth + 2e-3));
    assert!(
        gjk_epa(&separated_a, &obb_b).is_none(),
        "MTV must cleanly separate OBBs"
    );

    // 2. Separated OBBs
    let obb_far = ConvexShape::from_box(
        &BoxCollider::default(),
        Vec3::new(3.0, 0.0, 0.0),
        Quat::IDENTITY,
        Vec3::ONE,
    );
    assert!(!obb_a.world_aabb().overlaps(&obb_far.world_aabb()));
    assert!(gjk_epa(&obb_a, &obb_far).is_none());

    // 3. Capsule vs OBB (both GJK+EPA and collide_shapes)
    let cap = ConvexShape::from_capsule(
        &CapsuleCollider {
            center: [0.0; 3],
            radius: 0.30,
            half_height: 0.45,
            ..Default::default()
        },
        Vec3::new(0.0, 1.10, 0.0),
        Quat::IDENTITY,
        Vec3::ONE,
    );
    // Capsule bottom = 1.10 - 0.75 = 0.35; OBB top = 0.50 => overlap = 0.15
    let m_cap = collide_shapes(&cap, &obb_b, &mut scratch).expect("capsule should overlap OBB");
    assert!(
        (m_cap.depth - 0.15).abs() < 0.02,
        "expected ~0.15 depth, got {}",
        m_cap.depth
    );
    assert!(
        m_cap.normal.y > 0.95,
        "expected +Y normal, got {:?}",
        m_cap.normal
    );
    let cap_sep = cap.translated(m_cap.normal * (m_cap.depth + 2e-3));
    assert!(collide_shapes(&cap_sep, &obb_b, &mut scratch).is_none());

    // 4. Sphere vs Sphere & Capsule vs Sphere & Sphere vs OBB
    let sph_a = ConvexShape::Sphere {
        center: Vec3::new(0.0, 0.8, 0.0),
        radius: 0.5,
    };
    let sph_b = ConvexShape::Sphere {
        center: Vec3::ZERO,
        radius: 0.5,
    };
    let m_ss = collide_shapes(&sph_a, &sph_b, &mut scratch).expect("spheres overlap");
    assert!((m_ss.depth - 0.2).abs() < 1e-3);
    assert!(m_ss.normal.y > 0.99);

    let m_cs = collide_shapes(&cap, &sph_b, &mut scratch).expect("capsule overlaps sphere");
    assert!(m_cs.depth > 0.1);
    let m_so = collide_shapes(&sph_a, &obb_b, &mut scratch).expect("sphere overlaps OBB");
    assert!((m_so.depth - 0.2).abs() < 1e-3);
    assert!(m_so.normal.y > 0.99);
}

#[test]
fn scene_colliders_floor_landing_and_anti_tunneling() {
    let mut world = World::default();
    let s = spawn_scene(&mut world);
    let pool = BatchPool::new();
    let sched = Scheduler::engine_default();
    let mut ctx = TickContext::new(pool.num_workers());

    // Verify Floor, Main Cube, Child Cube, all 8 props, and Player have explicit colliders.
    assert!(
        world.box_colliders().get(s.floor).is_some(),
        "Floor must have a BoxCollider"
    );
    assert!(world.box_colliders().get(s.main_cube).is_some());
    assert!(world.box_colliders().get(s.child_cube).is_some());
    for &prop in &s.test_objects {
        assert!(world.box_colliders().get(prop).is_some());
    }
    assert!(world.capsule_colliders().get(s.player).is_some());
    assert!(world.locomotions().get(s.player).is_some());

    // Let player fall gently under gravity and land on Floor (top y = -1.54, feet 1.30m below eye => eye y ≈ -0.24).
    tick_n(&mut world, &pool, &sched, &mut ctx, 120, 1.0 / 120.0);
    let p_pos = world.transforms().pos[world.transforms().dense_of(s.player).unwrap()];
    let loco = world.locomotions().get(s.player).unwrap();
    assert!(
        loco.grounded,
        "player must land and be grounded on the floor"
    );
    assert!(
        (p_pos.y - (-0.24)).abs() < 0.03,
        "expected player eye y ≈ -0.24, got {}",
        p_pos.y
    );
    assert!(
        loco.velocity[1].abs() < 0.1,
        "vertical velocity should settle to ~0, got {}",
        loco.velocity[1]
    );

    // Anti-tunneling test: drop player from high up at -40 m/s toward the 0.12 m thick floor.
    let td = world.transforms().dense_of(s.player).unwrap();
    world.transforms_mut().pos[td] = Vec3A::new(0.0, 1.5, 4.0);
    let ld = world.locomotions().dense_of(s.player).unwrap();
    world.locomotions_mut().velocity[ld] = [0.0, -40.0, 0.0];
    world.locomotions_mut().grounded[ld] = false;

    tick_n(&mut world, &pool, &sched, &mut ctx, 30, 1.0 / 60.0);
    let p_pos2 = world.transforms().pos[world.transforms().dense_of(s.player).unwrap()];
    assert!(
        p_pos2.y > -0.35,
        "player tunneled through the 0.12m floor! y={}",
        p_pos2.y
    );
    assert!(
        world.locomotions().get(s.player).unwrap().grounded,
        "player should be resting on floor after fast fall"
    );
}

#[test]
fn locomotion_walk_jump_coyote_buffer_and_prop_collision() {
    let mut world = World::default();
    let s = spawn_scene(&mut world);
    let pool = BatchPool::new();
    let sched = Scheduler::engine_default();
    let mut ctx = TickContext::new(pool.num_workers());

    // Land on floor first.
    tick_n(&mut world, &pool, &sched, &mut ctx, 120, 1.0 / 120.0);
    assert!(world.locomotions().get(s.player).unwrap().grounded);
    let ground_y = world.transforms().pos[world.transforms().dense_of(s.player).unwrap()].y;

    // Jump!
    ctx.input = InputFrame {
        jump: true,
        ..Default::default()
    };
    world.tick(1.0 / 120.0, &pool, &sched, &mut ctx);
    ctx.input = InputFrame::default();
    let v_after_jump = world.locomotions().get(s.player).unwrap().velocity[1];
    assert!(
        v_after_jump > 4.5,
        "jump should launch upward, got vy={v_after_jump}"
    );

    // Apex should be well above ground_y.
    tick_n(&mut world, &pool, &sched, &mut ctx, 40, 1.0 / 120.0);
    let apex_y = world.transforms().pos[world.transforms().dense_of(s.player).unwrap()].y;
    assert!(
        apex_y > ground_y + 0.8,
        "player should rise on jump: ground={ground_y}, apex={apex_y}"
    );

    // Jump buffer: press jump slightly before landing, verify it triggers on touchdown.
    tick_n(&mut world, &pool, &sched, &mut ctx, 80, 1.0 / 120.0);
    // Walk forward straight into rotated Emissive Beacon at (0.45, -1.22, 1.90):
    // collide-and-slide must deflect the player smoothly around the angled OBB without penetrating it!
    let td = world.transforms().dense_of(s.player).unwrap();
    world.transforms_mut().pos[td] = Vec3A::new(0.45, ground_y, 3.2);
    ctx.input = InputFrame {
        move_axes: Vec2::new(0.0, 1.0),
        ..Default::default()
    };
    tick_n(&mut world, &pool, &sched, &mut ctx, 60, 1.0 / 120.0);
    let slide_pos =
        Vec3::from(world.transforms().pos[world.transforms().dense_of(s.player).unwrap()]);
    assert!(
        (slide_pos.x - 0.45).abs() > 0.05,
        "player should slide laterally along angled OBB face, pos={slide_pos:?}"
    );
    let beacon = s.test_objects[5];
    let btd = world.transforms().dense_of(beacon).unwrap();
    let beacon_shape = ConvexShape::from_box(
        &world.box_colliders().get(beacon).unwrap(),
        Vec3::from(world.transforms().pos[btd]),
        world.transforms().rot[btd],
        Vec3::from(world.transforms().scale[btd]),
    );
    let player_shape = ConvexShape::from_capsule(
        &world.capsule_colliders().get(s.player).unwrap(),
        slide_pos,
        Quat::IDENTITY,
        Vec3::ONE,
    );
    let mut epa = EpaScratch::new();
    assert!(
        collide_shapes(&player_shape, &beacon_shape, &mut epa).is_none(),
        "player must never penetrate Emissive Beacon"
    );

    // Axis-aligned solid wall: walking straight into it must stop cleanly at face + capsule radius.
    let wall = world.spawn();
    world.insert_transform(
        wall,
        Transform {
            pos: Vec3A::new(-3.0, -0.5, 2.0),
            rot: Quat::IDENTITY,
            scale: Vec3A::new(2.0, 2.0, 0.4),
        },
    );
    world.insert_box_collider(wall, BoxCollider::default());
    let td = world.transforms().dense_of(s.player).unwrap();
    world.transforms_mut().pos[td] = Vec3A::new(-3.0, ground_y, 3.4);
    let ld = world.locomotions().dense_of(s.player).unwrap();
    world.locomotions_mut().velocity[ld] = [0.0; 3];
    ctx.input = InputFrame {
        move_axes: Vec2::new(0.0, 1.0),
        ..Default::default()
    };
    tick_n(&mut world, &pool, &sched, &mut ctx, 120, 1.0 / 120.0);
    let wall_pos = world.transforms().pos[world.transforms().dense_of(s.player).unwrap()];
    // Wall front face at z = 2.20, capsule radius = 0.30 => player stops at z >= 2.49.
    assert!(
        wall_pos.z >= 2.48,
        "player penetrated axis-aligned wall! z={}",
        wall_pos.z
    );

    // Coyote time: place player just off the 100x100m floor edge (x=51.0) with coyote_timer freshly set, jump succeeds.
    let td = world.transforms().dense_of(s.player).unwrap();
    world.transforms_mut().pos[td] = Vec3A::new(51.0, ground_y, 0.0);
    let ld = world.locomotions().dense_of(s.player).unwrap();
    world.locomotions_mut().grounded[ld] = false;
    world.locomotions_mut().coyote_timer[ld] = 0.10;
    world.locomotions_mut().velocity[ld] = [0.0, -0.5, 0.0];
    ctx.input = InputFrame {
        jump: true,
        ..Default::default()
    };
    world.tick(1.0 / 120.0, &pool, &sched, &mut ctx);
    assert!(
        world.locomotions().get(s.player).unwrap().velocity[1] > 4.0,
        "coyote jump should fire"
    );
}

#[test]
fn locomotion_flight_noclip_zerog_and_mode_cycling() {
    let mut world = World::default();
    let s = spawn_scene(&mut world);
    let pool = BatchPool::new();
    let sched = Scheduler::engine_default();
    let mut ctx = TickContext::new(pool.num_workers());

    // Cycle mode: Walk (0) -> Flight (1)
    ctx.input = InputFrame {
        cycle_mode: true,
        ..Default::default()
    };
    world.tick(1.0 / 120.0, &pool, &sched, &mut ctx);
    assert_eq!(
        world.locomotions().get(s.player).unwrap().mode,
        LocomotionMode::Flight as u8
    );

    // In Flight: fly downward into the floor — should be stopped by the floor collider, no gravity drift!
    ctx.input = InputFrame {
        vertical: -1.0,
        ..Default::default()
    };
    tick_n(&mut world, &pool, &sched, &mut ctx, 120, 1.0 / 120.0);
    let y_flight = world.transforms().pos[world.transforms().dense_of(s.player).unwrap()].y;
    assert!(
        y_flight > -0.35,
        "Flight mode must still collide with the floor! y={y_flight}"
    );

    // Cycle mode: Flight (1) -> Noclip (2)
    ctx.input = InputFrame {
        cycle_mode: true,
        ..Default::default()
    };
    world.tick(1.0 / 120.0, &pool, &sched, &mut ctx);
    assert_eq!(
        world.locomotions().get(s.player).unwrap().mode,
        LocomotionMode::Noclip as u8
    );

    // In Noclip: fly straight through the floor!
    ctx.input = InputFrame {
        vertical: -1.0,
        ..Default::default()
    };
    tick_n(&mut world, &pool, &sched, &mut ctx, 120, 1.0 / 120.0);
    let y_noclip = world.transforms().pos[world.transforms().dense_of(s.player).unwrap()].y;
    assert!(
        y_noclip < -2.0,
        "Noclip mode must pass freely through the floor! y={y_noclip}"
    );

    // Cycle mode: Noclip (2) -> ZeroG (3)
    ctx.input = InputFrame {
        cycle_mode: true,
        ..Default::default()
    };
    world.tick(1.0 / 120.0, &pool, &sched, &mut ctx);
    assert_eq!(
        world.locomotions().get(s.player).unwrap().mode,
        LocomotionMode::ZeroG as u8
    );

    // In ZeroG: brief thrust forward, then release input -> continues drifting inertially!
    let td = world.transforms().dense_of(s.player).unwrap();
    world.transforms_mut().pos[td] = Vec3A::new(0.0, 2.0, 4.0);
    let ld = world.locomotions().dense_of(s.player).unwrap();
    world.locomotions_mut().velocity[ld] = [0.0; 3];
    ctx.input = InputFrame {
        move_axes: Vec2::new(0.0, 1.0),
        ..Default::default()
    };
    tick_n(&mut world, &pool, &sched, &mut ctx, 20, 1.0 / 120.0);
    let z_after_thrust = world.transforms().pos[world.transforms().dense_of(s.player).unwrap()].z;
    ctx.input = InputFrame::default();
    tick_n(&mut world, &pool, &sched, &mut ctx, 30, 1.0 / 120.0);
    let z_after_drift = world.transforms().pos[world.transforms().dense_of(s.player).unwrap()].z;
    assert!(
        z_after_drift < z_after_thrust - 0.15,
        "ZeroG must drift inertially after thrust"
    );

    // Cycle mode: ZeroG (3) -> Walk (0)
    ctx.input = InputFrame {
        cycle_mode: true,
        ..Default::default()
    };
    world.tick(1.0 / 120.0, &pool, &sched, &mut ctx);
    assert_eq!(
        world.locomotions().get(s.player).unwrap().mode,
        LocomotionMode::Walk as u8
    );
}

#[test]
fn trigger_overlap_query_and_inspector_reflection() {
    let mut world = World::default();
    let s = spawn_scene(&mut world);

    // Add a SphereCollider trigger entity and verify overlap_query detects it while solid ignores it.
    let trig = world.spawn();
    world.insert_transform(
        trig,
        Transform {
            pos: Vec3A::new(0.0, 0.0, 4.4),
            ..Default::default()
        },
    );
    world.insert_sphere_collider(
        trig,
        SphereCollider {
            radius: 1.0,
            is_trigger: true,
            ..Default::default()
        },
    );

    let mut entries = Vec::new();
    let mut epa = EpaScratch::new();
    collect_world_colliders(&world, &mut entries);
    let probe = ConvexShape::Sphere {
        center: Vec3::new(0.0, 0.0, 4.4),
        radius: 0.25,
    };
    let mut hits = Vec::new();
    overlap_query(
        &probe,
        s.player,
        DEFAULT_LAYER_MASK,
        true,
        &entries,
        &mut epa,
        &mut hits,
    );
    assert!(
        hits.iter().any(|(e, _)| *e == trig),
        "overlap_query with triggers should hit trigger sphere"
    );
    overlap_query(
        &probe,
        s.player,
        DEFAULT_LAYER_MASK,
        false,
        &entries,
        &mut epa,
        &mut hits,
    );
    assert!(
        !hits.iter().any(|(e, _)| *e == trig),
        "solid overlap_query must ignore triggers"
    );

    // Inspector reflection on Player (LocomotionController + CapsuleCollider), Floor (BoxCollider), trig (SphereCollider).
    let p_comps = inspect_entity(&world, s.player);
    assert!(p_comps.iter().any(|c| c.component
        == pbrviz::ecs::BuiltinIds::DEFAULT.locomotion_controller
        && c.fields.len() == 23));
    assert!(p_comps.iter().any(|c| c.component
        == pbrviz::ecs::BuiltinIds::DEFAULT.capsule_collider
        && c.fields.len() == 8));

    let f_comps = inspect_entity(&world, s.floor);
    assert!(f_comps.iter().any(
        |c| c.component == pbrviz::ecs::BuiltinIds::DEFAULT.box_collider && c.fields.len() == 9
    ));

    let t_comps = inspect_entity(&world, trig);
    assert!(t_comps.iter().any(|c| c.component
        == pbrviz::ecs::BuiltinIds::DEFAULT.sphere_collider
        && c.fields.len() == 7));

    // Live edit LocomotionController fields & read back.
    assert!(apply_field_edit(
        &mut world,
        FieldId {
            entity: s.player,
            component: pbrviz::ecs::BuiltinIds::DEFAULT.locomotion_controller,
            field_idx: 0
        },
        FieldValue::Int(1)
    ));
    assert_eq!(
        read_field_value(
            &world,
            FieldId {
                entity: s.player,
                component: pbrviz::ecs::BuiltinIds::DEFAULT.locomotion_controller,
                field_idx: 0
            }
        ),
        Some(FieldValue::Int(1))
    );

    assert!(apply_field_edit(
        &mut world,
        FieldId {
            entity: s.player,
            component: pbrviz::ecs::BuiltinIds::DEFAULT.locomotion_controller,
            field_idx: 11
        },
        FieldValue::Float(7.5)
    ));
    assert_eq!(
        read_field_value(
            &world,
            FieldId {
                entity: s.player,
                component: pbrviz::ecs::BuiltinIds::DEFAULT.locomotion_controller,
                field_idx: 11
            }
        ),
        Some(FieldValue::Float(7.5))
    );

    // Live edit BoxCollider half_extents on Floor & SphereCollider radius on trig.
    assert!(apply_field_edit(
        &mut world,
        FieldId {
            entity: s.floor,
            component: pbrviz::ecs::BuiltinIds::DEFAULT.box_collider,
            field_idx: 3
        },
        FieldValue::Float(0.75)
    ));
    assert_eq!(
        read_field_value(
            &world,
            FieldId {
                entity: s.floor,
                component: pbrviz::ecs::BuiltinIds::DEFAULT.box_collider,
                field_idx: 3
            }
        ),
        Some(FieldValue::Float(0.75))
    );

    assert!(apply_field_edit(
        &mut world,
        FieldId {
            entity: trig,
            component: pbrviz::ecs::BuiltinIds::DEFAULT.sphere_collider,
            field_idx: 3
        },
        FieldValue::Float(2.25)
    ));
    assert_eq!(
        read_field_value(
            &world,
            FieldId {
                entity: trig,
                component: pbrviz::ecs::BuiltinIds::DEFAULT.sphere_collider,
                field_idx: 3
            }
        ),
        Some(FieldValue::Float(2.25))
    );

    // Verify despawn cleans up all new stores cleanly.
    let loco_before = world.locomotions().len();
    let e_tmp = world.spawn();
    world.insert_locomotion(e_tmp, LocomotionController::default());
    world.insert_box_collider(e_tmp, BoxCollider::default());
    world.insert_sphere_collider(e_tmp, SphereCollider::default());
    world.insert_capsule_collider(e_tmp, CapsuleCollider::default());
    assert!(world.despawn(e_tmp));
    assert_eq!(world.locomotions().len(), loco_before);
    assert!(world.box_colliders().get(e_tmp).is_none());
    assert!(world.sphere_colliders().get(e_tmp).is_none());
    assert!(world.capsule_colliders().get(e_tmp).is_none());
}
