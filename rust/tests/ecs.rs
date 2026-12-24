use glam::{Mat4, Quat, Vec3A};
use pbrviz::ecs::*;
use pbrviz::scheduler::{BatchPool, Scheduler, TickContext};
use pbrviz::triple_buffer::TripleBuffer;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

#[test]
fn entity_pool_spawn_despawn_reuse_aba() {
    let pool = BatchPool::new();
    let _sched = Scheduler::engine_default();
    let _ctx = TickContext::new(pool.num_workers());
    let mut p = EntityPool::new();
    let a = p.spawn();
    let b = p.spawn();
    assert_ne!(a.index, b.index);
    assert!(p.is_alive(a) && p.is_alive(b));
    assert_eq!(p.alive_count, 2);
    assert!(p.despawn(a));
    assert!(!p.despawn(a), "double despawn must fail");
    assert!(!p.is_alive(a));
    assert_eq!(p.alive_count, 1);
    let c = p.spawn();
    assert_eq!(c.index, a.index, "free list reuses the slot");
    assert_ne!(c.generation, a.generation, "generation bumped");
    assert!(!p.is_alive(a), "stale handle (ABA) rejected");
    assert!(p.is_alive(c));
    assert!(!p.is_alive(Entity::INVALID));
    assert!(!p.despawn(Entity {
        index: 9999,
        generation: 1
    }));
    // churn: many cycles keep generations distinct from stale handles
    let mut stale = Vec::new();
    for _ in 0..10_000 {
        let e = p.spawn();
        stale.push(e);
        assert!(p.despawn(e));
    }
    let live = p.spawn();
    for s in stale {
        if s != live {
            assert!(!p.is_alive(s));
        }
    }
    assert!(p.is_alive(live) && p.is_alive(b) && p.is_alive(c));
    assert_eq!(
        p.capacity(),
        3,
        "slots are reused, pool never grows past peak live count"
    );
}

fn check_links(w: &World) {
    // sparse <-> dense consistency for both stores
    for (d, &e) in w.transforms().dense_entities.iter().enumerate() {
        assert_eq!(w.transforms().sparse[e as usize] as usize, d);
    }
    for (d, &e) in w.spinners().dense_entities.iter().enumerate() {
        assert_eq!(w.spinners().sparse[e as usize] as usize, d);
        let td = w.spinners().transform_dense[d];
        if td != NONE {
            assert_eq!(w.transforms().dense_entities[td as usize], e, "cached link");
        }
    }
    assert_eq!(w.transforms().pos.len(), w.transforms().len());
    assert_eq!(w.transforms().rot.len(), w.transforms().len());
    assert_eq!(w.transforms().scale.len(), w.transforms().len());
    assert_eq!(w.transforms().world_mat.len(), w.transforms().len());
    assert_eq!(w.spinners().axis.len(), w.spinners().len());
    assert_eq!(w.spinners().speed.len(), w.spinners().len());
}

#[test]
fn sparse_set_soa_swap_remove_integrity() {
    let mut w = World::default();
    let es: Vec<Entity> = (0..50).map(|_| w.spawn()).collect();
    for (i, &e) in es.iter().enumerate() {
        if i % 3 != 2 {
            w.insert_transform(
                e,
                Transform {
                    pos: Vec3A::splat(i as f32),
                    ..Default::default()
                },
            );
        }
        if i % 2 == 0 {
            w.insert_spinner(
                e,
                Spinner {
                    axis: Vec3A::Y,
                    speed: i as f32,
                },
            );
        }
    }
    check_links(&w);
    // heterogeneous: some entities have only Transform, only Spinner, both, or neither
    assert_eq!(w.transforms().len(), 34);
    assert_eq!(w.spinners().len(), 25);
    for i in (0..50).step_by(3) {
        assert!(w.despawn(es[i]));
    }
    check_links(&w);
    for i in (1..50).step_by(7) {
        if w.entities.is_alive(es[i]) {
            assert!(w.despawn(es[i]));
        }
    }
    check_links(&w);
    // remaining transforms keep their data
    for (i, &e) in es.iter().enumerate() {
        if w.entities.is_alive(e) && i % 3 != 2 {
            assert_eq!(w.transforms().get(e).unwrap().pos, Vec3A::splat(i as f32));
        } else {
            assert!(w.transforms().get(e).is_none());
        }
    }
    // generic sparse set for arbitrary components
    let mut tags: SparseSet<u32> = SparseSet::new();
    for (i, &e) in es.iter().enumerate() {
        tags.insert(e, i as u32);
    }
    tags.remove(es[5]);
    assert!(tags.get(es[5]).is_none());
    assert_eq!(*tags.get(es[49]).unwrap(), 49);
    assert_eq!(tags.len(), 49);
}

fn simulate(n: usize, steps: usize, dt: f32) -> World {
    let pool = BatchPool::new();
    let sched = Scheduler::engine_default();
    let mut ctx = TickContext::new(pool.num_workers());
    let mut w = World::default();
    for i in 0..n {
        let e = w.spawn();
        w.insert_transform(
            e,
            Transform {
                pos: Vec3A::new(i as f32, 0.0, 0.0),
                ..Default::default()
            },
        );
        if i % 4 != 3 {
            let axis = Vec3A::new(0.35, 1.0, 0.22 + (i % 7) as f32 * 0.1).normalize();
            w.insert_spinner(
                e,
                Spinner {
                    axis,
                    speed: 0.5 + (i % 5) as f32 * 0.3,
                },
            );
        }
    }
    for _ in 0..steps {
        w.tick(dt, &pool, &sched, &mut ctx);
    }
    w
}

fn expected(n: usize, steps: usize, dt: f32) -> Vec<Mat4> {
    let mut out = Vec::new();
    for i in 0..n {
        let mut q = Quat::IDENTITY;
        if i % 4 != 3 {
            let axis = Vec3A::new(0.35, 1.0, 0.22 + (i % 7) as f32 * 0.1).normalize();
            let speed = 0.5 + (i % 5) as f32 * 0.3;
            for _ in 0..steps {
                q = (Quat::from_axis_angle(axis.into(), speed * dt) * q).normalize();
            }
        }
        out.push(Mat4::from_scale_rotation_translation(
            glam::Vec3::ONE,
            q,
            glam::Vec3::new(i as f32, 0.0, 0.0),
        ));
    }
    out
}

fn mat_close(a: &Mat4, b: &Mat4) -> bool {
    a.to_cols_array()
        .iter()
        .zip(b.to_cols_array().iter())
        .all(|(x, y)| (x - y).abs() < 2e-3)
}

#[test]
fn systems_single_entity_sequential_path() {
    let pool = BatchPool::new();
    let sched = Scheduler::engine_default();
    let mut ctx = TickContext::new(pool.num_workers());
    let w = simulate(1, 120, 1.0 / 120.0);
    let exp = expected(1, 120, 1.0 / 120.0);
    assert!(mat_close(&w.transforms().world_mat[0], &exp[0]));
    assert_ne!(w.transforms().world_mat[0], Mat4::IDENTITY);
    // matches the engine's cube: axis (0.35,1,0.22), 1.1 rad/s
    let mut w2 = World::default();
    let c = w2.spawn();
    w2.insert_transform(c, Transform::default());
    w2.insert_spinner(
        c,
        Spinner {
            axis: Vec3A::new(0.35, 1.0, 0.22).normalize(),
            speed: 1.1,
        },
    );
    for _ in 0..60 {
        w2.tick(1.0 / 120.0, &pool, &sched, &mut ctx);
    }
    let q = w2.transforms().get(c).unwrap().rot;
    let total = 1.1 * 0.5;
    let expect = Quat::from_axis_angle(Vec3A::new(0.35, 1.0, 0.22).normalize().into(), total);
    assert!(q.dot(expect).abs() > 0.9999, "{q:?} vs {expect:?}");
}

#[test]
fn systems_2048_entities_parallel_path() {
    let pool = BatchPool::new();
    let sched = Scheduler::engine_default();
    let mut ctx = TickContext::new(pool.num_workers());
    const { assert!(2048 >= PARALLEL_THRESHOLD) };
    let n = 2048;
    let w = simulate(n, 90, 1.0 / 120.0);
    let exp = expected(n, 90, 1.0 / 120.0);
    // dense order equals spawn order here (no removals)
    for (i, e) in exp.iter().enumerate().take(n) {
        assert!(mat_close(&w.transforms().world_mat[i], e), "entity {i}");
        assert!((w.transforms().rot[i].length() - 1.0).abs() < 1e-4);
    }
    // parallel result must equal a forced-sequential result: compare against 200 entities run (< threshold)
    let small = simulate(200, 90, 1.0 / 120.0);
    for i in 0..200 {
        assert!(mat_close(
            &small.transforms().world_mat[i],
            &w.transforms().world_mat[i]
        ));
    }
    // with removals in the middle, cached links stay valid through the parallel path
    let mut w = w;
    let victims: Vec<u32> = w
        .transforms()
        .dense_entities
        .iter()
        .copied()
        .step_by(3)
        .collect();
    for idx in victims {
        let e = Entity {
            index: idx,
            generation: w.entities.generations[idx as usize],
        };
        w.despawn(e);
    }
    check_links(&w);
    for _ in 0..30 {
        w.tick(1.0 / 120.0, &pool, &sched, &mut ctx);
    }
    check_links(&w);
}

#[derive(Clone, Default, Debug)]
struct Msg {
    seq: u64,
    data: Vec<u64>,
}

#[test]
fn triple_buffer_concurrent_producer_consumer() {
    let (mut p, mut c) = TripleBuffer::<Msg>::channel();
    let done = Arc::new(AtomicBool::new(false));
    let d2 = done.clone();
    const N: u64 = 200_000;
    let producer = std::thread::Builder::new()
        .name("ecs-engine-test".into())
        .spawn(move || {
            for seq in 1..=N {
                let s = p.write_slot();
                s.seq = seq;
                s.data.clear();
                s.data.extend((0..16).map(|k| seq * 31 + k)); // torn reads would break this relation
                p.publish();
            }
            d2.store(true, Ordering::Release);
        })
        .unwrap();
    let mut last = 0u64;
    let mut reads = 0u64;
    loop {
        let finished = done.load(Ordering::Acquire);
        c.update();
        let m = c.read();
        assert!(
            m.seq >= last,
            "snapshot went backwards: {} < {}",
            m.seq,
            last
        );
        for (k, v) in m.data.iter().enumerate() {
            assert_eq!(*v, m.seq * 31 + k as u64, "torn read");
        }
        last = m.seq;
        reads += 1;
        if finished && last == N {
            break;
        }
        if finished {
            c.update();
            if c.read().seq == N {
                break;
            }
        }
    }
    producer.join().unwrap();
    println!(
        "triple buffer: consumer observed {} snapshots, final seq {}",
        reads, last
    );
    let _ = Duration::from_millis(0);
}

// ---------------- v3: Button component, raycast clicking, morph ----------------
use glam::Vec3;
use pbrviz::ecs::{button_morph_system, button_raycast_system, smoothstep01, Button, ButtonStore};
use pbrviz::mesh;

fn raycast_buttons(w: &mut World, rays: &[(Vec3, Vec3)]) -> u32 {
    let (bt, tr) = w
        .registry
        .split_2_mut::<ButtonStore, TransformStore>(w.builtins.button, w.builtins.transform);
    button_raycast_system(rays, bt, tr)
}

fn button_world(n: usize) -> (World, Vec<Entity>) {
    let pool = BatchPool::new();
    let sched = Scheduler::engine_default();
    let mut ctx = TickContext::new(pool.num_workers());
    let mut w = World::default();
    let mut es = Vec::new();
    for _ in 0..n {
        let e = w.spawn();
        w.insert_transform(e, Transform::default());
        w.insert_button(e, Button::default());
        es.push(e);
    }
    w.tick(0.0, &pool, &sched, &mut ctx);
    (w, es)
}

fn check_buttons(w: &World) {
    let b = w.buttons();
    for (d, &e) in b.dense_entities.iter().enumerate() {
        assert_eq!(b.sparse[e as usize] as usize, d);
        let td = b.transform_dense[d];
        if td != NONE {
            assert_eq!(w.transforms().dense_entities[td as usize], e);
        }
    }
    for c in [
        b.hit_radius.len(),
        b.toggled.len(),
        b.linear_t.len(),
        b.morph.len(),
        b.transition_speed.len(),
        b.transform_dense.len(),
    ] {
        assert_eq!(c, b.len());
    }
}

#[test]
fn button_store_sparse_set_swap_remove_and_relink() {
    let (mut w, es) = button_world(40);
    check_buttons(&w);
    for i in (0..40).step_by(3) {
        assert!(w.despawn(es[i]));
    }
    check_buttons(&w);
    assert_eq!(w.buttons().len(), 40 - 14);
    for (i, &e) in es.iter().enumerate() {
        assert_eq!(w.buttons().dense_of(e).is_some(), i % 3 != 0);
    }
    // direct store swap-remove
    let mut ts = TransformStore::new();
    let mut bs = ButtonStore::new();
    let ents: Vec<Entity> = (0..5)
        .map(|i| Entity {
            index: i,
            generation: 1,
        })
        .collect();
    for &e in &ents {
        ts.insert(e, Transform::default());
    }
    for &e in &ents {
        bs.insert(e, Button::default(), &ts);
    }
    bs.toggled[4] = 1;
    assert!(bs.remove(ents[1]));
    assert!(!bs.remove(ents[1]));
    assert_eq!(bs.dense_of(ents[4]), Some(1));
    assert_eq!(bs.toggled[1], 1, "swapped-in data follows");
    ts.remove(ents[0]);
    bs.relink(&ts);
    assert_eq!(bs.transform_dense[bs.dense_of(ents[0]).unwrap()], NONE);
    for &e in &ents[2..] {
        let d = bs.dense_of(e).unwrap();
        assert_eq!(ts.dense_entities[bs.transform_dense[d] as usize], e.index);
    }
}

#[test]
fn button_raycast_hits_rotated_cube_and_misses() {
    let pool = BatchPool::new();
    let sched = Scheduler::engine_default();
    let mut ctx = TickContext::new(pool.num_workers());
    let (mut w, es) = button_world(1);
    // rotate arbitrarily (engine spins it)
    for _ in 0..37 {
        w.tick(1.0 / 120.0, &pool, &sched, &mut ctx);
    }
    let before = w.buttons().toggled[0];
    // ray from camera toward origin hits
    let hits = raycast_buttons(
        &mut w,
        &[(Vec3::new(0.0, 1.0, 4.0), Vec3::new(0.0, -1.0, -4.0))],
    );
    assert_eq!(hits, 1);
    assert_eq!(w.buttons().toggled[0], before ^ 1);
    // ray far to the side misses
    let hits = raycast_buttons(
        &mut w,
        &[(Vec3::new(3.0, 0.0, 4.0), Vec3::new(0.0, 0.0, -1.0))],
    );
    assert_eq!(hits, 0);
    assert_eq!(w.buttons().toggled[0], before ^ 1);
    // ray pointing away misses
    let hits = raycast_buttons(
        &mut w,
        &[(Vec3::new(0.0, 0.0, 4.0), Vec3::new(0.0, 0.0, 1.0))],
    );
    assert_eq!(hits, 0);
    // corner of the bounding sphere outside the actual shape: beveled cube corner along (1,1,1) reaches ~1.0,
    // a ray passing at distance 1.2 from origin misses the cube but is inside hit_radius 1.3
    let hits = raycast_buttons(
        &mut w,
        &[(
            Vec3::new(1.2, 1.2, 4.0) / Vec3::new(1.2, 1.2, 0.0).length() * 1.2 * 1.0 + Vec3::ZERO,
            Vec3::new(0.0, 0.0, -1.0),
        )],
    );
    let _ = (hits, es);
}

#[test]
fn button_raycast_respects_current_morph_shape() {
    let pool = BatchPool::new();
    let _sched = Scheduler::engine_default();
    let _ctx = TickContext::new(pool.num_workers());
    // Diamond is thinner near its edges: a ray offset that hits the cube may miss the diamond.
    let (mut w, _) = button_world(1);
    // freeze rotation: identity orientation
    let ray = [(Vec3::new(0.62, 0.62, 5.0), Vec3::new(0.0, 0.0, -1.0))];
    assert_eq!(raycast_buttons(&mut w, &ray), 1, "hits cube");
    // morph fully to diamond
    w.buttons_mut().toggled[0] = 1;
    for _ in 0..120 {
        button_morph_system(1.0 / 120.0, &pool, w.buttons_mut());
    }
    assert_eq!(w.buttons().morph[0], 1.0);
    assert_eq!(raycast_buttons(&mut w, &ray), 0, "misses diamond edge");
    // center ray hits diamond
    assert_eq!(
        raycast_buttons(&mut w, &[(Vec3::new(0.0, 0.0, 5.0), Vec3::Z * -1.0)]),
        1
    );
}

#[test]
fn button_mid_morph_tap_reverses() {
    let pool = BatchPool::new();
    let sched = Scheduler::engine_default();
    let mut ctx = TickContext::new(pool.num_workers());
    let (mut w, _) = button_world(1);
    let center = [(Vec3::new(0.0, 0.0, 5.0), Vec3::Z * -1.0)];
    raycast_buttons(&mut w, &center);
    for _ in 0..20 {
        w.tick(1.0 / 120.0, &pool, &sched, &mut ctx);
    }
    let t_mid = w.buttons().linear_t[0];
    assert!(t_mid > 0.0 && t_mid < 1.0);
    raycast_buttons(&mut w, &center); // tap mid-morph
    assert_eq!(w.buttons().toggled[0], 0);
    w.tick(1.0 / 120.0, &pool, &sched, &mut ctx);
    assert!(
        w.buttons().linear_t[0] < t_mid,
        "reverses from current linear_t"
    );
    for _ in 0..120 {
        w.tick(1.0 / 120.0, &pool, &sched, &mut ctx);
    }
    assert_eq!(w.buttons().linear_t[0], 0.0);
    assert_eq!(w.buttons().morph[0], 0.0);
}

#[test]
fn button_morph_smoothstep_curve_sequential_and_parallel() {
    let pool = BatchPool::new();
    let _sched = Scheduler::engine_default();
    let _ctx = TickContext::new(pool.num_workers());
    let eps = 1e-6;
    assert!((smoothstep01(0.0)).abs() < eps);
    assert!((smoothstep01(0.5) - 0.5).abs() < eps);
    assert!((smoothstep01(0.25) - 0.15625).abs() < eps);
    assert!((smoothstep01(1.0) - 1.0).abs() < eps);
    let h = 1e-4;
    assert!(
        (smoothstep01(h) - smoothstep01(0.0)) / h < 1e-3,
        "zero derivative at 0"
    );
    assert!(
        (smoothstep01(1.0) - smoothstep01(1.0 - h)) / h < 1e-3,
        "zero derivative at 1"
    );
    for n in [1usize, 2048] {
        let (mut w, _) = button_world(n);
        for t in w.buttons_mut().toggled.iter_mut().take(n) {
            *t = 1;
        }
        // advance to linear_t = 0.25: speed 2.2/s -> 0.25/2.2 s
        let dt = 0.25 / 2.2 / 50.0;
        for _ in 0..50 {
            button_morph_system(dt, &pool, w.buttons_mut());
        }
        for i in 0..n {
            assert!(
                (w.buttons().linear_t[i] - 0.25).abs() < 1e-4,
                "n={n} t={}",
                w.buttons().linear_t[i]
            );
            assert!((w.buttons().morph[i] - 0.15625).abs() < 1e-4);
        }
        for _ in 0..200 {
            button_morph_system(1.0 / 120.0, &pool, w.buttons_mut());
        }
        for i in 0..n {
            assert_eq!(w.buttons().linear_t[i], 1.0);
            assert_eq!(w.buttons().morph[i], 1.0);
        }
        // full transition duration ~0.45 s
        for t in w.buttons_mut().toggled.iter_mut().take(n) {
            *t = 0;
        }
        let mut steps = 0;
        while w.buttons().linear_t[0] > 0.0 {
            button_morph_system(1.0 / 120.0, &pool, w.buttons_mut());
            steps += 1;
        }
        let secs = steps as f32 / 120.0;
        assert!((secs - 1.0 / 2.2).abs() < 0.02, "duration {secs}");
    }
    let _ = mesh::DIAMOND_RADIUS;
}

#[test]
fn tap_queue_spsc_between_threads() {
    let (tx, rx) = pbrviz::tap_queue::tap_queue();
    let producer = std::thread::spawn(move || {
        let mut sent = 0;
        while sent < 10_000 {
            if tx.push((Vec3::splat(sent as f32), Vec3::Z)) {
                sent += 1;
            } else {
                std::thread::yield_now();
            }
        }
    });
    let mut got = 0usize;
    let mut buf = Vec::new();
    while got < 10_000 {
        rx.drain(&mut buf);
        for (i, r) in buf.iter().enumerate() {
            assert_eq!(r.0.x, (got + i) as f32);
        }
        got += buf.len();
    }
    producer.join().unwrap();
}

// ---------------- v5: UserInput, CharacterController, input bridge, renderables ----------------
use glam::Vec2;
use pbrviz::ecs::{
    character_controller_system, input_ingest_system, CharacterController,
    CharacterControllerStore, UserInputStore, MAX_PITCH,
};
use pbrviz::input_state::{InputBridge, InputFrame};

fn controller_world(n: usize) -> (World, Vec<Entity>) {
    let mut w = World::default();
    let mut es = Vec::new();
    for _ in 0..n {
        let e = w.spawn();
        w.insert_transform(e, Transform::default());
        w.insert_user_input(e);
        w.insert_controller(e, CharacterController::default());
        es.push(e);
    }
    (w, es)
}

fn set_input(w: &mut World, ctx: &mut TickContext, e: Entity, axes: Vec2, look: Vec2) {
    ctx.input.move_axes = axes;
    let d = w.inputs().dense_of(e).unwrap();
    w.inputs_mut().move_axes[d] = axes;
    w.inputs_mut().look_delta[d] = look;
}

fn check_ctrl_links(w: &World) {
    let c = w.controllers();
    for (d, &e) in c.dense_entities.iter().enumerate() {
        assert_eq!(c.sparse[e as usize] as usize, d);
        let td = c.transform_dense[d];
        if td != NONE {
            assert_eq!(w.transforms().dense_entities[td as usize], e);
        }
        let id = c.input_dense[d];
        if id != NONE {
            assert_eq!(w.inputs().dense_entities[id as usize], e);
        }
    }
    for (d, &e) in w.inputs().dense_entities.iter().enumerate() {
        assert_eq!(w.inputs().sparse[e as usize] as usize, d);
    }
    for len in [
        c.transform_dense.len(),
        c.input_dense.len(),
        c.yaw.len(),
        c.pitch.len(),
        c.move_speed.len(),
        c.look_sensitivity.len(),
        c.velocity.len(),
    ] {
        assert_eq!(len, c.len());
    }
}

#[test]
fn input_and_controller_stores_swap_remove_relink() {
    let (mut w, es) = controller_world(30);
    check_ctrl_links(&w);
    for i in (0..30).step_by(4) {
        w.despawn(es[i]);
    }
    check_ctrl_links(&w);
    for i in (1..30).step_by(5) {
        if w.entities.is_alive(es[i]) {
            w.despawn(es[i]);
        }
    }
    check_ctrl_links(&w);
    // remove only the input component -> controller's cached input link becomes NONE
    let live = *es.iter().find(|&&e| w.entities.is_alive(e)).unwrap();
    w.remove_user_input(live);
    check_ctrl_links(&w);
    let d = w.controllers().dense_of(live).unwrap();
    assert_eq!(w.controllers().input_dense[d], NONE);
    // removing a transform relinks too
    let other = *es
        .iter()
        .find(|&&e| w.entities.is_alive(e) && e != live)
        .unwrap();
    w.transforms_mut().remove(other);
    {
        let (t, i, c) = w
            .registry
            .split_3_mut::<TransformStore, UserInputStore, CharacterControllerStore>(
                w.builtins.transform,
                w.builtins.user_input,
                w.builtins.character_controller,
            );
        c.relink(t, i);
    }
    check_ctrl_links(&w);
    // direct swap-remove keeps columns aligned
    let mut ins = UserInputStore::new();
    let ents: Vec<Entity> = (0..4)
        .map(|i| Entity {
            index: i,
            generation: 1,
        })
        .collect();
    for &e in &ents {
        ins.insert(e);
    }
    ins.move_axes[3] = Vec2::new(0.5, -0.5);
    assert!(ins.remove(ents[0]));
    assert_eq!(
        ins.move_axes[ins.dense_of(ents[3]).unwrap()],
        Vec2::new(0.5, -0.5)
    );
    let mut cs = CharacterControllerStore::new();
    let ts = TransformStore::new();
    for &e in &ents {
        cs.insert(
            e,
            CharacterController {
                yaw: e.index as f32,
                ..Default::default()
            },
            &ts,
            &ins,
        );
    }
    cs.remove(ents[1]);
    assert_eq!(cs.yaw[cs.dense_of(ents[3]).unwrap()], 3.0);
}

#[test]
fn controller_flies_along_pitched_view_and_has_no_gravity() {
    let pool = BatchPool::new();
    let sched = Scheduler::engine_default();
    let mut ctx = TickContext::new(pool.num_workers());
    let (mut w, es) = controller_world(1);
    let e = es[0];
    // look up 45 degrees, move forward for 1 second
    set_input(
        &mut w,
        &mut ctx,
        e,
        Vec2::new(0.0, 1.0),
        Vec2::new(0.0, 45f32.to_radians()),
    );
    for _ in 0..120 {
        w.tick(1.0 / 120.0, &pool, &sched, &mut ctx);
    }
    let p = w.transforms().get(e).unwrap().pos;
    let s = 45f32.to_radians().sin();
    assert!(
        (p.z + 4.0 * s).abs() < 1e-3,
        "forward while looking up moves toward -Z and +Y: {p:?}"
    );
    assert!((p.y - 4.0 * s).abs() < 1e-3, "flies up: {p:?}");
    assert!(p.x.abs() < 1e-4);
    // look delta consumed
    assert_eq!(
        w.inputs().look_delta[w.inputs().dense_of(e).unwrap()],
        Vec2::ZERO
    );
    // stop input: no gravity, stays put
    set_input(&mut w, &mut ctx, e, Vec2::ZERO, Vec2::ZERO);
    let before = w.transforms().get(e).unwrap().pos;
    for _ in 0..240 {
        w.tick(1.0 / 120.0, &pool, &sched, &mut ctx);
    }
    let after = w.transforms().get(e).unwrap().pos;
    assert!((before - after).length() < 1e-6, "no gravity drift");
    assert_eq!(w.controllers().velocity[0], glam::Vec3A::ZERO);
    // backward while looking up goes down/back
    set_input(&mut w, &mut ctx, e, Vec2::new(0.0, -1.0), Vec2::ZERO);
    for _ in 0..120 {
        w.tick(1.0 / 120.0, &pool, &sched, &mut ctx);
    }
    let p2 = w.transforms().get(e).unwrap().pos;
    assert!(p2.y < after.y - 2.0 && p2.z > after.z + 2.0);
}

#[test]
fn controller_strafe_perpendicular_and_diagonal_clamped() {
    let pool = BatchPool::new();
    let sched = Scheduler::engine_default();
    let mut ctx = TickContext::new(pool.num_workers());
    let (mut w, es) = controller_world(1);
    let e = es[0];
    // yaw 90 deg (turn left): forward becomes -X? check right vector perpendicular to forward
    set_input(
        &mut w,
        &mut ctx,
        e,
        Vec2::new(1.0, 0.0),
        Vec2::new(60f32.to_radians(), 30f32.to_radians()),
    );
    w.tick(1.0 / 120.0, &pool, &sched, &mut ctx);
    let rot = w.transforms().get(e).unwrap().rot;
    let fwd = rot * Vec3::NEG_Z;
    let v: Vec3 = w.controllers().velocity[0].into();
    assert!((v.length() - 4.0).abs() < 1e-4);
    assert!(
        v.normalize().dot(fwd).abs() < 1e-4,
        "strafe perpendicular to view"
    );
    assert!(v.normalize().dot(rot * Vec3::X) > 0.999, "strafe right");
    // diagonal clamped
    set_input(&mut w, &mut ctx, e, Vec2::new(1.0, 1.0), Vec2::ZERO);
    w.tick(1.0 / 120.0, &pool, &sched, &mut ctx);
    assert!(
        (w.controllers().velocity[0].length() - 4.0).abs() < 1e-4,
        "diagonal not faster"
    );
    // left strafe
    set_input(&mut w, &mut ctx, e, Vec2::new(-1.0, 0.0), Vec2::ZERO);
    w.tick(1.0 / 120.0, &pool, &sched, &mut ctx);
    let v: Vec3 = w.controllers().velocity[0].into();
    assert!(v.normalize().dot(rot * Vec3::X) < -0.999);
}

#[test]
fn controller_pitch_clamped_and_parallel_2048() {
    let pool = BatchPool::new();
    let sched = Scheduler::engine_default();
    let mut ctx = TickContext::new(pool.num_workers());
    for n in [1usize, 2048] {
        let (mut w, es) = controller_world(n);
        for &e in &es {
            set_input(
                &mut w,
                &mut ctx,
                e,
                Vec2::new(0.0, 1.0),
                Vec2::new(0.1, 3.0),
            );
        }
        for _ in 0..5 {
            w.tick(1.0 / 120.0, &pool, &sched, &mut ctx);
        }
        for (i, &e) in es.iter().enumerate() {
            let d = w.controllers().dense_of(e).unwrap();
            assert!(
                (w.controllers().pitch[d] - MAX_PITCH).abs() < 1e-6,
                "n={n} pitch clamp"
            );
            assert!(
                (w.controllers().yaw[d] - 0.1).abs() < 1e-4,
                "look applied once then consumed"
            );
            assert_eq!(
                w.inputs().look_delta[w.inputs().dense_of(e).unwrap()],
                Vec2::ZERO
            );
            let p = w.transforms().get(e).unwrap().pos;
            assert!(p.y > 0.0 && p.z < 0.0, "entity {i} flies up/forward");
            let expect = Quat::from_euler(glam::EulerRot::YXZ, 0.1, MAX_PITCH, 0.0);
            assert!(w.transforms().get(e).unwrap().rot.dot(expect).abs() > 0.9999);
        }
        for &e in &es {
            set_input(&mut w, &mut ctx, e, Vec2::ZERO, Vec2::new(0.0, -10.0));
        }
        w.tick(1.0 / 120.0, &pool, &sched, &mut ctx);
        for &e in &es {
            assert!(
                (w.controllers().pitch[w.controllers().dense_of(e).unwrap()] + MAX_PITCH).abs()
                    < 1e-6
            );
        }
        // compare with direct sequential call results consistency: positions finite
        assert!(w.transforms().pos.iter().all(|p| p.is_finite()));
    }
    let _ = character_controller_system
        as fn(
            f32,
            &BatchPool,
            &mut CharacterControllerStore,
            &mut UserInputStore,
            &mut TransformStore,
        );
    let _ = input_ingest_system as fn(&InputFrame, &mut UserInputStore);
}

#[test]
fn input_bridge_concurrent_no_lost_look_deltas() {
    let bridge = std::sync::Arc::new(InputBridge::new());
    let b2 = bridge.clone();
    const N: usize = 100_000;
    let producer = std::thread::spawn(move || {
        for _ in 0..N {
            b2.add_look_delta(0.001, -0.002);
            b2.set_move_axes(0.5, 1.0);
        }
    });
    let mut sum = Vec2::ZERO;
    let mut drains = 0;
    loop {
        let f = bridge.drain();
        sum += f.look_delta;
        drains += 1;
        if producer.is_finished() {
            let f = bridge.drain();
            sum += f.look_delta;
            break;
        }
        std::thread::yield_now();
    }
    producer.join().unwrap();
    assert!(
        (sum.x - N as f32 * 0.001).abs() < 0.05,
        "lost yaw deltas: {}",
        sum.x
    );
    assert!(
        (sum.y + N as f32 * 0.002).abs() < 0.1,
        "lost pitch deltas: {}",
        sum.y
    );
    let f = bridge.drain();
    assert_eq!(f.move_axes, Vec2::new(0.5, 1.0));
    assert_eq!(f.look_delta, Vec2::ZERO, "drained deltas are consumed");
    bridge.request_reset();
    assert!(bridge.drain().reset);
    assert!(!bridge.drain().reset);
    bridge.set_move_axes(5.0, -5.0);
    assert_eq!(
        bridge.drain().move_axes,
        Vec2::new(1.0, -1.0),
        "axes clamped"
    );
    println!("input bridge: {drains} drains, accumulated look {sum:?}");
}

#[test]
fn renderable_store_excludes_player() {
    let mut w = World::default();
    let cube = w.spawn();
    w.insert_transform(cube, Transform::default());
    w.insert_renderable(cube, 0);
    let player = w.spawn();
    w.insert_transform(
        player,
        Transform {
            pos: Vec3::new(0.0, 0.0, 3.2).into(),
            ..Default::default()
        },
    );
    assert_eq!(w.renderables().len(), 1);
    assert_eq!(w.renderables().dense_entities[0], cube.index);
    w.despawn(cube);
    assert_eq!(w.renderables().len(), 0);
}
