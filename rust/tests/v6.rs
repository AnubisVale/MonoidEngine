use glam::{Quat, Vec2, Vec3};
use pbrviz::ecs::*;
use pbrviz::scheduler::*;
use std::sync::atomic::{AtomicUsize, Ordering};

#[test]
fn batch_pool_visits_each_index_exactly_once() {
    for workers in [1usize, 2, 4, 8] {
        let pool = BatchPool::with_workers(workers);
        assert_eq!(pool.num_workers(), workers);
        for &n in &[0usize, 1, 63, 64, 255, 256, 257, 4096, 50000] {
            let counts: Vec<AtomicUsize> = (0..n).map(|_| AtomicUsize::new(0)).collect();
            for round in 0..5 {
                pool.parallel_for_batches(n, BATCH_SIZE, &|_w, range| {
                    for i in range {
                        counts[i].fetch_add(1, Ordering::Relaxed);
                    }
                });
                assert!(
                    counts
                        .iter()
                        .all(|c| c.load(Ordering::Relaxed) == round + 1),
                    "workers={workers} n={n} round={round}"
                );
            }
        }
        // many tiny bursts in a row (wakeup race stress)
        let hits: Vec<AtomicUsize> = (0..1000).map(|_| AtomicUsize::new(0)).collect();
        for _ in 0..2000 {
            pool.parallel_for_batches(1000, 16, &|_w, range| {
                for i in range {
                    hits[i].fetch_add(1, Ordering::Relaxed);
                }
            });
        }
        assert!(hits.iter().all(|c| c.load(Ordering::Relaxed) == 2000));
    }
}

#[test]
fn batch_pool_disjoint_writes_and_clean_drop() {
    let pool = BatchPool::with_workers(8);
    let mut v = vec![0u64; 50000];
    let ptr = v.as_mut_ptr() as usize;
    pool.parallel_for_batches(v.len(), 64, &|_w, range| {
        for i in range {
            unsafe {
                *((ptr as *mut u64).add(i)) = i as u64 * 3;
            }
        }
    });
    assert!(v.iter().enumerate().all(|(i, &x)| x == i as u64 * 3));
    drop(pool); // joins workers
    for _ in 0..20 {
        let p = BatchPool::new();
        assert!(p.num_workers() >= 1);
    }
}

fn ro(m: ComponentMask) -> SystemAccess {
    SystemAccess::new(m, ComponentMask::EMPTY)
}
fn wo(m: ComponentMask) -> SystemAccess {
    SystemAccess::new(ComponentMask::EMPTY, m)
}

#[test]
fn scheduler_dag_hazards_independence_and_order() {
    use ComponentMask as M;
    use SystemId as S;
    // RAW: A writes T, B reads T -> edge
    let s = Scheduler::build(vec![
        (S::Spinner, "A", wo(M::TRANSFORM)),
        (S::TransformMatrix, "B", ro(M::TRANSFORM)),
    ])
    .unwrap();
    assert_eq!(s.order_names(), vec!["A", "B"]);
    assert!(s.nodes[1].deps.contains(&0));
    // WAR
    let s = Scheduler::build(vec![
        (S::Spinner, "A", ro(M::BUTTON)),
        (S::TransformMatrix, "B", wo(M::BUTTON)),
    ])
    .unwrap();
    assert!(s.nodes[1].deps.contains(&0));
    // WAW
    let s = Scheduler::build(vec![
        (S::Spinner, "A", wo(M::BUTTON)),
        (S::TransformMatrix, "B", wo(M::BUTTON)),
    ])
    .unwrap();
    assert!(s.nodes[1].deps.contains(&0));
    // independent systems: no edges
    let s = Scheduler::build(vec![
        (S::Spinner, "A", wo(M::TRANSFORM)),
        (S::ButtonMorph, "B", wo(M::BUTTON)),
    ])
    .unwrap();
    assert!(s.nodes[0].dependents.is_empty() && s.nodes[1].deps.is_empty());
    // read-read: no edge
    assert!(!conflicts(&ro(M::TRANSFORM), &ro(M::TRANSFORM)));
    // structural writes conflict with everything
    assert!(conflicts(&wo(M::STRUCTURAL), &wo(M::BUTTON)));
}

#[test]
fn scheduler_engine_dag_order() {
    let s = Scheduler::engine_default();
    let order = s.order_names();
    println!("engine order: {order:?}");
    let pos = |n: &str| order.iter().position(|&x| x == n).unwrap();
    assert_eq!(order.len(), 9);
    assert!(pos("character_controller") < pos("locomotion"));
    assert!(pos("locomotion") < pos("transform_matrix"));
    assert!(pos("input_ingest") < pos("character_controller"));
    assert!(pos("character_controller") < pos("transform_matrix"));
    assert!(pos("spinner") < pos("transform_matrix"));
    assert!(pos("button_raycast") < pos("button_morph"));
    assert!(pos("ui_layout") < pos("transform_matrix"));
    assert_eq!(pos("flush_commands"), order.len() - 1);
    // transitive reduction: no edge that is implied by a longer path
    for (i, n) in s.nodes.iter().enumerate() {
        for &d in &n.dependents {
            let alt = n.dependents.iter().any(|&m| m != d && reaches(&s, m, d));
            assert!(!alt, "redundant edge {i}->{d}");
        }
    }
}
fn reaches(s: &Scheduler, a: usize, b: usize) -> bool {
    let mut stack = vec![a];
    let mut seen = vec![false; s.nodes.len()];
    while let Some(x) = stack.pop() {
        for &y in &s.nodes[x].dependents {
            if y == b {
                return true;
            }
            if !seen[y] {
                seen[y] = true;
                stack.push(y);
            }
        }
    }
    false
}

#[test]
fn temp_write_buffers_multi_worker_deterministic_flush() {
    let pool = BatchPool::with_workers(4);
    let buf: TempWriteBuffers<(usize, u64)> = TempWriteBuffers::new(4);
    let n = 8192usize;
    pool.parallel_for_batches(n, 64, &|w, range| {
        for i in range {
            buf.push_for_worker(w, (w, i as u64));
        }
    });
    let mut buf = buf;
    assert_eq!(buf.pending(), n);
    let mut items = Vec::new();
    buf.flush(|x| items.push(x));
    assert_eq!(items.len(), n);
    assert_eq!(
        items.iter().map(|x| x.1).sum::<u64>(),
        (n as u64) * (n as u64 - 1) / 2
    );
    assert!(
        items.windows(2).all(|p| p[0].0 <= p[1].0),
        "flush in worker order"
    );
    assert_eq!(buf.pending(), 0);
    let caps = buf.capacities();
    pool.parallel_for_batches(n, 64, &|w, range| {
        for i in range {
            buf.push_for_worker(w, (w, i as u64));
        }
    });
    let mut c = 0;
    buf.flush(|_| c += 1);
    assert_eq!(c, n);
    assert!(
        buf.capacities().iter().zip(&caps).all(|(a, b)| a >= b),
        "drain keeps capacity"
    );
}

#[test]
fn command_buffers_parallel_deferred_despawn() {
    let pool = BatchPool::with_workers(4);
    let mut w = World::default();
    let mut es = Vec::new();
    for _ in 0..2048 {
        let e = w.spawn();
        w.insert_transform(e, Transform::default());
        w.insert_button(e, Button::default());
        es.push(e);
    }
    let mut cmds = CommandBuffers::new(pool.num_workers());
    pool.parallel_for_batches(es.len(), 64, &|wk, range| {
        for i in range {
            if i % 2 == 0 {
                cmds.push_for_worker(wk, EcsCommand::Despawn(es[i]));
            } else {
                cmds.push_for_worker(
                    wk,
                    EcsCommand::SetMorphTarget {
                        entity: es[i],
                        toggled: 1,
                    },
                );
            }
        }
    });
    assert_eq!(
        w.entities.alive_count, 2048,
        "deferred: nothing applied yet"
    );
    cmds.flush(&mut w);
    assert_eq!(w.entities.alive_count, 1024);
    for (i, &e) in es.iter().enumerate() {
        if i % 2 == 0 {
            assert!(!w.entities.is_alive(e));
        } else {
            assert_eq!(w.buttons().toggled[w.buttons().dense_of(e).unwrap()], 1);
        }
    }
}

#[test]
fn controller_pitch_strictly_locked_at_85_degrees_never_flips() {
    let pool = BatchPool::new();
    let sched = Scheduler::engine_default();
    let mut ctx = TickContext::new(pool.num_workers());
    for n in [1usize, 2048] {
        let mut w = World::default();
        let mut es = Vec::new();
        for _ in 0..n {
            let e = w.spawn();
            w.insert_transform(e, Transform::default());
            w.insert_user_input(e);
            w.insert_controller(e, CharacterController::default());
            es.push(e);
        }
        for (delta, limit) in [
            (-10.0f32, MIN_PITCH),
            (10.0, MAX_PITCH),
            (-1.0e6, MIN_PITCH),
            (1.0e6, MAX_PITCH),
            (f32::NEG_INFINITY, MIN_PITCH),
            (f32::INFINITY, MAX_PITCH),
        ] {
            for _ in 0..50 {
                for &e in &es {
                    {
                        let d = w.inputs().dense_of(e).unwrap();
                        w.inputs_mut().look_delta[d] = Vec2::new(0.0, delta);
                    }
                }
                w.tick(1.0 / 120.0, &pool, &sched, &mut ctx);
                for &e in &es {
                    let p = w.controllers().pitch[w.controllers().dense_of(e).unwrap()];
                    assert_eq!(
                        p, limit,
                        "n={n} delta={delta}: pitch must be locked at limit"
                    );
                    assert!((MIN_PITCH..=MAX_PITCH).contains(&p));
                    // view never flips: camera up stays pointing upward
                    let up = w.transforms().get(e).unwrap().rot * Vec3::Y;
                    assert!(up.y > 0.08, "view flipped upside down: up={up:?}");
                    let fwd = w.transforms().get(e).unwrap().rot * Vec3::NEG_Z;
                    assert!(fwd.y.abs() < 0.997, "look never fully vertical or past it");
                }
            }
        }
        // sweeping back and forth with huge deltas alternates exactly between the two locks
        for k in 0..20 {
            let d = if k % 2 == 0 { -10.0 } else { 10.0 };
            for &e in &es {
                {
                    let di = w.inputs().dense_of(e).unwrap();
                    w.inputs_mut().look_delta[di] = Vec2::new(3.0, d);
                }
            }
            w.tick(1.0 / 120.0, &pool, &sched, &mut ctx);
            let p = w.controllers().pitch[0];
            assert_eq!(p, if d < 0.0 { MIN_PITCH } else { MAX_PITCH });
        }
    }
    // insertion clamps too
    let mut w = World::default();
    let e = w.spawn();
    w.insert_transform(e, Transform::default());
    w.insert_controller(
        e,
        CharacterController {
            pitch: -100.0,
            ..Default::default()
        },
    );
    assert_eq!(w.controllers().pitch[0], MIN_PITCH);
    let e2 = w.spawn();
    w.insert_transform(e2, Transform::default());
    w.insert_controller(
        e2,
        CharacterController {
            pitch: 100.0,
            ..Default::default()
        },
    );
    assert_eq!(
        w.controllers().pitch[w.controllers().dense_of(e2).unwrap()],
        MAX_PITCH
    );
    assert!(
        (MAX_PITCH - 85f32.to_radians()).abs() < 1e-6
            && (MIN_PITCH + 85f32.to_radians()).abs() < 1e-6
    );
    let _ = Quat::IDENTITY;
}
