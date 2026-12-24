use glam::{Mat4, Quat, Vec3, Vec3A};
use pbrviz::ecs::*;
use pbrviz::engine::{spawn_scene, PLAYER_START};
use pbrviz::scheduler::*;

fn ent(w: &mut World) -> Entity {
    let e = w.spawn();
    w.insert_transform(e, Transform::default());
    e
}
fn kids(w: &World, e: Entity) -> Vec<Entity> {
    w.children_of(e).collect()
}

#[test]
fn hierarchy_links_set_detach_reparent_and_sibling_removal() {
    let mut w = World::default();
    let p = ent(&mut w);
    let q = ent(&mut w);
    let c: Vec<Entity> = (0..4).map(|_| ent(&mut w)).collect();
    for &x in &c {
        w.set_parent(x, p).unwrap();
    }
    // children are pushed to the front: newest first
    assert_eq!(kids(&w, p), vec![c[3], c[2], c[1], c[0]]);
    assert_eq!(w.child_count_of(p), 4);
    for &x in &c {
        assert_eq!(w.parent_of(x), Some(p));
        assert_eq!(w.parenting().depth_of(x), 1);
    }
    assert_eq!(w.parent_of(p), None);
    w.parenting().check_invariants().unwrap();

    // remove first child (front of list)
    assert!(w.detach_parent(c[3]));
    assert_eq!(kids(&w, p), vec![c[2], c[1], c[0]]);
    assert_eq!(w.parent_of(c[3]), None);
    assert_eq!(w.parenting().depth_of(c[3]), 0);
    w.parenting().check_invariants().unwrap();
    // remove middle
    assert!(w.detach_parent(c[1]));
    assert_eq!(kids(&w, p), vec![c[2], c[0]]);
    w.parenting().check_invariants().unwrap();
    // remove last
    assert!(w.detach_parent(c[0]));
    assert_eq!(kids(&w, p), vec![c[2]]);
    assert_eq!(w.child_count_of(p), 1);
    w.parenting().check_invariants().unwrap();
    assert!(!w.detach_parent(c[0]), "already a root");

    // reparent between parents
    w.set_parent(c[2], q).unwrap();
    assert_eq!(w.parent_of(c[2]), Some(q));
    assert_eq!(w.child_count_of(p), 0);
    assert!(kids(&w, p).is_empty());
    assert_eq!(kids(&w, q), vec![c[2]]);
    w.parenting().check_invariants().unwrap();

    // ancestors / descendants
    w.set_parent(c[0], c[2]).unwrap();
    w.set_parent(c[1], c[0]).unwrap();
    assert_eq!(
        w.ancestors_of(c[1]).collect::<Vec<_>>(),
        vec![c[0], c[2], q]
    );
    let d = w.descendants_of(q);
    assert_eq!(d.len(), 3);
    assert!(d.contains(&c[0]) && d.contains(&c[1]) && d.contains(&c[2]));
    assert_eq!(w.parenting().depth_of(c[1]), 3);
    w.parenting().check_invariants().unwrap();
    // reparent a subtree: depths shift
    w.set_parent(c[2], p).unwrap();
    assert_eq!(w.parenting().depth_of(c[2]), 1);
    assert_eq!(w.parenting().depth_of(c[0]), 2);
    assert_eq!(w.parenting().depth_of(c[1]), 3);
    w.parenting().check_invariants().unwrap();
    // dead entity
    let dead = ent(&mut w);
    w.despawn(dead);
    assert_eq!(w.set_parent(dead, p), Err(HierarchyError::DeadEntity));
    assert_eq!(w.set_parent(p, dead), Err(HierarchyError::DeadEntity));
}

#[test]
fn hierarchy_rejects_self_parent_and_cycles_leaving_tree_intact() {
    let mut w = World::default();
    let a = ent(&mut w);
    let b = ent(&mut w);
    let c = ent(&mut w);
    assert_eq!(w.set_parent(a, a), Err(HierarchyError::SelfParent));
    w.set_parent(b, a).unwrap();
    w.set_parent(c, b).unwrap();
    assert_eq!(w.set_parent(a, c), Err(HierarchyError::Cycle));
    assert_eq!(w.set_parent(a, b), Err(HierarchyError::Cycle));
    assert_eq!(w.set_parent(b, b), Err(HierarchyError::SelfParent));
    assert_eq!(w.parent_of(a), None);
    assert_eq!(w.parent_of(b), Some(a));
    assert_eq!(w.parent_of(c), Some(b));
    assert_eq!(kids(&w, a), vec![b]);
    w.parenting().check_invariants().unwrap();
    // deep chain cycle
    let mut chain = vec![ent(&mut w)];
    for _ in 0..50 {
        let e = ent(&mut w);
        w.set_parent(e, *chain.last().unwrap()).unwrap();
        chain.push(e);
    }
    assert_eq!(
        w.set_parent(chain[0], chain[50]),
        Err(HierarchyError::Cycle)
    );
    w.parenting().check_invariants().unwrap();
}

fn wm(w: &World, e: Entity) -> Mat4 {
    w.transforms().world_mat[w.transforms().dense_of(e).unwrap()]
}
fn close(a: &Mat4, b: &Mat4, eps: f32) -> bool {
    a.to_cols_array()
        .iter()
        .zip(b.to_cols_array().iter())
        .all(|(x, y)| (x - y).abs() <= eps * (1.0 + y.abs()))
}

#[test]
fn despawn_detaches_children_and_recursive_despawn_removes_subtree() {
    let pool = BatchPool::new();
    let sched = Scheduler::engine_default();
    let mut ctx = TickContext::new(pool.num_workers());
    let mut w = World::default();
    let root = ent(&mut w);
    {
        let d = w.transforms().dense_of(root).unwrap();
        w.transforms_mut().pos[d] = Vec3A::new(1.0, 2.0, 3.0);
    }
    let mid = ent(&mut w);
    {
        let d = w.transforms().dense_of(mid).unwrap();
        w.transforms_mut().pos[d] = Vec3A::new(0.0, 1.0, 0.0);
    }
    let k1 = ent(&mut w);
    let k2 = ent(&mut w);
    let g = ent(&mut w);
    w.set_parent(mid, root).unwrap();
    w.set_parent(k1, mid).unwrap();
    w.set_parent(k2, mid).unwrap();
    w.set_parent(g, k1).unwrap();
    w.tick(0.0, &pool, &sched, &mut ctx);
    assert!(w.despawn(mid));
    assert!(!w.entities.is_alive(mid));
    for &k in &[k1, k2] {
        assert!(w.entities.is_alive(k));
        assert_eq!(w.parent_of(k), None);
        assert_eq!(w.parenting().depth_of(k), 0);
    }
    assert_eq!(w.parent_of(g), Some(k1));
    assert_eq!(w.parenting().depth_of(g), 1);
    assert_eq!(w.child_count_of(root), 0);
    assert!(w.parenting().dense_of(mid).is_none());
    w.parenting().check_invariants().unwrap();
    w.tick(0.0, &pool, &sched, &mut ctx);
    for &k in &[k1, k2, g, root] {
        assert!(wm(&w, k).is_finite());
    }
    // k1 became a root: world == local
    let d = w.transforms().dense_of(k1).unwrap();
    let local = Mat4::from_scale_rotation_translation(
        w.transforms().scale[d].into(),
        w.transforms().rot[d],
        w.transforms().pos[d].into(),
    );
    assert!(close(&wm(&w, k1), &local, 1e-6));

    // recursive despawn
    let n = w.despawn_recursive(k1);
    assert_eq!(n, 2);
    assert!(!w.entities.is_alive(k1) && !w.entities.is_alive(g));
    assert!(w.parenting().dense_of(k1).is_none() && w.parenting().dense_of(g).is_none());
    assert!(w.transforms().dense_of(g).is_none());
    w.parenting().check_invariants().unwrap();
    assert_eq!(w.despawn_recursive(k1), 0);
    w.tick(0.0, &pool, &sched, &mut ctx);
    assert!(w.transforms().world_mat.iter().all(|m| m.is_finite()));
    // stale handle reuse: respawn into recycled slot must not inherit links
    let fresh = ent(&mut w);
    assert_eq!(w.parent_of(fresh), None);
    assert_eq!(w.child_count_of(fresh), 0);
}

#[test]
fn multilevel_transform_math_matches_analytic_product() {
    let pool = BatchPool::with_workers(4);
    let sched = Scheduler::engine_default();
    let mut ctx = TickContext::new(pool.num_workers());
    let mut w = World::default();
    let locals = [
        Transform {
            pos: Vec3A::new(1.0, 2.0, -3.0),
            rot: Quat::from_rotation_y(0.7),
            scale: Vec3A::new(2.0, 1.0, 0.5),
        },
        Transform {
            pos: Vec3A::new(0.5, -1.0, 2.0),
            rot: Quat::from_rotation_x(-0.4),
            scale: Vec3A::new(0.3, 1.7, 1.0),
        },
        Transform {
            pos: Vec3A::new(-2.0, 0.25, 0.75),
            rot: Quat::from_rotation_z(1.1),
            scale: Vec3A::new(1.5, 0.5, 2.5),
        },
        Transform {
            pos: Vec3A::new(0.1, 0.2, 0.3),
            rot: Quat::from_euler(glam::EulerRot::XYZ, 0.3, 0.9, -0.2),
            scale: Vec3A::new(0.8, 1.2, 0.6),
        },
    ];
    let es: Vec<Entity> = locals
        .iter()
        .map(|&t| {
            let e = w.spawn();
            w.insert_transform(e, t);
            e
        })
        .collect();
    for i in 1..4 {
        w.set_parent(es[i], es[i - 1]).unwrap();
    }
    w.tick(0.0, &pool, &sched, &mut ctx);
    assert_eq!(w.parenting().max_depth, 3);
    let m: Vec<Mat4> = locals
        .iter()
        .map(|t| Mat4::from_scale_rotation_translation(t.scale.into(), t.rot, t.pos.into()))
        .collect();
    let mut expect = Mat4::IDENTITY;
    for i in 0..4 {
        expect *= m[i];
        assert!(
            close(&wm(&w, es[i]), &expect, 1e-5),
            "level {i}: {:?} vs {:?}",
            wm(&w, es[i]),
            expect
        );
    }
    // detach grandchild -> its subtree becomes independent
    w.detach_parent(es[2]);
    w.tick(0.0, &pool, &sched, &mut ctx);
    assert!(close(&wm(&w, es[2]), &m[2], 1e-5));
    assert!(close(&wm(&w, es[3]), &(m[2] * m[3]), 1e-5));
}

fn local_of(w: &World, e: Entity) -> Mat4 {
    let d = w.transforms().dense_of(e).unwrap();
    Mat4::from_scale_rotation_translation(
        w.transforms().scale[d].into(),
        w.transforms().rot[d],
        w.transforms().pos[d].into(),
    )
}
fn reference(w: &World, e: Entity) -> Mat4 {
    let mut m = local_of(w, e);
    for a in w.ancestors_of(e) {
        if w.transforms().dense_of(a).is_some() {
            m = local_of(w, a) * m;
        }
    }
    m
}

#[test]
fn parallel_wide_deep_hierarchy_matches_recursive_reference() {
    for workers in [1usize, 4, 8] {
        let pool = BatchPool::with_workers(workers);
        let sched = Scheduler::engine_default();
        let mut ctx = TickContext::new(pool.num_workers());
        let mut w = World::default();
        let mut es = Vec::new();
        // 8 roots, then levels of children: 2048 entities total across >= 5 levels
        let mut level: Vec<Entity> = Vec::new();
        for _ in 0..8 {
            let e = ent(&mut w);
            es.push(e);
            level.push(e);
        }
        let mut seed = 12345u32;
        let mut rnd = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 8) as f32 / (1u32 << 24) as f32
        };
        while es.len() < 2048 {
            let parent = level[(rnd() * level.len() as f32) as usize % level.len()];
            let e = ent(&mut w);
            let d = w.transforms().dense_of(e).unwrap();
            w.transforms_mut().pos[d] =
                Vec3A::new(rnd() * 4.0 - 2.0, rnd() * 4.0 - 2.0, rnd() * 4.0 - 2.0);
            w.transforms_mut().rot[d] =
                Quat::from_euler(glam::EulerRot::XYZ, rnd() * 3.0, rnd() * 3.0, rnd() * 3.0);
            w.transforms_mut().scale[d] = Vec3A::new(0.5 + rnd(), 0.5 + rnd(), 0.5 + rnd());
            w.set_parent(e, parent).unwrap();
            es.push(e);
            if rnd() < 0.3 {
                level.push(e);
            }
        }
        for step in 0..10 {
            // animate locals
            for (i, &e) in es.iter().enumerate() {
                let d = w.transforms().dense_of(e).unwrap();
                w.transforms_mut().rot[d] = (Quat::from_rotation_y(0.01 * (i % 7) as f32)
                    * w.transforms().rot[d])
                    .normalize();
            }
            w.tick(1.0 / 120.0, &pool, &sched, &mut ctx);
            for &e in &es {
                assert!(
                    close(&wm(&w, e), &reference(&w, e), 1e-5),
                    "workers={workers} step={step} entity={e:?}"
                );
            }
        }
        assert!(
            w.parenting().max_depth >= 4,
            "depth {}",
            w.parenting().max_depth
        );
        let rev = w.parenting().revision;
        w.tick(0.0, &pool, &sched, &mut ctx);
        assert!(
            !w.parenting().dirty && w.parenting().revision == rev,
            "no rebuild on steady-state frames"
        );
        w.parenting().check_invariants().unwrap();

        // deferred commands
        let a = es[0];
        let b = es[1];
        ctx.commands.push_for_worker(
            0,
            EcsCommand::SetParent {
                child: b,
                parent: a,
            },
        );
        ctx.commands
            .push_for_worker(0, EcsCommand::DetachParent(es[3]));
        assert_eq!(w.parent_of(b), None, "deferred");
        w.tick(0.0, &pool, &sched, &mut ctx);
        assert_eq!(w.parent_of(b), Some(a));
        assert_eq!(w.parent_of(es[3]), None);
        for &e in &es {
            assert!(close(&wm(&w, e), &reference(&w, e), 1e-5));
        }
        w.parenting().check_invariants().unwrap();
    }
}

#[test]
fn live_scene_has_parented_child_cube_and_publishes_both() {
    let pool = BatchPool::new();
    let sched = Scheduler::engine_default();
    let mut ctx = TickContext::new(pool.num_workers());
    let mut w = World::default();
    let s = spawn_scene(&mut w);
    assert_eq!(w.parent_of(s.child_cube), Some(s.main_cube));
    assert_eq!(kids(&w, s.main_cube), vec![s.child_cube]);
    assert_eq!(w.child_count_of(s.main_cube), 1);
    assert_eq!(w.parenting().depth_of(s.child_cube), 1);
    assert_eq!(w.renderables().len(), 43);
    assert_eq!(w.buttons().len(), 10);
    assert_eq!(w.spinners().len(), 2);
    assert_eq!(PLAYER_START, Vec3::new(0.0, 0.0, 4.4));
    assert_eq!(
        Vec3::from(w.transforms().get(s.player).unwrap().pos),
        PLAYER_START
    );
    let cd = w.transforms().dense_of(s.child_cube).unwrap();
    assert_eq!(w.transforms().pos[cd], Vec3A::new(1.65, 0.0, 0.0));
    assert_eq!(w.transforms().scale[cd], Vec3A::splat(0.42));

    // child orbits with the parent and spins on its own axis
    let start_child = {
        w.tick(0.0, &pool, &sched, &mut ctx);
        wm(&w, s.child_cube).w_axis
    };
    let start_rot_rel;
    {
        let pm = wm(&w, s.main_cube);
        start_rot_rel = pm.inverse() * wm(&w, s.child_cube);
    }
    for _ in 0..120 {
        w.tick(1.0 / 120.0, &pool, &sched, &mut ctx);
    }
    let end_child = wm(&w, s.child_cube).w_axis;
    assert!((start_child - end_child).length() > 0.1, "child orbits");
    let rel = wm(&w, s.main_cube).inverse() * wm(&w, s.child_cube);
    let r0 = Mat4::from_cols(
        start_rot_rel.x_axis,
        start_rot_rel.y_axis,
        start_rot_rel.z_axis,
        start_rot_rel.w_axis,
    );
    assert!(
        (rel.w_axis - r0.w_axis).length() < 1e-4,
        "child stays fixed in parent local space"
    );
    assert!(!close(&rel, &r0, 1e-3), "child spins relative to parent");
    let dist = (end_child.truncate() - wm(&w, s.main_cube).w_axis.truncate()).length();
    assert!((dist - 1.65).abs() < 1e-3, "orbit radius {dist}");
    assert!(close(
        &wm(&w, s.child_cube),
        &reference(&w, s.child_cube),
        1e-5
    ));
}

#[test]
fn tapping_child_cube_toggles_only_the_child_button() {
    let pool = BatchPool::new();
    let sched = Scheduler::engine_default();
    let mut ctx = TickContext::new(pool.num_workers());
    let mut w = World::default();
    let s = spawn_scene(&mut w);
    w.tick(0.0, &pool, &sched, &mut ctx);
    let cpos = wm(&w, s.child_cube).w_axis.truncate();
    let origin = Vec3::new(cpos.x, cpos.y, 6.0);
    ctx.input = Default::default();
    let rays = [(origin, Vec3::new(0.0, 0.0, -1.0))];
    ctx.rays = Box::leak(Box::new(rays));
    w.tick(1.0 / 120.0, &pool, &sched, &mut ctx);
    ctx.rays = &[];
    let cb = w.buttons().dense_of(s.child_cube).unwrap();
    let mb = w.buttons().dense_of(s.main_cube).unwrap();
    assert_eq!(ctx.button_hits, 1);
    assert_eq!(w.buttons().toggled[cb], 1, "child toggled");
    assert_eq!(w.buttons().toggled[mb], 0, "main untouched");
    for _ in 0..240 {
        w.tick(1.0 / 120.0, &pool, &sched, &mut ctx);
    }
    assert!(w.buttons().morph[cb] > 0.99 && w.buttons().morph[mb] == 0.0);
}
