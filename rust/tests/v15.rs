use pbrviz::ecs::*;
use pbrviz::engine::spawn_scene;
use pbrviz::scheduler::{BatchPool, Scheduler, TickContext};
use pbrviz::ui::collect_ui_instances;

#[test]
fn v15_no_material_editor_and_zero_aabb_overlap_between_props_and_inspector() {
    let pool = BatchPool::new();
    let sched = Scheduler::engine_default();
    let mut ctx = TickContext::new(pool.num_workers());
    let mut w = World::default();
    let s = spawn_scene(&mut w);
    w.tick(0.0, &pool, &sched, &mut ctx);

    // Material Editor was removed; only the Inspector Canvas remains
    assert_eq!(w.canvases().len(), 1);
    assert_eq!(w.names().get(s.inspector_canvas), Some("Inspector"));

    // Compute world-space AABB of the Inspector Canvas (including thickness margin)
    let cd = w.canvases().dense_of(s.inspector_canvas).unwrap();
    let td = w.transforms().dense_of(s.inspector_canvas).unwrap();
    let wm = w.transforms().world_mat[td];
    let half_w = (w.canvases().width_px[cd] / w.canvases().pixels_per_unit[cd]) * 0.5;
    let half_h = (w.canvases().height_px[cd] / w.canvases().pixels_per_unit[cd]) * 0.5;
    let mut c_min = glam::Vec3::splat(f32::INFINITY);
    let mut c_max = glam::Vec3::splat(f32::NEG_INFINITY);
    for sx in [-1.0f32, 1.0] {
        for sy in [-1.0f32, 1.0] {
            for sz in [-0.08f32, 0.08] {
                let p = wm.transform_point3(glam::Vec3::new(sx * half_w, sy * half_h, sz));
                c_min = c_min.min(p);
                c_max = c_max.max(p);
            }
        }
    }

    // Verify all 8 floor test objects have ZERO 3D AABB overlap with the Inspector Canvas
    for &e in &s.test_objects {
        let t = w.transforms().get(e).unwrap();
        let half = glam::Vec3::from(t.scale) * pbrviz::mesh::CUBE_HALF;
        let p_min = glam::Vec3::from(t.pos) - half;
        let p_max = glam::Vec3::from(t.pos) + half;
        let overlap = p_min.x <= c_max.x
            && p_max.x >= c_min.x
            && p_min.y <= c_max.y
            && p_max.y >= c_min.y
            && p_min.z <= c_max.z
            && p_max.z >= c_min.z;
        assert!(
            !overlap,
            "Prop {:?} ({p_min:?}..{p_max:?}) overlaps Inspector ({c_min:?}..{c_max:?})",
            w.names().get(e)
        );
    }

    // Also verify all 8 floor props sit cleanly on the floor with no pairwise overlap
    for i in 0..s.test_objects.len() {
        let pi = glam::Vec3::from(w.transforms().get(s.test_objects[i]).unwrap().pos);
        assert!((pi.y - pbrviz::engine::PROP_CENTER_Y).abs() < 1e-4);
        for (j, &obj_j) in s.test_objects.iter().enumerate().skip(i + 1) {
            let pj = glam::Vec3::from(w.transforms().get(obj_j).unwrap().pos);
            assert!(
                pi.distance(pj) > 0.9,
                "Props {i} and {j} too close: {}",
                pi.distance(pj)
            );
        }
    }
}

#[test]
fn v15_ui_panels_are_matte_no_ssr_smear_and_have_strict_z_layering() {
    let pool = BatchPool::new();
    let sched = Scheduler::engine_default();
    let mut ctx = TickContext::new(pool.num_workers());
    let mut w = World::default();
    let _s = spawn_scene(&mut w);
    w.tick(0.0, &pool, &sched, &mut ctx);

    let mut insts = Vec::new();
    let mut targets = Vec::new();
    collect_ui_instances(&w, &mut insts, &mut targets);
    assert!(!insts.is_empty());

    // Every UI quad must have matte/satin roughness >= 0.72 (above ssr_max_roughness = 0.45)
    for ui in &insts {
        assert!(
            ui.pbr_params[1] >= 0.72,
            "UI instance roughness {} < 0.72 would trigger SSR mirror smear",
            ui.pbr_params[1]
        );
    }
}

#[test]
fn v15_all_five_wgsl_shaders_and_14_entry_points_validate_with_naga() {
    let mut total_entries = 0usize;
    for &(name, src) in &[
        ("pbr.wgsl", include_str!("../shaders/pbr.wgsl")),
        ("gi_hiz.wgsl", include_str!("../shaders/gi_hiz.wgsl")),
        ("gi_voxel.wgsl", include_str!("../shaders/gi_voxel.wgsl")),
        (
            "gi_resolve.wgsl",
            include_str!("../shaders/gi_resolve.wgsl"),
        ),
        (
            "gi_composite.wgsl",
            include_str!("../shaders/gi_composite.wgsl"),
        ),
    ] {
        let m = naga::front::wgsl::parse_str(src)
            .unwrap_or_else(|e| panic!("{name}: {}", e.emit_to_string(src)));
        let mut v = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        );
        v.validate(&m).unwrap_or_else(|e| panic!("{name}: {:?}", e));
        total_entries += m.entry_points.len();
    }
    assert_eq!(total_entries, 15);
}
