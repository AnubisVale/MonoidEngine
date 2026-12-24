use pbrviz::ecs::*;
use pbrviz::engine::{fill_snapshot, spawn_scene, RenderSnapshot};
use pbrviz::inspector::*;

fn snap(w: &World) -> RenderSnapshot {
    let mut s = RenderSnapshot::default();
    fill_snapshot(&mut s, w, 120.0, 1, 0);
    s
}
fn fid(e: Entity, c: ComponentId, i: u8) -> FieldId {
    FieldId {
        entity: e,
        component: c,
        field_idx: i,
    }
}
fn close(a: f32, b: f32) -> bool {
    (a - b).abs() < 1e-4
}

#[test]
fn gtgi_fields_exposed_in_ecs_inspector_clamped_and_propagated() {
    let mut w = World::default();
    let s = spawn_scene(&mut w);
    let g = w.gi().get(s.gi).unwrap();
    assert!(close(g.gtgi_intensity, 1.5));
    assert!(close(g.gtgi_thickness, 0.25));

    let comps = inspect_entity(&w, s.gi);
    let gi_comp = comps
        .iter()
        .find(|c| c.component == pbrviz::ecs::BuiltinIds::DEFAULT.global_illumination)
        .unwrap();
    assert_eq!(gi_comp.fields.len(), GI_FIELDS.len());
    assert_eq!(gi_comp.fields[13].name, "gtgi_int");
    assert_eq!(gi_comp.fields[14].name, "gtgi_thick");

    // Edit & verify clamps
    assert!(apply_field_edit(
        &mut w,
        fid(
            s.gi,
            pbrviz::ecs::BuiltinIds::DEFAULT.global_illumination,
            13
        ),
        FieldValue::Float(9.0)
    ));
    assert!(close(w.gi().get(s.gi).unwrap().gtgi_intensity, 8.0));
    assert!(apply_field_edit(
        &mut w,
        fid(
            s.gi,
            pbrviz::ecs::BuiltinIds::DEFAULT.global_illumination,
            13
        ),
        FieldValue::Float(-2.0)
    ));
    assert!(close(w.gi().get(s.gi).unwrap().gtgi_intensity, 0.0));

    assert!(apply_field_edit(
        &mut w,
        fid(
            s.gi,
            pbrviz::ecs::BuiltinIds::DEFAULT.global_illumination,
            14
        ),
        FieldValue::Float(0.0)
    ));
    assert!(close(w.gi().get(s.gi).unwrap().gtgi_thickness, 0.02));
    assert!(apply_field_edit(
        &mut w,
        fid(
            s.gi,
            pbrviz::ecs::BuiltinIds::DEFAULT.global_illumination,
            14
        ),
        FieldValue::Float(9.0)
    ));
    assert!(close(w.gi().get(s.gi).unwrap().gtgi_thickness, 2.0));

    // Propagates to RenderSnapshot
    assert!(apply_field_edit(
        &mut w,
        fid(
            s.gi,
            pbrviz::ecs::BuiltinIds::DEFAULT.global_illumination,
            13
        ),
        FieldValue::Float(1.75)
    ));
    assert!(apply_field_edit(
        &mut w,
        fid(
            s.gi,
            pbrviz::ecs::BuiltinIds::DEFAULT.global_illumination,
            14
        ),
        FieldValue::Float(0.40)
    ));
    let sn = snap(&w);
    assert!(close(sn.gi.gtgi_intensity, 1.75));
    assert!(close(sn.gi.gtgi_thickness, 0.40));
}

#[test]
fn v13_all_shaders_validate_with_naga() {
    let shaders: &[(&str, &str, &[&str])] = &[
        (
            "pbr.wgsl",
            include_str!("../shaders/pbr.wgsl"),
            &["vs_main", "fs_main", "vs_sky", "fs_sky", "vs_ui", "fs_ui"],
        ),
        (
            "gi_hiz.wgsl",
            include_str!("../shaders/gi_hiz.wgsl"),
            &["cs_hiz_copy", "cs_hiz_downsample"],
        ),
        (
            "gi_voxel.wgsl",
            include_str!("../shaders/gi_voxel.wgsl"),
            &["cs_voxel_inject", "cs_voxel_mip"],
        ),
        (
            "gi_resolve.wgsl",
            include_str!("../shaders/gi_resolve.wgsl"),
            &["cs_gi_resolve"],
        ),
        (
            "gi_composite.wgsl",
            include_str!("../shaders/gi_composite.wgsl"),
            &["vs_fsq", "fs_composite", "fs_tonemap"],
        ),
    ];
    for &(name, src, expected) in shaders {
        let m = naga::front::wgsl::parse_str(src)
            .unwrap_or_else(|e| panic!("{name}: {}", e.emit_to_string(src)));
        let mut v = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        );
        v.validate(&m).unwrap_or_else(|e| panic!("{name}: {:?}", e));
        let names: Vec<&str> = m.entry_points.iter().map(|e| e.name.as_str()).collect();
        for &ep in expected {
            assert!(names.contains(&ep), "{name} missing {ep}");
        }
    }
}
