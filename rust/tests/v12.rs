use pbrviz::ecs::*;
use pbrviz::engine::{fill_snapshot, spawn_scene, RenderSnapshot};
use pbrviz::inspector::*;

fn snap(w: &World) -> RenderSnapshot {
    let mut s = RenderSnapshot::default();
    fill_snapshot(&mut s, w, 120.0, 1, 0);
    s
}
fn close(a: f32, b: f32) -> bool {
    (a - b).abs() < 1e-4
}

#[test]
fn six_diverse_pbr_and_emissive_test_objects_spawn_on_floor_and_in_inspector() {
    let mut w = World::default();
    let s = spawn_scene(&mut w);
    let expected = [
        ("Mirror Chrome", 1.0, 0.05, 0.0, 0.0),
        ("Brushed Copper", 1.0, 0.28, 0.0, 0.0),
        ("Rough Gunmetal", 0.95, 0.62, 0.0, 0.0),
        ("Clearcoat Ruby", 0.0, 0.42, 1.0, 0.0),
        ("Matte Ceramic", 0.0, 0.88, 0.0, 0.0),
        ("Emissive Beacon", 0.0, 0.35, 0.0, 4.5),
    ];
    let roots = build_visible_hierarchy(&w);
    for (i, &(name, met, rough, cc, em_b)) in expected.iter().enumerate() {
        let e = s.test_objects[i];
        assert_eq!(w.names().get(e), Some(name));
        let t = w.transforms().get(e).expect("Transform present");
        // Resting flush on the 100x100m Floor (top y = -1.54, scale = 0.64 * CUBE_HALF = 0.4608)
        assert!(
            close(t.pos.y, pbrviz::engine::PROP_CENTER_Y),
            "{name} y={}",
            t.pos.y
        );
        assert!(close(t.scale.x, 0.64));
        assert!(w.renderables().dense_of(e).is_some());
        let m = w.materials().get(e).expect("PbrMaterial present");
        assert!(close(m.metallic, met), "{name} metallic");
        assert!(close(m.roughness, rough), "{name} roughness");
        assert!(close(m.clearcoat, cc), "{name} clearcoat");
        assert!(close(m.emissive[2], em_b), "{name} emissive.b");
        assert!(
            roots.iter().any(|r| r.0 == e),
            "{name} missing from Inspector hierarchy"
        );
    }

    // All 9 renderable meshes (Main Cube + Child Cube + Floor + 6 test objects) reach the GPU snapshot
    let sn = snap(&w);
    assert_eq!(sn.instances.len(), 43);
    // Live-edit Emissive Beacon via Inspector reflection
    assert!(apply_field_edit(
        &mut w,
        FieldId {
            entity: s.test_objects[5],
            component: pbrviz::ecs::BuiltinIds::DEFAULT.pbr_material,
            field_idx: 9
        },
        FieldValue::Float(5.0),
    ));
    assert!(close(
        w.materials().get(s.test_objects[5]).unwrap().emissive[0],
        5.0
    ));
}

#[test]
fn v12_gi_shaders_all_validate_with_naga() {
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
    }
}
