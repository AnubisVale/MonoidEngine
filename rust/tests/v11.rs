use pbrviz::ecs::*;
use pbrviz::engine::{fill_snapshot, spawn_scene, RenderSnapshot};
use pbrviz::inspector::*;
use pbrviz::scene::*;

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
fn gi_entity_spawned_named_with_efficient_defaults_and_in_hierarchy() {
    let mut w = World::default();
    let s = spawn_scene(&mut w);
    assert_eq!(w.names().get(s.gi), Some("Global Illumination"));
    let g = w
        .gi()
        .get(s.gi)
        .expect("GlobalIllumination component present");
    assert_eq!(g, GlobalIllumination::default());
    assert!(g.enabled);
    // Default extent 28.0 over 64^3 -> voxel_size = 0.4375; ssr_max_roughness = 0.45 for mobile 60 FPS
    let voxel_size = g.voxel_world_extent / 64.0;
    assert!(close(voxel_size, 0.4375));
    assert!(g.gtao_radius > 0.2 && g.gtao_radius < 0.6);
    assert!(close(g.ssr_max_roughness, 0.45));
    let roots = build_visible_hierarchy(&w);
    assert!(
        roots.iter().any(|r| r.0 == s.gi),
        "Global Illumination entity missing from Inspector hierarchy"
    );
}

#[test]
fn gi_propagates_to_snapshot_and_falls_back_on_despawn() {
    let mut w = World::default();
    let s = spawn_scene(&mut w);
    assert!(apply_field_edit(
        &mut w,
        fid(
            s.gi,
            pbrviz::ecs::BuiltinIds::DEFAULT.global_illumination,
            0
        ),
        FieldValue::Int(0)
    ));
    assert!(apply_field_edit(
        &mut w,
        fid(
            s.gi,
            pbrviz::ecs::BuiltinIds::DEFAULT.global_illumination,
            1
        ),
        FieldValue::Float(2.5)
    ));
    assert!(apply_field_edit(
        &mut w,
        fid(
            s.gi,
            pbrviz::ecs::BuiltinIds::DEFAULT.global_illumination,
            8
        ),
        FieldValue::Float(1.75)
    ));
    let sn = snap(&w);
    assert!(!sn.gi.enabled);
    assert!(close(sn.gi.voxel_diffuse_intensity, 2.5));
    assert!(close(sn.gi.ssr_intensity, 1.75));

    // Despawning removes the component cleanly and snapshot falls back to defaults
    assert!(w.despawn(s.gi));
    assert!(w.gi().dense_of(s.gi).is_none());
    assert_eq!(w.gi().len(), 0);
    let sn2 = snap(&w);
    assert_eq!(sn2.gi, GlobalIllumination::default());
}

#[test]
fn gi_inspector_reflection_exposes_all_13_fields_with_clamps() {
    let mut w = World::default();
    let s = spawn_scene(&mut w);
    let comps = inspect_entity(&w, s.gi);
    let gi_comp = comps
        .iter()
        .find(|c| c.component == pbrviz::ecs::BuiltinIds::DEFAULT.global_illumination)
        .expect("GI reflected");
    assert_eq!(gi_comp.fields.len(), GI_FIELDS.len());
    assert_eq!(
        w.component_id::<pbrviz::scene::GlobalIlluminationStore>(),
        Some(pbrviz::ecs::BuiltinIds::DEFAULT.global_illumination)
    );
    assert_eq!(
        w.store_by_id(pbrviz::ecs::BuiltinIds::DEFAULT.global_illumination)
            .unwrap()
            .type_name(),
        "GlobalIllumination"
    );

    // Check clamps on every tunable parameter
    assert!(apply_field_edit(
        &mut w,
        fid(
            s.gi,
            pbrviz::ecs::BuiltinIds::DEFAULT.global_illumination,
            1
        ),
        FieldValue::Float(-5.0)
    ));
    assert!(close(
        w.gi().get(s.gi).unwrap().voxel_diffuse_intensity,
        0.0
    ));
    assert!(apply_field_edit(
        &mut w,
        fid(
            s.gi,
            pbrviz::ecs::BuiltinIds::DEFAULT.global_illumination,
            2
        ),
        FieldValue::Float(99.0)
    ));
    assert!(close(
        w.gi().get(s.gi).unwrap().voxel_specular_intensity,
        8.0
    ));
    // v22: single-bounce emissive gain, adjustable up to 8.0 (no temporal feedback loop)
    assert!(apply_field_edit(
        &mut w,
        fid(
            s.gi,
            pbrviz::ecs::BuiltinIds::DEFAULT.global_illumination,
            3
        ),
        FieldValue::Float(5.0)
    ));
    assert!(close(w.gi().get(s.gi).unwrap().voxel_bounce_strength, 5.0));
    assert!(apply_field_edit(
        &mut w,
        fid(
            s.gi,
            pbrviz::ecs::BuiltinIds::DEFAULT.global_illumination,
            3
        ),
        FieldValue::Float(99.0)
    ));
    assert!(close(w.gi().get(s.gi).unwrap().voxel_bounce_strength, 8.0));
    assert!(apply_field_edit(
        &mut w,
        fid(
            s.gi,
            pbrviz::ecs::BuiltinIds::DEFAULT.global_illumination,
            4
        ),
        FieldValue::Float(0.1)
    ));
    assert!(close(w.gi().get(s.gi).unwrap().voxel_world_extent, 2.0));
    assert!(apply_field_edit(
        &mut w,
        fid(
            s.gi,
            pbrviz::ecs::BuiltinIds::DEFAULT.global_illumination,
            5
        ),
        FieldValue::Float(10.0)
    ));
    assert!(close(w.gi().get(s.gi).unwrap().gtao_intensity, 2.0));
    assert!(apply_field_edit(
        &mut w,
        fid(
            s.gi,
            pbrviz::ecs::BuiltinIds::DEFAULT.global_illumination,
            6
        ),
        FieldValue::Float(0.0)
    ));
    assert!(close(w.gi().get(s.gi).unwrap().gtao_radius, 0.05));
    assert!(apply_field_edit(
        &mut w,
        fid(
            s.gi,
            pbrviz::ecs::BuiltinIds::DEFAULT.global_illumination,
            7
        ),
        FieldValue::Float(3.0)
    ));
    assert!(close(w.gi().get(s.gi).unwrap().bent_normal_strength, 1.0));
    assert!(apply_field_edit(
        &mut w,
        fid(
            s.gi,
            pbrviz::ecs::BuiltinIds::DEFAULT.global_illumination,
            8
        ),
        FieldValue::Float(-1.0)
    ));
    assert!(close(w.gi().get(s.gi).unwrap().ssr_intensity, 0.0));
    assert!(apply_field_edit(
        &mut w,
        fid(
            s.gi,
            pbrviz::ecs::BuiltinIds::DEFAULT.global_illumination,
            9
        ),
        FieldValue::Float(0.0)
    ));
    assert!(close(w.gi().get(s.gi).unwrap().ssr_max_roughness, 0.05));
    assert!(apply_field_edit(
        &mut w,
        fid(
            s.gi,
            pbrviz::ecs::BuiltinIds::DEFAULT.global_illumination,
            10
        ),
        FieldValue::Float(9.0)
    ));
    assert!(close(w.gi().get(s.gi).unwrap().ssr_thickness, 2.0));
    assert!(apply_field_edit(
        &mut w,
        fid(
            s.gi,
            pbrviz::ecs::BuiltinIds::DEFAULT.global_illumination,
            11
        ),
        FieldValue::Float(0.9)
    ));
    assert!(close(w.gi().get(s.gi).unwrap().ssr_border_fade, 0.45));
    assert!(apply_field_edit(
        &mut w,
        fid(
            s.gi,
            pbrviz::ecs::BuiltinIds::DEFAULT.global_illumination,
            12
        ),
        FieldValue::Float(10.0)
    ));
    assert!(close(
        w.gi().get(s.gi).unwrap().specular_occlusion_strength,
        2.0
    ));
    assert!(!apply_field_edit(
        &mut w,
        fid(
            s.gi,
            pbrviz::ecs::BuiltinIds::DEFAULT.global_illumination,
            1
        ),
        FieldValue::Float(f32::NAN)
    ));
}

#[test]
fn gi_sparse_set_swap_remove_preserves_remaining_entries() {
    let mut store = GlobalIlluminationStore::new();
    let e0 = Entity {
        index: 0,
        generation: 1,
    };
    let e1 = Entity {
        index: 1,
        generation: 1,
    };
    let e2 = Entity {
        index: 2,
        generation: 1,
    };
    store.insert(
        e0,
        GlobalIllumination {
            gtao_radius: 0.2,
            ..Default::default()
        },
    );
    store.insert(
        e1,
        GlobalIllumination {
            gtao_radius: 0.5,
            ..Default::default()
        },
    );
    store.insert(
        e2,
        GlobalIllumination {
            gtao_radius: 0.9,
            ..Default::default()
        },
    );
    assert!(store.remove(e0));
    assert!(store.get(e0).is_none());
    assert!(close(store.get(e1).unwrap().gtao_radius, 0.5));
    assert!(close(store.get(e2).unwrap().gtao_radius, 0.9));
}

#[test]
fn all_v11_gi_shaders_validate_with_naga_and_have_expected_entry_points() {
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
            assert!(
                names.contains(&ep),
                "{name} missing entry point {ep}; found {names:?}"
            );
        }
    }
}

#[test]
fn floor_entity_is_10x10_named_editable_and_in_snapshot() {
    let mut w = World::default();
    let s = spawn_scene(&mut w);
    assert_eq!(w.names().get(s.floor), Some("Floor"));
    let t = w.transforms().get(s.floor).expect("Floor has Transform");
    let expected_scale = pbrviz::engine::FLOOR_SIZE_M;
    assert!(close(t.scale.x, expected_scale) && close(t.scale.z, expected_scale));
    assert!(t.pos.y < -1.0);
    assert!(w.renderables().dense_of(s.floor).is_some());
    let m = w.materials().get(s.floor).expect("Floor has PbrMaterial");
    assert!(m.roughness < GlobalIllumination::default().ssr_max_roughness);
    let roots = build_visible_hierarchy(&w);
    assert!(
        roots.iter().any(|r| r.0 == s.floor),
        "Floor missing from Inspector hierarchy"
    );
    // Live-editable via Inspector
    assert!(apply_field_edit(
        &mut w,
        fid(s.floor, pbrviz::ecs::BuiltinIds::DEFAULT.pbr_material, 5),
        FieldValue::Float(0.20)
    ));
    assert!(close(w.materials().get(s.floor).unwrap().roughness, 0.20));
    // Propagates to snapshot (Main Cube + Child Cube + Floor = 3)
    let sn = snap(&w);
    assert_eq!(sn.instances.len(), 43);
    assert!(sn
        .instances
        .iter()
        .any(|i| close(i.material.params[0], 0.20)));
    // Cleaned up on despawn
    assert!(w.despawn(s.floor));
    assert!(w.materials().dense_of(s.floor).is_none());
    assert!(w.renderables().dense_of(s.floor).is_none());
}
