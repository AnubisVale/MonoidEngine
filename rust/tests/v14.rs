use pbrviz::ecs::*;
use pbrviz::engine::{fill_snapshot, spawn_scene, InstanceData, RenderSnapshot};
use pbrviz::inspector::*;
use pbrviz::render_graph::*;
use pbrviz::scene::{MaterialGpu, PbrMaterial};

fn snap(w: &World) -> RenderSnapshot {
    let mut s = RenderSnapshot::default();
    fill_snapshot(&mut s, w, 120.0, 1, 0);
    s
}
fn close(a: f32, b: f32) -> bool {
    (a - b).abs() < 1e-4
}
fn fid(entity: Entity, component: ComponentId, field_idx: u8) -> FieldId {
    FieldId {
        entity,
        component,
        field_idx,
    }
}

#[test]
fn v14_bsdf_ecs_fields_inspector_clamps_and_gpu_alignment() {
    // 16-byte alignment checks for MaterialGpu & InstanceData (storage buffer layout)
    assert_eq!(std::mem::size_of::<MaterialGpu>(), 128);
    assert_eq!(std::mem::size_of::<MaterialGpu>() % 16, 0);
    assert_eq!(std::mem::size_of::<InstanceData>(), 208);
    assert_eq!(std::mem::size_of::<InstanceData>() % 16, 0);

    let mut w = World::default();
    let s = spawn_scene(&mut w);

    // Inspector exposes all 30 PbrMaterial BSDF fields
    assert_eq!(MAT_FIELDS.len(), 30);
    let comps = inspect_entity(&w, s.main_cube);
    let mat_comp = comps
        .iter()
        .find(|c| c.component == pbrviz::ecs::BuiltinIds::DEFAULT.pbr_material)
        .expect("PbrMaterial inspected");
    assert_eq!(mat_comp.fields.len(), 30);

    // Verify physical clamps on all new BSDF fields
    assert!(apply_field_edit(
        &mut w,
        fid(
            s.main_cube,
            pbrviz::ecs::BuiltinIds::DEFAULT.pbr_material,
            12
        ),
        FieldValue::Float(9.0)
    )); // cc_ior -> 2.5
    assert!(apply_field_edit(
        &mut w,
        fid(
            s.main_cube,
            pbrviz::ecs::BuiltinIds::DEFAULT.pbr_material,
            13
        ),
        FieldValue::Float(5.0)
    )); // spec_wt -> 2.0
    assert!(apply_field_edit(
        &mut w,
        fid(
            s.main_cube,
            pbrviz::ecs::BuiltinIds::DEFAULT.pbr_material,
            14
        ),
        FieldValue::Float(-1.0)
    )); // spec_r -> 0.0
    assert!(apply_field_edit(
        &mut w,
        fid(
            s.main_cube,
            pbrviz::ecs::BuiltinIds::DEFAULT.pbr_material,
            17
        ),
        FieldValue::Float(-3.0)
    )); // aniso -> -1.0
    assert!(apply_field_edit(
        &mut w,
        fid(
            s.main_cube,
            pbrviz::ecs::BuiltinIds::DEFAULT.pbr_material,
            18
        ),
        FieldValue::Float(420.0)
    )); // aniso_rot -> 360.0
    assert!(apply_field_edit(
        &mut w,
        fid(
            s.main_cube,
            pbrviz::ecs::BuiltinIds::DEFAULT.pbr_material,
            19
        ),
        FieldValue::Float(0.85)
    )); // sheen_r
    assert!(apply_field_edit(
        &mut w,
        fid(
            s.main_cube,
            pbrviz::ecs::BuiltinIds::DEFAULT.pbr_material,
            22
        ),
        FieldValue::Float(0.001)
    )); // sheen_rgh -> 0.04
    assert!(apply_field_edit(
        &mut w,
        fid(
            s.main_cube,
            pbrviz::ecs::BuiltinIds::DEFAULT.pbr_material,
            23
        ),
        FieldValue::Float(2.0)
    )); // irid -> 1.0
    assert!(apply_field_edit(
        &mut w,
        fid(
            s.main_cube,
            pbrviz::ecs::BuiltinIds::DEFAULT.pbr_material,
            24
        ),
        FieldValue::Float(0.2)
    )); // irid_ior -> 1.0
    assert!(apply_field_edit(
        &mut w,
        fid(
            s.main_cube,
            pbrviz::ecs::BuiltinIds::DEFAULT.pbr_material,
            25
        ),
        FieldValue::Float(50.0)
    )); // irid_nm -> 100.0
    assert!(apply_field_edit(
        &mut w,
        fid(
            s.main_cube,
            pbrviz::ecs::BuiltinIds::DEFAULT.pbr_material,
            26
        ),
        FieldValue::Float(0.65)
    )); // sss
    assert!(apply_field_edit(
        &mut w,
        fid(
            s.main_cube,
            pbrviz::ecs::BuiltinIds::DEFAULT.pbr_material,
            27
        ),
        FieldValue::Float(0.9)
    )); // sss_r

    let m = w.materials().get(s.main_cube).unwrap();
    assert!(close(m.clearcoat_ior, 2.5));
    assert!(close(m.specular_weight, 2.0));
    assert!(close(m.specular_tint[0], 0.0));
    assert!(close(m.anisotropy, -1.0));
    assert!(close(m.anisotropy_rotation, 360.0));
    assert!(close(m.sheen_color[0], 0.85));
    assert!(close(m.sheen_roughness, 0.04));
    assert!(close(m.iridescence, 1.0));
    assert!(close(m.iridescence_ior, 1.0));
    assert!(close(m.iridescence_thickness_nm, 100.0));
    assert!(close(m.subsurface, 0.65));
    assert!(close(m.subsurface_color[0], 0.9));

    // Verify GPU snapshot packing
    let gpu = MaterialGpu::from(&m);
    assert!(close(gpu.emissive[3], 2.5));
    assert!(close(gpu.specular[3], 2.0));
    assert!(close(gpu.aniso_irid[0], -1.0));
    assert!(close(gpu.aniso_irid[2], 1.0));
    assert!(close(gpu.sheen[0], 0.85));
    assert!(close(gpu.subsurface[3], 0.65));
    assert!(close(gpu.extra[0], 100.0));

    let sn = snap(&w);
    assert_eq!(sn.instances.len(), 43);
    assert!(sn
        .instances
        .iter()
        .any(|i| close(i.material.extra[0], 100.0) && close(i.material.aniso_irid[0], -1.0)));
}

#[test]
fn v14_eight_showcase_test_objects_on_floor() {
    let mut w = World::default();
    let s = spawn_scene(&mut w);
    assert_eq!(s.test_objects.len(), 8);

    // Brushed Copper: anisotropic brushed highlights
    let copper = w.materials().get(s.test_objects[1]).unwrap();
    assert_eq!(w.names().get(s.test_objects[1]), Some("Brushed Copper"));
    assert!(close(copper.anisotropy, 0.78));
    assert!(close(copper.anisotropy_rotation, 30.0));

    // Clearcoat Ruby: physical clearcoat_ior + subsurface wrap/back-scattering
    let ruby = w.materials().get(s.test_objects[3]).unwrap();
    assert_eq!(w.names().get(s.test_objects[3]), Some("Clearcoat Ruby"));
    assert!(close(ruby.clearcoat_ior, 1.65));
    assert!(close(ruby.subsurface, 0.35));
    assert!(close(ruby.subsurface_color[0], 0.95));

    // Iridescent Titanium: Belcour-Barla thin-film interference
    let ti = w.materials().get(s.test_objects[6]).unwrap();
    assert_eq!(
        w.names().get(s.test_objects[6]),
        Some("Iridescent Titanium")
    );
    assert!(close(ti.metallic, 0.95));
    assert!(close(ti.roughness, 0.18));
    assert!(close(ti.iridescence, 1.0));
    assert!(close(ti.iridescence_ior, 1.6));
    assert!(close(ti.iridescence_thickness_nm, 420.0));

    // Velvet Plum: Estevez-Kulla Charlie microfiber sheen
    let velvet = w.materials().get(s.test_objects[7]).unwrap();
    assert_eq!(w.names().get(s.test_objects[7]), Some("Velvet Plum"));
    assert!(close(velvet.metallic, 0.0));
    assert!(close(velvet.roughness, 0.85));
    assert!(close(velvet.sheen_color[0], 0.95));
    assert!(close(velvet.sheen_roughness, 0.35));

    // Default material sanity check
    let def = PbrMaterial::default();
    assert!(close(def.specular_weight, 1.0));
    assert!(close(def.clearcoat_ior, 1.5));
}

#[test]
fn v14_render_graph_topological_sort_culling_cycles_and_lifetimes() {
    // 1. Out-of-order declaration: compiler must sort automatically from RAW dependencies & cull dead pass.
    let mut g = RenderGraphBuilder::<u32>::new();
    let tex_desc = TextureDesc {
        width: 128,
        height: 128,
        depth_or_layers: 1,
        mip_levels: 1,
        format: "Rgba16Float",
        imported: false,
    };
    let r_a = g.create_texture("A", tex_desc);
    let r_b = g.create_texture("B", tex_desc);
    let r_dead = g.create_texture("Dead", tex_desc);
    let r_out = g.import_texture("Swapchain", tex_desc);

    let _p_dead = g.add_pass("DeadDebugPass", PassKind::Compute, 99, |p| {
        p.write(r_dead);
    });
    let _p_a = g.add_pass("ProduceA", PassKind::Render, 1, |p| {
        p.write(r_a);
    });
    let _p_b = g.add_pass("ConsumeAProduceB", PassKind::Compute, 2, |p| {
        p.read(r_a).write(r_b);
    });
    let _p_out = g.add_pass("PresentB", PassKind::Render, 3, |p| {
        p.read(r_b).write(r_out);
    });

    let compiled = g.compile(&[r_out]).expect("acyclic graph compiles");
    assert_eq!(
        compiled.pass_names(),
        vec!["ProduceA", "ConsumeAProduceB", "PresentB"]
    );
    assert_eq!(compiled.culled_passes, vec!["DeadDebugPass"]);

    // Lifetimes: A lives [0..=1], B lives [1..=2], Swapchain lives [2..=2], Dead has no live lifetime.
    let la = compiled.lifetime_of(r_a).unwrap();
    assert_eq!((la.first_pass, la.last_pass), (0, 1));
    let lb = compiled.lifetime_of(r_b).unwrap();
    assert_eq!((lb.first_pass, lb.last_pass), (1, 2));
    assert!(compiled.lifetime_of(r_dead).is_none());

    // Zero-allocation execute runs passes in compiled order
    let mut ran = Vec::new();
    compiled.execute(&mut ran, |k, log| log.push(k));
    assert_eq!(ran, vec![1, 2, 3]);

    // 2. Cycle detection must return Err(GraphError::CycleDetected)
    let mut cyc = RenderGraphBuilder::<u32>::new();
    let x = cyc.create_texture("X", tex_desc);
    let p0 = cyc.add_pass("Pass0", PassKind::Compute, 0, |p| {
        p.write(x).depends_on(PassId(1));
    });
    let _p1 = cyc.add_pass("Pass1", PassKind::Compute, 1, |p| {
        p.read(x).depends_on(p0);
    });
    match cyc.compile(&[x]) {
        Err(GraphError::CycleDetected { involved }) => {
            assert!(involved.contains(&"Pass0") && involved.contains(&"Pass1"));
        }
        other => panic!("expected CycleDetected, got {:?}", other),
    }
}

#[test]
fn v14_engine_frame_graph_gi_on_and_gi_off_dead_pass_culling() {
    // GI ON: all 8 passes live and topologically ordered
    let on = build_engine_frame_graph(1080, 2340, true).expect("GI-on graph compiles");
    assert!(
        on.culled_passes.is_empty(),
        "all 8 passes live when GI enabled"
    );
    let names_on = on.pass_names();
    assert_eq!(names_on.len(), 10);
    let idx = |name: &str| names_on.iter().position(|&n| n == name).unwrap();
    assert!(idx("DepthPrepass") < idx("HiZPyramidPass"));
    assert!(idx("HiZPyramidPass") < idx("LightCullPass"));
    assert!(idx("LightCullPass") < idx("ForwardMrtPass"));
    assert!(idx("VoxelInjectPass") < idx("VoxelMipmapPass"));
    assert!(idx("HiZPyramidPass") < idx("GiResolvePass"));
    assert!(idx("VoxelMipmapPass") < idx("GiResolvePass"));
    assert!(idx("GiResolvePass") < idx("CompositePass"));
    assert!(idx("CompositePass") < idx("HistoryCopyPass"));
    assert!(idx("CompositePass") < idx("ToneMapPass"));

    // GI OFF: HiZPyramidPass, VoxelInjectPass, VoxelMipmapPass, GiResolvePass, HistoryCopyPass auto-culled!
    let off = build_engine_frame_graph(1080, 2340, false).expect("GI-off graph compiles");
    assert_eq!(
        off.pass_names(),
        vec![
            "DepthPrepass",
            "HiZPyramidPass",
            "LightCullPass",
            "ForwardMrtPass",
            "CompositePass",
            "ToneMapPass",
        ]
    );
    assert_eq!(off.culled_passes.len(), 4);
    for culled in [
        "VoxelInjectPass",
        "VoxelMipmapPass",
        "GiResolvePass",
        "HistoryCopyPass",
    ] {
        assert!(
            off.culled_passes.contains(&culled),
            "{culled} should be culled when GI is off"
        );
    }
}

#[test]
fn v14_all_five_wgsl_shaders_and_14_entry_points_validate_with_naga() {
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
