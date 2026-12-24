//! v26: Hybrid VX Shadows + Screen-Space Contact/Detail Shadows (SSCS) — no shadow maps.
//! Covers ECS reflection, Uniforms packing & scale-awareness (0.001x..1000x), naga WGSL
//! validation of all 5 shaders, and shader architectural invariants.
use pbrviz::ecs::*;
use pbrviz::engine::{fill_snapshot, spawn_scene, RenderSnapshot};
use pbrviz::inspector::*;
use pbrviz::renderer::{build_uniforms, Uniforms};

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
    (a - b).abs() <= 1e-4 * a.abs().max(b.abs()).max(1.0)
}

#[test]
fn contact_shadow_fields_exposed_in_ecs_inspector_with_defaults_and_clamps() {
    let mut w = World::default();
    let s = spawn_scene(&mut w);
    let gi_id = BuiltinIds::DEFAULT.global_illumination;

    let def = w.gi().get(s.gi).unwrap();
    assert!(close(def.contact_shadow_strength, 1.0));
    assert!(close(def.contact_shadow_length, 0.75));
    assert!(close(def.contact_shadow_thickness, 0.08));

    let comps = inspect_entity(&w, s.gi);
    let gi_comp = comps
        .iter()
        .find(|c| c.component == gi_id)
        .expect("GI reflected");
    assert_eq!(GI_FIELDS.len(), 20);
    assert_eq!(gi_comp.fields.len(), 20);
    assert_eq!(gi_comp.fields[17].name, "contact_str");
    assert_eq!(gi_comp.fields[18].name, "contact_len");
    assert_eq!(gi_comp.fields[19].name, "contact_thick");

    // Strength clamp [0.0, 1.0]
    assert!(apply_field_edit(
        &mut w,
        fid(s.gi, gi_id, 17),
        FieldValue::Float(-1.5)
    ));
    assert!(close(
        w.gi().get(s.gi).unwrap().contact_shadow_strength,
        0.0
    ));
    assert!(apply_field_edit(
        &mut w,
        fid(s.gi, gi_id, 17),
        FieldValue::Float(4.2)
    ));
    assert!(close(
        w.gi().get(s.gi).unwrap().contact_shadow_strength,
        1.0
    ));
    assert!(apply_field_edit(
        &mut w,
        fid(s.gi, gi_id, 17),
        FieldValue::Float(0.65)
    ));
    assert!(close(
        w.gi().get(s.gi).unwrap().contact_shadow_strength,
        0.65
    ));

    // Length clamp [0.05, 4.0]
    assert!(apply_field_edit(
        &mut w,
        fid(s.gi, gi_id, 18),
        FieldValue::Float(0.0)
    ));
    assert!(close(w.gi().get(s.gi).unwrap().contact_shadow_length, 0.05));
    assert!(apply_field_edit(
        &mut w,
        fid(s.gi, gi_id, 18),
        FieldValue::Float(99.0)
    ));
    assert!(close(w.gi().get(s.gi).unwrap().contact_shadow_length, 4.0));
    assert!(apply_field_edit(
        &mut w,
        fid(s.gi, gi_id, 18),
        FieldValue::Float(1.25)
    ));
    assert!(close(w.gi().get(s.gi).unwrap().contact_shadow_length, 1.25));

    // Thickness clamp [0.01, 1.0]
    assert!(apply_field_edit(
        &mut w,
        fid(s.gi, gi_id, 19),
        FieldValue::Float(-0.5)
    ));
    assert!(close(
        w.gi().get(s.gi).unwrap().contact_shadow_thickness,
        0.01
    ));
    assert!(apply_field_edit(
        &mut w,
        fid(s.gi, gi_id, 19),
        FieldValue::Float(10.0)
    ));
    assert!(close(
        w.gi().get(s.gi).unwrap().contact_shadow_thickness,
        1.0
    ));
    assert!(apply_field_edit(
        &mut w,
        fid(s.gi, gi_id, 19),
        FieldValue::Float(0.12)
    ));
    assert!(close(
        w.gi().get(s.gi).unwrap().contact_shadow_thickness,
        0.12
    ));

    // Re-read via Inspector reflection
    let comps2 = inspect_entity(&w, s.gi);
    let gi_comp2 = comps2.iter().find(|c| c.component == gi_id).unwrap();
    assert!(close(gi_comp2.fields[17].value.as_f32(), 0.65));
    assert!(close(gi_comp2.fields[18].value.as_f32(), 1.25));
    assert!(close(gi_comp2.fields[19].value.as_f32(), 0.12));
}

#[test]
fn contact_shadow_uniforms_pack_and_scale_proportionally_across_extreme_scales() {
    assert_eq!(std::mem::size_of::<Uniforms>() % 16, 0);

    let mut w = World::default();
    let s = spawn_scene(&mut w);
    let base_gi = w.gi().get(s.gi).unwrap();

    for &scale in &[0.001_f32, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0] {
        let td = w.transforms().dense_of(s.player).unwrap();
        w.transforms_mut().scale[td] = glam::Vec3A::splat(scale);
        let sn = snap(&w);
        let u = build_uniforms(&sn, 1080, 2400, 6, 0.0, 0, false).uniforms;

        assert!(
            close(u.gi_params5[0], base_gi.contact_shadow_strength),
            "strength at {scale}"
        );
        assert!(
            close(u.gi_params5[1], base_gi.contact_shadow_length * scale),
            "contact_shadow_length scaled at {scale}: got {}",
            u.gi_params5[1]
        );
        assert!(
            close(u.gi_params5[2], base_gi.contact_shadow_thickness * scale),
            "contact_shadow_thickness scaled at {scale}: got {}",
            u.gi_params5[2]
        );
        assert_eq!(u.gi_params5[3], 0.0);
    }

    // Disabling SSCS via strength = 0.0 packs cleanly into gi_params5.x
    let gi_id = BuiltinIds::DEFAULT.global_illumination;
    assert!(apply_field_edit(
        &mut w,
        fid(s.gi, gi_id, 17),
        FieldValue::Float(0.0)
    ));
    let sn = snap(&w);
    let u = build_uniforms(&sn, 1080, 2400, 6, 0.0, 0, false).uniforms;
    assert_eq!(u.gi_params5[0], 0.0);
}

#[test]
fn all_five_wgsl_shaders_validate_with_naga_and_match_uniform_layout() {
    let shaders = [
        ("pbr.wgsl", include_str!("../shaders/pbr.wgsl"), true),
        ("gi_hiz.wgsl", include_str!("../shaders/gi_hiz.wgsl"), false),
        (
            "gi_voxel.wgsl",
            include_str!("../shaders/gi_voxel.wgsl"),
            true,
        ),
        (
            "gi_resolve.wgsl",
            include_str!("../shaders/gi_resolve.wgsl"),
            true,
        ),
        (
            "gi_composite.wgsl",
            include_str!("../shaders/gi_composite.wgsl"),
            true,
        ),
    ];

    for (name, src, has_uniforms) in shaders {
        let module = naga::front::wgsl::parse_str(src)
            .unwrap_or_else(|e| panic!("{name} parse failed: {}", e.emit_to_string(src)));
        let mut validator = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        );
        validator
            .validate(&module)
            .unwrap_or_else(|e| panic!("{name} validation failed: {e:?}"));

        if has_uniforms {
            assert!(
                src.contains("gi_params5: vec4<f32>"),
                "{name} must declare gi_params5: vec4<f32> in struct Uniforms"
            );
        }
    }
}

#[test]
fn hybrid_vx_plus_sscs_shader_invariants_hold() {
    let r = include_str!("../shaders/gi_resolve.wgsl");
    let c = include_str!("../shaders/gi_composite.wgsl");

    // SSCS function & mobile Vulkan step budget (8 steps)
    assert!(
        r.contains("fn trace_contact_shadow("),
        "gi_resolve.wgsl must define trace_contact_shadow"
    );
    assert!(
        r.contains("const CS_STEPS: i32 = 8;"),
        "SSCS must stay within 8-step mobile budget"
    );

    // Scale- & pixel-footprint-aware normal bias and depth thickness
    assert!(
        r.contains("pixel_world * 1.5"),
        "SSCS normal bias must be pixel-footprint aware"
    );
    assert!(
        r.contains("pixel_world * 2.5"),
        "SSCS depth thickness must be pixel-footprint aware"
    );
    assert!(
        r.contains("u.screen_params.y * 0.15"),
        "SSCS screen march must clamp for cache locality"
    );

    // Smooth fading near ray end, screen border, and slab back
    assert!(r.contains("ray_fade") && r.contains("border_fade") && r.contains("thick_fade"));

    // Hybrid VX + SSCS combination with early-out when already in VX shadow
    assert!(
        r.contains("trace_sun_visibility("),
        "VX shadow march must remain active"
    );
    assert!(
        r.contains("vx_vis > 0.02"),
        "SSCS should early-out when pixel is already in VX shadow"
    );
    assert!(
        r.contains("sun_vis = min(vx_vis, sscs_vis);"),
        "VX and SSCS must combine via min()"
    );

    // Zero extra render passes or shadow-map bindings in composite
    assert!(
        !c.contains("shadow_map"),
        "MonoidEngine uses hybrid VX + SSCS, not shadow maps"
    );
    assert!(
        c.contains("sun_vis"),
        "gi_composite.wgsl must apply packed sun_vis from gi_spec.a"
    );
}
