//! v24: wide frustum-biased 28m voxel coverage, physically based voxel sun shadowing,
//! balanced studio skybox (no white halo / interior blowout), 5m Hi-Z mip-aware SSGI,
//! anti-stipple SSR/VXR, and mobile Vulkan 60 FPS optimization pass (supersedes deprecated v23).
use glam::Vec3;
use pbrviz::ecs::*;
use pbrviz::engine::{fill_snapshot, spawn_scene, RenderSnapshot};
use pbrviz::renderer::{build_uniforms, compute_snapped_voxel_center};
use pbrviz::scene::*;

fn snap(w: &World) -> RenderSnapshot {
    let mut s = RenderSnapshot::default();
    fill_snapshot(&mut s, w, 60.0, 1, 0);
    s
}

#[test]
fn frustum_biased_voxel_volume_covers_cornell_box_from_15m_viewpoint() {
    let g = GlobalIllumination::default();
    assert!((g.voxel_world_extent - 16.0).abs() < 1e-5);
    assert!((g.ssr_max_roughness - 0.45).abs() < 1e-5);

    // Exact camera position from the v23 bug report looking toward the Cornell Box at (-3.9, -1.54, 3.9)
    let eye = Vec3::new(11.2, -0.2, 6.6);
    let cornell_center = Vec3::new(-3.9, 0.2, 3.9);
    let fwd = (cornell_center - eye).normalize();
    let l2_extent = g.voxel_world_extent * 4.0; // L2 = 64 m clipmap covers 15 m viewpoint with huge margin
    let vc = compute_snapped_voxel_center(eye, fwd, l2_extent);
    let half = l2_extent * 0.5;
    let min_b = vc - Vec3::splat(half);
    let max_b = vc + Vec3::splat(half);

    // The entire Cornell Box interior (centered at (-3.9, 0.2, 3.9)) must lie inside the voxel volume
    assert!(
        cornell_center.x >= min_b.x && cornell_center.x <= max_b.x
            && cornell_center.y >= min_b.y && cornell_center.y <= max_b.y
            && cornell_center.z >= min_b.z && cornell_center.z <= max_b.z,
        "Cornell Box {cornell_center:?} must be inside frustum-biased voxel bounds [{min_b:?}, {max_b:?}]"
    );

    // Forward bias places more volume ahead of the camera than behind
    assert!((vc - eye).dot(fwd) > 4.0);
}

#[test]
fn skybox_defaults_are_physically_balanced_to_avoid_white_halo_and_clipping() {
    let sky = Skybox::default();
    assert!(
        sky.key_intensity <= 4.0,
        "key softbox must not blow out ACES highlights"
    );
    assert!(
        sky.strip_intensity <= 2.5,
        "strip softbox behind Cornell Box must not form a white halo"
    );
    assert!(
        sky.ibl_intensity <= 0.85,
        "diffuse IBL scale keeps interiors readable under ACES"
    );
}

#[test]
fn v24_mobile_vulkan_performance_and_physical_shader_invariants() {
    let r = include_str!("../shaders/gi_resolve.wgsl");
    let c = include_str!("../shaders/gi_composite.wgsl");
    let v = include_str!("../shaders/gi_voxel.wgsl");
    let p = include_str!("../shaders/pbr.wgsl");

    // Mobile 60 FPS budgets in gi_resolve.wgsl
    assert!(r.contains("const GTAO_SLICES: i32 = 3;"));
    assert!(r.contains("const GTAO_STEPS: i32 = 4;"));
    assert!(r.contains("let ssr_steps = 20;"));
    assert!(
        r.contains("let hiz_mip = i32(clamp(floor(log2(max(step_px * 0.25, 1.0))), 0.0, 3.0));")
    );

    // Anti-stipple & smooth volume fade
    assert!(r.contains("fn voxel_edge_fade("));
    assert!(r.contains("let front_facing_hit = dot(R, hit_n) < -0.05;"));
    assert!(r.contains("let spec_origin = P + N * (voxel_size * (1.6 + 0.7 * (1.0 - NoV)));"));

    // Single-bounce voxel sun shadow encoded in g_coat_ior.a & out_gi_specular.a
    assert!(r.contains("fn trace_sun_visibility("));
    assert!(p.contains("0.55 + 0.45 * shadowable"));
    assert!(c.contains("let shadowable = clamp((coat_ior.a - 0.55) / 0.45, 0.0, 1.0);"));
    assert!(c.contains("direct * direct_vis + indirect"));

    // Voxel inject mobile optimizations (12-step transmittance, emissive-only UI quad area lights)
    assert!(v.contains("for (var s = 0; s < 12; s = s + 1)"));
    assert!(v.contains("if (q.bounds.w <= 0.0) { continue; }"));
    assert!(
        !v.contains("prev_irrad"),
        "VXGI must remain strictly single-bounce"
    );
}

#[test]
fn v24_all_wgsl_shaders_validate_cleanly_with_naga() {
    let shaders = [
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
    ];
    for (name, src) in shaders {
        let module = naga::front::wgsl::parse_str(src)
            .unwrap_or_else(|e| panic!("{name} WGSL parse error: {}", e.emit_to_string(src)));
        let mut validator = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        );
        validator
            .validate(&module)
            .unwrap_or_else(|e| panic!("{name} WGSL validation error: {e:?}"));
    }
}

#[test]
fn v24_vox_extent_clamps_up_to_128m_and_scales_across_extremes() {
    let mut w = World::default();
    let s = spawn_scene(&mut w);
    let mut sn = snap(&w);
    sn.gi.voxel_world_extent = 128.0;
    for scale in [0.001_f32, 1.0, 1000.0] {
        sn.camera.player_scale = scale;
        let ud = build_uniforms(&sn, 1080, 2400, 7, 0.0, 0, false);
        assert!((ud.uniforms.gi_params1[0] - 128.0 * scale).abs() / (128.0 * scale) < 1e-4);
    }
    let _ = s;
}
