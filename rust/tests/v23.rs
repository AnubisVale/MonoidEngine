//! v23: physically based SSGI, SSR, VXGI, and VXR math fixes + full scale-awareness
//! across extreme player scales (0.001x to 1000x).
use glam::Vec3;
use pbrviz::ecs::*;
use pbrviz::engine::{fill_snapshot, spawn_scene, RenderSnapshot};
use pbrviz::inspector::*;
use pbrviz::renderer::{
    build_uniforms, compute_effective_gi_scale, compute_snapped_voxel_center, Uniforms,
};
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
    (a - b).abs() <= 1e-4 * a.abs().max(b.abs()).max(1.0)
}

#[test]
fn player_scale_from_transform_handles_normal_extreme_and_degenerate_inputs() {
    assert!(close(player_scale_from_transform(Vec3::ONE), 1.0));
    assert!(close(
        player_scale_from_transform(Vec3::splat(0.005)),
        0.005
    ));
    assert!(close(
        player_scale_from_transform(Vec3::splat(100.0)),
        100.0
    ));
    assert!(close(
        player_scale_from_transform(Vec3::new(2.0, 4.0, 6.0)),
        4.0
    ));
    assert!(close(player_scale_from_transform(Vec3::splat(-0.5)), 0.5));
    assert!(close(player_scale_from_transform(Vec3::splat(1e-6)), 1e-3));
    assert!(close(player_scale_from_transform(Vec3::splat(1e6)), 1e3));
    assert!(close(player_scale_from_transform(Vec3::ZERO), 1.0));
    assert!(close(
        player_scale_from_transform(Vec3::splat(f32::NAN)),
        1.0
    ));
}

#[test]
fn all_four_gi_paths_and_camera_near_far_scale_proportionally_across_extreme_scales() {
    let mut w = World::default();
    let s = spawn_scene(&mut w);
    let base_cam = w.cameras().get(s.player).unwrap();
    let base_gi = w.gi().get(s.gi).unwrap();
    let base_ratio = base_cam.far / base_cam.near;

    for &scale in &[0.005_f32, 0.01, 0.1, 1.0, 10.0, 100.0] {
        let td = w.transforms().dense_of(s.player).unwrap();
        w.transforms_mut().scale[td] = glam::Vec3A::splat(scale);
        let sn = snap(&w);
        assert!(
            close(sn.camera.player_scale, scale),
            "snapshot captured player_scale={scale}"
        );

        let ud = build_uniforms(&sn, 1080, 2400, 6, 0.0, 0, false);
        let u = ud.uniforms;

        // Effective gi_scale in gi_params4.z
        assert!(close(u.gi_params4[2], scale), "gi_params4.z == {scale}");
        // VXGI & VXR voxel volume extent scales with player scale
        assert!(close(u.gi_params1[0], base_gi.voxel_world_extent * scale));
        // GTAO contact radius scales with player scale
        assert!(close(u.gi_params1[2], base_gi.gtao_radius * scale));
        // SSR depth thickness scales with player scale
        assert!(close(u.gi_params2[2], base_gi.ssr_thickness * scale));
        // SSGI back-surface thickness scales with player scale
        assert!(close(u.gi_params4[1], base_gi.gtgi_thickness * scale));

        // Camera near/far scale proportionally while keeping depth ratio healthy
        let near = u.cam_params[2];
        let far = u.light_count[2];
        assert!(
            close(near, base_cam.near * scale),
            "near scaled at {scale}: got {near}"
        );
        assert!(
            close(far, base_cam.far * scale),
            "far scaled at {scale}: got {far}"
        );
        assert!(
            close(far / near, base_ratio),
            "far/near depth ratio preserved at {scale}"
        );
    }
}

#[test]
fn voxel_center_snaps_to_two_voxel_grid_and_contains_cornell_box_at_default_scale() {
    let mut w = World::default();
    let _s = spawn_scene(&mut w);
    let sn = snap(&w);
    let ud = build_uniforms(&sn, 1080, 2400, 6, 0.0, 0, false);
    let extent = ud.uniforms.gi_params1[0];
    let half = extent * 0.5;
    let vc = Vec3::new(
        ud.uniforms.gi_params3[1],
        ud.uniforms.gi_params3[2],
        ud.uniforms.gi_params3[3],
    );
    let voxel_size = extent / 64.0;

    // World-locked toroidal window center is an exact integer multiple of voxel_size
    for c in [vc.x, vc.y, vc.z] {
        let q = (c / voxel_size).round() * voxel_size;
        assert!(
            (c - q).abs() < 1e-4,
            "voxel_center {c} not aligned to voxel_size={voxel_size}"
        );
    }

    // Small camera movement within a voxel cell does not shift the active window
    let vc_a = compute_snapped_voxel_center(vc + Vec3::new(0.01, 0.02, 0.03), Vec3::ZERO, extent);
    assert!(
        (vc_a - vc).length() < 1e-5,
        "small movement within a cell must not shift window center"
    );

    // Cornell Box (x in [-5.9, -1.9], y in [-1.54, +2.06], z in [+1.9, +5.9]) is strictly inside at spawn
    let min_b = vc - Vec3::splat(half);
    let max_b = vc + Vec3::splat(half);
    assert!(
        min_b.x <= -5.9 && max_b.x >= -1.9,
        "Cornell X bounds inside voxel volume: [{}, {}]",
        min_b.x,
        max_b.x
    );
    assert!(
        min_b.y <= -1.54 && max_b.y >= 2.06,
        "Cornell Y bounds inside voxel volume: [{}, {}]",
        min_b.y,
        max_b.y
    );
    assert!(
        min_b.z <= 1.9 && max_b.z >= 5.9,
        "Cornell Z bounds inside voxel volume: [{}, {}]",
        min_b.z,
        max_b.z
    );
}

#[test]
fn scale_aware_toggle_and_gi_scale_exposed_in_inspector_with_clamps() {
    let mut w = World::default();
    let s = spawn_scene(&mut w);
    let gi_id = pbrviz::ecs::BuiltinIds::DEFAULT.global_illumination;

    let comps = inspect_entity(&w, s.gi);
    let gi_comp = comps
        .iter()
        .find(|c| c.component == gi_id)
        .expect("GI reflected");
    assert_eq!(gi_comp.fields.len(), GI_FIELDS.len());
    assert_eq!(gi_comp.fields[15].name, "scale_aware");
    assert_eq!(gi_comp.fields[16].name, "gi_scale");

    // Clamp gi_scale to [0.001, 1000.0]
    assert!(apply_field_edit(
        &mut w,
        fid(s.gi, gi_id, 16),
        FieldValue::Float(0.0)
    ));
    assert!(close(w.gi().get(s.gi).unwrap().gi_scale, 0.001));
    assert!(apply_field_edit(
        &mut w,
        fid(s.gi, gi_id, 16),
        FieldValue::Float(99999.0)
    ));
    assert!(close(w.gi().get(s.gi).unwrap().gi_scale, 1000.0));

    // When scale_aware is false, player_scale is ignored and manual gi_scale is used directly
    assert!(apply_field_edit(
        &mut w,
        fid(s.gi, gi_id, 15),
        FieldValue::Int(0)
    ));
    assert!(apply_field_edit(
        &mut w,
        fid(s.gi, gi_id, 16),
        FieldValue::Float(2.5)
    ));
    let g = w.gi().get(s.gi).unwrap();
    assert!(!g.scale_aware);
    assert!(close(compute_effective_gi_scale(50.0, &g), 2.5));

    // When scale_aware is true, player_scale * gi_scale is used
    assert!(apply_field_edit(
        &mut w,
        fid(s.gi, gi_id, 15),
        FieldValue::Int(1)
    ));
    let g2 = w.gi().get(s.gi).unwrap();
    assert!(close(compute_effective_gi_scale(4.0, &g2), 10.0));
}

#[test]
fn ssgi_ssr_vxgi_vxr_physical_invariants_and_uniform_alignment() {
    // Uniforms struct must stay 16-byte aligned for std140/WGSL
    assert_eq!(std::mem::size_of::<Uniforms>() % 16, 0);

    let r = include_str!("../shaders/gi_resolve.wgsl");
    let c = include_str!("../shaders/gi_composite.wgsl");
    let v = include_str!("../shaders/gi_voxel.wgsl");
    let p = include_str!("../shaders/pbr.wgsl");

    // SSGI physical fixes: exact HALF_PI normalization, soft front-face guard (no double-cosine n_emit_dot),
    // separate contact AO vs wider SSGI radius, and energy-conserving handoff to VXGI without mb_ao crushing SSGI.
    assert!(r.contains("let ssgi_rad = max(gtao_rad * 12.0, 5.0 * gi_scale);"));
    assert!(r.contains(
        "let w_sector = HALF_PI * sector_w * n_recv_dot * proj_n_len * front_emit * gi_falloff;"
    ));
    assert!(
        !r.contains("let n_emit_dot"),
        "no double-cosine solid-angle foreshortening in SSGI"
    );
    assert!(r.contains("var diff_irrad = ssgi_rad_avg * gtgi_int + far_diff * (1.0 - ssgi_mix);"));

    // SSR scale-aware bias/thickness/max_ray_dist + mobile-optimized single-tap hit with VXR handoff
    assert!(r.contains(
        "let pixel_world = max(2.0 * view_z * u.cam_params.y / max(u.screen_params.y, 1.0), 1e-6);"
    ));
    assert!(r.contains(
        "let normal_bias = max(pixel_world * 2.0, view_z * 0.004) * (1.0 + (1.0 - NoV));"
    ));
    assert!(r.contains("var max_ray_dist = max(12.0 * gi_scale, view_z * 2.5);"));

    // VXGI & VXR scale-aware extent floor & single-bounce preserved
    assert!(v.contains("let extent = max(u.gi_params1.x, 1e-3);"));
    assert!(!v.contains("prev_irrad"));

    // Consistent radiance units in irradiance(n) across all shaders (no 0.55 dimming bug)
    for (name, src) in [("gi_resolve", r), ("gi_composite", c), ("pbr", p)] {
        assert!(
            !src.contains("studio_env(n, 1.0) * 0.55"),
            "{name} must not dim irradiance by 0.55"
        );
    }

    // Scale-invariant bilateral upsample depth denominator in gi_composite
    assert!(c.contains("let inv_lin_z = 1.0 / max(lin_z, 1e-5);"));
}
