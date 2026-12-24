//! v22: stronger VXGI (voxel shadows + hemisphere multi-bounce, occlusion-conservative cones),
//! feet-pivot camera rig, and 90-degree default vertical FOV.
use glam::{Quat, Vec3};
use pbrviz::ecs::*;
use pbrviz::engine::{fill_snapshot, spawn_scene, RenderSnapshot};
use pbrviz::renderer::build_uniforms;
use pbrviz::scene::*;
use pbrviz::scheduler::{BatchPool, Scheduler, TickContext};

fn snap(w: &World) -> RenderSnapshot {
    let mut s = RenderSnapshot::default();
    fill_snapshot(&mut s, w, 120.0, 1, 0);
    s
}

fn look(
    w: &mut World,
    pool: &BatchPool,
    sched: &Scheduler,
    ctx: &mut TickContext,
    yaw: f32,
    pitch: f32,
) {
    let d = w.inputs().dense_of(w.player).unwrap();
    w.inputs_mut().look_delta[d] = glam::Vec2::new(yaw, pitch);
    w.tick(1.0 / 60.0, pool, sched, ctx);
}

#[test]
fn default_camera_fov_is_90_degrees_vertical_and_inspector_editable() {
    assert_eq!(Camera::default().fov_y_deg, 90.0);
    let mut w = World::default();
    let s = spawn_scene(&mut w);
    assert_eq!(w.cameras().get(s.player).unwrap().fov_y_deg, 90.0);
    let sn = snap(&w);
    // Portrait phone aspect (w/h = 0.5): vertical FOV stays 90 deg.
    let ud = build_uniforms(&sn, 540, 1080, 1, 0.0, 0, false);
    assert!((ud.uniforms.cam_params[1] - (45.0f32).to_radians().tan()).abs() < 1e-5);
    assert!((ud.uniforms.proj_mat[1][1] - 1.0 / (45.0f32).to_radians().tan()).abs() < 1e-4);
    // Inspector reflection exposes fov_deg and eye_h.
    let schema = w
        .registry
        .get(w.builtins.camera)
        .expect("camera store")
        .field_schema();
    assert!(schema.iter().any(|f| f.name == "fov_deg"));
    assert!(schema.iter().any(|f| f.name == "eye_h"));
}

#[test]
fn camera_rotates_about_feet_axis_without_horizontal_swing() {
    let mut w = World::default();
    spawn_scene(&mut w);
    let mut pool = BatchPool::new();
    let sched = Scheduler::engine_default();
    let mut ctx = TickContext::new(pool.num_workers());
    for _ in 0..30 {
        w.tick(1.0 / 60.0, &pool, &sched, &mut ctx);
    }
    let base = snap(&w).camera.pos;
    let td = w.transforms().dense_of(w.player).unwrap();
    let body: Vec3 = w.transforms().pos[td].into();
    let feet = body - Vec3::Y * DEFAULT_EYE_HEIGHT;
    assert!(
        (base - body).length() < 1e-5,
        "default eye height keeps the eye at the body anchor"
    );
    assert!((base.x - feet.x).abs() < 1e-6 && (base.z - feet.z).abs() < 1e-6);

    for (yaw, pitch) in [
        (0.7, 0.0),
        (-1.9, 0.0),
        (0.3, 1.2),
        (2.2, -1.3),
        (-0.4, 0.9),
    ] {
        look(&mut w, &pool, &sched, &mut ctx, yaw, pitch);
        let c = snap(&w).camera;
        assert!(
            (c.pos.x - feet.x).abs() < 1e-5,
            "yaw/pitch must not swing the camera in x"
        );
        assert!(
            (c.pos.z - feet.z).abs() < 1e-5,
            "yaw/pitch must not swing the camera in z"
        );
        assert!((c.pos.y - (feet.y + DEFAULT_EYE_HEIGHT)).abs() < 1e-5);
        let fwd = c.rot * Vec3::NEG_Z;
        let horiz = Vec3::new(fwd.x, 0.0, fwd.z).normalize();
        let _ = horiz;
    }
    pool.shutdown();
}

#[test]
fn feet_pivot_helper_ignores_look_rotation_and_respects_eye_height() {
    let body = Vec3::new(1.0, 0.0, 4.4);
    let rots = [
        Quat::IDENTITY,
        Quat::from_euler(glam::EulerRot::YXZ, 1.3, 1.2, 0.0),
        Quat::from_euler(glam::EulerRot::YXZ, -2.0, -1.4, 0.0),
    ];
    for r in rots {
        let eye = camera_eye_from_feet_pivot(body, r, DEFAULT_EYE_HEIGHT);
        assert!((eye - body).length() < 1e-6);
        let high = camera_eye_from_feet_pivot(body, r, 1.6);
        assert!((high - (body + Vec3::Y * 0.3)).length() < 1e-6);
        // Rotating the old eye-height arm by pitch would move the eye horizontally; verify it does not.
        let swung = body - Vec3::Y * DEFAULT_EYE_HEIGHT + r * Vec3::Y * DEFAULT_EYE_HEIGHT;
        if (r * Vec3::Y).x.abs() + (r * Vec3::Y).z.abs() > 1e-3 {
            assert!((swung.x - eye.x).abs() + (swung.z - eye.z).abs() > 1e-3);
        }
    }
    assert!((camera_eye_from_feet_pivot(body, Quat::IDENTITY, f32::NAN) - body).length() < 1e-6);
}

#[test]
fn eye_height_is_ecs_editable_and_moves_eye_vertically_only() {
    let mut w = World::default();
    let s = spawn_scene(&mut w);
    let d = w.cameras().dense_of(s.player).unwrap();
    w.cameras_mut().eye_height[d] = 1.6;
    let c = snap(&w).camera;
    let td = w.transforms().dense_of(w.player).unwrap();
    let body: Vec3 = w.transforms().pos[td].into();
    assert!((c.pos - (body + Vec3::Y * 0.3)).length() < 1e-5);
    assert_eq!(c.camera.eye_height, 1.6);
}

#[test]
fn vxgi_is_strictly_single_bounce_with_direct_emissive_injection_and_shadowed_sun() {
    let v = include_str!("../shaders/gi_voxel.wgsl");
    assert!(
        !v.contains("prev_irrad"),
        "no temporal multi-bounce radiance feedback"
    );
    assert!(
        !v.contains("gather_prev_irradiance"),
        "no multi-bounce hemisphere feedback"
    );
    assert!(
        v.contains("fn voxel_transmittance("),
        "voxel-space visibility for sun and emissive"
    );
    assert!(
        v.contains("fn mesh_world_center("),
        "emissive mesh centers reconstructed for single bounce"
    );
    assert!(
        v.contains("(bounce_albedo / PI) * e_sum * emit_gain"),
        "single bounce converts irradiance with one 1/PI"
    );
    let g = GlobalIllumination::default();
    assert_eq!(g.voxel_bounce_strength, 2.0);
    assert_eq!(g.voxel_diffuse_intensity, 2.5);
    assert_eq!(g.voxel_specular_intensity, 2.5);
}

#[test]
fn vxgi_resolve_uses_consistent_radiance_units_and_no_double_ao() {
    let r = include_str!("../shaders/gi_resolve.wgsl");
    assert!(
        r.contains("let sky_fallback = studio_env(cd, 1.0) * ibl_scale;"),
        "sky fallback in radiance units"
    );
    assert!(
        r.contains("let far_diff = diff_vox + diff_sky * mb_ao;"),
        "AO not applied twice to voxel bounce"
    );
    assert!(r.contains("var occ = 0.0;"));
    assert!(r.contains("let a_occ = max(a_corr, a_raw * 0.92);"));
    assert!(r.contains("return vec4<f32>(acc, occ);"));
    assert!(r.contains("spec_hit = trace_voxel_cone(spec_origin, R, spec_tan_half, 18,"));
    assert!(r.contains("diff_tan_half, 10,"));
    // Composite applies albedo exactly once to the diffuse GI (albedo/PI * PI * L_avg).
    let c = include_str!("../shaders/gi_composite.wgsl");
    assert!(c.contains("gi_diff * albedo * kD"));
    assert!(!c.contains("gi_diff * albedo / PI"));
}
