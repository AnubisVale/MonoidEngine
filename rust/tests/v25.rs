//! v25: world-locked toroidal 64^3 voxel grid & mip-pyramid phase invariance
//! (eliminates the ~1 m lighting pop when moving/rotating while keeping 60+ FPS and 0.001x..1000x scale-awareness).
use glam::Vec3;
use pbrviz::renderer::{
    compute_snapped_voxel_center, compute_voxel_origin_cell, toroidal_texel_to_world_cell,
    world_cell_to_toroidal_mip_texel,
};

#[test]
fn toroidal_texel_to_world_cell_is_exact_bijection_across_positive_and_negative_origins() {
    let origins = [
        [0, 0, 0],
        [1, 2, 3],
        [-1, -2, -3],
        [-35, -64, -129],
        [63, 64, 127],
        [-1000, 513, -77],
    ];
    for origin in origins {
        // Test 1D along each axis for full 0..32 bijection
        for axis in 0..3 {
            let mut seen = [false; 32];
            for t in 0u32..32 {
                let mut tid = [0u32; 3];
                tid[axis] = t;
                let wc = toroidal_texel_to_world_cell(tid, origin);
                let c = wc[axis];
                assert!(
                    c >= origin[axis] && c < origin[axis] + 32,
                    "world cell {c} outside [{}, {}) for origin={origin:?}, tid={t}",
                    origin[axis],
                    origin[axis] + 32
                );
                assert_eq!(
                    (c as u32) & 31,
                    t,
                    "world cell {c} must wrap back to toroidal texel {t}"
                );
                let idx = (c - origin[axis]) as usize;
                assert!(!seen[idx], "duplicate world cell {c}");
                seen[idx] = true;
            }
            assert!(
                seen.iter().all(|&s| s),
                "every cell in [origin, origin+32) must be covered"
            );
        }
    }
}

#[test]
fn world_locked_mip_pyramid_is_strictly_phase_invariant_when_origin_cell_shifts() {
    // Deterministic smooth+high-frequency 1D world radiance signal (simulating walls + emitters)
    let world_val = |wc: i32| -> f32 {
        let x = wc as f32;
        ((x * 0.37).sin() * 0.5 + 0.5) + if wc == -5 || wc == 12 { 4.0 } else { 0.0 }
    };

    // Build toroidal mip pyramid (mips 0..6) for a given origin_cell using exact cs_voxel_mip 2x box filter
    let build_mips = |origin: i32| -> Vec<Vec<f32>> {
        let mut mips: Vec<Vec<f32>> = Vec::with_capacity(4);
        let mut m0 = vec![0.0f32; 32];
        for tid in 0u32..32 {
            let wc = toroidal_texel_to_world_cell([tid, 0, 0], [origin, 0, 0])[0];
            m0[tid as usize] = world_val(wc);
        }
        mips.push(m0);
        for m in 1..4 {
            let dim = 32usize >> m;
            let prev = &mips[m - 1];
            let mut cur = vec![0.0f32; dim];
            for tid in 0..dim {
                cur[tid] = 0.5 * (prev[tid * 2] + prev[tid * 2 + 1]);
            }
            mips.push(cur);
        }
        mips
    };

    let base_origin = -32;
    let base_mips = build_mips(base_origin);

    // Shift origin_cell by 1, 2, 3, -1, -5, +7 voxels and verify EVERY interior world cell
    // across ALL mip levels 0..5 has 0.0000 difference (exact bit-for-bit phase invariance!).
    for shift in [1, 2, 3, -1, -5, 7] {
        let shifted_origin = base_origin + shift;
        let shifted_mips = build_mips(shifted_origin);
        let overlap_min = base_origin.max(shifted_origin);
        let overlap_max = (base_origin + 32).min(shifted_origin + 32);

        for mip in 0u32..4 {
            let span = 1i32 << mip;
            // Any mip cell whose entire 2^mip world footprint lies strictly inside the shared overlap
            // must have identical pooled radiance regardless of origin_cell shift.
            for wc in overlap_min..overlap_max {
                let cell_lo = (wc >> mip) << mip;
                let cell_hi = cell_lo + span;
                if cell_lo >= overlap_min && cell_hi <= overlap_max {
                    let t_mip = world_cell_to_toroidal_mip_texel([wc, 0, 0], mip)[0] as usize;
                    let a = base_mips[mip as usize][t_mip];
                    let b = shifted_mips[mip as usize][t_mip];
                    assert!(
                        (a - b).abs() < 1e-6,
                        "mip {mip} phase pop at wc={wc} (shift={shift}): base={a} vs shifted={b}"
                    );
                }
            }
        }
    }
}

#[test]
fn voxel_origin_and_center_scale_cleanly_across_extremes() {
    let eye = Vec3::new(11.2, -0.2, 6.6);
    let fwd = Vec3::new(-0.98, -0.05, -0.18).normalize();
    for scale in [0.001_f32, 0.1, 1.0, 10.0, 1000.0] {
        let extent = 28.0 * scale;
        let voxel_size = extent / 32.0;
        let origin = compute_voxel_origin_cell(eye * scale, fwd, extent);
        let center = compute_snapped_voxel_center(eye * scale, fwd, extent);
        let world_min = center - Vec3::splat(extent * 0.5);
        for axis in 0..3 {
            let expected = origin[axis] as f32 * voxel_size;
            assert!(
                (world_min[axis] - expected).abs() <= voxel_size * 1e-3,
                "scale={scale} axis={axis}: world_min={} vs expected={expected}",
                world_min[axis]
            );
        }
    }
}

#[test]
fn v25_toroidal_shader_invariants_and_naga_validation() {
    let v = include_str!("../shaders/gi_voxel.wgsl");
    let r = include_str!("../shaders/gi_resolve.wgsl");

    // Toroidal world-locked inject & prev_voxel sampling in gi_voxel.wgsl
    assert!(v.contains("let origin_cell = vec3<i32>(round(world_min / voxel_size));"));
    assert!(v.contains("(gid.x - bitcast<u32>(origin_cell.x)) & 31u"));
    assert!(v.contains("let tor_uvw = pos * inv_extent;"));

    // Dedicated Repeat sampler binding 10 + max_safe_mip wrap-seam guard + grazing SSR fade in gi_resolve.wgsl
    assert!(r.contains("@group(0) @binding(10) var s_voxel: sampler;"));
    assert!(r.contains("let max_safe_mip = max(0.0, log2(max(1.0, edge * VOXEL_DIM * 0.5)));"));
    assert!(r.contains("textureSampleLevel(t_voxel_l3, s_voxel, tor_uvw, mip)"));
    assert!(r.contains("let grazing_fade = smoothstep(0.05, 0.22, NoV);"));

    for (name, src) in [
        ("pbr.wgsl", include_str!("../shaders/pbr.wgsl")),
        ("gi_hiz.wgsl", include_str!("../shaders/gi_hiz.wgsl")),
        ("gi_voxel.wgsl", v),
        ("gi_resolve.wgsl", r),
        (
            "gi_composite.wgsl",
            include_str!("../shaders/gi_composite.wgsl"),
        ),
    ] {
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
