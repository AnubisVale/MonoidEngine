//! v28 regression tests: DepthPrepass index format parity, @invariant vertex
//! positions, Early-Z skybox ordering, 8x8 wave64 2.5D light culling, and
//! border-only dual-tap clipmap sampling.

use naga::valid::{Capabilities, ValidationFlags, Validator};

#[test]
fn depth_prepass_and_forward_mrt_share_uint32_mesh_draw_helper() {
    let core_src = include_str!("../src/renderer/core.rs");
    assert!(
        !core_src.contains("IndexFormat::Uint16"),
        "DepthPrepass/ForwardMrt must NEVER bind Uint16 for Uint32 procedural mesh index buffers"
    );
    assert!(
        core_src
            .contains("const MESH_INDEX_FORMAT: wgpu::IndexFormat = wgpu::IndexFormat::Uint32;"),
        "core.rs must define a single shared MESH_INDEX_FORMAT = Uint32 constant"
    );
    let helper_calls = core_src.matches("draw_mesh_batches(").count();
    assert!(
        helper_calls >= 2 && core_src.contains("fn draw_mesh_batches"),
        "core.rs must define draw_mesh_batches and call it from both DepthPrepass and ForwardMrt (found {helper_calls} occurrences)"
    );
}

#[test]
fn pbr_depth_prepass_and_forward_vertex_shaders_are_invariant_and_share_world_pos() {
    let pbr_wgsl = include_str!("../shaders/pbr.wgsl");
    assert!(
        pbr_wgsl.contains("fn compute_mesh_world_pos("),
        "pbr.wgsl must share compute_mesh_world_pos between vs_main and vs_depth"
    );
    let invariant_positions = pbr_wgsl.matches("@invariant @builtin(position)").count();
    assert!(
        invariant_positions >= 2,
        "both VsOut.clip and vs_depth must mark @builtin(position) as @invariant (found {invariant_positions})"
    );
    let helper_calls = pbr_wgsl.matches("compute_mesh_world_pos(").count();
    assert!(
        helper_calls >= 3,
        "compute_mesh_world_pos must be defined once and called in both vs_main and vs_depth"
    );
}

#[test]
fn skybox_uses_early_z_less_equal_and_draws_after_opaque_pbr() {
    let device_src = include_str!("../src/renderer/core/device.rs");
    let sky_idx = device_src
        .find("let sky_pipe =")
        .expect("sky pipeline in device.rs");
    let sky_block = &device_src[sky_idx..(sky_idx + 1200).min(device_src.len())];
    assert!(
        sky_block.contains("CompareFunction::LessEqual"),
        "sky_pipe must use CompareFunction::LessEqual so Early-Z skips opaque pixels"
    );
    assert!(
        !sky_block.contains("CompareFunction::Always"),
        "sky_pipe must not use CompareFunction::Always (causes 100% opaque overdraw)"
    );

    let core_src = include_str!("../src/renderer/core.rs");
    let fwd_idx = core_src
        .find("FramePassKey::ForwardMrt")
        .expect("ForwardMrt pass in core.rs");
    let fwd_block = &core_src[fwd_idx..(fwd_idx + 3500).min(core_src.len())];
    let pbr_pos = fwd_block
        .find("set_pipeline(&core.pbr_pipe)")
        .expect("pbr_pipe in ForwardMrt");
    let sky_pos = fwd_block
        .find("set_pipeline(&core.sky_pipe)")
        .expect("sky_pipe in ForwardMrt");
    assert!(
        pbr_pos < sky_pos,
        "ForwardMrt must draw opaque pbr_pipe before sky_pipe for Early-Z culling"
    );
}

#[test]
fn mobile_rdna3_light_cull_and_clipmap_optimizations_and_wgsl_validation() {
    let cull_wgsl = include_str!("../shaders/light_cull.wgsl");
    assert!(
        cull_wgsl.contains("@workgroup_size(8, 8, 1)"),
        "light_cull.wgsl must use 8x8 workgroup (1 RDNA3 wave64 per 16x16 tile)"
    );

    let resolve_wgsl = include_str!("../shaders/gi_resolve.wgsl");
    assert!(
        resolve_wgsl.contains("border_promote > 0.01"),
        "gi_resolve.wgsl sample_clipmap must only issue a 2nd 3D tap in the 15% border promotion zone"
    );

    let shaders = [
        ("pbr.wgsl", include_str!("../shaders/pbr.wgsl")),
        ("gi_voxel.wgsl", include_str!("../shaders/gi_voxel.wgsl")),
        ("gi_hiz.wgsl", include_str!("../shaders/gi_hiz.wgsl")),
        ("light_cull.wgsl", cull_wgsl),
        ("gi_resolve.wgsl", resolve_wgsl),
        (
            "gi_composite.wgsl",
            include_str!("../shaders/gi_composite.wgsl"),
        ),
    ];
    for (name, src) in shaders {
        let module = naga::front::wgsl::parse_str(src)
            .unwrap_or_else(|e| panic!("failed to parse {name}: {e}"));
        let mut validator = Validator::new(ValidationFlags::all(), Capabilities::all());
        validator
            .validate(&module)
            .unwrap_or_else(|e| panic!("failed to validate {name}: {e}"));
    }
}
