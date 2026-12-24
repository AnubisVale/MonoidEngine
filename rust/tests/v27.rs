//! v27: 4-level power-of-two toroidal VX clipmaps (16 m -> 32 m -> 64 m -> 128 m)
//! and 2.5D Tiled Forward+ with fixed 128-bit per-tile light bitmasks & physical LocalLight ECS.

use glam::{Mat4, Vec3};
use pbrviz::ecs::*;
use pbrviz::engine::{fill_snapshot, spawn_scene, RenderSnapshot};
use pbrviz::inspector::{apply_field_edit, inspect_entity, FieldId};
use pbrviz::render_graph::build_engine_frame_graph;
use pbrviz::renderer::{
    build_uniforms, clipmap_level_extent, clipmap_level_voxel_size, compute_snapped_voxel_center,
    compute_tile_dims, compute_voxel_origin_cell, cull_lights_25d_tile, depth_range_bitmask,
    depth_slice_bit, select_clipmap_level, tile_mask_buffer_len, ClipmapScheduler, TileCullInput,
    CLIPMAP_L3_MIPS, CLIPMAP_LEVELS, VOXEL_DIM,
};
use pbrviz::scene::*;
use pbrviz::scheduler::{BatchPool, Scheduler, TickContext};

fn close(a: f32, b: f32) -> bool {
    (a - b).abs() <= 1e-4 * b.abs().max(1.0)
}

fn fid(entity: Entity, component: ComponentId, field_idx: u8) -> FieldId {
    FieldId {
        entity,
        component,
        field_idx,
    }
}

#[test]
fn four_level_pot_clipmap_extents_voxel_sizes_and_scale_awareness() {
    assert_eq!(CLIPMAP_LEVELS, 4);
    assert_eq!(VOXEL_DIM, 32);
    assert_eq!(CLIPMAP_L3_MIPS, 4);

    let g = GlobalIllumination::default();
    assert!(close(g.voxel_world_extent, 16.0));
    assert!(g.clipmap_round_robin);

    // Exact 2x power-of-two doubling: 16 -> 32 -> 64 -> 128 m (0.5 -> 1.0 -> 2.0 -> 4.0 m voxels)
    let expected_ext = [16.0, 32.0, 64.0, 128.0];
    let expected_vs = [0.5, 1.0, 2.0, 4.0];
    for scale in [0.001_f32, 0.1, 1.0, 10.0, 1000.0] {
        let base = g.voxel_world_extent * scale;
        for lvl in 0..CLIPMAP_LEVELS {
            let ext = clipmap_level_extent(base, lvl);
            let vs = clipmap_level_voxel_size(base, lvl);
            assert!(close(ext, expected_ext[lvl] * scale));
            assert!(close(vs, expected_vs[lvl] * scale));

            // Snapped center must align strictly to integer multiples of this level's voxel size
            let eye = Vec3::new(1.37, -0.42, 3.91) * scale;
            let fwd = Vec3::new(0.4, -0.1, 0.91).normalize();
            let orig = compute_voxel_origin_cell(eye, fwd, ext);
            let center = compute_snapped_voxel_center(eye, fwd, ext);
            let expected_c = Vec3::new(
                (orig[0] as f32 + 16.0) * vs,
                (orig[1] as f32 + 16.0) * vs,
                (orig[2] as f32 + 16.0) * vs,
            );
            assert!((center - expected_c).length() <= vs * 1e-4);
        }
    }

    // Continuous level selection log2(cone_diameter / v0)
    assert!(close(select_clipmap_level(0.25, 0.5), 0.0));
    assert!(close(select_clipmap_level(0.5, 0.5), 0.0));
    assert!(close(select_clipmap_level(1.0, 0.5), 1.0));
    assert!(close(select_clipmap_level(2.0, 0.5), 2.0));
    assert!(close(select_clipmap_level(4.0, 0.5), 3.0));
    assert!(close(select_clipmap_level(16.0, 0.5), 3.0));
}

#[test]
fn clipmap_scheduler_round_robin_and_force_refresh_invariants() {
    let mut sched = ClipmapScheduler::default();
    assert!(!sched.is_initialized());
    let eye = Vec3::new(0.0, 1.5, 2.0);
    let fwd = Vec3::NEG_Z;

    // Frame 0 (startup): forces all 4 levels
    let f0 = sched.plan_frame(eye, fwd, 16.0, 1.0, true, false);
    assert_eq!(f0, [true, true, true, true]);
    assert!(sched.is_initialized());

    // Steady-state frames: L0 every frame + round-robin L1 -> L2 -> L3 -> L1
    let f1 = sched.plan_frame(eye + Vec3::new(0.2, 0.0, 0.0), fwd, 16.0, 1.0, true, false);
    let f2 = sched.plan_frame(eye + Vec3::new(0.4, 0.0, 0.0), fwd, 16.0, 1.0, true, false);
    let f3 = sched.plan_frame(eye + Vec3::new(0.6, 0.0, 0.0), fwd, 16.0, 1.0, true, false);
    let f4 = sched.plan_frame(eye + Vec3::new(0.8, 0.0, 0.0), fwd, 16.0, 1.0, true, false);
    assert_eq!(f1, [true, true, false, false]);
    assert_eq!(f2, [true, false, true, false]);
    assert_eq!(f3, [true, false, false, true]);
    assert_eq!(f4, [true, true, false, false]);

    // Non-updated levels retain exact previous centers/extents (no wrap-seam drift)
    let packed_before = sched.packed_centers();
    let f5 = sched.plan_frame(eye + Vec3::new(2.5, 0.0, 0.0), fwd, 16.0, 1.0, true, false);
    assert_eq!(f5, [true, false, true, false]);
    let packed_after = sched.packed_centers();
    assert_eq!(
        packed_after[1], packed_before[1],
        "L1 not updated -> keeps previous window"
    );
    assert_eq!(
        packed_after[3], packed_before[3],
        "L3 not updated -> keeps previous window"
    );

    // Large teleport (> 0.5 * L0 extent = 8 m) forces full 4-level refresh
    let f_tp = sched.plan_frame(eye + Vec3::new(20.0, 0.0, 0.0), fwd, 16.0, 1.0, true, false);
    assert_eq!(f_tp, [true, true, true, true]);

    // gi_scale jump (> 1.25x) forces full 4-level refresh
    let f_sc = sched.plan_frame(
        eye + Vec3::new(20.0, 0.0, 0.0),
        fwd,
        16.0 * 2.0,
        2.0,
        true,
        false,
    );
    assert_eq!(f_sc, [true, true, true, true]);

    // Disabling round-robin updates all 4 every frame
    let f_full = sched.plan_frame(
        eye + Vec3::new(20.1, 0.0, 0.0),
        fwd,
        32.0,
        2.0,
        false,
        false,
    );
    assert_eq!(f_full, [true, true, true, true]);

    // Explicit reset forces full 4-level refresh on next frame
    sched.reset();
    assert!(!sched.is_initialized());
    let f_rst = sched.plan_frame(eye + Vec3::new(20.1, 0.0, 0.0), fwd, 32.0, 2.0, true, false);
    assert_eq!(f_rst, [true, true, true, true]);
}

#[test]
fn local_light_ecs_reflection_inspector_and_snapshot_extraction() {
    let mut w = World::default();
    let s = spawn_scene(&mut w);
    let mut pool = BatchPool::new();
    let sched = Scheduler::engine_default();
    let mut ctx = TickContext::new(pool.num_workers());
    w.tick(1.0 / 60.0, &pool, &sched, &mut ctx);
    pool.shutdown();

    // Default scene spawns 4 physical local lights (parkour accents + showcase spotlight)
    assert_eq!(s.local_lights.len(), 4);
    assert_eq!(w.local_lights().len(), 4);
    assert_eq!(LOCAL_LIGHT_FIELDS.len(), 9);

    let ll_id = BuiltinIds::DEFAULT.local_light;
    let first = s.local_lights[0];
    let comps = inspect_entity(&w, first);
    let ll_comp = comps
        .iter()
        .find(|c| c.component == ll_id)
        .expect("LocalLight reflected in Inspector");
    assert_eq!(ll_comp.fields.len(), 9);
    assert_eq!(ll_comp.fields[0].name, "enabled");
    assert_eq!(ll_comp.fields[4].name, "intensity");
    assert_eq!(ll_comp.fields[5].name, "range");
    assert_eq!(ll_comp.fields[6].name, "is_spot");

    // Edit via generic reflection and verify clamping
    assert!(apply_field_edit(
        &mut w,
        fid(first, ll_id, 4),
        FieldValue::Float(999.0)
    ));
    assert!(close(w.local_lights().get(first).unwrap().intensity, 500.0));
    assert!(apply_field_edit(
        &mut w,
        fid(first, ll_id, 5),
        FieldValue::Float(0.01)
    ));
    assert!(close(w.local_lights().get(first).unwrap().range, 0.25));
    assert!(apply_field_edit(
        &mut w,
        fid(first, ll_id, 0),
        FieldValue::Int(0)
    ));
    assert!(!w.local_lights().get(first).unwrap().enabled);

    // Snapshot extraction skips disabled lights and packs enabled ones into LocalLightGpu
    let mut snap = RenderSnapshot::default();
    fill_snapshot(&mut snap, &w, 60.0, 1, 0);
    assert_eq!(snap.local_lights.len(), 3);

    // Uniforms pack tile_params and clipmap_centers cleanly
    let ud = build_uniforms(&snap, 1080, 2340, 7, 1.0, 1, true);
    let (tx, ty) = compute_tile_dims(1080, 2340);
    assert_eq!(tx, 68);
    assert_eq!(ty, 147);
    assert_eq!(tile_mask_buffer_len(1080, 2340), (68 * 147) * 4);
    assert!(close(ud.uniforms.tile_params[0], tx as f32));
    assert!(close(ud.uniforms.tile_params[1], ty as f32));
    assert!(close(ud.uniforms.tile_params[2], 3.0));
    assert!(close(ud.uniforms.tile_params[3], 16.0));
    for lvl in 0..CLIPMAP_LEVELS {
        assert!(close(
            ud.uniforms.clipmap_centers[lvl][3],
            16.0 * (1 << lvl) as f32
        ));
    }
}

#[test]
fn tiled_25d_culling_handles_depth_discontinuity_and_128_light_bitmask() {
    let view = Mat4::look_to_rh(Vec3::ZERO, Vec3::NEG_Z, Vec3::Y);
    let proj = Mat4::perspective_rh(90.0_f32.to_radians(), 16.0 / 9.0, 0.1, 100.0);
    let (fw, fh) = (1280u32, 720u32);
    // Center tile
    let (tx, ty) = (40u32, 22u32);

    // Tile has foreground at z = 2.0 m and background at z = 20.0 m (empty gap in between!)
    let min_z = 2.0;
    let max_z = 20.0;
    let tile_depth_mask = (1u32 << depth_slice_bit(2.0, min_z, max_z))
        | (1u32 << depth_slice_bit(20.0, min_z, max_z));
    assert_eq!(tile_depth_mask.count_ones(), 2);

    // Build 128 lights:
    // - Light 0: at foreground (0, 0, -2.2), range 1.5 -> MUST PASS
    // - Light 35 (word 1): inside the depth discontinuity gap (0, 0, -11.0), range 2.0 -> MUST BE REJECTED by 2.5D mask!
    // - Light 67 (word 2): at background (0, 0, -19.5), range 2.0 -> MUST PASS
    // - Light 99 (word 3): far off-screen to the right (50.0, 0, -2.0), range 2.0 -> MUST BE REJECTED by frustum planes!
    // - Light 127 (word 3, bit 31): at foreground (0, 0, -2.0), range 1.0 -> MUST PASS
    let mut lights = vec![LocalLightGpu::default(); MAX_LOCAL_LIGHTS];
    lights[0] = LocalLight {
        intensity: 10.0,
        range: 1.5,
        ..Default::default()
    }
    .to_gpu(Vec3::new(0.0, 0.0, -2.2), Vec3::NEG_Y);
    lights[35] = LocalLight {
        intensity: 10.0,
        range: 2.0,
        ..Default::default()
    }
    .to_gpu(Vec3::new(0.0, 0.0, -11.0), Vec3::NEG_Y);
    lights[67] = LocalLight {
        intensity: 10.0,
        range: 2.0,
        ..Default::default()
    }
    .to_gpu(Vec3::new(0.0, 0.0, -19.5), Vec3::NEG_Y);
    lights[99] = LocalLight {
        intensity: 10.0,
        range: 2.0,
        ..Default::default()
    }
    .to_gpu(Vec3::new(50.0, 0.0, -2.0), Vec3::NEG_Y);
    lights[127] = LocalLight {
        intensity: 10.0,
        range: 1.0,
        ..Default::default()
    }
    .to_gpu(Vec3::new(0.0, 0.0, -2.0), Vec3::NEG_Y);

    let masks = cull_lights_25d_tile(
        &lights,
        &TileCullInput {
            view_mat: view,
            proj_mat: proj,
            tile_x: tx,
            tile_y: ty,
            full_w: fw,
            full_h: fh,
            min_z,
            max_z,
            tile_depth_mask,
        },
    );
    assert_ne!(masks[0] & (1u32 << 0), 0, "light 0 (foreground) must pass");
    assert_eq!(
        masks[1] & (1u32 << (35 - 32)),
        0,
        "light 35 (in 2.5D depth gap) must be culled"
    );
    assert_ne!(
        masks[2] & (1u32 << (67 - 64)),
        0,
        "light 67 (background) must pass"
    );
    assert_eq!(
        masks[3] & (1u32 << (99 - 96)),
        0,
        "light 99 (off-screen) must be culled"
    );
    assert_ne!(
        masks[3] & (1u32 << (127 - 96)),
        0,
        "light 127 (word 3 bit 31) must pass"
    );

    // Empty overlap returns 0
    assert_eq!(depth_range_bitmask(25.0, 30.0, 2.0, 20.0), 0);
}

#[test]
fn all_six_wgsl_shaders_validate_and_v27_invariants_hold() {
    let shaders = [
        ("pbr.wgsl", include_str!("../shaders/pbr.wgsl")),
        (
            "light_cull.wgsl",
            include_str!("../shaders/light_cull.wgsl"),
        ),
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
    let mut total_entries = 0usize;
    for &(name, src) in &shaders {
        let m = naga::front::wgsl::parse_str(src)
            .unwrap_or_else(|e| panic!("{name} parse failed: {}", e.emit_to_string(src)));
        let mut v = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        );
        v.validate(&m)
            .unwrap_or_else(|e| panic!("{name} validate failed: {e:?}"));
        total_entries += m.entry_points.len();
        if name != "gi_hiz.wgsl" {
            assert!(
                src.contains("clipmap_centers: array<vec4<f32>, 4>"),
                "{name} must declare clipmap_centers"
            );
            assert!(
                src.contains("tile_params: vec4<f32>"),
                "{name} must declare tile_params"
            );
        }
    }
    assert_eq!(total_entries, 16);

    // Verify 2.5D Forward+ & sun-only shadowable separation in pbr.wgsl
    let pbr = shaders[0].1;
    assert!(pbr.contains("fn vs_depth("));
    assert!(pbr.contains("countTrailingZeros(mask)"));
    assert!(pbr.contains("let sun_lum = dot(d_out.sun,"));
    assert!(pbr.contains("let unshadowed_lum = dot(d_out.unshadowed + mat.emissive.rgb,"));

    // Verify 4-level clipmap bindings & pop-free selection in gi_resolve.wgsl
    let res = shaders[4].1;
    assert!(res.contains("t_voxel_l0: texture_3d<f32>"));
    assert!(res.contains("t_voxel_l1: texture_3d<f32>"));
    assert!(res.contains("t_voxel_l2: texture_3d<f32>"));
    assert!(res.contains("t_voxel_l3: texture_3d<f32>"));
    assert!(res.contains("fn sample_clipmap("));

    // Verify RenderGraph DAG includes DepthPrepass -> HiZPyramid -> LightCull -> ForwardMrt
    let g_on = build_engine_frame_graph(1280, 720, true).expect("gi on");
    let names = g_on.pass_names();
    let pos = |n: &str| names.iter().position(|&x| x == n).unwrap();
    assert!(pos("DepthPrepass") < pos("HiZPyramidPass"));
    assert!(pos("HiZPyramidPass") < pos("LightCullPass"));
    assert!(pos("LightCullPass") < pos("ForwardMrtPass"));
    assert!(pos("VoxelInjectPass") < pos("VoxelMipmapPass"));
    assert!(pos("VoxelMipmapPass") < pos("GiResolvePass"));
}
