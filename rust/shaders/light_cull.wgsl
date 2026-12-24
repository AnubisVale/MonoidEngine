// v27 2.5D Tiled Forward+ Compute Light Culling Pass.
// 16x16 screen-space tiles reading Hi-Z depth, building a 32-bit per-tile depth bitmask over
// [min_z, max_z] to eliminate foreground/background depth-discontinuity false positives, and
// writing a fixed 128-light bitmask (array<u32, 4>) per tile with zero global atomics or overflow.
struct Uniforms {
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    view_mat: mat4x4<f32>,
    proj_mat: mat4x4<f32>,
    cam_pos: vec4<f32>,
    cam_fwd: vec4<f32>,
    cam_params: vec4<f32>,     // x = exposure, y = tan(fov_y / 2), z = near, w = output_is_srgb
    screen_params: vec4<f32>,  // x = full_w, y = full_h, z = half_w, w = half_h
    light_count: vec4<f32>,    // x = n_lights (0..4), y = hiz_mips, z = far, w = frame_idx
    lights_dir: array<vec4<f32>, 4>,
    lights_col: array<vec4<f32>, 4>,
    sky_zenith: vec4<f32>,
    sky_horizon: vec4<f32>,
    sky_ground: vec4<f32>,
    sky_nadir: vec4<f32>,
    sky_horizon_band: vec4<f32>,
    sky_top: vec4<f32>,
    sky_key: vec4<f32>,
    sky_rim: vec4<f32>,
    sky_strip: vec4<f32>,
    sky_floor: vec4<f32>,
    sky_params: vec4<f32>,
    gi_params0: vec4<f32>,
    gi_params1: vec4<f32>,
    gi_params2: vec4<f32>,
    gi_params3: vec4<f32>,
    gi_params4: vec4<f32>,
    gi_params5: vec4<f32>,     // x = contact_shadow_strength, y = contact_shadow_length (scaled), z = contact_shadow_thickness (scaled), w = unused
    clipmap_centers: array<vec4<f32>, 4>, // per-level (xyz = snapped world center, w = world extent)
    tile_params: vec4<f32>,    // x = tiles_x, y = tiles_y, z = local_light_count, w = tile_size (16)
};

struct LocalLightGpu {
    pos_range: vec4<f32>,   // xyz = world position, w = range (meters)
    color_int: vec4<f32>,   // rgb = linear color, w = intensity
    dir_inner: vec4<f32>,   // xyz = spot forward dir, w = cos(inner_cone)
    spot_outer: vec4<f32>,  // x = is_spot (0 or 1), y = cos(outer_cone), zw = reserved
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var t_hiz: texture_2d<f32>;
@group(0) @binding(2) var<storage, read> local_lights: array<LocalLightGpu>;
@group(0) @binding(3) var<storage, read_write> tile_masks: array<u32>;

var<workgroup> wg_min_z: atomic<u32>;
var<workgroup> wg_max_z: atomic<u32>;
var<workgroup> wg_depth_mask: atomic<u32>;
var<workgroup> wg_light_mask: array<atomic<u32>, 4>;

fn linearize_depth(d: f32) -> f32 {
    let n = max(u.cam_params.z, 1e-5);
    let f = max(u.light_count.z, n * 2.0);
    return (n * f) / max(f - d * (f - n), 1e-5);
}

fn depth_slice_bit(lin_z: f32, min_z: f32, max_z: f32) -> u32 {
    let span = max(max_z - min_z, 1e-4);
    let t = clamp((lin_z - min_z) / span, 0.0, 1.0);
    return min(u32(floor(t * 32.0)), 31u);
}

fn depth_range_bitmask(z_near: f32, z_far: f32, min_z: f32, max_z: f32) -> u32 {
    if (z_far < min_z || z_near > max_z) {
        return 0u;
    }
    let b0 = depth_slice_bit(max(z_near, min_z), min_z, max_z);
    let b1 = depth_slice_bit(min(z_far, max_z), min_z, max_z);
    let lo = min(b0, b1);
    let hi = max(b0, b1);
    let cnt = hi - lo + 1u;
    let ones = select((1u << cnt) - 1u, 0xFFFFFFFFu, cnt >= 32u);
    return ones << lo;
}

fn norm_plane_xyz(p: vec4<f32>) -> vec3<f32> {
    let n = p.xyz;
    return n / max(length(n), 1e-6);
}

@compute @workgroup_size(16, 16, 1)
fn cs_light_cull(
    @builtin(workgroup_id) wg_id: vec3<u32>,
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(local_invocation_index) local_idx: u32,
) {
    if (local_idx == 0u) {
        atomicStore(&wg_min_z, 0x7F7FFFFFu);
        atomicStore(&wg_max_z, 0u);
        atomicStore(&wg_depth_mask, 0u);
    }
    if (local_idx < 4u) {
        atomicStore(&wg_light_mask[local_idx], 0u);
    }
    workgroupBarrier();

    let full_w = u32(max(u.screen_params.x + 0.5, 1.0));
    let full_h = u32(max(u.screen_params.y + 0.5, 1.0));
    let tiles_x = u32(max(u.tile_params.x + 0.5, 1.0));
    let tiles_y = u32(max(u.tile_params.y + 0.5, 1.0));
    let tile_valid = wg_id.x < tiles_x && wg_id.y < tiles_y;

    let px = wg_id.xy * 16u + lid.xy;
    var has_depth = false;
    var lin_z = 0.0;

    // Seed conservative tile min depth from Hi-Z mip 4 (16x16 footprint) on thread 0
    if (local_idx == 0u && tile_valid) {
        let max_mip = max(i32(u.light_count.y + 0.5) - 1, 0);
        let hiz_mip = min(4, max_mip);
        let mip_dims = vec2<i32>(textureDimensions(t_hiz, hiz_mip));
        let hiz_coord = clamp(vec2<i32>(wg_id.xy), vec2<i32>(0), mip_dims - vec2<i32>(1));
        let coarse_d = textureLoad(t_hiz, hiz_coord, hiz_mip).r;
        if (coarse_d < 0.99999) {
            atomicMin(&wg_min_z, bitcast<u32>(linearize_depth(coarse_d)));
        }
    }

    if (tile_valid && px.x < full_w && px.y < full_h) {
        let d = textureLoad(t_hiz, vec2<i32>(px), 0).r;
        if (d < 0.99999) {
            lin_z = linearize_depth(d);
            has_depth = true;
            let z_bits = bitcast<u32>(lin_z);
            atomicMin(&wg_min_z, z_bits);
            atomicMax(&wg_max_z, z_bits);
        }
    }
    workgroupBarrier();

    let min_z = bitcast<f32>(atomicLoad(&wg_min_z));
    let max_z = bitcast<f32>(atomicLoad(&wg_max_z));
    if (has_depth && max_z >= min_z) {
        let bit = depth_slice_bit(lin_z, min_z, max_z);
        atomicOr(&wg_depth_mask, 1u << bit);
    }
    workgroupBarrier();

    let tile_depth_mask = atomicLoad(&wg_depth_mask);
    let n_local = min(u32(max(u.tile_params.z + 0.5, 0.0)), 128u);

    if (tile_valid && tile_depth_mask != 0u && local_idx < n_local) {
        let l = local_lights[local_idx];
        let radius = l.pos_range.w;
        if (radius > 0.0 && l.color_int.w > 0.0) {
            let pos_v = (u.view_mat * vec4<f32>(l.pos_range.xyz, 1.0)).xyz;
            let lz = -pos_v.z;
            let lmask = depth_range_bitmask(lz - radius, lz + radius, min_z, max_z);
            if ((lmask & tile_depth_mask) != 0u) {
                let fw = f32(full_w);
                let fh = f32(full_h);
                let x0 = (f32(wg_id.x * 16u) / fw) * 2.0 - 1.0;
                let x1 = (f32(min((wg_id.x + 1u) * 16u, full_w)) / fw) * 2.0 - 1.0;
                let y1 = 1.0 - (f32(wg_id.y * 16u) / fh) * 2.0;
                let y0 = 1.0 - (f32(min((wg_id.y + 1u) * 16u, full_h)) / fh) * 2.0;

                let r0 = vec4<f32>(u.proj_mat[0][0], u.proj_mat[1][0], u.proj_mat[2][0], u.proj_mat[3][0]);
                let r1 = vec4<f32>(u.proj_mat[0][1], u.proj_mat[1][1], u.proj_mat[2][1], u.proj_mat[3][1]);
                let r3 = vec4<f32>(u.proj_mat[0][3], u.proj_mat[1][3], u.proj_mat[2][3], u.proj_mat[3][3]);

                let p_left   = norm_plane_xyz(r0 - r3 * x0);
                let p_right  = norm_plane_xyz(r3 * x1 - r0);
                let p_bottom = norm_plane_xyz(r1 - r3 * y0);
                let p_top    = norm_plane_xyz(r3 * y1 - r1);

                let inside = dot(p_left, pos_v)   >= -radius
                          && dot(p_right, pos_v)  >= -radius
                          && dot(p_bottom, pos_v) >= -radius
                          && dot(p_top, pos_v)    >= -radius;
                if (inside) {
                    atomicOr(&wg_light_mask[local_idx >> 5u], 1u << (local_idx & 31u));
                }
            }
        }
    }
    workgroupBarrier();

    if (tile_valid && local_idx < 4u) {
        let tile_idx = wg_id.y * tiles_x + wg_id.x;
        tile_masks[tile_idx * 4u + local_idx] = atomicLoad(&wg_light_mask[local_idx]);
    }
}
