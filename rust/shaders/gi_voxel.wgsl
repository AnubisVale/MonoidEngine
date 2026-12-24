// v22 3D Radiance Voxel Volume (64^3 Rgba16Float): single-bounce compute voxelization.
// Direct sun/fill (voxel-shadowed) + direct emission from emissive meshes/quads onto surfaces
// (analytic single bounce, no temporal multi-bounce feedback) + emissive self-radiance, then mipmap.
struct Uniforms {
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    view_mat: mat4x4<f32>,
    proj_mat: mat4x4<f32>,
    cam_pos: vec4<f32>,        // xyz camera position, w = time (s)
    cam_fwd: vec4<f32>,        // xyz camera forward, w = aspect (w/h)
    cam_params: vec4<f32>,     // x = exposure, y = tan(fov_y / 2), z = near, w = output_is_srgb
    screen_params: vec4<f32>,  // x = full_w, y = full_h, z = half_w, w = half_h
    light_count: vec4<f32>,    // x = n_lights (0..4), y = hiz_mips, z = far, w = frame_idx
    lights_dir: array<vec4<f32>, 4>, // xyz direction TO light, w = intensity
    lights_col: array<vec4<f32>, 4>, // rgb linear color
    sky_zenith: vec4<f32>,     // rgb, w = skybox enabled
    sky_horizon: vec4<f32>,
    sky_ground: vec4<f32>,
    sky_nadir: vec4<f32>,
    sky_horizon_band: vec4<f32>,
    sky_top: vec4<f32>,        // rgb, w = intensity
    sky_key: vec4<f32>,        // rgb, w = intensity
    sky_rim: vec4<f32>,        // rgb, w = intensity
    sky_strip: vec4<f32>,      // rgb, w = intensity
    sky_floor: vec4<f32>,      // rgb, w = intensity
    sky_params: vec4<f32>,     // x = sky intensity, y = IBL intensity, z = floor darkening, w = key sharpness
    gi_params0: vec4<f32>,     // x = enabled, y = voxel_diffuse_intensity, z = voxel_specular_intensity, w = voxel_bounce_strength
    gi_params1: vec4<f32>,     // x = voxel_world_extent, y = gtao_intensity, z = gtao_radius, w = bent_normal_strength
    gi_params2: vec4<f32>,     // x = ssr_intensity, y = ssr_max_roughness, z = ssr_thickness, w = ssr_border_fade
    gi_params3: vec4<f32>,     // x = specular_occlusion_strength, yzw = voxel_center
    gi_params4: vec4<f32>,     // x = gtgi_intensity, y = gtgi_thickness (scaled), z = gi_scale, w = unused
    gi_params5: vec4<f32>,     // x = contact_shadow_strength, y = contact_shadow_length (scaled), z = contact_shadow_thickness (scaled), w = unused
    clipmap_centers: array<vec4<f32>, 4>, // per-level (xyz = snapped world center, w = world extent)
    tile_params: vec4<f32>,    // x = tiles_x, y = tiles_y, z = local_light_count, w = tile_size (16)
};

struct VoxelMesh {
    inv_model: mat4x4<f32>,
    model_rot: mat4x4<f32>,  // upper 3x3 normal transform, col3.x = world scale, col3.y = morph
    base_color: vec4<f32>,   // rgb linear albedo, w = metallic
    emissive: vec4<f32>,     // rgb HDR emission, w = roughness
};

struct VoxelQuad {
    inv_model: mat4x4<f32>,
    radiance: vec4<f32>,     // rgb premultiplied direct+emissive radiance, w = opacity
    bounds: vec4<f32>,       // xyz world center, w = bounding radius
};

struct VoxelCounts {
    mesh_count: u32,
    quad_count: u32,
    level: u32,
    pad1: u32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var<uniform> counts: VoxelCounts;
@group(0) @binding(2) var<storage, read> meshes: array<VoxelMesh>;
@group(0) @binding(3) var<storage, read> quads: array<VoxelQuad>;
@group(0) @binding(4) var t_prev_voxel: texture_3d<f32>;
@group(0) @binding(5) var s_linear: sampler;
@group(0) @binding(6) var out_voxel_mip0: texture_storage_3d<rgba16float, write>;

const VOXEL_DIM: f32 = 32.0;
const PI: f32 = 3.14159265359;

fn sd_box(p: vec3<f32>, b: vec3<f32>) -> f32 {
    let q = abs(p) - b;
    return length(max(q, vec3<f32>(0.0))) + min(max(q.x, max(q.y, q.z)), 0.0);
}

// Analytic SDF of the chamfered-cube <-> 8-face diamond morph mesh (unit cube [-0.5, 0.5]^3).
fn sd_morph_mesh(p: vec3<f32>, morph: f32) -> f32 {
    let d_box = sd_box(p, vec3<f32>(0.5));
    let ap = abs(p);
    let d_oct = (ap.x + ap.y + ap.z - 0.85) * 0.57735027;
    // Slight chamfer on the cube edges
    let d_chamfer = max(d_box, (ap.x + ap.y + ap.z - 1.32) * 0.57735027);
    return mix(d_chamfer, d_oct, clamp(morph, 0.0, 1.0));
}

fn sdf_normal(p: vec3<f32>, morph: f32) -> vec3<f32> {
    let e = 0.005;
    let dx = sd_morph_mesh(p + vec3<f32>(e, 0.0, 0.0), morph) - sd_morph_mesh(p - vec3<f32>(e, 0.0, 0.0), morph);
    let dy = sd_morph_mesh(p + vec3<f32>(0.0, e, 0.0), morph) - sd_morph_mesh(p - vec3<f32>(0.0, e, 0.0), morph);
    let dz = sd_morph_mesh(p + vec3<f32>(0.0, 0.0, e), morph) - sd_morph_mesh(p - vec3<f32>(0.0, 0.0, e), morph);
    let g = vec3<f32>(dx, dy, dz);
    let len = length(g);
    if (len < 1e-5) { return vec3<f32>(0.0, 1.0, 0.0); }
    return g / len;
}


fn mat3_inverse(m: mat3x3<f32>) -> mat3x3<f32> {
    let c0 = m[0]; let c1 = m[1]; let c2 = m[2];
    let r0 = cross(c1, c2);
    let r1 = cross(c2, c0);
    let r2 = cross(c0, c1);
    let det = dot(c0, r0);
    let inv_det = 1.0 / select(det, 1e-8, abs(det) < 1e-8);
    return transpose(mat3x3<f32>(r0, r1, r2)) * inv_det;
}

// World-space center of a voxelized mesh (inverse of the stored inverse model matrix).
fn mesh_world_center(m: VoxelMesh) -> vec3<f32> {
    let lin = mat3x3<f32>(m.inv_model[0].xyz, m.inv_model[1].xyz, m.inv_model[2].xyz);
    return -(mat3_inverse(lin) * m.inv_model[3].xyz);
}

// Opacity-only march through the previous frame's voxel occupancy (geometry is static
// frame to frame, radiance feedback is NOT used). Returns transmittance in [0, 1].
fn voxel_transmittance(origin: vec3<f32>, dir: vec3<f32>, max_t: f32, voxel_size: f32, extent: f32, center: vec3<f32>) -> f32 {
    var occ = 0.0;
    var t = voxel_size * 0.6;
    let inv_extent = 1.0 / extent;
    for (var s = 0; s < 12; s = s + 1) {
        if (t >= max_t || occ >= 0.96) { break; }
        let pos = origin + dir * t;
        let win_uvw = (pos - center) * inv_extent + vec3<f32>(0.5);
        if (any(win_uvw <= vec3<f32>(0.0)) || any(win_uvw >= vec3<f32>(1.0))) { break; }
        let edge = min(min(min(win_uvw.x, 1.0 - win_uvw.x), min(win_uvw.y, 1.0 - win_uvw.y)), min(win_uvw.z, 1.0 - win_uvw.z));
        let max_safe_mip = max(0.0, log2(max(1.0, edge * VOXEL_DIM * 0.5)));
        let mip = min(select(0.0, 0.5, s >= 4), max_safe_mip);
        // World-locked toroidal UVW (Repeat sampler) stays 100% aligned even when origin_cell slides.
        let tor_uvw = pos * inv_extent;
        let a = clamp(textureSampleLevel(t_prev_voxel, s_linear, tor_uvw, mip).a, 0.0, 1.0);
        // Thin voxelized shells (< 1 voxel) still block: opacity-conservative weight.
        occ = occ + (1.0 - occ) * min(1.0, a * 1.40);
        t = t + voxel_size * (0.95 + f32(s) * 0.14);
    }
    return clamp(1.0 - occ, 0.0, 1.0);
}

@compute @workgroup_size(4, 4, 4)
fn cs_voxel_inject(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= 64u || gid.y >= 64u || gid.z >= 64u) { return; }

    let extent = max(u.gi_params1.x, 1e-3);
    let voxel_size = extent / VOXEL_DIM;
    let center = u.gi_params3.yzw;
    // World-locked toroidal mapping: each texel gid writes the unique world cell wc in [origin_cell, origin_cell + 64)
    // with (wc & 63) == gid, keeping all mip levels (0..5) 100% phase-invariant as the camera moves.
    let world_min = center - vec3<f32>(extent * 0.5);
    let origin_cell = vec3<i32>(round(world_min / voxel_size));
    let off_x = (gid.x - bitcast<u32>(origin_cell.x)) & 31u;
    let off_y = (gid.y - bitcast<u32>(origin_cell.y)) & 31u;
    let off_z = (gid.z - bitcast<u32>(origin_cell.z)) & 31u;
    let wc = origin_cell + vec3<i32>(i32(off_x), i32(off_y), i32(off_z));
    let wp = (vec3<f32>(wc) + vec3<f32>(0.5)) * voxel_size;

    var acc_rad = vec3<f32>(0.0);
    var acc_alpha = 0.0;

    let n_lights = i32(u.light_count.x + 0.5);

    // 1. Inject dynamic renderable meshes (exact OBB + SDF for uniform morph cubes AND non-uniform slabs like Floor)
    for (var mi = 0u; mi < counts.mesh_count; mi = mi + 1u) {
        let m = meshes[mi];
        let lp = (m.inv_model * vec4<f32>(wp, 1.0)).xyz;
        let extents = vec3<f32>(max(m.model_rot[0].w, 1e-4), max(m.model_rot[1].w, 1e-4), max(m.model_rot[2].w, 1e-4));
        let half_ext = extents * 0.5;
        let sp = lp * extents; // oriented world-unit coordinates
        let shell = voxel_size * 0.90;
        // Fast exact world-unit OBB reject (works for 10x0.12x10 floor slabs and unit cubes alike)
        if (any(abs(sp) > half_ext + vec3<f32>(shell))) { continue; }

        let morph = m.model_rot[3].y;
        let is_uniform = morph >= 0.0 && abs(extents.x - extents.y) < 0.02 && abs(extents.x - extents.z) < 0.02;
        var d_world = 0.0;
        var n_local = vec3<f32>(0.0, 1.0, 0.0);
        if (is_uniform) {
            d_world = sd_morph_mesh(lp, morph) * extents.x;
            if (d_world > shell) { continue; }
            n_local = sdf_normal(lp, morph);
        } else {
            d_world = sd_box(sp, half_ext);
            if (d_world > shell) { continue; }
            let e = max(voxel_size * 0.02, 1e-5);
            let gx = sd_box(sp + vec3<f32>(e, 0.0, 0.0), half_ext) - sd_box(sp - vec3<f32>(e, 0.0, 0.0), half_ext);
            let gy = sd_box(sp + vec3<f32>(0.0, e, 0.0), half_ext) - sd_box(sp - vec3<f32>(0.0, e, 0.0), half_ext);
            let gz = sd_box(sp + vec3<f32>(0.0, 0.0, e), half_ext) - sd_box(sp - vec3<f32>(0.0, 0.0, e), half_ext);
            let g = vec3<f32>(gx, gy, gz);
            let gl = length(g);
            n_local = select(vec3<f32>(0.0, 1.0, 0.0), g / max(gl, 1e-5), gl > 1e-5);
        }

        let cov = clamp(1.0 - max(d_world, 0.0) / shell, 0.0, 1.0);
        let n_world = normalize((mat3x3<f32>(m.model_rot[0].xyz, m.model_rot[1].xyz, m.model_rot[2].xyz)) * n_local);

        let albedo = m.base_color.rgb;
        let metallic = clamp(m.base_color.w, 0.0, 1.0);
        // Diffuse + broad metallic reflection proxy for voxel bounce radiance
        let bounce_albedo = mix(albedo, albedo * 0.65, metallic);

        // Directional lights with voxel-space visibility: sunlight no longer passes through
        // ceilings/walls into enclosed boxes. L_o = albedo/PI * E, E = L_light * NoL * V.
        var direct = vec3<f32>(0.0);
        for (var k = 0; k < n_lights; k = k + 1) {
            let Lk = normalize(u.lights_dir[k].xyz);
            let NoL = max(dot(n_world, Lk), 0.0);
            if (NoL > 0.0) {
                var vis = 1.0;
                if (u.lights_dir[k].w >= 0.5) {
                    let so = wp + n_world * (voxel_size * 1.5) + Lk * (voxel_size * 0.5);
                    vis = voxel_transmittance(so, Lk, extent, voxel_size, extent, center);
                }
                direct = direct + (bounce_albedo / PI) * u.lights_col[k].rgb * u.lights_dir[k].w * NoL * vis;
            }
        }

        // Single bounce from emissive meshes (e.g. the Cornell ceiling panel) directly onto this
        // surface: two-sided Lambertian area emitter approximated by its largest face,
        // E = L_e * A * |cos_e| * cos_r / d^2, L_o = albedo/PI * E. Scaled by the ECS
        // voxel_bounce_strength gain (single-bounce emissive gain). No temporal feedback.
        var bounce = vec3<f32>(0.0);
        let emit_gain = max(u.gi_params0.w, 0.0);
        if (emit_gain > 0.001) {
            let recv = wp + n_world * (voxel_size * 0.75);
            var e_sum = vec3<f32>(0.0);
            for (var ei = 0u; ei < counts.mesh_count; ei = ei + 1u) {
                if (ei == mi) { continue; }
                let em = meshes[ei];
                let Le = em.emissive.rgb;
                if (max(Le.r, max(Le.g, Le.b)) <= 0.001) { continue; }
                let ex = vec3<f32>(max(em.model_rot[0].w, 1e-4), max(em.model_rot[1].w, 1e-4), max(em.model_rot[2].w, 1e-4));
                let area = max(ex.x * ex.y, max(ex.y * ex.z, ex.z * ex.x));
                let ec = mesh_world_center(em);
                let to_e = ec - recv;
                let d2 = dot(to_e, to_e);
                let dist = sqrt(max(d2, 1e-6));
                let dir = to_e / dist;
                let cos_r = max(dot(n_world, dir), 0.0);
                if (cos_r <= 0.0) { continue; }
                // Emitter normal: axis of its thinnest extent (panel normal), two-sided.
                var en = (em.model_rot * vec4<f32>(0.0, 1.0, 0.0, 0.0)).xyz;
                if (ex.x <= ex.y && ex.x <= ex.z) { en = (em.model_rot * vec4<f32>(1.0, 0.0, 0.0, 0.0)).xyz; }
                else if (ex.z <= ex.y && ex.z <= ex.x) { en = (em.model_rot * vec4<f32>(0.0, 0.0, 1.0, 0.0)).xyz; }
                let cos_e = abs(dot(normalize(en), -dir));
                // Near-field clamp: emitter radius keeps the point-area approximation finite.
                let d2c = max(d2, area * 0.5);
                let vis = voxel_transmittance(recv, dir, max(dist - voxel_size * 1.2, 0.0), voxel_size, extent, center);
                e_sum = e_sum + Le * (area * cos_e * cos_r / d2c) * vis;
            }
            // Only genuinely emissive UI quads (bounds.w > 0) act as single-bounce area emitters.
            for (var qi2 = 0u; qi2 < counts.quad_count; qi2 = qi2 + 1u) {
                let q = quads[qi2];
                if (q.bounds.w <= 0.0) { continue; }
                let Le = q.radiance.rgb;
                if (max(Le.r, max(Le.g, Le.b)) <= 0.001) { continue; }
                let to_e = q.bounds.xyz - recv;
                let d2 = dot(to_e, to_e);
                let dist = sqrt(max(d2, 1e-6));
                let dir = to_e / dist;
                let cos_r = max(dot(n_world, dir), 0.0);
                let area = 4.0 * q.bounds.w * q.bounds.w * 0.5;
                let vis = voxel_transmittance(recv, dir, max(dist - voxel_size * 1.2, 0.0), voxel_size, extent, center);
                e_sum = e_sum + Le * (area * cos_r / max(d2, area * 0.5)) * vis;
            }
            bounce = (bounce_albedo / PI) * e_sum * emit_gain;
        }

        let rad = direct + bounce + m.emissive.rgb;
        acc_rad = acc_rad + rad * cov;
        acc_alpha = min(1.0, acc_alpha + cov);
    }

    // 2. Inject in-world PBR + emissive UI Canvas quads (glowing panels physically bounce light!)
    for (var qi = 0u; qi < counts.quad_count; qi = qi + 1u) {
        let q = quads[qi];
        let to_c = wp - q.bounds.xyz;
        let r = abs(q.bounds.w) + voxel_size;
        if (dot(to_c, to_c) > r * r) { continue; }
        let lp = (q.inv_model * vec4<f32>(wp, 1.0)).xyz;
        let d_xy = max(abs(lp.x) - 0.5, abs(lp.y) - 0.5);
        // Scale local z thickness into world units roughly via voxel_size
        let d_z = abs(lp.z);
        if (d_xy <= 0.12 && d_z <= voxel_size * 0.95) {
            let cov = clamp(1.0 - d_z / (voxel_size * 0.95), 0.0, 1.0) * q.radiance.w;
            acc_rad = acc_rad + q.radiance.rgb * cov;
            acc_alpha = min(1.0, acc_alpha + cov);
        }
    }

    textureStore(out_voxel_mip0, vec3<i32>(gid), vec4<f32>(acc_rad, acc_alpha));
}

// ---------------- Compute Voxel Mipmap (2x2x2 box filter on premultiplied RGBA) ----------------
@group(0) @binding(0) var t_voxel_src: texture_3d<f32>;
@group(0) @binding(1) var out_voxel_dst: texture_storage_3d<rgba16float, write>;

@compute @workgroup_size(4, 4, 4)
fn cs_voxel_mip(@builtin(global_invocation_id) gid: vec3<u32>) {
    let dst_dims = textureDimensions(out_voxel_dst);
    if (gid.x >= dst_dims.x || gid.y >= dst_dims.y || gid.z >= dst_dims.z) { return; }
    let base = vec3<i32>(gid) * 2;
    var sum = vec4<f32>(0.0);
    for (var dz = 0; dz < 2; dz = dz + 1) {
        for (var dy = 0; dy < 2; dy = dy + 1) {
            for (var dx = 0; dx < 2; dx = dx + 1) {
                sum = sum + textureLoad(t_voxel_src, base + vec3<i32>(dx, dy, dz), 0);
            }
        }
    }
    // Area-preserving opacity for thin surfaces (1-voxel floor/UI keeps radiance across mips)
    let alpha_out = min(1.0, sum.a * 0.25);
    let rgb_out = select(vec3<f32>(0.0), (sum.rgb / max(sum.a, 1e-4)) * alpha_out, sum.a > 1e-4);
    textureStore(out_voxel_dst, vec3<i32>(gid), vec4<f32>(rgb_out, alpha_out));
}
