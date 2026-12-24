// v12 Half-Resolution 4-Part Hybrid Diffuse + Specular GI Resolve:
//   Part 1: Canonical Jimenez 2016 GTAO (projected normal ||n_p||, cosine-weighted horizon integral,
//           analytical bent normal, quadratic distance falloff + thin-surface attenuation, multi-bounce AO)
//   Part 2: Crassin 2011 5-Cone Diffuse Voxel Cone Tracing (Beer-Lambert step-size opacity correction,
//           IGN start jitter, t_start = 1.5 * voxel_size -> Skybox IBL fallback)
//   Part 3: McGuire/Mara 2014 + Uludag 2014 Hi-Z SSR (linear view-space depth comparison, near-plane
//           clip, view-distance-scaled normal bias, >= 2.5px min travel, 6-iteration binary search)
//   Part 4: 1 Specular Voxel Cone (GGX roughness aperture, early-out when blend_c >= 0.99) + Skybox IBL
//           + non-additive confidence mix + Lagarde 2014 specular occlusion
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
    gi_params0: vec4<f32>,     // x = enabled, y = voxel_diffuse_intensity, z = voxel_specular_intensity, w = voxel_bounce_strength
    gi_params1: vec4<f32>,     // x = voxel_world_extent, y = gtao_intensity, z = gtao_radius, w = bent_normal_strength
    gi_params2: vec4<f32>,     // x = ssr_intensity, y = ssr_max_roughness, z = ssr_thickness, w = ssr_border_fade
    gi_params3: vec4<f32>,     // x = specular_occlusion_strength, yzw = voxel_center
    gi_params4: vec4<f32>,     // x = gtgi_intensity, y = gtgi_thickness (scaled), z = gi_scale, w = unused
    gi_params5: vec4<f32>,     // x = contact_shadow_strength, y = contact_shadow_length (scaled), z = contact_shadow_thickness (scaled), w = unused
    clipmap_centers: array<vec4<f32>, 4>, // per-level (xyz = snapped world center, w = world extent)
    tile_params: vec4<f32>,    // x = tiles_x, y = tiles_y, z = local_light_count, w = tile_size (16)
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var t_hiz: texture_2d<f32>;
@group(0) @binding(2) var t_normal_rough: texture_2d<f32>;
@group(0) @binding(3) var t_albedo_metal: texture_2d<f32>;
@group(0) @binding(4) var t_coat_ior: texture_2d<f32>;
@group(0) @binding(5) var t_prev_hdr: texture_2d<f32>;
@group(0) @binding(6) var t_voxel_l0: texture_3d<f32>;
@group(0) @binding(7) var s_linear: sampler;
@group(0) @binding(8) var out_gi_diffuse: texture_storage_2d<rgba16float, write>;
@group(0) @binding(9) var out_gi_specular: texture_storage_2d<rgba16float, write>;
@group(0) @binding(10) var s_voxel: sampler;
@group(0) @binding(11) var t_voxel_l1: texture_3d<f32>;
@group(0) @binding(12) var t_voxel_l2: texture_3d<f32>;
@group(0) @binding(13) var t_voxel_l3: texture_3d<f32>;

const PI: f32 = 3.14159265359;
const HALF_PI: f32 = 1.57079632679;
const VOXEL_DIM: f32 = 32.0;
const GTAO_SLICES: i32 = 3;
const GTAO_STEPS: i32 = 4;

fn softbox(d: vec3<f32>, c: vec3<f32>, sharp: f32, blur: f32) -> f32 {
    let cd = clamp(dot(d, normalize(c)), -1.0, 1.0);
    let ang = acos(cd);
    let w = sharp + blur;
    return 1.0 - smoothstep(sharp * 0.35, w, ang);
}

fn studio_env(dir_in: vec3<f32>, rough: f32) -> vec3<f32> {
    let d = normalize(dir_in);
    let blur = rough * rough * 1.4;
    let y = d.y;
    let sky = mix(u.sky_horizon.rgb, u.sky_zenith.rgb, smoothstep(0.0, 1.0, y));
    let ground = mix(u.sky_ground.rgb, u.sky_nadir.rgb, smoothstep(0.0, 1.0, -y));
    var col = mix(ground, sky, smoothstep(-0.08 - blur * 0.3, 0.08 + blur * 0.3, y));
    col = col + u.sky_horizon_band.rgb * exp(-y * y * (18.0 / (1.0 + blur * 6.0)));
    let top = softbox(d, vec3<f32>(0.0, 1.0, 0.0), 0.55, blur);
    col = col + u.sky_top.rgb * top * u.sky_top.w / (1.0 + blur * 3.0);
    let key = softbox(d, vec3<f32>(-0.6, 0.45, 0.7), max(u.sky_params.w, 0.01), blur);
    col = col + u.sky_key.rgb * key * u.sky_key.w / (1.0 + blur * 4.0);
    let rim = softbox(d, vec3<f32>(0.75, 0.25, -0.6), 0.22, blur);
    col = col + u.sky_rim.rgb * rim * u.sky_rim.w / (1.0 + blur * 4.0);
    let strip_dir = normalize(vec3<f32>(-0.95, 0.1, -0.2));
    let sd = dot(d, strip_dir);
    let horiz = length(d - strip_dir * sd);
    let strip = (1.0 - smoothstep(0.05 + blur * 0.5, 0.16 + blur * 0.8, horiz)) * smoothstep(-0.6, -0.2, d.y) * (1.0 - smoothstep(0.5, 0.85, d.y));
    col = col + u.sky_strip.rgb * strip * u.sky_strip.w / (1.0 + blur * 5.0);
    let fl = softbox(d, vec3<f32>(0.2, -1.0, 0.4), 0.5, blur);
    col = col + u.sky_floor.rgb * fl * u.sky_floor.w / (1.0 + blur * 2.0);
    return col;
}

fn irradiance(n: vec3<f32>) -> vec3<f32> {
    let up = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(n.y) > 0.92);
    let t = normalize(cross(up, n));
    let b = cross(n, t);
    let c0 = studio_env(n, 1.0);
    let c1 = studio_env(normalize(n * 0.7 + t * 0.714), 1.0);
    let c2 = studio_env(normalize(n * 0.7 - t * 0.357 + b * 0.618), 1.0);
    let c3 = studio_env(normalize(n * 0.7 - t * 0.357 - b * 0.618), 1.0);
    return c0 * 0.40 + (c1 + c2 + c3) * 0.20;
}

fn ign(p: vec2<f32>) -> f32 {
    return fract(52.9829189 * fract(dot(p, vec2<f32>(0.06711056, 0.00583715))));
}

fn linearize_depth(ndc_z: f32) -> f32 {
    let near = max(u.cam_params.z, 1e-5);
    let far = max(u.light_count.z, near * 2.0);
    // RH perspective (glam::Mat4::perspective_rh maps z in [0, 1])
    return (near * far) / max(far - ndc_z * (far - near), 1e-7);
}

fn reconstruct_world_pos(uv: vec2<f32>, depth: f32) -> vec3<f32> {
    let ndc = vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, depth, 1.0);
    let hp = u.inv_view_proj * ndc;
    return hp.xyz / max(abs(hp.w), 1e-6);
}

fn load_hiz(uv: vec2<f32>, mip: i32) -> f32 {
    let max_mip = max(i32(u.light_count.y) - 1, 0);
    let m = clamp(mip, 0, max_mip);
    let dims = vec2<i32>(textureDimensions(t_hiz, m));
    let xy = clamp(vec2<i32>(uv * vec2<f32>(dims)), vec2<i32>(0), dims - vec2<i32>(1));
    return textureLoad(t_hiz, xy, m).r;
}

fn build_basis(n: vec3<f32>) -> mat3x3<f32> {
    let up = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(n.y) > 0.92);
    let t = normalize(cross(up, n));
    let b = cross(n, t);
    return mat3x3<f32>(t, b, n);
}

// Jimenez 2016 multi-bounce colored AO approximation
fn multi_bounce_ao(ao: f32, albedo: vec3<f32>) -> vec3<f32> {
    let a = 2.0404 * albedo - vec3<f32>(0.3324);
    let b = -4.7951 * albedo + vec3<f32>(0.6417);
    let c = 2.7552 * albedo + vec3<f32>(0.6903);
    return max(vec3<f32>(ao), ((ao * a + b) * ao + c) * ao);
}

// Crassin 2011 Voxel Cone Trace with Beer-Lambert step-size opacity correction & IGN jitter.
// Returns (radiance.rgb, occlusion). Radiance uses the energy-preserving step correction;
// occlusion uses an opacity-conservative weight (never thinner than the stored voxel opacity)
// so thin voxelized walls (Cornell walls are < 1 voxel thick) fully block sky leaking indoors.
fn voxel_edge_margin(win_uvw: vec3<f32>) -> f32 {
    return min(min(min(win_uvw.x, 1.0 - win_uvw.x), min(win_uvw.y, 1.0 - win_uvw.y)), min(win_uvw.z, 1.0 - win_uvw.z));
}

fn voxel_edge_fade(win_uvw: vec3<f32>) -> f32 {
    return smoothstep(0.0, 0.12, voxel_edge_margin(win_uvw));
}

fn sample_clipmap_tex(lvl: u32, tor_uvw: vec3<f32>, mip: f32) -> vec4<f32> {
    if (lvl == 0u) {
        return textureSampleLevel(t_voxel_l0, s_voxel, tor_uvw, 0.0);
    }
    if (lvl == 1u) {
        return textureSampleLevel(t_voxel_l1, s_voxel, tor_uvw, 0.0);
    }
    if (lvl == 2u) {
        return textureSampleLevel(t_voxel_l2, s_voxel, tor_uvw, 0.0);
    }
    return textureSampleLevel(t_voxel_l3, s_voxel, tor_uvw, mip);
}

fn sample_clipmap_level(lvl: u32, pos: vec3<f32>, diameter: f32) -> vec4<f32> {
    let clip = u.clipmap_centers[min(lvl, 3u)];
    let extent = max(clip.w, 1e-3);
    let inv_extent = 1.0 / extent;
    let win_uvw = (pos - clip.xyz) * inv_extent + vec3<f32>(0.5);
    let edge = voxel_edge_margin(win_uvw);
    if (edge <= 0.0) {
        return vec4<f32>(0.0);
    }
    var mip = 0.0;
    if (lvl >= 3u) {
        let vs3 = extent / VOXEL_DIM;
        let max_safe_mip = max(0.0, log2(max(1.0, edge * VOXEL_DIM * 0.5)));
        mip = min(clamp(log2(max(1.0, diameter / vs3)), 0.0, 3.0), max_safe_mip);
    }
    let tor_uvw = pos * inv_extent;
    let samp = sample_clipmap_tex(lvl, tor_uvw, mip);
    if (lvl >= 3u) {
        let outer_fade = smoothstep(0.0, 0.15, edge);
        return samp * outer_fade;
    }
    return samp;
}

// Pop-free 4-level POT toroidal clipmap lookup: selects continuous level from cone diameter
// (log2(diameter / v0)) and promotes smoothly across overlap borders L0 -> L1 -> L2 -> L3 -> skybox.
fn sample_clipmap(pos: vec3<f32>, diameter: f32, v0: f32) -> vec4<f32> {
    let cont_lvl = clamp(log2(max(1.0, diameter / max(v0, 1e-5))), 0.0, 3.0);

    var min_lvl = 4u;
    var border_promote = 0.0;
    for (var l = 0u; l < 4u; l = l + 1u) {
        let clip = u.clipmap_centers[l];
        let inv_ext = 1.0 / max(clip.w, 1e-3);
        let win_uvw = (pos - clip.xyz) * inv_ext + vec3<f32>(0.5);
        let edge = voxel_edge_margin(win_uvw);
        if (edge > 0.0) {
            min_lvl = l;
            if (l < 3u) {
                border_promote = 1.0 - smoothstep(0.0, 0.15, edge);
            }
            break;
        }
    }
    if (min_lvl >= 4u) {
        return vec4<f32>(0.0);
    }

    let eff_lvl = clamp(max(cont_lvl, f32(min_lvl) + border_promote), 0.0, 3.0);
    if (eff_lvl >= 2.99) {
        return sample_clipmap_level(3u, pos, diameter);
    }
    let l_lo = u32(floor(eff_lvl));
    let l_hi = min(l_lo + 1u, 3u);
    let frac = eff_lvl - f32(l_lo);
    let s_lo = sample_clipmap_level(l_lo, pos, diameter);
    if (frac <= 0.01) {
        return s_lo;
    }
    let s_hi = sample_clipmap_level(l_hi, pos, diameter);
    return mix(s_lo, s_hi, frac);
}

fn trace_voxel_cone(
    origin: vec3<f32>,
    dir: vec3<f32>,
    tan_half_angle: f32,
    max_steps: i32,
    voxel_size: f32,
    extent: f32,
    voxel_center: vec3<f32>,
    jitter: f32,
    t_start_mult: f32,
    step_mult: f32,
) -> vec4<f32> {
    var acc = vec3<f32>(0.0);
    var alpha = 0.0;
    var occ = 0.0;
    let l3_clip = u.clipmap_centers[3];
    let l3_ext = max(l3_clip.w, extent);
    let l3_inv = 1.0 / l3_ext;
    // Clear the emitter's own voxel shell with subtle IGN jitter to eliminate slice banding
    var t = t_start_mult * voxel_size * (0.90 + 0.20 * jitter);
    let max_t = l3_ext * 0.55;

    for (var s = 0; s < max_steps; s = s + 1) {
        if (occ >= 0.985 || t > max_t) { break; }
        let diameter = max(voxel_size, 2.0 * tan_half_angle * t);
        let pos = origin + dir * t;
        let l3_uvw = (pos - l3_clip.xyz) * l3_inv + vec3<f32>(0.5);
        if (any(l3_uvw <= vec3<f32>(0.0)) || any(l3_uvw >= vec3<f32>(1.0))) {
            break;
        }
        let samp = sample_clipmap(pos, diameter, voxel_size);
        let dt = max(voxel_size * step_mult, diameter * step_mult);
        // Beer-Lambert step-size opacity correction: alpha_corr = 1 - (1 - a)^(dt / diameter)
        let ratio = dt / diameter;
        let a_raw = clamp(samp.a, 0.0, 0.999);
        let a_corr = 1.0 - pow(1.0 - a_raw, ratio);
        let rad_corr = select(vec3<f32>(0.0), samp.rgb * (a_corr / max(a_raw, 1e-5)), a_raw > 1e-5);
        acc = acc + (1.0 - alpha) * rad_corr;
        alpha = alpha + (1.0 - alpha) * a_corr;
        let a_occ = max(a_corr, a_raw * 0.92);
        occ = occ + (1.0 - occ) * a_occ;
        t = t + dt;
    }
    return vec4<f32>(acc, occ);
}

// Fast 12-step occupancy-only 4-level clipmap voxel sun shadow march (strictly single-bounce-free direct visibility).
fn trace_sun_visibility(
    origin: vec3<f32>,
    sun_dir: vec3<f32>,
    voxel_size: f32,
    extent: f32,
    voxel_center: vec3<f32>,
    jitter: f32,
) -> f32 {
    let l3_clip = u.clipmap_centers[3];
    let l3_ext = max(l3_clip.w, extent);
    let l3_inv = 1.0 / l3_ext;
    let start_uvw = (origin - l3_clip.xyz) * l3_inv + vec3<f32>(0.5);
    if (any(start_uvw <= vec3<f32>(0.0)) || any(start_uvw >= vec3<f32>(1.0))) {
        return 1.0;
    }
    let start_fade = voxel_edge_fade(start_uvw);
    var occ = 0.0;
    var t = voxel_size * (0.65 + 0.35 * jitter);
    let max_t = l3_ext * 0.50;
    for (var s = 0; s < 12; s = s + 1) {
        if (t >= max_t || occ >= 0.96) { break; }
        let pos = origin + sun_dir * t;
        let l3_uvw = (pos - l3_clip.xyz) * l3_inv + vec3<f32>(0.5);
        if (any(l3_uvw <= vec3<f32>(0.0)) || any(l3_uvw >= vec3<f32>(1.0))) { break; }
        let diameter = max(voxel_size, t * 0.16);
        let a = clamp(sample_clipmap(pos, diameter, voxel_size).a, 0.0, 1.0);
        occ = occ + (1.0 - occ) * min(1.0, a * 1.35);
        t = t + max(voxel_size * (0.95 + f32(s) * 0.25), diameter * 0.95);
    }
    return clamp(1.0 - occ * start_fade, 0.0, 1.0);
}

fn project_to_uv_and_lin_z(wp: vec3<f32>) -> vec3<f32> {
    let vp = u.view_mat * vec4<f32>(wp, 1.0);
    let lin_z = -vp.z;
    let clip = u.proj_mat * vp;
    let inv_w = 1.0 / max(abs(clip.w), 1e-6);
    let ndc = clip.xyz * inv_w;
    let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    return vec3<f32>(uv, lin_z);
}

// Fast 8-step scale-aware Screen-Space Contact/Detail Shadow (SSCS) trace toward the dominant directional light.
// Pairs with world-locked toroidal VX shadows (trace_sun_visibility) for crisp near-field grounding without shadow maps.
fn trace_contact_shadow(
    P: vec3<f32>,
    N: vec3<f32>,
    sun_dir: vec3<f32>,
    uv: vec2<f32>,
    view_z: f32,
    near_z: f32,
    pixel_world: f32,
    max_world_len: f32,
    base_thick: f32,
    jitter: f32,
) -> f32 {
    let NoL = clamp(dot(N, sun_dir), 0.02, 1.0);
    // Scale- and pixel-footprint-aware normal bias prevents flat-surface and bevel self-shadowing at any scale (0.001x..1000x)
    let n_bias = max(pixel_world * 1.5, view_z * 0.0025) * (1.0 + 0.5 * (1.0 - NoL));
    let origin = P + N * n_bias;
    let eff_thick = max(base_thick, max(pixel_world * 2.5, view_z * 0.008));

    // Clip ray against camera near plane when marching toward the viewer
    let l_view_z = (u.view_mat * vec4<f32>(sun_dir, 0.0)).z;
    let o_view_z = (u.view_mat * vec4<f32>(origin, 1.0)).z;
    var ray_len = max_world_len;
    if (l_view_z > 1e-4) {
        let t_near = (-near_z * 1.1 - o_view_z) / l_view_z;
        ray_len = min(ray_len, max(t_near, 0.0));
    }

    // Clamp screen-space march footprint to 15% of screen height for mobile L1/L2 cache locality
    let end_proj = project_to_uv_and_lin_z(origin + sun_dir * ray_len);
    let end_px = length((end_proj.xy - uv) * u.screen_params.xy);
    let max_px = u.screen_params.y * 0.15;
    if (end_px > max_px && end_px > 1e-3) {
        ray_len = ray_len * (max_px / end_px);
    }
    if (ray_len <= n_bias * 1.25) {
        return 1.0;
    }

    const CS_STEPS: i32 = 8;
    let step_dt = ray_len / f32(CS_STEPS);
    let step_thick = max(eff_thick, step_dt * 1.25);
    var shadow_occ = 0.0;

    for (var s = 0; s < CS_STEPS; s = s + 1) {
        let frac = (f32(s) + 0.35 + 0.65 * jitter) / f32(CS_STEPS);
        let t = frac * ray_len;
        let rp = origin + sun_dir * t;
        let proj = project_to_uv_and_lin_z(rp);
        let r_uv = proj.xy;
        let ray_lin_z = proj.z;

        if (any(r_uv < vec2<f32>(0.0)) || any(r_uv > vec2<f32>(1.0)) || ray_lin_z <= near_z) {
            break;
        }

        let px_travel = length((r_uv - uv) * u.screen_params.xy);
        if (px_travel < 1.25) {
            continue;
        }

        // Adaptive mip 0/1: mip 0 directly for near taps, mip 1 conservative gate -> mip 0 verify for wider taps
        var check_fine = true;
        if (s >= 4) {
            let coarse_d = load_hiz(r_uv, 1);
            if (coarse_d >= 0.99999 || ray_lin_z < linearize_depth(coarse_d)) {
                check_fine = false;
            }
        }
        if (check_fine) {
            let sample_d = load_hiz(r_uv, 0);
            if (sample_d < 0.99999) {
                let sample_z = linearize_depth(sample_d);
                let delta_z = ray_lin_z - sample_z;
                if (delta_z > 0.0 && delta_z < step_thick) {
                    let ray_fade = 1.0 - smoothstep(0.65, 1.0, frac);
                    let edge_d = min(min(r_uv.x, 1.0 - r_uv.x), min(r_uv.y, 1.0 - r_uv.y));
                    let border_fade = smoothstep(0.0, 0.05, edge_d);
                    let thick_fade = 1.0 - smoothstep(step_thick * 0.6, step_thick, delta_z);
                    let occ = ray_fade * border_fade * thick_fade;
                    shadow_occ = max(shadow_occ, occ);
                    if (shadow_occ >= 0.95) { break; }
                }
            }
        }
    }

    return clamp(1.0 - shadow_occ, 0.0, 1.0);
}

@compute @workgroup_size(8, 8, 1)
fn cs_gi_resolve(@builtin(global_invocation_id) gid: vec3<u32>) {
    let half_dims = vec2<u32>(u32(u.screen_params.z + 0.5), u32(u.screen_params.w + 0.5));
    if (gid.x >= half_dims.x || gid.y >= half_dims.y) { return; }

    let full_dims = vec2<i32>(i32(u.screen_params.x + 0.5), i32(u.screen_params.y + 0.5));
    let full_xy = min(vec2<i32>(gid.xy) * 2, full_dims - vec2<i32>(1));
    let uv = (vec2<f32>(full_xy) + vec2<f32>(0.5)) / u.screen_params.xy;

    let coat_ior = textureLoad(t_coat_ior, full_xy, 0);
    if (coat_ior.a < 0.5) {
        textureStore(out_gi_diffuse, vec2<i32>(gid.xy), vec4<f32>(0.0, 0.0, 0.0, 1.0));
        textureStore(out_gi_specular, vec2<i32>(gid.xy), vec4<f32>(0.0));
        return;
    }

    let depth = textureLoad(t_hiz, full_xy, 0).r;
    if (depth >= 0.99999) {
        textureStore(out_gi_diffuse, vec2<i32>(gid.xy), vec4<f32>(0.0, 0.0, 0.0, 1.0));
        textureStore(out_gi_specular, vec2<i32>(gid.xy), vec4<f32>(0.0));
        return;
    }

    let nr = textureLoad(t_normal_rough, full_xy, 0);
    let am = textureLoad(t_albedo_metal, full_xy, 0);
    let N = normalize(nr.xyz);
    let rough = clamp(nr.w, 0.04, 1.0);
    let albedo = am.rgb;

    let P = reconstruct_world_pos(uv, depth);
    let V = normalize(u.cam_pos.xyz - P);
    let NoV = clamp(dot(N, V), 1e-4, 1.0);
    let R = reflect(-V, N);
    let ibl_scale = u.sky_params.y;

    // Master ECS GI toggle: when disabled, cleanly fall back to pure Skybox IBL
    if (u.gi_params0.x < 0.5) {
        textureStore(out_gi_diffuse, vec2<i32>(gid.xy), vec4<f32>(irradiance(N) * ibl_scale, 1.0));
        textureStore(out_gi_specular, vec2<i32>(gid.xy), vec4<f32>(studio_env(R, rough) * ibl_scale, 0.0));
        return;
    }

    let extent = max(u.gi_params1.x, 1e-3);
    let voxel_size = extent / VOXEL_DIM;
    let voxel_center = u.gi_params3.yzw;
    let gi_scale = max(u.gi_params4.z, 1e-3);
    // Spatial IGN jitter (temporally stable — no frame-to-frame shimmer without TAA)
    let jitter = ign(vec2<f32>(gid.xy));

    // =========================================================================
    // PART 1: Scale-Aware Visibility Bitmask GTAO + SSGI (Therrien & Levesque 2023)
    //   - Tight contact GTAO within gtao_rad (scaled by gi_scale) -> AO + bent normal
    //   - Wide near-field SSGI within ssgi_rad = max(gtao_rad * 6, 2.4 * gi_scale)
    //   - Exact HALF_PI cosine-weighted solid-angle normalization (no double-cosine n_emit_dot)
    //   - Scale-aware thickness from both gi_scale and local pixel_world footprint
    // =========================================================================
    let gtao_int = u.gi_params1.y;
    let gtao_rad = max(u.gi_params1.z, 1e-5);
    let bent_k = clamp(u.gi_params1.w, 0.0, 1.0);
    let gtgi_int = max(u.gi_params4.x, 0.0);
    let gtgi_thick = max(u.gi_params4.y, 1e-5);

    let near_z = max(u.cam_params.z, 1e-5);
    let view_z = max(-(u.view_mat * vec4<f32>(P, 1.0)).z, near_z);
    let pixel_world = max(2.0 * view_z * u.cam_params.y / max(u.screen_params.y, 1.0), 1e-6);
    let proj_scale = abs(u.proj_mat[1][1]) * 0.5 * u.screen_params.y;

    let ssgi_rad = max(gtao_rad * 12.0, 5.0 * gi_scale);
    let eff_thick = max(gtgi_thick, max(pixel_world * 2.5, view_z * 0.02));
    let px_radius = clamp(ssgi_rad * proj_scale / view_z, 4.0, u.screen_params.y * 0.22);

    let cam_right = normalize(cross(u.cam_fwd.xyz, vec3<f32>(0.0, 1.0, 0.0)));
    let cam_up = normalize(cross(cam_right, u.cam_fwd.xyz));

    var ao_sum = 0.0;
    var bent_acc = N * 0.15;
    var gtgi_sum = vec3<f32>(0.0);
    var ssgi_w_sum = 0.0;
    let slice_angle_step = PI / f32(GTAO_SLICES);

    for (var sl = 0; sl < GTAO_SLICES; sl = sl + 1) {
        let phi = (f32(sl) + jitter) * slice_angle_step;
        let dir_2d = vec2<f32>(cos(phi), sin(phi)) / u.screen_params.xy;
        let slice_world = normalize(cam_right * cos(phi) - cam_up * sin(phi));

        // Project shading normal N onto the slice plane spanned by (ortho_dir, V)
        let ortho_dir = normalize(slice_world - V * dot(slice_world, V));
        let plane_n = normalize(cross(ortho_dir, V));
        let proj_n = N - plane_n * dot(N, plane_n);
        let proj_n_len = max(length(proj_n), 1e-4);
        let proj_n_unit = proj_n / proj_n_len;
        let cos_n = clamp(dot(proj_n_unit, V), -1.0, 1.0);
        let n_sign = select(-1.0, 1.0, dot(proj_n_unit, ortho_dir) >= 0.0);
        let n_ang = n_sign * acos(cos_n);
        let hemi_min = n_ang - HALF_PI;

        var ao_mask: u32 = 0u;
        var gi_mask: u32 = 0u;
        var gtgi_slice = vec3<f32>(0.0);
        var ssgi_w_slice = 0.0;

        for (var side_i = 0; side_i < 2; side_i = side_i + 1) {
            let side = select(-1.0, 1.0, side_i == 0);
            for (var st = 1; st <= GTAO_STEPS; st = st + 1) {
                // Quadratic spacing: dense near P for contact GTAO, wide reach for SSGI color bleed
                let t_lin = (f32(st) - 0.5 + 0.5 * jitter) / f32(GTAO_STEPS);
                let step_px = max(1.5, t_lin * t_lin * px_radius);
                let uv_s = uv + dir_2d * (side * step_px);

                if (any(uv_s < vec2<f32>(0.0)) || any(uv_s > vec2<f32>(1.0))) { continue; }
                // Hi-Z mip-aware depth sampling: mip 0 for near contact steps, higher mips for wide SSGI taps (mobile cache-friendly)
                let hiz_mip = i32(clamp(floor(log2(max(step_px * 0.25, 1.0))), 0.0, 3.0));
                let d_s = load_hiz(uv_s, hiz_mip);
                if (d_s >= 0.99999) { continue; }

                let delta = reconstruct_world_pos(uv_s, d_s) - P;
                let dist = length(delta);
                if (dist <= pixel_world * 0.5 || dist >= ssgi_rad) { continue; }

                // Project front & scale-aware thickness-offset back onto the slice hemisphere
                let v_front = delta / dist;
                let v_back = normalize(delta - V * eff_thick);
                let ang_front = side * acos(clamp(dot(v_front, V), -1.0, 1.0));
                let ang_back  = side * acos(clamp(dot(v_back,  V), -1.0, 1.0));
                let lo_ang = min(ang_front, ang_back);
                let hi_ang = max(ang_front, ang_back);

                let u0 = clamp((lo_ang - hemi_min) / PI, 0.0, 1.0);
                let u1 = clamp((hi_ang - hemi_min) / PI, 0.0, 1.0);
                let b0 = u32(clamp(floor(u0 * 32.0), 0.0, 31.0));
                let b1 = u32(clamp(ceil(u1 * 32.0), 0.0, 32.0));
                var sample_mask: u32 = 0u;
                if (b1 > b0) {
                    let cnt = b1 - b0;
                    let bits = select((1u << cnt) - 1u, 0xFFFFFFFFu, cnt >= 32u);
                    sample_mask = bits << b0;
                }

                // Contact AO bitmask within gtao_rad
                if (dist < gtao_rad) {
                    ao_mask = ao_mask | sample_mask;
                }

                // Near-field SSGI from newly covered solid-angle sectors within ssgi_rad
                let new_gi_bits = sample_mask & (~gi_mask);
                gi_mask = gi_mask | sample_mask;

                if (new_gi_bits != 0u && gtgi_int > 0.001) {
                    let s_xy = clamp(vec2<i32>(uv_s * u.screen_params.xy), vec2<i32>(0), full_dims - vec2<i32>(1));
                    let n_emit_raw = textureLoad(t_normal_rough, s_xy, 0).xyz;
                    let n_emit_len = length(n_emit_raw);
                    if (n_emit_len > 0.1) {
                        let n_emit = n_emit_raw / n_emit_len;
                        let n_recv_dot = max(dot(N, v_front), 0.0);
                        // Soft front-face guard (no extra cos_emit factor: solid angle already encodes foreshortening)
                        let front_emit = smoothstep(-0.10, 0.15, dot(n_emit, -v_front));
                        if (n_recv_dot > 0.0 && front_emit > 0.0) {
                            let r_gi = dist / ssgi_rad;
                            let gi_falloff = clamp(1.0 - r_gi * r_gi, 0.0, 1.0);
                            let sector_w = f32(countOneBits(new_gi_bits)) / 32.0;
                            // Exact slice cosine-weighted solid-angle normalization: int_{-pi/2}^{pi/2} cos(t) dt = 2
                            let w_sector = HALF_PI * sector_w * n_recv_dot * proj_n_len * front_emit * gi_falloff;
                            let emit_rad = min(textureSampleLevel(t_prev_hdr, s_linear, uv_s, 0.0).rgb, vec3<f32>(20.0));
                            gtgi_slice = gtgi_slice + emit_rad * w_sector;
                            ssgi_w_slice = ssgi_w_slice + w_sector;
                        }
                    }
                }
            }
        }

        // Contact AO from 32-bit visibility bitmask
        let slice_occ = f32(countOneBits(ao_mask)) / 32.0;
        let slice_vis = clamp(1.0 - slice_occ * proj_n_len, 0.0, 1.0);
        ao_sum = ao_sum + slice_vis;
        gtgi_sum = gtgi_sum + gtgi_slice;
        ssgi_w_sum = ssgi_w_sum + min(ssgi_w_slice, 1.0);

        // Bent normal accumulated from unoccluded contact sectors (~ao_mask) in 4 angular quadrants
        let unocc_mask = ~ao_mask;
        for (var q = 0u; q < 4u; q = q + 1u) {
            let qw = f32(countOneBits((unocc_mask >> (q * 8u)) & 0xFFu)) / 32.0;
            if (qw > 0.0) {
                let theta_q = hemi_min + (f32(q) + 0.5) * (PI * 0.25);
                let dir_q = V * cos(theta_q) + ortho_dir * sin(theta_q);
                bent_acc = bent_acc + dir_q * (qw * proj_n_len);
            }
        }
    }

    let raw_ao = clamp(ao_sum / f32(GTAO_SLICES), 0.0, 1.0);
    var ao = 1.0;
    if (gtao_int <= 1.0) {
        ao = mix(1.0, raw_ao, max(gtao_int, 0.0));
    } else {
        ao = pow(max(raw_ao, 1e-4), gtao_int);
    }
    let N_bent = normalize(mix(N, normalize(bent_acc), bent_k));
    let mb_ao = multi_bounce_ao(ao, albedo);
    let ssgi_rad_avg = gtgi_sum / f32(GTAO_SLICES);
    let ssgi_cov = clamp(ssgi_w_sum / f32(GTAO_SLICES), 0.0, 1.0);
    let ssgi_mix = clamp(ssgi_cov * min(gtgi_int, 1.0), 0.0, 1.0);

    // =========================================================================
    // PART 2: Scale-Aware VXGI — 5-Cone Single-Bounce Diffuse Voxel Cone Tracing + Skybox IBL
    // =========================================================================
    let basis = build_basis(N_bent);
    let diff_origin = P + N * (voxel_size * 1.65);
    let diff_tan_half = 0.57735027; // 60 deg aperture
    let vox_diff_int = u.gi_params0.y;

    var cone_dirs = array<vec3<f32>, 5>(
        basis * vec3<f32>( 0.0,       0.0,       1.0),
        basis * vec3<f32>( 0.8660254, 0.0,       0.5),
        basis * vec3<f32>(-0.8660254, 0.0,       0.5),
        basis * vec3<f32>( 0.0,       0.8660254, 0.5),
        basis * vec3<f32>( 0.0,      -0.8660254, 0.5),
    );
    var cone_weights = array<f32, 5>(0.28, 0.18, 0.18, 0.18, 0.18);

    // Units: cones return cosine-weighted average incoming RADIANCE L_avg; E = PI * L_avg,
    // and the Lambertian composite multiplies by albedo/PI * E = albedo * L_avg.
    var diff_vox = vec3<f32>(0.0);
    var diff_sky = vec3<f32>(0.0);
    for (var ci = 0; ci < 5; ci = ci + 1) {
        let cd = normalize(cone_dirs[ci]);
        let hit = trace_voxel_cone(diff_origin, cd, diff_tan_half, 10, voxel_size, extent, voxel_center, jitter, 1.4, 0.65);
        let sky_fallback = studio_env(cd, 1.0) * ibl_scale;
        diff_vox = diff_vox + hit.rgb * vox_diff_int * cone_weights[ci];
        diff_sky = diff_sky + (1.0 - hit.a) * sky_fallback * cone_weights[ci];
    }
    // Energy-conserving SSGI <-> VXGI handoff:
    //   - Near-field resolved sectors come from SSGI (never crushed by mb_ao).
    //   - Remaining (1 - ssgi_mix) hemisphere comes from VXGI + AO-modulated sky fallback.
    //   - Voxel cones already integrate occlusion, so AO never darkens diff_vox a second time.
    let far_diff = diff_vox + diff_sky * mb_ao;
    var diff_irrad = ssgi_rad_avg * gtgi_int + far_diff * (1.0 - ssgi_mix);
    textureStore(out_gi_diffuse, vec2<i32>(gid.xy), vec4<f32>(diff_irrad, ao));

    // =========================================================================
    // PART 3: Scale-Aware Hi-Z SSR (Linear View-Space Depth + Pixel/Scale Bias + Glossy Blur)
    // =========================================================================
    let ssr_int = u.gi_params2.x;
    let ssr_max_r = max(u.gi_params2.y, 0.05);
    let ssr_thick = max(u.gi_params2.z, 1e-5);
    let ssr_border = max(u.gi_params2.w, 0.01);

    var ssr_col = vec3<f32>(0.0);
    var ssr_conf = 0.0;

    if (rough < ssr_max_r && ssr_int > 0.001) {
        // Scale-, grazing-, and pixel-footprint-aware normal bias and hit thickness
        let normal_bias = max(pixel_world * 2.0, view_z * 0.004) * (1.0 + (1.0 - NoV));
        let eff_ssr_thick = max(ssr_thick, max(pixel_world * 3.0, view_z * 0.015));
        let ray_origin = P + N * normal_bias;

        // Clip reflection ray against the camera near plane
        let r_view_z = (u.view_mat * vec4<f32>(R, 0.0)).z; // negative = going away from camera
        let o_view_z = (u.view_mat * vec4<f32>(ray_origin, 1.0)).z;
        var max_ray_dist = max(12.0 * gi_scale, view_z * 2.5);
        if (r_view_z > 1e-4) {
            let t_near = (-near_z * 1.1 - o_view_z) / r_view_z;
            max_ray_dist = min(max_ray_dist, max(t_near, 0.0));
        }

        // Mobile-optimized 20-step adaptive-stride Hi-Z SSR + 4-step binary refinement
        let ssr_steps = 20;
        let base_step = max_ray_dist / f32(ssr_steps);
        var prev_t = 0.0;
        var curr_t = base_step * (0.35 + 0.30 * jitter);
        var hit_uv = vec2<f32>(0.0);
        var found = false;

        if (max_ray_dist > normal_bias * 2.0) {
            for (var si = 0; si < ssr_steps; si = si + 1) {
                if (curr_t > max_ray_dist) { break; }
                let rp = ray_origin + R * curr_t;
                let proj = project_to_uv_and_lin_z(rp);
                let r_uv = proj.xy;
                let ray_lin_z = proj.z;

                if (any(r_uv < vec2<f32>(0.0)) || any(r_uv > vec2<f32>(1.0)) || ray_lin_z <= near_z) {
                    break;
                }

                // Require >= 4.0 full-res pixels of screen travel to eliminate grazing self-intersection
                let px_travel = length((r_uv - uv) * u.screen_params.xy);
                if (px_travel >= 4.0) {
                    let hiz_d = load_hiz(r_uv, 1);
                    let hiz_lin_z = linearize_depth(hiz_d);
                    if (ray_lin_z >= hiz_lin_z) {
                        let fine_d = load_hiz(r_uv, 0);
                        if (fine_d < 0.99999) {
                            let fine_lin_z = linearize_depth(fine_d);
                            let delta_z = ray_lin_z - fine_lin_z;
                            let step_len = max(curr_t - prev_t, base_step * 0.5);
                            let bracket_thick = max(eff_ssr_thick * 2.5, step_len * 1.35);
                            if (delta_z >= 0.0 && delta_z < bracket_thick) {
                                // 4-iteration binary search refinement between prev_t and curr_t
                                var lo = prev_t;
                                var hi = curr_t;
                                var best_uv = r_uv;
                                var best_err = delta_z;
                                for (var bi = 0; bi < 4; bi = bi + 1) {
                                    let mid = 0.5 * (lo + hi);
                                    let mp = project_to_uv_and_lin_z(ray_origin + R * mid);
                                    let md = load_hiz(mp.xy, 0);
                                    let mz = linearize_depth(md);
                                    let diff = mp.z - mz;
                                    if (diff >= 0.0) {
                                        hi = mid;
                                        best_uv = mp.xy;
                                        best_err = diff;
                                    } else {
                                        lo = mid;
                                    }
                                }
                                // Strict front-facing & thickness validation eliminates coplanar underside/floor stippling
                                let hit_xy = clamp(vec2<i32>(best_uv * u.screen_params.xy), vec2<i32>(0), full_dims - vec2<i32>(1));
                                let hit_mask = textureLoad(t_coat_ior, hit_xy, 0).a;
                                let hit_n_raw = textureLoad(t_normal_rough, hit_xy, 0).xyz;
                                let hit_n_len = length(hit_n_raw);
                                let hit_n = select(vec3<f32>(0.0, 1.0, 0.0), hit_n_raw / max(hit_n_len, 1e-5), hit_n_len > 0.1);
                                let front_facing_hit = dot(R, hit_n) < -0.05;
                                if (hit_mask >= 0.5 && front_facing_hit && best_err >= 0.0 && best_err < eff_ssr_thick + (hi - lo) * 1.5) {
                                    hit_uv = best_uv;
                                    found = true;
                                    break;
                                }
                            }
                        }
                    }
                }
                prev_t = curr_t;
                curr_t = curr_t + base_step * (0.65 + f32(si) * 0.08);
            }
        }

        if (found) {
            ssr_col = textureSampleLevel(t_prev_hdr, s_linear, clamp(hit_uv, vec2<f32>(0.001), vec2<f32>(0.999)), 0.0).rgb;
            let edge_d = min(min(hit_uv.x, 1.0 - hit_uv.x), min(hit_uv.y, 1.0 - hit_uv.y));
            let border_fade = smoothstep(0.0, ssr_border, edge_d);
            // Fade out rays reflecting back toward the camera (dot(R, V) > 0)
            let cam_fade = 1.0 - smoothstep(0.25, 0.75, dot(R, V));
            let rough_fade = 1.0 - smoothstep(ssr_max_r * 0.45, ssr_max_r, rough);
            let grazing_fade = smoothstep(0.05, 0.22, NoV);
            ssr_conf = clamp(border_fade * cam_fade * rough_fade * grazing_fade, 0.0, 1.0);
        }
    }

    // =========================================================================
    // PART 4: Global Specular GI (VXR) — 1 Specular Voxel Cone + Skybox IBL + Blend + Spec Occ
    // =========================================================================
    let blend_c = clamp(ssr_conf * min(ssr_int, 1.0), 0.0, 1.0);
    var L_voxel_and_sky = vec3<f32>(0.0);

    // Early-out completely when SSR has a clean interior hit on a smooth surface
    if (blend_c < 0.99) {
        // GGX roughness-derived specular cone aperture with grazing-aware normal offset (prevents underside stippling)
        let spec_tan_half = max(0.035, tan(0.5 * clamp(rough * rough * 1.15, 0.04, 1.25)));
        let spec_origin = P + N * (voxel_size * (1.6 + 0.7 * (1.0 - NoV)));
        let spec_hit = trace_voxel_cone(spec_origin, R, spec_tan_half, 18, voxel_size, extent, voxel_center, jitter, 1.9, 0.55);
        let sky_spec = studio_env(R, rough) * ibl_scale;
        L_voxel_and_sky = spec_hit.rgb * u.gi_params0.z + (1.0 - spec_hit.a) * sky_spec;
    }

    // Clean non-additive confidence-weighted blend
    let L_spec = mix(L_voxel_and_sky, ssr_col * ssr_int, blend_c);

    // Lagarde 2014 specular occlusion
    let spec_occ_k = u.gi_params3.x;
    let spec_occ_raw = clamp(pow(NoV + ao, exp2(-16.0 * rough - 1.0)) - 1.0 + ao, 0.0, 1.0);
    var spec_occ = 1.0;
    if (spec_occ_k <= 1.0) {
        spec_occ = mix(1.0, spec_occ_raw, max(spec_occ_k, 0.0));
    } else {
        spec_occ = pow(max(spec_occ_raw, 1e-4), spec_occ_k);
    }

    // Hybrid VX + Screen-Space Contact/Detail Shadows (SSCS) toward primary directional light (no shadow maps)
    var sun_vis = 1.0;
    if (i32(u.light_count.x + 0.5) > 0 && u.lights_dir[0].w > 0.001) {
        let L0 = normalize(u.lights_dir[0].xyz);
        if (dot(N, L0) > 0.02) {
            let sun_origin = P + N * (voxel_size * 1.5) + L0 * (voxel_size * 0.75);
            let vx_vis = trace_sun_visibility(sun_origin, L0, voxel_size, extent, voxel_center, jitter);
            let cs_str = clamp(u.gi_params5.x, 0.0, 1.0);
            var sscs_vis = 1.0;
            if (cs_str > 0.001 && vx_vis > 0.02) {
                let raw_cs = trace_contact_shadow(
                    P, N, L0, uv, view_z, near_z, pixel_world,
                    max(u.gi_params5.y, 1e-5), max(u.gi_params5.z, 1e-5), jitter
                );
                sscs_vis = mix(1.0, raw_cs, cs_str);
            }
            sun_vis = min(vx_vis, sscs_vis);
        }
    }

    textureStore(out_gi_specular, vec2<i32>(gid.xy), vec4<f32>(L_spec * spec_occ, sun_vis));
}
