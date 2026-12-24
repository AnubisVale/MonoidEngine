// v14 Bilateral Upsample + Fdez-Aguera Multi-Scattering Energy-Conserving IBL Composite + ACES.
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
@group(0) @binding(1) var t_direct_hdr: texture_2d<f32>;
@group(0) @binding(2) var t_normal_rough: texture_2d<f32>;
@group(0) @binding(3) var t_albedo_metal: texture_2d<f32>;
@group(0) @binding(4) var t_coat_ior: texture_2d<f32>;
@group(0) @binding(5) var t_hiz: texture_2d<f32>;
@group(0) @binding(6) var t_gi_diffuse: texture_2d<f32>;
@group(0) @binding(7) var t_gi_specular: texture_2d<f32>;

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

fn env_brdf_ab(rough: f32, NoV: f32) -> vec2<f32> {
    let c0 = vec4<f32>(-1.0, -0.0275, -0.572, 0.022);
    let c1 = vec4<f32>(1.0, 0.0425, 1.04, -0.04);
    let r = rough * c0 + c1;
    let a004 = min(r.x * r.x, exp2(-9.28 * NoV)) * r.x + r.y;
    return clamp(vec2<f32>(-1.04, 1.04) * a004 + r.zw, vec2<f32>(0.0), vec2<f32>(1.0));
}

fn linearize_depth(ndc_z: f32) -> f32 {
    let near = max(u.cam_params.z, 1e-5);
    let far = max(u.light_count.z, near * 2.0);
    return (near * far) / max(far - ndc_z * (far - near), 1e-7);
}

fn reconstruct_world_pos(uv: vec2<f32>, depth: f32) -> vec3<f32> {
    let ndc = vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, depth, 1.0);
    let hp = u.inv_view_proj * ndc;
    return hp.xyz / max(abs(hp.w), 1e-6);
}

fn camera_view_dir(uv: vec2<f32>) -> vec3<f32> {
    let ndc = vec2<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0);
    let fwd = normalize(u.cam_fwd.xyz);
    let aspect = u.cam_fwd.w;
    let world_up = vec3<f32>(0.0, 1.0, 0.0);
    var right = normalize(cross(fwd, world_up));
    if (abs(fwd.y) > 0.999) { right = vec3<f32>(1.0, 0.0, 0.0); }
    let up = normalize(cross(right, fwd));
    let tan_half = u.cam_params.y;
    return -normalize(fwd + right * (ndc.x * aspect * tan_half) + up * (ndc.y * tan_half));
}

struct FsqOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_fsq(@builtin(vertex_index) vi: u32) -> FsqOut {
    var o: FsqOut;
    let x = f32(i32(vi & 1u) * 4 - 1);
    let y = f32(i32(vi & 2u) * 2 - 1);
    o.clip = vec4<f32>(x, y, 0.0, 1.0);
    o.uv = vec2<f32>(x * 0.5 + 0.5, 0.5 - y * 0.5);
    return o;
}

// Pass A: Bilateral upsample (when GI enabled) + Fdez-Aguera multi-scattering IBL composite -> lit_hdr
@fragment
fn fs_composite(i: FsqOut) -> @location(0) vec4<f32> {
    let full_dims = vec2<i32>(i32(u.screen_params.x + 0.5), i32(u.screen_params.y + 0.5));
    let xy = clamp(vec2<i32>(i.clip.xy), vec2<i32>(0), full_dims - vec2<i32>(1));
    let direct = textureLoad(t_direct_hdr, xy, 0).rgb;
    let coat_ior = textureLoad(t_coat_ior, xy, 0);

    if (coat_ior.a < 0.5) {
        return vec4<f32>(direct, 1.0);
    }

    let nr = textureLoad(t_normal_rough, xy, 0);
    let am = textureLoad(t_albedo_metal, xy, 0);
    let N = normalize(nr.xyz);
    let rough = clamp(nr.w, 0.04, 1.0);
    let albedo = am.rgb;
    let metallic = clamp(am.a, 0.0, 1.0);
    let cc = coat_ior.x;
    let cc_rough = clamp(coat_ior.y, 0.04, 1.0);
    let ior = 1.0 + coat_ior.z * 1.5;

    var gi_diff = vec3<f32>(0.0);
    var ao = 1.0;
    var gi_spec = vec3<f32>(0.0);
    var sun_vis = 1.0;
    var V = vec3<f32>(0.0, 0.0, 1.0);

    if (u.gi_params0.x >= 0.5) {
        let depth = textureLoad(t_hiz, xy, 0).r;
        let lin_z = linearize_depth(depth);
        let P = reconstruct_world_pos(i.uv, depth);
        V = normalize(u.cam_pos.xyz - P);

        // 2x2 linear-depth + normal bilateral upsample from half-res GI buffers
        let half_dims = vec2<i32>(i32(u.screen_params.z + 0.5), i32(u.screen_params.w + 0.5));
        let hf = vec2<f32>(xy) * 0.5 - vec2<f32>(0.25);
        let h0 = vec2<i32>(floor(hf));
        let f = clamp(hf - vec2<f32>(h0), vec2<f32>(0.0), vec2<f32>(1.0));

        var diff_acc = vec4<f32>(0.0);
        var spec_acc = vec4<f32>(0.0);
        var w_sum = 0.0;
        var max_norm_match = 0.0;
        let inv_lin_z = 1.0 / max(lin_z, 1e-5);

        for (var dy = 0; dy < 2; dy = dy + 1) {
            for (var dx = 0; dx < 2; dx = dx + 1) {
                let hc = clamp(h0 + vec2<i32>(dx, dy), vec2<i32>(0), half_dims - vec2<i32>(1));
                let f_xy = min(hc * 2, full_dims - vec2<i32>(1));
                let h_mask = textureLoad(t_coat_ior, f_xy, 0).a;
                if (h_mask < 0.5) { continue; }
                let hd = textureLoad(t_hiz, f_xy, 0).r;
                let h_lin_z = linearize_depth(hd);
                let hn_raw = textureLoad(t_normal_rough, f_xy, 0).xyz;
                let hn_len = length(hn_raw);
                let hn = select(N, hn_raw / max(hn_len, 1e-5), hn_len > 0.1);
                let n_dot = max(dot(N, hn), 0.0);
                let bil_x = select(1.0 - f.x, f.x, dx == 1);
                let bil_y = select(1.0 - f.y, f.y, dy == 1);
                let rel_dz = abs(lin_z - h_lin_z) * inv_lin_z;
                let w_depth = exp(-rel_dz * 30.0);
                let w_norm = pow(n_dot, 8.0);
                if (rel_dz < 0.06) {
                    max_norm_match = max(max_norm_match, n_dot);
                }
                let w = bil_x * bil_y * w_depth * w_norm;
                diff_acc = diff_acc + textureLoad(t_gi_diffuse, hc, 0) * w;
                spec_acc = spec_acc + textureLoad(t_gi_specular, hc, 0) * w;
                w_sum = w_sum + w;
            }
        }

        if (w_sum > 1e-4) {
            let inv_w = 1.0 / w_sum;
            gi_diff = diff_acc.rgb * inv_w;
            ao = clamp(diff_acc.a * inv_w, 0.0, 1.0);
            gi_spec = spec_acc.rgb * inv_w;
            sun_vis = clamp(spec_acc.a * inv_w, 0.0, 1.0);
            // Only evaluate analytical IBL fallback on narrow normal-mismatched bevels (~5% of pixels)
            if (max_norm_match < 0.94) {
                let bevel_trust = smoothstep(0.76, 0.94, max_norm_match);
                let R_fallback = reflect(-V, N);
                let env_diff_fb = irradiance(N) * u.sky_params.y;
                let env_spec_fb = studio_env(R_fallback, rough) * u.sky_params.y;
                gi_diff = mix(env_diff_fb, gi_diff, bevel_trust);
                ao = mix(1.0, ao, bevel_trust);
                gi_spec = mix(env_spec_fb, gi_spec, bevel_trust);
            }
        } else {
            let R_fallback = reflect(-V, N);
            gi_diff = irradiance(N) * u.sky_params.y;
            ao = 1.0;
            gi_spec = studio_env(R_fallback, rough) * u.sky_params.y;
        }
    } else {
        // GI disabled: Render Graph culled Hi-Z / Voxel / GI Resolve; evaluate pure Studio IBL cleanly.
        V = camera_view_dir(i.uv);
        let R_env = reflect(-V, N);
        gi_diff = irradiance(N) * u.sky_params.y;
        gi_spec = studio_env(R_env, rough) * u.sky_params.y;
        ao = 1.0;
    }

    // Fdez-Aguera (2019) Multiple-Scattering IBL (exact white-furnace energy conservation)
    let NoV = clamp(dot(N, V), 1e-4, 1.0);
    let fd = (ior - 1.0) / (ior + 1.0);
    let F0 = mix(vec3<f32>(fd * fd), albedo, metallic);
    let F90 = vec3<f32>(1.0);

    let ab = env_brdf_ab(rough, NoV);
    let F_ssEss = F0 * ab.x + F90 * ab.y;
    let E_ms = max(0.0, 1.0 - (ab.x + ab.y));
    let F_avg = F0 + (vec3<f32>(1.0) - F0) / 21.0;
    let F_ms = F_ssEss * F_avg / max(vec3<f32>(1e-4), vec3<f32>(1.0) - E_ms * (vec3<f32>(1.0) - F_avg));
    let kS = F_ssEss + F_ms * E_ms;
    let kD = max(vec3<f32>(0.0), vec3<f32>(1.0) - kS) * (1.0 - metallic);

    var indirect = gi_diff * albedo * kD + gi_spec * kS;
    if (cc > 0.001) {
        let R = reflect(-V, N);
        let ab_coat = env_brdf_ab(cc_rough, NoV);
        let Fc_env = 0.04 * ab_coat.x + ab_coat.y;
        let coat_occ = clamp(pow(NoV + ao, exp2(-16.0 * cc_rough - 1.0)) - 1.0 + ao, 0.0, 1.0);
        let coat_sky = studio_env(R, cc_rough) * u.sky_params.y * coat_occ;
        let coat_rad = select(coat_sky, mix(gi_spec, coat_sky, smoothstep(0.35, 0.85, abs(cc_rough - rough))), u.gi_params0.x >= 0.5);
        indirect = indirect * (1.0 - cc * Fc_env) + coat_rad * Fc_env * cc;
    }

    // Apply hybrid VX + screen-space contact sun visibility only to the non-emissive direct-lit fraction (emissive panels stay full brightness)
    let shadowable = clamp((coat_ior.a - 0.55) / 0.45, 0.0, 1.0);
    let direct_vis = mix(1.0, mix(0.15, 1.0, sun_vis), shadowable);
    return vec4<f32>(direct * direct_vis + indirect, 1.0);
}

// Pass B: ACES Filmic Tone-Map + optional sRGB encode to swapchain
@group(0) @binding(1) var t_lit_hdr: texture_2d<f32>;

fn aces(x: vec3<f32>) -> vec3<f32> {
    let a = 2.51; let b = 0.03; let c = 2.43; let d = 0.59; let e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}
fn linear_to_srgb(c: vec3<f32>) -> vec3<f32> {
    let lo = c * 12.92;
    let hi = 1.055 * pow(max(c, vec3<f32>(0.0)), vec3<f32>(1.0 / 2.4)) - 0.055;
    return select(hi, lo, c <= vec3<f32>(0.0031308));
}

@fragment
fn fs_tonemap(i: FsqOut) -> @location(0) vec4<f32> {
    let full_dims = vec2<i32>(i32(u.screen_params.x + 0.5), i32(u.screen_params.y + 0.5));
    let xy = clamp(vec2<i32>(i.clip.xy), vec2<i32>(0), full_dims - vec2<i32>(1));
    let hdr = textureLoad(t_lit_hdr, xy, 0).rgb;
    var c = aces(hdr * u.cam_params.x);
    if (u.cam_params.w < 0.5) {
        c = linear_to_srgb(c);
    }
    return vec4<f32>(c, 1.0);
}
