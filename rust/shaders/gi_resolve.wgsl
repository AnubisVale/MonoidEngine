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
    gi_params4: vec4<f32>,     // x = gtgi_intensity, y = gtgi_thickness, zw = unused
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var t_hiz: texture_2d<f32>;
@group(0) @binding(2) var t_normal_rough: texture_2d<f32>;
@group(0) @binding(3) var t_albedo_metal: texture_2d<f32>;
@group(0) @binding(4) var t_coat_ior: texture_2d<f32>;
@group(0) @binding(5) var t_prev_hdr: texture_2d<f32>;
@group(0) @binding(6) var t_voxel: texture_3d<f32>;
@group(0) @binding(7) var s_linear: sampler;
@group(0) @binding(8) var out_gi_diffuse: texture_storage_2d<rgba16float, write>;
@group(0) @binding(9) var out_gi_specular: texture_storage_2d<rgba16float, write>;

const PI: f32 = 3.14159265359;
const HALF_PI: f32 = 1.57079632679;
const VOXEL_DIM: f32 = 64.0;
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
    return studio_env(n, 1.0) * 0.55;
}

fn ign(p: vec2<f32>) -> f32 {
    return fract(52.9829189 * fract(dot(p, vec2<f32>(0.06711056, 0.00583715))));
}

fn linearize_depth(ndc_z: f32) -> f32 {
    let near = max(u.cam_params.z, 1e-3);
    let far = max(u.light_count.z, near * 2.0);
    // RH perspective (glam::Mat4::perspective_rh maps z in [0, 1])
    return (near * far) / max(far - ndc_z * (far - near), 1e-5);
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
) -> vec4<f32> {
    var acc = vec3<f32>(0.0);
    var alpha = 0.0;
    var occ = 0.0;
    // Clear the emitter's own voxel shell with subtle IGN jitter to eliminate slice banding
    var t = t_start_mult * voxel_size * (0.85 + 0.30 * jitter);
    let max_t = extent * 0.85;
    let inv_extent = 1.0 / extent;
    let inv_voxel_size = 1.0 / voxel_size;

    for (var s = 0; s < max_steps; s = s + 1) {
        if (occ >= 0.985 || t > max_t) { break; }
        let diameter = max(voxel_size, 2.0 * tan_half_angle * t);
        let mip = clamp(log2(max(1.0, diameter * inv_voxel_size)), 0.0, 5.0);
        let pos = origin + dir * t;
        let uvw = (pos - voxel_center) * inv_extent + vec3<f32>(0.5);
        if (any(uvw < vec3<f32>(0.0)) || any(uvw > vec3<f32>(1.0))) {
            break;
        }
        // Finer steps (0.5 diameter) reduce slice banding on glossy reflections.
        let dt = max(voxel_size * 0.5, diameter * 0.5);
        let samp = textureSampleLevel(t_voxel, s_linear, uvw, mip);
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

fn project_to_uv_and_lin_z(wp: vec3<f32>) -> vec3<f32> {
    let vp = u.view_mat * vec4<f32>(wp, 1.0);
    let lin_z = -vp.z;
    let clip = u.proj_mat * vp;
    let inv_w = 1.0 / max(abs(clip.w), 1e-6);
    let ndc = clip.xyz * inv_w;
    let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    return vec3<f32>(uv, lin_z);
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

    let extent = max(u.gi_params1.x, 2.0);
    let voxel_size = extent / VOXEL_DIM;
    let voxel_center = u.gi_params3.yzw;
    // Spatial IGN jitter (temporally stable — no frame-to-frame shimmer without TAA)
    let jitter = ign(vec2<f32>(gid.xy));

    // =========================================================================
    // PART 1: Visibility Bitmask SSGI / GTGI (Therrien & Levesque 2023)
    //         32-bit u32 sector bitmask per slice -> thin-surface-aware AO,
    //         bent normal from unoccluded sectors, AND near-field diffuse bounce
    // =========================================================================
    let gtao_int = u.gi_params1.y;
    let gtao_rad = max(u.gi_params1.z, 0.05);
    let bent_k = clamp(u.gi_params1.w, 0.0, 1.0);
    let gtgi_int = max(u.gi_params4.x, 0.0);
    let gtgi_thick = max(u.gi_params4.y, 0.02);

    let view_z = max(-(u.view_mat * vec4<f32>(P, 1.0)).z, 0.05);
    let proj_scale = abs(u.proj_mat[1][1]) * 0.5 * u.screen_params.y;
    let px_radius = clamp(gtao_rad * proj_scale / view_z, 2.0, 48.0);

    let cam_right = normalize(cross(u.cam_fwd.xyz, vec3<f32>(0.0, 1.0, 0.0)));
    let cam_up = normalize(cross(cam_right, u.cam_fwd.xyz));

    var ao_sum = 0.0;
    var bent_acc = N * 0.15;
    var gtgi_sum = vec3<f32>(0.0);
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

        var vis_mask: u32 = 0u;
        var gtgi_slice = vec3<f32>(0.0);

        for (var side_i = 0; side_i < 2; side_i = side_i + 1) {
            let side = select(-1.0, 1.0, side_i == 0);
            for (var st = 1; st <= GTAO_STEPS; st = st + 1) {
                let frac = (f32(st) - 0.5 + 0.5 * jitter) / f32(GTAO_STEPS);
                let step_px = frac * px_radius;
                let hiz_mip = i32(clamp(floor(log2(max(step_px * 0.5, 1.0))), 0.0, 4.0));
                let uv_s = uv + dir_2d * (side * step_px);

                if (any(uv_s < vec2<f32>(0.0)) || any(uv_s > vec2<f32>(1.0))) { continue; }
                let d_s = load_hiz(uv_s, hiz_mip);
                if (d_s >= 0.99999) { continue; }

                let delta = reconstruct_world_pos(uv_s, d_s) - P;
                let dist = length(delta);
                if (dist <= 1e-4 || dist >= gtao_rad) { continue; }

                let r_ratio = dist / gtao_rad;
                let falloff = clamp(1.0 - r_ratio * r_ratio, 0.0, 1.0);

                // Project front & thickness-offset back of the sample onto the slice hemisphere
                let v_front = delta / dist;
                let v_back = normalize(delta - V * gtgi_thick);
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

                let new_bits = sample_mask & (~vis_mask);
                vis_mask = vis_mask | sample_mask;

                // High-frequency near-field diffuse GI from newly covered sectors
                if (new_bits != 0u && gtgi_int > 0.001) {
                    let s_xy = clamp(vec2<i32>(uv_s * u.screen_params.xy), vec2<i32>(0), full_dims - vec2<i32>(1));
                    let n_emit_raw = textureLoad(t_normal_rough, s_xy, 0).xyz;
                    let n_emit_len = length(n_emit_raw);
                    if (n_emit_len > 0.1) {
                        let n_emit = n_emit_raw / n_emit_len;
                        let n_recv_dot = max(dot(N, v_front), 0.0);
                        let n_emit_dot = max(dot(n_emit, -v_front), 0.0);
                        if (n_recv_dot > 0.0 && n_emit_dot > 0.0) {
                            let sector_w = f32(countOneBits(new_bits)) / 32.0;
                            let emit_rad = min(textureSampleLevel(t_prev_hdr, s_linear, uv_s, 0.0).rgb, vec3<f32>(10.0));
                            gtgi_slice = gtgi_slice + emit_rad * (sector_w * n_recv_dot * n_emit_dot * falloff * proj_n_len);
                        }
                    }
                }
            }
        }

        // Occlusion from 32-bit visibility bitmask
        let slice_occ = f32(countOneBits(vis_mask)) / 32.0;
        let slice_vis = clamp(1.0 - slice_occ * proj_n_len, 0.0, 1.0);
        ao_sum = ao_sum + slice_vis;
        gtgi_sum = gtgi_sum + gtgi_slice;

        // Bent normal accumulated from the unoccluded sectors (~vis_mask) in 4 angular quadrants
        let unocc_mask = ~vis_mask;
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
    let gtgi_irrad = (gtgi_sum / f32(GTAO_SLICES)) * PI * gtgi_int;

    // =========================================================================
    // PART 2: Global Diffuse GI — 5-Cone Voxel Cone Tracing + Skybox IBL
    // =========================================================================
    let basis = build_basis(N_bent);
    let diff_origin = P + N * (voxel_size * 1.2);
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

    // Units: cones return the cosine-weighted average incoming RADIANCE L_avg; the irradiance is
    // E = PI * L_avg, and the Lambertian composite multiplies by albedo/PI * E = albedo * L_avg.
    // The sky fallback must therefore be the sky RADIANCE (studio_env), not irradiance(n) =
    // 0.55 * studio_env, which previously dimmed sky/ambient by 0.55 wherever cones escaped.
    var diff_vox = vec3<f32>(0.0);
    var diff_sky = vec3<f32>(0.0);
    for (var ci = 0; ci < 5; ci = ci + 1) {
        let cd = normalize(cone_dirs[ci]);
        let hit = trace_voxel_cone(diff_origin, cd, diff_tan_half, 16, voxel_size, extent, voxel_center, jitter, 1.2);
        let sky_fallback = studio_env(cd, 1.0) * ibl_scale;
        diff_vox = diff_vox + hit.rgb * vox_diff_int * cone_weights[ci];
        diff_sky = diff_sky + (1.0 - hit.a) * sky_fallback * cone_weights[ci];
    }
    // Voxel cones already integrate occlusion, so GTAO only modulates the sky/ambient part and
    // the near-field GTGI; multiplying the voxel bounce by AO darkened it a second time.
    var diff_irrad = diff_vox + (diff_sky + gtgi_irrad) * mb_ao;
    textureStore(out_gi_diffuse, vec2<i32>(gid.xy), vec4<f32>(diff_irrad, ao));

    // =========================================================================
    // PART 3: Hi-Z SSR (Linear View-Space Depth + Normal Bias + 6-Step Binary Search)
    // =========================================================================
    let ssr_int = u.gi_params2.x;
    let ssr_max_r = max(u.gi_params2.y, 0.05);
    let ssr_thick = max(u.gi_params2.z, 0.01);
    let ssr_border = max(u.gi_params2.w, 0.01);

    var ssr_col = vec3<f32>(0.0);
    var ssr_conf = 0.0;

    if (rough < ssr_max_r && ssr_int > 0.001) {
        // View-distance-scaled normal bias kills grazing self-intersection acne
        let normal_bias = max(0.015, view_z * 0.004);
        let ray_origin = P + N * normal_bias;

        // Clip reflection ray against the camera near plane
        let near_z = max(u.cam_params.z, 1e-3);
        let r_view_z = (u.view_mat * vec4<f32>(R, 0.0)).z; // negative = going away from camera
        let o_view_z = (u.view_mat * vec4<f32>(ray_origin, 1.0)).z;
        var max_ray_dist = 10.0;
        if (r_view_z > 1e-4) {
            // Ray moves toward camera: clip before reaching z = -near_z * 1.1
            let t_near = (-near_z * 1.1 - o_view_z) / r_view_z;
            max_ray_dist = min(max_ray_dist, max(t_near, 0.0));
        }

        let ssr_steps = 36;
        let base_step = max_ray_dist / f32(ssr_steps);
        var prev_t = 0.0;
        var curr_t = base_step * (0.20 + 0.65 * jitter);
        var hit_uv = vec2<f32>(0.0);
        var found = false;

        if (max_ray_dist > 0.05) {
            for (var si = 0; si < ssr_steps; si = si + 1) {
                if (curr_t > max_ray_dist) { break; }
                let rp = ray_origin + R * curr_t;
                let proj = project_to_uv_and_lin_z(rp);
                let r_uv = proj.xy;
                let ray_lin_z = proj.z;

                if (any(r_uv < vec2<f32>(0.0)) || any(r_uv > vec2<f32>(1.0)) || ray_lin_z <= near_z) {
                    break;
                }

                // Require >= 2.5 full-res pixels of screen travel to eliminate self-intersection
                let px_travel = length((r_uv - uv) * u.screen_params.xy);
                if (px_travel >= 2.5) {
                    // Coarse Hi-Z mip 1 linear depth test
                    let hiz_d = load_hiz(r_uv, 1);
                    let hiz_lin_z = linearize_depth(hiz_d);
                    if (ray_lin_z >= hiz_lin_z) {
                        // Fine mip 0 linear depth test
                        let fine_d = load_hiz(r_uv, 0);
                        if (fine_d < 0.99999) {
                            let fine_lin_z = linearize_depth(fine_d);
                            let delta_z = ray_lin_z - fine_lin_z;
                            let step_len = max(curr_t - prev_t, base_step * 0.5);
                            let bracket_thick = max(ssr_thick * 2.0, step_len * 1.15);
                            if (delta_z >= 0.0 && delta_z < bracket_thick) {
                                // 6-iteration binary search refinement between prev_t and curr_t
                                var lo = prev_t;
                                var hi = curr_t;
                                var best_uv = r_uv;
                                var best_err = delta_z;
                                for (var bi = 0; bi < 6; bi = bi + 1) {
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
                                // Final strict linear-depth thickness + surface/backface validation (kills double-sliced ghosts)
                                let hit_xy = clamp(vec2<i32>(best_uv * u.screen_params.xy), vec2<i32>(0), full_dims - vec2<i32>(1));
                                let hit_mask = textureLoad(t_coat_ior, hit_xy, 0).a;
                                let hit_n_raw = textureLoad(t_normal_rough, hit_xy, 0).xyz;
                                let hit_n_len = length(hit_n_raw);
                                let hit_n = select(vec3<f32>(0.0, 1.0, 0.0), hit_n_raw / max(hit_n_len, 1e-5), hit_n_len > 0.1);
                                let front_facing_hit = dot(R, hit_n) <= 0.15;
                                if (hit_mask >= 0.5 && front_facing_hit && best_err >= 0.0 && best_err < ssr_thick + (hi - lo) * 1.5) {
                                    hit_uv = best_uv;
                                    found = true;
                                    break;
                                }
                            }
                        }
                    }
                }
                prev_t = curr_t;
                curr_t = curr_t + base_step * (0.55 + f32(si) * 0.035);
            }
        }

        if (found) {
            ssr_col = textureSampleLevel(t_prev_hdr, s_linear, hit_uv, 0.0).rgb;
            let edge_d = min(min(hit_uv.x, 1.0 - hit_uv.x), min(hit_uv.y, 1.0 - hit_uv.y));
            let border_fade = smoothstep(0.0, ssr_border, edge_d);
            // Fade out rays reflecting back toward the camera (dot(R, V) > 0)
            let cam_fade = 1.0 - smoothstep(0.25, 0.75, dot(R, V));
            let rough_fade = 1.0 - smoothstep(ssr_max_r * 0.55, ssr_max_r, rough);
            ssr_conf = clamp(border_fade * cam_fade * rough_fade, 0.0, 1.0);
        }
    }

    // =========================================================================
    // PART 4: Global Specular GI — 1 Specular Voxel Cone + Skybox IBL + Blend + Spec Occ
    // =========================================================================
    let blend_c = clamp(ssr_conf * min(ssr_int, 1.0), 0.0, 1.0);
    var L_voxel_and_sky = vec3<f32>(0.0);

    // Early-out completely when SSR has a clean interior hit on a smooth surface
    if (blend_c < 0.99) {
        // GGX roughness-derived specular cone aperture
        let spec_tan_half = max(0.035, tan(0.5 * clamp(rough * rough * 1.15, 0.04, 1.25)));
        let spec_origin = P + N * (voxel_size * 1.25);
        let spec_hit = trace_voxel_cone(spec_origin, R, spec_tan_half, 32, voxel_size, extent, voxel_center, jitter, 1.6);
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

    textureStore(out_gi_specular, vec2<i32>(gid.xy), vec4<f32>(L_spec * spec_occ, blend_c));
}
