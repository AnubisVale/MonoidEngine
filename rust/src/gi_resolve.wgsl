// v11 Half-Resolution 4-Part Hybrid Diffuse + Specular GI Resolve:
//   Part 1: GTAO + Bent Normals + Jimenez multi-bounce colored AO (over Hi-Z depth pyramid)
//   Part 2: 5-Cone Diffuse Voxel Cone Tracing (starting at t_start = 1.5 * voxel_size -> Skybox IBL fallback)
//   Part 3: Hi-Z Screen-Space Reflections (roughness early-out + smooth confidence c)
//   Part 4: Single Specular Voxel Cone (early-out when c >= 0.99) + Skybox IBL + mix + Lagarde specular occlusion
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
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var t_hiz: texture_2d<f32>;            // R32Float Hi-Z min-depth pyramid (textureLoad only!)
@group(0) @binding(2) var t_normal_rough: texture_2d<f32>;   // Rgba16Float world normal + roughness
@group(0) @binding(3) var t_albedo_metal: texture_2d<f32>;   // Rgba16Float linear albedo + metallic
@group(0) @binding(4) var t_coat_ior: texture_2d<f32>;       // Rgba8Unorm clearcoat, cc_rough, ior, surface_mask
@group(0) @binding(5) var t_prev_hdr: texture_2d<f32>;       // Rgba16Float previous-frame pre-tonemap HDR
@group(0) @binding(6) var t_voxel: texture_3d<f32>;          // Rgba16Float 64^3 mipmapped radiance volume
@group(0) @binding(7) var s_linear: sampler;
@group(0) @binding(8) var out_gi_diffuse: texture_storage_2d<rgba16float, write>;
@group(0) @binding(9) var out_gi_specular: texture_storage_2d<rgba16float, write>;

const PI: f32 = 3.14159265359;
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

// Jimenez multi-bounce colored ambient occlusion approximation
fn multi_bounce_ao(ao: f32, albedo: vec3<f32>) -> vec3<f32> {
    let a = 2.0404 * albedo - vec3<f32>(0.3324);
    let b = -4.7951 * albedo + vec3<f32>(0.6417);
    let c = 2.7552 * albedo + vec3<f32>(0.6903);
    return max(vec3<f32>(ao), ((ao * a + b) * ao + c) * ao);
}

// Trace a single cone through the 64^3 mipmapped 3D radiance voxel volume.
// Returns vec4(accumulated_radiance_rgb, accumulated_opacity_a).
fn trace_voxel_cone(origin: vec3<f32>, dir: vec3<f32>, tan_half_angle: f32, max_steps: i32, voxel_size: f32, extent: f32, voxel_center: vec3<f32>) -> vec4<f32> {
    var acc = vec4<f32>(0.0);
    // Exact spatial handoff from GTAO: start at t_start = 1.5 * voxel_size along the cone
    var t = 1.5 * voxel_size;
    let max_t = extent * 0.85;
    let inv_extent = 1.0 / extent;

    for (var s = 0; s < max_steps; s = s + 1) {
        if (acc.a >= 0.96 || t > max_t) { break; }
        let diameter = max(voxel_size, 2.0 * tan_half_angle * t);
        let mip = clamp(log2(diameter / voxel_size), 0.0, 5.0);
        let pos = origin + dir * t;
        let uvw = (pos - voxel_center) * inv_extent + vec3<f32>(0.5);
        if (any(uvw < vec3<f32>(0.0)) || any(uvw > vec3<f32>(1.0))) {
            break;
        }
        let samp = textureSampleLevel(t_voxel, s_linear, uvw, mip);
        let remain = 1.0 - acc.a;
        acc = vec4<f32>(acc.rgb + remain * samp.rgb, acc.a + remain * samp.a);
        t = t + max(voxel_size * 0.75, diameter * 0.65);
    }
    return acc;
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

    // Master ECS GI toggle: when disabled, cleanly fall back to pure Skybox IBL for A/B comparison
    if (u.gi_params0.x < 0.5) {
        textureStore(out_gi_diffuse, vec2<i32>(gid.xy), vec4<f32>(irradiance(N) * ibl_scale, 1.0));
        textureStore(out_gi_specular, vec2<i32>(gid.xy), vec4<f32>(studio_env(R, rough) * ibl_scale, 0.0));
        return;
    }

    let extent = max(u.gi_params1.x, 2.0);
    let voxel_size = extent / VOXEL_DIM;
    let voxel_center = u.gi_params3.yzw;
    let jitter = ign(vec2<f32>(gid.xy) + vec2<f32>(u.light_count.w * 1.7, u.light_count.w * 2.3));

    // =========================================================================
    // PART 1: Screen-Space Diffuse GI — GTAO + Bent Normals (over Hi-Z pyramid)
    // =========================================================================
    let gtao_int = u.gi_params1.y;
    let gtao_rad = max(u.gi_params1.z, 0.05);
    let bent_k = clamp(u.gi_params1.w, 0.0, 1.0);

    let view_z = max(-(u.view_mat * vec4<f32>(P, 1.0)).z, 0.05);
    let proj_scale = abs(u.proj_mat[1][1]) * 0.5 * u.screen_params.y;
    let px_radius = clamp(gtao_rad * proj_scale / view_z, 2.0, 48.0);

    var ao_sum = 0.0;
    var bent_acc = N * 0.25;
    let slice_angle_step = PI / f32(GTAO_SLICES);

    for (var sl = 0; sl < GTAO_SLICES; sl = sl + 1) {
        let phi = (f32(sl) + jitter) * slice_angle_step;
        let dir_2d = vec2<f32>(cos(phi), sin(phi)) / u.screen_params.xy;

        var h_pos = -1.0; // max cos(horizon) on +side
        var h_neg = -1.0; // max cos(horizon) on -side

        for (var st = 1; st <= GTAO_STEPS; st = st + 1) {
            let frac = (f32(st) - 0.5 + 0.5 * jitter) / f32(GTAO_STEPS);
            let step_px = frac * px_radius;
            let hiz_mip = i32(clamp(floor(log2(max(step_px * 0.5, 1.0))), 0.0, 4.0));
            let delta_uv = dir_2d * step_px;

            // +side
            let uv_p = uv + delta_uv;
            if (all(uv_p >= vec2<f32>(0.0)) && all(uv_p <= vec2<f32>(1.0))) {
                let d_p = load_hiz(uv_p, hiz_mip);
                if (d_p < 0.99999) {
                    let sp = reconstruct_world_pos(uv_p, d_p) - P;
                    let dist = length(sp);
                    if (dist > 1e-4 && dist < gtao_rad * 2.0) {
                        let falloff = clamp(1.0 - (dist / (gtao_rad * 2.0)), 0.0, 1.0);
                        let c = dot(sp / dist, V);
                        h_pos = max(h_pos, mix(-1.0, c, falloff));
                    }
                }
            }
            // -side
            let uv_n = uv - delta_uv;
            if (all(uv_n >= vec2<f32>(0.0)) && all(uv_n <= vec2<f32>(1.0))) {
                let d_n = load_hiz(uv_n, hiz_mip);
                if (d_n < 0.99999) {
                    let sn = reconstruct_world_pos(uv_n, d_n) - P;
                    let dist = length(sn);
                    if (dist > 1e-4 && dist < gtao_rad * 2.0) {
                        let falloff = clamp(1.0 - (dist / (gtao_rad * 2.0)), 0.0, 1.0);
                        let c = dot(sn / dist, V);
                        h_neg = max(h_neg, mix(-1.0, c, falloff));
                    }
                }
            }
        }

        let ang_p = acos(clamp(h_pos, -1.0, 1.0));
        let ang_n = acos(clamp(h_neg, -1.0, 1.0));
        // Visible horizon arc normalized to [0, 1]
        let slice_vis = clamp((ang_p + ang_n) / PI, 0.0, 1.0);
        ao_sum = ao_sum + slice_vis;

        // Tilt bent normal away from the more-occluded side in world space
        let bias = (ang_p - ang_n) * 0.35;
        let cam_right = normalize(cross(u.cam_fwd.xyz, vec3<f32>(0.0, 1.0, 0.0)));
        let cam_up = normalize(cross(cam_right, u.cam_fwd.xyz));
        let slice_world = normalize(cam_right * cos(phi) - cam_up * sin(phi));
        bent_acc = bent_acc + (N + slice_world * bias) * slice_vis;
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

    // =========================================================================
    // PART 2: Global Diffuse GI — 5-Cone Voxel Cone Tracing + Skybox IBL
    // =========================================================================
    let basis = build_basis(N_bent);
    let diff_origin = P + N * (voxel_size * 0.5);
    let diff_tan_half = 0.57735027; // 60 deg full aperture
    let vox_diff_int = u.gi_params0.y;

    var cone_dirs = array<vec3<f32>, 5>(
        basis * vec3<f32>( 0.0,       0.0,       1.0),
        basis * vec3<f32>( 0.8660254, 0.0,       0.5),
        basis * vec3<f32>(-0.8660254, 0.0,       0.5),
        basis * vec3<f32>( 0.0,       0.8660254, 0.5),
        basis * vec3<f32>( 0.0,      -0.8660254, 0.5),
    );
    var cone_weights = array<f32, 5>(0.28, 0.18, 0.18, 0.18, 0.18);

    var diff_irrad = vec3<f32>(0.0);
    for (var ci = 0; ci < 5; ci = ci + 1) {
        let cd = normalize(cone_dirs[ci]);
        let hit = trace_voxel_cone(diff_origin, cd, diff_tan_half, 9, voxel_size, extent, voxel_center);
        let sky_fallback = irradiance(cd) * ibl_scale;
        let cone_rad = hit.rgb * vox_diff_int + (1.0 - hit.a) * sky_fallback;
        diff_irrad = diff_irrad + cone_rad * cone_weights[ci];
    }
    diff_irrad = diff_irrad * mb_ao;
    textureStore(out_gi_diffuse, vec2<i32>(gid.xy), vec4<f32>(diff_irrad, ao));

    // =========================================================================
    // PART 3: Screen-Space Specular GI — Hi-Z SSR (roughness early-out + conf c)
    // =========================================================================
    let ssr_int = u.gi_params2.x;
    let ssr_max_r = max(u.gi_params2.y, 0.05);
    let ssr_thick = max(u.gi_params2.z, 0.01);
    let ssr_border = max(u.gi_params2.w, 0.01);

    var ssr_col = vec3<f32>(0.0);
    var ssr_conf = 0.0;

    if (rough < ssr_max_r && ssr_int > 0.001) {
        let max_ray_dist = 8.0;
        let ssr_steps = 20;
        let step_dist = max_ray_dist / f32(ssr_steps);
        var ray_t = step_dist * (0.35 + 0.65 * jitter);
        var hit_uv = vec2<f32>(0.0);
        var found = false;

        for (var si = 0; si < ssr_steps; si = si + 1) {
            let rp = P + R * ray_t;
            let clip = u.view_proj * vec4<f32>(rp, 1.0);
            if (clip.w <= 0.001) { break; }
            let ndc = clip.xyz / clip.w;
            let r_uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
            if (any(r_uv < vec2<f32>(0.0)) || any(r_uv > vec2<f32>(1.0)) || ndc.z <= 0.0 || ndc.z >= 1.0) {
                break;
            }
            // Coarse Hi-Z test first, then refine at mip 0
            let hiz_d = load_hiz(r_uv, 1);
            if (ndc.z >= hiz_d) {
                let fine_d = load_hiz(r_uv, 0);
                if (ndc.z >= fine_d && fine_d < 0.99999) {
                    let hit_world = reconstruct_world_pos(r_uv, fine_d);
                    let thick_err = length(rp - hit_world);
                    if (thick_err < ssr_thick + ray_t * 0.04) {
                        hit_uv = r_uv;
                        found = true;
                        break;
                    }
                }
            }
            ray_t = ray_t + step_dist * (1.0 + f32(si) * 0.06);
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

    // Early-out completely when SSR has a clean interior hit on a smooth surface!
    if (blend_c < 0.99) {
        let spec_tan_half = max(0.06, rough * rough);
        let spec_origin = P + N * (voxel_size * 0.5);
        let spec_hit = trace_voxel_cone(spec_origin, R, spec_tan_half, 12, voxel_size, extent, voxel_center);
        let sky_spec = studio_env(R, rough) * ibl_scale;
        L_voxel_and_sky = spec_hit.rgb * u.gi_params0.z + (1.0 - spec_hit.a) * sky_spec;
    }

    // Clean confidence-weighted blend (never additive)
    let L_spec = mix(L_voxel_and_sky, ssr_col * ssr_int, blend_c);

    // Lagarde's specular occlusion: prevents sky/voxel reflection leaks in occluded crevices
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
