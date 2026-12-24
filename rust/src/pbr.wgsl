
// PBR visualizer shader: Cook-Torrance GGX + clearcoat + procedural HDR studio IBL.
struct Uniforms {
    view_proj: mat4x4<f32>,
    cam_pos: vec4<f32>,      // xyz camera position, w = time (s)
    cam_fwd: vec4<f32>,      // xyz camera forward, w = aspect (w/h)
    cam_params: vec4<f32>,   // Camera: x = exposure (linear multiplier), y = tan(fov_y / 2), z = unused, w = output_is_srgb
    light_count: vec4<f32>,  // x = number of active DirectionalLight entities (0..4)
    lights_dir: array<vec4<f32>, 4>, // DirectionalLight: xyz direction TO the light (from its Transform), w = intensity
    lights_col: array<vec4<f32>, 4>, // DirectionalLight: rgb linear color
    // Skybox component (procedural studio environment: background skybox + PBR IBL)
    sky_zenith: vec4<f32>,       // rgb, w = skybox enabled
    sky_horizon: vec4<f32>,
    sky_ground: vec4<f32>,
    sky_nadir: vec4<f32>,
    sky_horizon_band: vec4<f32>,
    sky_top: vec4<f32>,          // rgb overhead softbox, w = intensity
    sky_key: vec4<f32>,          // rgb key softbox, w = intensity
    sky_rim: vec4<f32>,          // rgb rim strip, w = intensity
    sky_strip: vec4<f32>,        // rgb left strip, w = intensity
    sky_floor: vec4<f32>,        // rgb floor bounce, w = intensity
    sky_params: vec4<f32>,       // x = sky intensity, y = IBL intensity, z = floor darkening, w = key softbox sharpness
};
@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var t_font: texture_2d<f32>;
@group(0) @binding(2) var s_font: sampler;

const PI: f32 = 3.14159265359;
const UI_IOR: f32 = 1.5; // dielectric IOR of in-world UI surfaces

struct VsOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) tangent: vec4<f32>,
    @location(3) uv: vec2<f32>,
    @location(4) mat_base: vec4<f32>,
    @location(5) mat_params: vec4<f32>,
    @location(6) mat_emissive: vec3<f32>,
};

// Cofactor matrix = det(M) * inverse-transpose(M): correct normal transform under any affine model.
fn cofactor3(m: mat3x3<f32>) -> mat3x3<f32> {
    let c0 = cross(m[1], m[2]);
    let c1 = cross(m[2], m[0]);
    let c2 = cross(m[0], m[1]);
    return mat3x3<f32>(c0, c1, c2);
}

@vertex
fn vs_main(
    // morph targets: A = beveled cube, B = 8-face diamond
    @location(0) pos_a: vec3<f32>,
    @location(1) normal_a: vec3<f32>,
    @location(2) tangent_a: vec4<f32>,
    @location(3) pos_b: vec3<f32>,
    @location(4) normal_b: vec3<f32>,
    @location(5) tangent_b: vec4<f32>,
    @location(6) uv: vec2<f32>,
    // per-instance model matrix (columns) + morph from the ECS engine snapshot
    @location(7) m0: vec4<f32>,
    @location(8) m1: vec4<f32>,
    @location(9) m2: vec4<f32>,
    @location(10) m3: vec4<f32>,
    @location(11) morph: f32,
    @location(12) pad: vec3<f32>,
    // v10 per-instance PbrMaterial: linear base color + metallic, roughness/clearcoat/cc_rough/ior, emissive
    @location(13) mat_base: vec4<f32>,
    @location(14) mat_params: vec4<f32>,
    @location(15) mat_emissive: vec4<f32>,
) -> VsOut {
    var o: VsOut;
    let m = clamp(morph, 0.0, 1.0);
    let pos = mix(pos_a, pos_b, m);
    let nrm = normalize(mix(normal_a, normal_b, m));
    let tan = normalize(mix(tangent_a.xyz, tangent_b.xyz, m));
    let model = mat4x4<f32>(m0, m1, m2, m3);
    let wp = model * vec4<f32>(pos, 1.0);
    let lin = mat3x3<f32>(m0.xyz, m1.xyz, m2.xyz);
    o.clip = u.view_proj * wp;
    o.world_pos = wp.xyz;
    o.normal = normalize(cofactor3(lin) * nrm);
    o.tangent = vec4<f32>(normalize(lin * tan), tangent_a.w);
    o.uv = uv;
    o.mat_base = mat_base;
    o.mat_params = mat_params;
    o.mat_emissive = mat_emissive.rgb;
    return o;
}

// ---------------- Environment ----------------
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
    // base gradient: sky above, horizon, darker ground with bounce (colors from the Skybox component)
    let sky = mix(u.sky_horizon.rgb, u.sky_zenith.rgb, smoothstep(0.0, 1.0, y));
    let ground = mix(u.sky_ground.rgb, u.sky_nadir.rgb, smoothstep(0.0, 1.0, -y));
    var col = mix(ground, sky, smoothstep(-0.08 - blur * 0.3, 0.08 + blur * 0.3, y));
    // horizon band
    col = col + u.sky_horizon_band.rgb * exp(-y * y * (18.0 / (1.0 + blur * 6.0)));
    // big overhead softbox (slightly blurred with roughness)
    let top = softbox(d, vec3<f32>(0.0, 1.0, 0.0), 0.55, blur);
    col = col + u.sky_top.rgb * top * u.sky_top.w / (1.0 + blur * 3.0);
    // key softbox, front-left
    let key = softbox(d, vec3<f32>(-0.6, 0.45, 0.7), max(u.sky_params.w, 0.01), blur);
    col = col + u.sky_key.rgb * key * u.sky_key.w / (1.0 + blur * 4.0);
    // rim strip, back-right
    let rim = softbox(d, vec3<f32>(0.75, 0.25, -0.6), 0.22, blur);
    col = col + u.sky_rim.rgb * rim * u.sky_rim.w / (1.0 + blur * 4.0);
    // thin vertical strip light left (nice streaks on metals)
    let strip_dir = normalize(vec3<f32>(-0.95, 0.1, -0.2));
    let sd = dot(d, strip_dir);
    let horiz = length(d - strip_dir * sd);
    let strip = (1.0 - smoothstep(0.05 + blur * 0.5, 0.16 + blur * 0.8, horiz)) * smoothstep(-0.6, -0.2, d.y) * (1.0 - smoothstep(0.5, 0.85, d.y));
    col = col + u.sky_strip.rgb * strip * u.sky_strip.w / (1.0 + blur * 5.0);
    // floor bounce panel
    let fl = softbox(d, vec3<f32>(0.2, -1.0, 0.4), 0.5, blur);
    col = col + u.sky_floor.rgb * fl * u.sky_floor.w / (1.0 + blur * 2.0);
    return col;
}

fn irradiance(n: vec3<f32>) -> vec3<f32> {
    // very rough environment ~= diffuse irradiance
    return studio_env(n, 1.0) * 0.55;
}

// ---------------- BRDF ----------------
fn D_GGX(NoH: f32, a: f32) -> f32 {
    let a2 = a * a;
    let f = (NoH * a2 - NoH) * NoH + 1.0;
    return a2 / (PI * f * f + 1e-7);
}

fn V_SmithGGXCorrelated(NoV: f32, NoL: f32, a: f32) -> f32 {
    let a2 = a * a;
    let gv = NoL * sqrt(NoV * NoV * (1.0 - a2) + a2);
    let gl = NoV * sqrt(NoL * NoL * (1.0 - a2) + a2);
    return 0.5 / max(gv + gl, 1e-6);
}

fn F_Schlick3(f0: vec3<f32>, VoH: f32) -> vec3<f32> {
    let f = pow(clamp(1.0 - VoH, 0.0, 1.0), 5.0);
    return f0 + (vec3<f32>(1.0) - f0) * f;
}
fn F_Schlick1(f0: f32, VoH: f32) -> f32 {
    let f = pow(clamp(1.0 - VoH, 0.0, 1.0), 5.0);
    return f0 + (1.0 - f0) * f;
}

// Karis analytic split-sum environment BRDF approximation
fn env_brdf(f0: vec3<f32>, rough: f32, NoV: f32) -> vec3<f32> {
    let c0 = vec4<f32>(-1.0, -0.0275, -0.572, 0.022);
    let c1 = vec4<f32>(1.0, 0.0425, 1.04, -0.04);
    let r = rough * c0 + c1;
    let a004 = min(r.x * r.x, exp2(-9.28 * NoV)) * r.x + r.y;
    let ab = vec2<f32>(-1.04, 1.04) * a004 + r.zw;
    return f0 * ab.x + vec3<f32>(ab.y);
}
fn env_brdf_scalar(f0: f32, rough: f32, NoV: f32) -> f32 {
    let r = env_brdf(vec3<f32>(f0), rough, NoV);
    return r.x;
}

fn aces(x: vec3<f32>) -> vec3<f32> {
    let a = 2.51; let b = 0.03; let c = 2.43; let d = 0.59; let e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}
fn linear_to_srgb(c: vec3<f32>) -> vec3<f32> {
    let lo = c * 12.92;
    let hi = 1.055 * pow(max(c, vec3<f32>(0.0)), vec3<f32>(1.0 / 2.4)) - 0.055;
    return select(hi, lo, c <= vec3<f32>(0.0031308));
}
fn finish_alpha(hdr: vec3<f32>, alpha: f32) -> vec4<f32> {
    var c = aces(hdr * u.cam_params.x);
    if (u.cam_params.w < 0.5) {
        c = linear_to_srgb(c);
    }
    return vec4<f32>(c, alpha);
}
fn finish(hdr: vec3<f32>) -> vec4<f32> {
    return finish_alpha(hdr, 1.0);
}

// Shared physical Cook-Torrance GGX + clearcoat + 3-light studio rig + Karis split-sum HDR IBL.
// Used by BOTH 3D meshes (fs_main) and in-world UI elements / SDF glyphs (fs_ui): zero unlit shaders.
fn eval_pbr(N: vec3<f32>, V: vec3<f32>, albedo: vec3<f32>, metallic: f32, rough_in: f32, cc: f32, cc_rough_in: f32, ior_in: f32) -> vec3<f32> {
    let rough = clamp(rough_in, 0.04, 1.0);
    let cc_rough = clamp(cc_rough_in, 0.04, 1.0);
    let ior = clamp(ior_in, 1.0, 2.5);
    let fd = (ior - 1.0) / (ior + 1.0);
    let dielectric_f0 = fd * fd;
    let F0 = mix(vec3<f32>(dielectric_f0), albedo, metallic);
    let diffuse_color = albedo * (1.0 - metallic);

    let NoV = clamp(dot(N, V), 1e-4, 1.0);
    let a = rough * rough;
    let R = reflect(-V, N);

    // ---- direct lighting: every active DirectionalLight entity (direction from its Transform) ----
    var direct = vec3<f32>(0.0);
    let n_lights = i32(u.light_count.x + 0.5);
    for (var k = 0; k < n_lights; k = k + 1) {
        let Lk = normalize(u.lights_dir[k].xyz);
        let light_col = u.lights_col[k].rgb * u.lights_dir[k].w;
        let NoL = clamp(dot(N, Lk), 0.0, 1.0);
        if (NoL <= 0.0) { continue; }
        let H = normalize(V + Lk);
        let NoH = clamp(dot(N, H), 0.0, 1.0);
        let VoH = clamp(dot(V, H), 0.0, 1.0);
        let D = D_GGX(NoH, a);
        let Vis = V_SmithGGXCorrelated(NoV, NoL, a);
        let F = F_Schlick3(F0, VoH);
        let spec = D * Vis * F;
        let diff = diffuse_color / PI;
        var c = (diff * (vec3<f32>(1.0) - F) + spec) * light_col * NoL;
        if (cc > 0.0) {
            let acc = cc_rough * cc_rough;
            let Dc = D_GGX(NoH, acc);
            let Vc = V_SmithGGXCorrelated(NoV, NoL, acc);
            let Fc = F_Schlick1(0.04, VoH);
            let coat = cc * Fc;
            c = c * (1.0 - coat) + vec3<f32>(Dc * Vc * coat) * light_col * NoL;
        }
        direct = direct + c;
    }

    let ibl_i = u.sky_params.y;
    let env_spec = studio_env(R, rough);
    let brdf = env_brdf(F0, rough, NoV);
    let spec_ibl = env_spec * brdf;
    let kD = (vec3<f32>(1.0) - F_Schlick3(F0, NoV)) * (1.0 - metallic);
    let diff_ibl = irradiance(N) * albedo * kD;
    var ibl = (spec_ibl + diff_ibl) * ibl_i;
    if (cc > 0.0) {
        let Fc = F_Schlick1(0.04, NoV) * cc;
        let coat_ibl = studio_env(R, cc_rough) * env_brdf_scalar(0.04, cc_rough, NoV) * ibl_i;
        ibl = ibl * (1.0 - Fc) + coat_ibl * cc;
    }
    return direct + ibl;
}

@fragment
fn fs_main(i: VsOut, @builtin(front_facing) ff: bool) -> @location(0) vec4<f32> {
    let V = normalize(u.cam_pos.xyz - i.world_pos);
    var N = normalize(i.normal);
    if (!ff) { N = -N; }

    // per-entity PbrMaterial from the instance buffer
    let metallic = clamp(i.mat_base.w, 0.0, 1.0);
    let rough = clamp(i.mat_params.x, 0.04, 1.0);
    let albedo = i.mat_base.rgb;
    let cc = clamp(i.mat_params.y, 0.0, 1.0);

    // same physical Cook-Torrance + clearcoat + DirectionalLight entities + Skybox IBL as the UI
    let pbr = eval_pbr(N, V, albedo, metallic, rough, cc, i.mat_params.z, i.mat_params.w);
    // physical HDR emission of this entity's PbrMaterial
    return finish(pbr + i.mat_emissive);
}

// ---------------- Skybox background ----------------
struct SkyOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) ndc: vec2<f32>,
};
@vertex
fn vs_sky(@builtin(vertex_index) vi: u32) -> SkyOut {
    var o: SkyOut;
    let x = f32(i32(vi & 1u) * 4 - 1);
    let y = f32(i32(vi & 2u) * 2 - 1);
    o.clip = vec4<f32>(x, y, 1.0, 1.0); // far plane
    o.ndc = vec2<f32>(x, y);
    return o;
}
@fragment
fn fs_sky(i: SkyOut) -> @location(0) vec4<f32> {
    let fwd = normalize(u.cam_fwd.xyz);
    let aspect = u.cam_fwd.w;
    let world_up = vec3<f32>(0.0, 1.0, 0.0);
    var right = normalize(cross(fwd, world_up));
    if (abs(fwd.y) > 0.999) { right = vec3<f32>(1.0, 0.0, 0.0); }
    let up = normalize(cross(right, fwd));
    let tan_half = u.cam_params.y; // tan(fov_y / 2) from the Camera component
    let dir = normalize(fwd + right * (i.ndc.x * aspect * tan_half) + up * (i.ndc.y * tan_half));
    var col = studio_env(dir, 0.0) * u.sky_params.x;
    // soft darkening toward the floor keeps the object grounded (Skybox.floor_darkening)
    col = col * mix(1.0, mix(0.55, 1.0, smoothstep(-0.9, 0.1, dir.y)), clamp(u.sky_params.z, 0.0, 1.0));
    if (u.sky_zenith.w < 0.5) {
        // skybox off: neutral dark studio backdrop gradient
        let g = 0.025 + 0.035 * smoothstep(-1.0, 1.0, i.ndc.y);
        col = vec3<f32>(g, g, g * 1.08);
    }
    return finish(col);
}


// ---------------- In-World Physical PBR + Emission UI (zero stencils, zero unlit) ----------------
struct UiInst {
    @location(0) m0: vec4<f32>,
    @location(1) m1: vec4<f32>,
    @location(2) m2: vec4<f32>,
    @location(3) m3: vec4<f32>,
    @location(4) color: vec4<f32>,        // linear albedo + alpha
    @location(5) emissive: vec4<f32>,     // HDR emissive rgb + mode (0 = rounded rect SDF, 1 = SDF glyph)
    @location(6) pbr_params: vec4<f32>,   // [metallic, roughness, corner_radius_px, border_width_px]
    @location(7) rect_size_uv: vec4<f32>, // [width_px, height_px, uv_min_x, uv_min_y]
    @location(8) uv_max_pos: vec4<f32>,   // [uv_max_x, uv_max_y, canvas_cx_px, canvas_cy_px]
    @location(9) clip_rect: vec4<f32>,    // [min_x, min_y, max_x, max_y] in Canvas local 2D px
    @location(10) border_color: vec4<f32>,
};

struct UiOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) local_uv: vec2<f32>,
    @location(3) canvas_px: vec2<f32>,
    @location(4) color: vec4<f32>,
    @location(5) emissive: vec4<f32>,
    @location(6) pbr_params: vec4<f32>,
    @location(7) rect_size_uv: vec4<f32>,
    @location(8) uv_max_pad: vec4<f32>,
    @location(9) clip_rect: vec4<f32>,
    @location(10) border_color: vec4<f32>,
};

@vertex
fn vs_ui(@builtin(vertex_index) vi: u32, inst: UiInst) -> UiOut {
    var quad = array<vec2<f32>, 6>(
        vec2<f32>(-0.5, -0.5),
        vec2<f32>( 0.5, -0.5),
        vec2<f32>( 0.5,  0.5),
        vec2<f32>(-0.5, -0.5),
        vec2<f32>( 0.5,  0.5),
        vec2<f32>(-0.5,  0.5),
    );
    let q = quad[vi];
    let uv = q + vec2<f32>(0.5, 0.5);
    let model = mat4x4<f32>(inst.m0, inst.m1, inst.m2, inst.m3);
    let wp = model * vec4<f32>(q.x, q.y, 0.0, 1.0);
    let lin = mat3x3<f32>(inst.m0.xyz, inst.m1.xyz, inst.m2.xyz);

    var o: UiOut;
    o.clip = u.view_proj * wp;
    o.world_pos = wp.xyz;
    o.normal = normalize(cofactor3(lin) * vec3<f32>(0.0, 0.0, 1.0));
    o.local_uv = uv;
    o.canvas_px = inst.uv_max_pos.zw + q * inst.rect_size_uv.xy;
    o.color = inst.color;
    o.emissive = inst.emissive;
    o.pbr_params = inst.pbr_params;
    o.rect_size_uv = inst.rect_size_uv;
    o.uv_max_pad = inst.uv_max_pos;
    o.clip_rect = inst.clip_rect;
    o.border_color = inst.border_color;
    return o;
}

@fragment
fn fs_ui(i: UiOut, @builtin(front_facing) ff: bool) -> @location(0) vec4<f32> {
    // Sample SDF font atlas in uniform control flow before any discard/branching.
    let glyph_uv = mix(i.rect_size_uv.zw, i.uv_max_pad.xy, vec2<f32>(i.local_uv.x, 1.0 - i.local_uv.y));
    let sdf_tex = textureSample(t_font, s_font, glyph_uv).r;
    let sdf_fw = max(fwidth(sdf_tex) * 0.75, 0.03);

    // Analytic Canvas-space clipping (zero stencils) with 1px smooth anti-aliased edge.
    let p = i.canvas_px;
    let cr = i.clip_rect;
    let clip_dist = max(max(cr.x - p.x, p.x - cr.z), max(cr.y - p.y, p.y - cr.w));
    let clip_alpha = 1.0 - smoothstep(-0.5, 0.5, clip_dist);

    // Rounded-rect SDF (nine-slice replacement) computed in pixel space.
    let sz = i.rect_size_uv.xy;
    let q = (i.local_uv - vec2<f32>(0.5, 0.5)) * sz;
    let half_sz = sz * 0.5;
    let radius = min(i.pbr_params.z, min(half_sz.x, half_sz.y));
    let d_vec = abs(q) - (half_sz - vec2<f32>(radius));
    let box_dist = length(max(d_vec, vec2<f32>(0.0))) + min(max(d_vec.x, d_vec.y), 0.0) - radius;
    let box_aa = max(fwidth(box_dist), 0.5);

    var albedo = i.color.rgb;
    var alpha = 0.0;
    var emissive = i.emissive.rgb;

    if (i.emissive.w < 0.5) {
        // Mode 0: Rounded-rect SDF / nine-slice panel, track, knob, or button
        let shape_a = 1.0 - smoothstep(-box_aa, box_aa, box_dist);
        let bw = i.pbr_params.w;
        var base_a = i.color.a;
        if (bw > 0.0) {
            let border_t = smoothstep(-bw - box_aa, -bw + box_aa, box_dist);
            albedo = mix(albedo, i.border_color.rgb, border_t * i.border_color.a);
            base_a = mix(base_a, max(base_a, i.border_color.a), border_t);
            emissive = emissive * (1.0 - border_t * 0.5);
        }
        alpha = base_a * shape_a * clip_alpha;
    } else {
        // Mode 1: SDF text glyph
        let glyph_a = smoothstep(0.5 - sdf_fw, 0.5 + sdf_fw, sdf_tex);
        alpha = i.color.a * glyph_a * clip_alpha;
    }

    if (alpha < 0.01) {
        discard;
    }

    let V = normalize(u.cam_pos.xyz - i.world_pos);
    var N = normalize(i.normal);
    if (!ff) { N = -N; }

    // Physical PBR shading + physical HDR emissive radiance -> ACES tone mapping.
    let pbr = eval_pbr(N, V, albedo, i.pbr_params.x, i.pbr_params.y, 0.0, 0.1, UI_IOR);
    return finish_alpha(pbr + emissive, alpha);
}
