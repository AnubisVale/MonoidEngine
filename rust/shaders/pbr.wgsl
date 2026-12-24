// v14 MRT Forward PBR + Emission Pass (Maximally Physically-Based Multi-Layer BSDF + G-buffer).
// Layers: Multi-Scattering GGX (Turquin 2019), Height-Correlated Isotropic & Anisotropic GGX
// (Heitz 2014 / Burley 2012), Frostbite Rough Diffuse (Lagarde 2014), Dielectric Specular Control
// (KHR_materials_specular), Physical Clearcoat (Kelemen), Microfiber Sheen (Estevez & Kulla 2017),
// Thin-Film Iridescence (Belcour & Barla 2017), Subsurface Wrap + Back-Scattering.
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
};

struct MaterialGpu {
    base_color: vec4<f32>,  // rgb linear albedo, w = metallic
    params: vec4<f32>,      // x = roughness, y = clearcoat, z = clearcoat_roughness, w = ior
    emissive: vec4<f32>,    // rgb HDR emission, w = clearcoat_ior
    specular: vec4<f32>,    // rgb specular_tint, w = specular_weight
    aniso_irid: vec4<f32>,  // x = anisotropy, y = anisotropy_rotation (rad), z = iridescence, w = iridescence_ior
    sheen: vec4<f32>,       // rgb sheen_color, w = sheen_roughness
    subsurface: vec4<f32>,  // rgb subsurface_color, w = subsurface
    extra: vec4<f32>,       // x = iridescence_thickness_nm, yzw = reserved
};

struct InstanceGpu {
    m0: vec4<f32>,
    m1: vec4<f32>,
    m2: vec4<f32>,
    m3: vec4<f32>,
    morph_pad: vec4<f32>,
    mat: MaterialGpu,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var t_font: texture_2d<f32>;
@group(0) @binding(2) var s_font: sampler;
@group(0) @binding(3) var<storage, read> instances: array<InstanceGpu>;

const PI: f32 = 3.14159265359;
const UI_IOR: f32 = 1.5;

struct MrtOut {
    @location(0) direct_hdr: vec4<f32>,     // linear direct PBR + HDR emission (or skybox HDR)
    @location(1) g_normal_rough: vec4<f32>, // world shading normal xyz, roughness w
    @location(2) g_albedo_metal: vec4<f32>, // linear albedo rgb, metallic a
    @location(3) g_coat_ior: vec4<f32>,     // clearcoat, cc_rough, (ior - 1)/1.5, surface_mask (1=surface, 0=sky)
};

struct VsOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) tangent: vec4<f32>,
    @location(3) uv: vec2<f32>,
    @location(4) @interpolate(flat) inst_idx: u32,
};

fn cofactor3(m: mat3x3<f32>) -> mat3x3<f32> {
    return mat3x3<f32>(cross(m[1], m[2]), cross(m[2], m[0]), cross(m[0], m[1]));
}

@vertex
fn vs_main(
    @builtin(instance_index) inst_idx: u32,
    @location(0) pos_a: vec3<f32>,
    @location(1) normal_a: vec3<f32>,
    @location(2) tangent_a: vec4<f32>,
    @location(3) pos_b: vec3<f32>,
    @location(4) normal_b: vec3<f32>,
    @location(5) tangent_b: vec4<f32>,
    @location(6) uv: vec2<f32>,
) -> VsOut {
    let inst = instances[inst_idx];
    var o: VsOut;
    let m = clamp(inst.morph_pad.x, 0.0, 1.0);
    let pos = mix(pos_a, pos_b, m);
    let nrm = normalize(mix(normal_a, normal_b, m));
    let tan = normalize(mix(tangent_a.xyz, tangent_b.xyz, m));
    let model = mat4x4<f32>(inst.m0, inst.m1, inst.m2, inst.m3);
    let wp = model * vec4<f32>(pos, 1.0);
    let lin = mat3x3<f32>(inst.m0.xyz, inst.m1.xyz, inst.m2.xyz);
    o.clip = u.view_proj * wp;
    o.world_pos = wp.xyz;
    o.normal = normalize(cofactor3(lin) * nrm);
    o.tangent = vec4<f32>(normalize(lin * tan), tangent_a.w);
    o.uv = uv;
    o.inst_idx = inst_idx;
    return o;
}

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

// ---- Analytical Split-Sum BRDF Directional Albedo (Lazarov 2013 / Karis 2014) ----
fn env_brdf_ab(rough: f32, NoV: f32) -> vec2<f32> {
    let c0 = vec4<f32>(-1.0, -0.0275, -0.572, 0.022);
    let c1 = vec4<f32>(1.0, 0.0425, 1.04, -0.04);
    let r = rough * c0 + c1;
    let a004 = min(r.x * r.x, exp2(-9.28 * NoV)) * r.x + r.y;
    return clamp(vec2<f32>(-1.04, 1.04) * a004 + r.zw, vec2<f32>(0.0), vec2<f32>(1.0));
}

// ---- Fresnel Helpers ----
fn F_Schlick3_F90(f0: vec3<f32>, f90: vec3<f32>, VoH: f32) -> vec3<f32> {
    let f = pow(clamp(1.0 - VoH, 0.0, 1.0), 5.0);
    return f0 + (f90 - f0) * f;
}
fn F_Schlick1_F90(f0: f32, f90: f32, VoH: f32) -> f32 {
    let f = pow(clamp(1.0 - VoH, 0.0, 1.0), 5.0);
    return f0 + (f90 - f0) * f;
}

// ---- Isotropic & Anisotropic Height-Correlated GGX (Heitz 2014 / Burley 2012 / Filament) ----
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
fn D_GGX_Anisotropic(ToH: f32, BoH: f32, NoH: f32, at: f32, ab: f32) -> f32 {
    let a2 = at * ab;
    let v = vec3<f32>(ab * ToH, at * BoH, a2 * NoH);
    let v2 = dot(v, v);
    let w2 = a2 / max(v2, 1e-7);
    return a2 * w2 * w2 / PI;
}
fn V_SmithGGXCorrelated_Anisotropic(at: f32, ab: f32, ToV: f32, BoV: f32, ToL: f32, BoL: f32, NoV: f32, NoL: f32) -> f32 {
    let lambdaV = NoL * length(vec3<f32>(at * ToV, ab * BoV, NoV));
    let lambdaL = NoV * length(vec3<f32>(at * ToL, ab * BoL, NoL));
    return 0.5 / max(lambdaV + lambdaL, 1e-6);
}

// ---- Frostbite Energy-Conserving Rough Diffuse (Lagarde & de Rousiers 2014) ----
fn Fd_Frostbite(NoV: f32, NoL: f32, LoH: f32, rough: f32) -> f32 {
    let energy_bias = mix(0.0, 0.5, rough);
    let energy_factor = mix(1.0, 1.0 / 1.51, rough);
    let fd90 = energy_bias + 2.0 * LoH * LoH * rough;
    let light_scatter = F_Schlick1_F90(1.0, fd90, NoL);
    let view_scatter = F_Schlick1_F90(1.0, fd90, NoV);
    return light_scatter * view_scatter * energy_factor / PI;
}

// ---- Clearcoat Kelemen Visibility ----
fn V_Kelemen(LoH: f32) -> f32 {
    return 0.25 / max(LoH * LoH, 1e-4);
}

// ---- Microfiber Sheen (Estevez & Kulla 2017: Charlie NDF + Neubelt Visibility) ----
fn D_Charlie(rough: f32, NoH: f32) -> f32 {
    let inv_r = 1.0 / max(rough * rough, 0.002);
    let sin2h = max(1.0 - NoH * NoH, 0.0078125);
    return (2.0 + inv_r) * pow(sin2h, inv_r * 0.5) / (2.0 * PI);
}
fn V_Neubelt(NoV: f32, NoL: f32) -> f32 {
    return 1.0 / max(4.0 * (NoL + NoV - NoL * NoV), 1e-4);
}
fn E_sheen(NoV: f32, rough: f32) -> f32 {
    let r = clamp(rough, 0.04, 1.0);
    let om = clamp(1.0 - NoV, 0.0, 1.0);
    return clamp(0.08 + 0.58 * pow(om, 2.2 + 1.8 * r) + 0.14 * r * om, 0.0, 1.0);
}

// ---- Thin-Film Iridescence (Belcour & Barla 2017 / KHR_materials_iridescence) ----
fn eval_sensitivity(opd: f32, shift: vec3<f32>) -> vec3<f32> {
    let phase = 2.0 * PI * opd * 1e-6;
    let val = vec3<f32>(5.4856e-13, 4.4201e-13, 5.2481e-13);
    let pos = vec3<f32>(1.6810e+06, 1.7953e+06, 2.2084e+06);
    let var_ = vec3<f32>(4.3278e+09, 9.3046e+09, 6.6121e+09);
    var xyz = val * sqrt(2.0 * PI * var_) * cos(pos * phase + shift) * exp(-var_ * phase * phase);
    xyz.x = xyz.x + 9.7470e-14 * sqrt(2.0 * PI * 4.5282e+09) * cos(2.2399e+06 * phase + shift.x) * exp(-4.5282e+09 * phase * phase);
    xyz = xyz / 1.0685e-7;

    // Canonical CIE XYZ -> Linear Rec.709 / sRGB matrix (column-major in WGSL)
    let xyz_to_srgb = mat3x3<f32>(
        vec3<f32>( 3.2404542, -0.9692660,  0.0556434),
        vec3<f32>(-1.5371385,  1.8760108, -0.2040259),
        vec3<f32>(-0.4985314,  0.0415560,  1.0572252),
    );
    return xyz_to_srgb * xyz;
}

fn eval_iridescence(outside_ior: f32, eta2: f32, cos_theta1: f32, thin_film_thickness: f32, base_f0: vec3<f32>) -> vec3<f32> {
    let ior = mix(outside_ior, eta2, smoothstep(0.0, 0.03, thin_film_thickness));
    let sin_theta2_sq = (outside_ior / ior) * (outside_ior / ior) * (1.0 - cos_theta1 * cos_theta1);
    let cos_theta2_sq = 1.0 - sin_theta2_sq;
    if (cos_theta2_sq <= 0.0) {
        return vec3<f32>(1.0);
    }
    let cos_theta2 = sqrt(cos_theta2_sq);

    // First interface: outside -> film
    let r0_12 = ((outside_ior - ior) / (outside_ior + ior)) * ((outside_ior - ior) / (outside_ior + ior));
    let R12 = F_Schlick1_F90(r0_12, 1.0, cos_theta1);
    let T121 = 1.0 - R12;
    let phi12 = select(0.0, PI, ior < outside_ior);
    let phi21 = PI - phi12;

    // Second interface: film -> base
    let sqrt_f0 = sqrt(clamp(base_f0, vec3<f32>(0.0), vec3<f32>(0.9999)));
    let base_ior = (vec3<f32>(1.0) + sqrt_f0) / max(vec3<f32>(1.0) - sqrt_f0, vec3<f32>(1e-4));
    let r0_23 = ((base_ior - vec3<f32>(ior)) / (base_ior + vec3<f32>(ior))) * ((base_ior - vec3<f32>(ior)) / (base_ior + vec3<f32>(ior)));
    let R23 = F_Schlick3_F90(r0_23, vec3<f32>(1.0), cos_theta2);
    let phi23 = select(vec3<f32>(0.0), vec3<f32>(PI), base_ior < vec3<f32>(ior));

    // Optical path difference (nm) & Airy summation (orders m = 1, 2)
    let opd = 2.0 * ior * thin_film_thickness * cos_theta2;
    let phi = vec3<f32>(phi21) + phi23;
    let R123 = clamp(R12 * R23, vec3<f32>(1e-5), vec3<f32>(0.9999));
    let r123 = sqrt(R123);
    let Rs = (T121 * T121) * R23 / (vec3<f32>(1.0) - R123);

    var I = vec3<f32>(R12) + Rs;
    var Cm = Rs - vec3<f32>(T121);
    for (var m = 1; m <= 2; m = m + 1) {
        Cm = Cm * r123;
        let Sm = 2.0 * eval_sensitivity(f32(m) * opd, f32(m) * phi);
        I = I + Cm * Sm;
    }
    return clamp(I, vec3<f32>(0.0), vec3<f32>(1.0));
}

// ---- Stable Orthonormal Tangent Frame with Anisotropy Rotation ----
fn build_tangent_frame(N: vec3<f32>, T_hint: vec3<f32>, rot_rad: f32) -> mat2x3<f32> {
    var T = T_hint - N * dot(N, T_hint);
    if (dot(T, T) < 1e-6) {
        let up = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(N.y) > 0.99);
        T = normalize(cross(up, N));
    } else {
        T = normalize(T);
    }
    let B0 = normalize(cross(N, T));
    let c = cos(rot_rad);
    let s = sin(rot_rad);
    let T_rot = T * c + B0 * s;
    let B_rot = -T * s + B0 * c;
    return mat2x3<f32>(T_rot, B_rot);
}

// Full Real-Time Multi-Layer Direct BSDF from active DirectionalLight entities.
// Indirect diffuse + specular GI are evaluated in the 4-part GI pass (no double-counting).
fn eval_direct_bsdf(N: vec3<f32>, T_hint: vec3<f32>, V: vec3<f32>, mat: MaterialGpu) -> vec3<f32> {
    let albedo = mat.base_color.rgb;
    let metallic = clamp(mat.base_color.w, 0.0, 1.0);
    let rough = clamp(mat.params.x, 0.04, 1.0);
    let cc = clamp(mat.params.y, 0.0, 1.0);
    let cc_rough = clamp(mat.params.z, 0.04, 1.0);
    let ior = clamp(mat.params.w, 1.0, 2.5);
    let cc_ior = clamp(mat.emissive.w, 1.0, 2.5);

    let spec_tint = clamp(mat.specular.rgb, vec3<f32>(0.0), vec3<f32>(1.0));
    let spec_weight = clamp(mat.specular.w, 0.0, 2.0);
    let aniso = clamp(mat.aniso_irid.x, -1.0, 1.0);
    let aniso_rot = mat.aniso_irid.y;
    let irid = clamp(mat.aniso_irid.z, 0.0, 1.0);
    let irid_ior = clamp(mat.aniso_irid.w, 1.0, 2.5);
    let irid_nm = clamp(mat.extra.x, 100.0, 1200.0);

    let sheen_col = clamp(mat.sheen.rgb, vec3<f32>(0.0), vec3<f32>(1.0));
    let sheen_rough = clamp(mat.sheen.w, 0.04, 1.0);
    let sheen_max = max(sheen_col.r, max(sheen_col.g, sheen_col.b));

    let sss_col = clamp(mat.subsurface.rgb, vec3<f32>(0.0), vec3<f32>(1.0));
    let sss = clamp(mat.subsurface.w, 0.0, 1.0);

    // Dielectric specular control (KHR_materials_specular)
    let fd = (ior - 1.0) / (ior + 1.0);
    let f0_ior = fd * fd;
    let f0_dielectric = min(vec3<f32>(f0_ior) * spec_tint, vec3<f32>(1.0)) * spec_weight;
    let F0 = mix(f0_dielectric, albedo, metallic);
    let F90 = mix(vec3<f32>(clamp(spec_weight, 0.0, 1.0)), vec3<f32>(1.0), metallic);

    var f0_coat = 0.04;
    if (cc > 0.001) {
        let fdc = (cc_ior - 1.0) / (cc_ior + 1.0);
        f0_coat = fdc * fdc;
    }

    let NoV = clamp(dot(N, V), 1e-4, 1.0);
    let a = rough * rough;
    let use_aniso = abs(aniso) >= 1e-3;
    var at = a;
    var ab_aniso = a;
    var T = vec3<f32>(1.0, 0.0, 0.0);
    var B = vec3<f32>(0.0, 1.0, 0.0);
    var ToV = 0.0;
    var BoV = 0.0;
    if (use_aniso) {
        at = max(a * (1.0 + aniso), 0.001);
        ab_aniso = max(a * (1.0 - aniso), 0.001);
        let tb = build_tangent_frame(N, T_hint, aniso_rot);
        T = tb[0];
        B = tb[1];
        ToV = dot(T, V);
        BoV = dot(B, V);
    }

    // Multi-scattering microfacet energy compensation (Turquin 2019)
    let brdf_ab = env_brdf_ab(rough, NoV);
    let ess = max(brdf_ab.x + brdf_ab.y, 1e-4);
    let energy_comp = vec3<f32>(1.0) + F0 * (1.0 / ess - 1.0);

    var ev_sheen = 0.0;
    if (sheen_max > 0.001) {
        ev_sheen = E_sheen(NoV, sheen_rough);
    }

    var direct = vec3<f32>(0.0);
    let n_lights = i32(u.light_count.x + 0.5);
    for (var k = 0; k < n_lights; k = k + 1) {
        let Lk = normalize(u.lights_dir[k].xyz);
        let light_col = u.lights_col[k].rgb * u.lights_dir[k].w;
        let raw_NoL = dot(N, Lk);
        let NoL = clamp(raw_NoL, 0.0, 1.0);

        // Subsurface wrap diffuse + view-aligned back-lit transmission (active even across terminator)
        var sss_contrib = vec3<f32>(0.0);
        if (sss > 0.001 && metallic < 0.999) {
            let wrap = 0.5 * sss;
            let NoL_wrap = max(0.0, (raw_NoL + wrap) / ((1.0 + wrap) * (1.0 + wrap)));
            let back_dir = -normalize(Lk + N * 0.35);
            let back_lobe = pow(clamp(dot(V, back_dir), 0.0, 1.0), 3.0) * sss * 0.35;
            sss_contrib = sss_col * albedo * (1.0 - metallic) * (NoL_wrap * sss / PI + back_lobe) * light_col;
        }

        if (NoL <= 0.0) {
            direct = direct + sss_contrib;
            continue;
        }

        let H = normalize(V + Lk);
        let NoH = clamp(dot(N, H), 0.0, 1.0);
        let VoH = clamp(dot(V, H), 0.0, 1.0);
        let LoH = VoH;

        var D = 0.0;
        var Vis = 0.0;
        if (use_aniso) {
            let ToH = dot(T, H);
            let BoH = dot(B, H);
            let ToL = dot(T, Lk);
            let BoL = dot(B, Lk);
            D = D_GGX_Anisotropic(ToH, BoH, NoH, at, ab_aniso);
            Vis = V_SmithGGXCorrelated_Anisotropic(at, ab_aniso, ToV, BoV, ToL, BoL, NoV, NoL);
        } else {
            D = D_GGX(NoH, a);
            Vis = V_SmithGGXCorrelated(NoV, NoL, a);
        }

        let F_base = F_Schlick3_F90(F0, F90, VoH);
        var F = F_base;
        if (irid > 0.001) {
            let F_irid = eval_iridescence(1.0, irid_ior, VoH, irid_nm, F0);
            F = mix(F_base, F_irid, irid);
        }

        let spec = D * Vis * F * energy_comp;
        let diff_brdf = Fd_Frostbite(NoV, NoL, LoH, rough);
        let diff = albedo * (1.0 - metallic) * (1.0 - sss * 0.5) * diff_brdf * (vec3<f32>(1.0) - F);

        var c = (diff + spec) * light_col * NoL + sss_contrib;

        // Microfiber Sheen Layer (Estevez & Kulla 2017) with energy-conserving base attenuation
        if (sheen_max > 0.001) {
            let el_sheen = E_sheen(NoL, sheen_rough);
            let sheen_scale = max(0.0, 1.0 - sheen_max * max(ev_sheen, el_sheen));
            let sheen_spec = sheen_col * D_Charlie(sheen_rough, NoH) * V_Neubelt(NoV, NoL);
            c = c * sheen_scale + sheen_spec * light_col * NoL;
        }

        // Physical Clearcoat Layer (Kelemen visibility + physical clearcoat_ior)
        if (cc > 0.001) {
            let acc = cc_rough * cc_rough;
            let Dc = D_GGX(NoH, acc);
            let Vc = V_Kelemen(LoH);
            let Fc = F_Schlick1_F90(f0_coat, 1.0, VoH);
            let coat = cc * Fc;
            c = c * (1.0 - coat) + vec3<f32>(Dc * Vc * coat) * light_col * NoL;
        }

        direct = direct + c;
    }

    // Soft indirect microfiber sheen IBL rim (not handled by G-buffer composite -> zero double-counting)
    if (sheen_max > 0.001) {
        let sheen_ibl = sheen_col * ev_sheen * irradiance(N) * u.sky_params.y;
        direct = direct + sheen_ibl;
    }

    return direct;
}

@fragment
fn fs_main(i: VsOut, @builtin(front_facing) ff: bool) -> MrtOut {
    let mat = instances[i.inst_idx].mat;
    let V = normalize(u.cam_pos.xyz - i.world_pos);
    var N = normalize(i.normal);
    if (!ff) { N = -N; }

    let albedo = mat.base_color.rgb;
    let metallic = clamp(mat.base_color.w, 0.0, 1.0);
    let rough = clamp(mat.params.x, 0.04, 1.0);
    let cc = clamp(mat.params.y, 0.0, 1.0);
    let cc_rough = clamp(mat.params.z, 0.04, 1.0);
    let ior = clamp(mat.params.w, 1.0, 2.5);

    let direct = eval_direct_bsdf(N, i.tangent.xyz, V, mat);

    let direct_lum = dot(direct, vec3<f32>(0.2126, 0.7152, 0.0722));
    let emit_lum = dot(mat.emissive.rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
    let shadowable = clamp(direct_lum / max(direct_lum + emit_lum, 1e-5), 0.0, 1.0);

    var o: MrtOut;
    o.direct_hdr = vec4<f32>(direct + mat.emissive.rgb, 1.0);
    o.g_normal_rough = vec4<f32>(N, rough);
    o.g_albedo_metal = vec4<f32>(albedo, metallic);
    o.g_coat_ior = vec4<f32>(cc, cc_rough, clamp((ior - 1.0) / 1.5, 0.0, 1.0), 0.55 + 0.45 * shadowable);
    return o;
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
    o.clip = vec4<f32>(x, y, 1.0, 1.0);
    o.ndc = vec2<f32>(x, y);
    return o;
}
@fragment
fn fs_sky(i: SkyOut) -> MrtOut {
    let fwd = normalize(u.cam_fwd.xyz);
    let aspect = u.cam_fwd.w;
    let world_up = vec3<f32>(0.0, 1.0, 0.0);
    var right = normalize(cross(fwd, world_up));
    if (abs(fwd.y) > 0.999) { right = vec3<f32>(1.0, 0.0, 0.0); }
    let up = normalize(cross(right, fwd));
    let tan_half = u.cam_params.y;
    let dir = normalize(fwd + right * (i.ndc.x * aspect * tan_half) + up * (i.ndc.y * tan_half));
    var col = studio_env(dir, 0.0) * u.sky_params.x;
    col = col * mix(1.0, mix(0.55, 1.0, smoothstep(-0.9, 0.1, dir.y)), clamp(u.sky_params.z, 0.0, 1.0));
    if (u.sky_zenith.w < 0.5) {
        let g = 0.025 + 0.035 * smoothstep(-1.0, 1.0, i.ndc.y);
        col = vec3<f32>(g, g, g * 1.08);
    }
    var o: MrtOut;
    o.direct_hdr = vec4<f32>(col, 1.0);
    o.g_normal_rough = vec4<f32>(0.0);
    o.g_albedo_metal = vec4<f32>(0.0);
    o.g_coat_ior = vec4<f32>(0.0); // surface_mask = 0 -> skybox pixel
    return o;
}

// ---------------- In-World Physical PBR + Emission UI ----------------
struct UiInst {
    @location(0) m0: vec4<f32>,
    @location(1) m1: vec4<f32>,
    @location(2) m2: vec4<f32>,
    @location(3) m3: vec4<f32>,
    @location(4) color: vec4<f32>,
    @location(5) emissive: vec4<f32>,
    @location(6) pbr_params: vec4<f32>,
    @location(7) rect_size_uv: vec4<f32>,
    @location(8) uv_max_pos: vec4<f32>,
    @location(9) clip_rect: vec4<f32>,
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
        vec2<f32>(-0.5, -0.5), vec2<f32>( 0.5, -0.5), vec2<f32>( 0.5,  0.5),
        vec2<f32>(-0.5, -0.5), vec2<f32>( 0.5,  0.5), vec2<f32>(-0.5,  0.5),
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
fn fs_ui(i: UiOut, @builtin(front_facing) ff: bool) -> MrtOut {
    let atlas_uv = mix(i.rect_size_uv.zw, i.uv_max_pad.xy, vec2<f32>(i.local_uv.x, 1.0 - i.local_uv.y));
    let sdf_tex = textureSample(t_font, s_font, atlas_uv).r;
    let sdf_fw = max(fwidth(sdf_tex) * 0.75, 0.03);

    let d_clip_min = i.canvas_px - i.clip_rect.xy;
    let d_clip_max = i.clip_rect.zw - i.canvas_px;
    let clip_dist = min(min(d_clip_min.x, d_clip_min.y), min(d_clip_max.x, d_clip_max.y));
    let clip_aa = max(fwidth(clip_dist), 0.5);
    let clip_alpha = smoothstep(-clip_aa, clip_aa, clip_dist);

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
        let glyph_a = smoothstep(0.5 - sdf_fw, 0.5 + sdf_fw, sdf_tex);
        alpha = i.color.a * glyph_a * clip_alpha;
    }

    if (alpha < 0.15) {
        discard;
    }

    let V = normalize(u.cam_pos.xyz - i.world_pos);
    var N = normalize(i.normal);
    if (!ff) { N = -N; }

    let metallic = clamp(i.pbr_params.x, 0.0, 1.0);
    // Keep physical UI panels matte/satin (>= 0.72) so Hi-Z SSR never smears mirror reflections over readable controls
    let rough = clamp(i.pbr_params.y, 0.72, 1.0);
    var ui_mat: MaterialGpu;
    ui_mat.base_color = vec4<f32>(albedo, metallic);
    ui_mat.params = vec4<f32>(rough, 0.0, 0.1, UI_IOR);
    ui_mat.emissive = vec4<f32>(0.0, 0.0, 0.0, 1.5);
    ui_mat.specular = vec4<f32>(1.0, 1.0, 1.0, 1.0);
    ui_mat.aniso_irid = vec4<f32>(0.0, 0.0, 0.0, 1.3);
    ui_mat.sheen = vec4<f32>(0.0, 0.0, 0.0, 0.5);
    ui_mat.subsurface = vec4<f32>(0.0, 0.0, 0.0, 0.0);
    ui_mat.extra = vec4<f32>(400.0, 0.0, 0.0, 0.0);
    let direct = eval_direct_bsdf(N, vec3<f32>(1.0, 0.0, 0.0), V, ui_mat);

    var o: MrtOut;
    o.direct_hdr = vec4<f32>(direct + emissive, alpha);
    o.g_normal_rough = vec4<f32>(N, rough);
    o.g_albedo_metal = vec4<f32>(albedo, metallic);
    o.g_coat_ior = vec4<f32>(0.0, 0.1, (UI_IOR - 1.0) / 1.5, 0.55);
    return o;
}
