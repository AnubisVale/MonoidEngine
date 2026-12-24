//! v10 scene components promoted from hardcoded renderer / shader state:
//! PbrMaterial (per renderable), DirectionalLight, Skybox (procedural studio environment + IBL),
//! and Camera. Sparse-set SoA, same pattern as the other stores.

use crate::ecs::{FieldKind, FieldMeta, FieldValue};
use glam::{Quat, Vec3};

#[inline]
pub fn srgb_to_linear(c: f32) -> f32 {
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

pub fn hsv_to_linear_rgb(h: f32, sat: f32, v: f32) -> [f32; 3] {
    let h = ((h % 360.0) + 360.0) % 360.0;
    let c = v * sat;
    let x = c * (1.0 - ((h / 60.0) % 2.0 - 1.0).abs());
    let m = v - c;
    let (r, g, b) = match (h / 60.0) as i32 {
        0 => (c, x, 0.0),
        1 => (x, c, 0.0),
        2 => (0.0, c, x),
        3 => (0.0, x, c),
        4 => (x, 0.0, c),
        _ => (c, 0.0, x),
    };
    [r + m, g + m, b + m].map(srgb_to_linear)
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PbrMaterial {
    pub base_color: [f32; 3], // linear RGB
    pub hue: f32,             // degrees (drives base_color when edited via slider / inspector)
    pub metallic: f32,        // [0, 1]
    pub roughness: f32,       // [0.04, 1]
    pub ior: f32,             // [1.0, 2.5]
    // KHR_materials_specular
    pub specular_weight: f32,    // [0, 2]
    pub specular_tint: [f32; 3], // [0, 1] linear
    // Anisotropy (Burley 2012 / Heitz 2014)
    pub anisotropy: f32,          // [-1, 1]
    pub anisotropy_rotation: f32, // [0, 360] degrees
    // Clearcoat layer
    pub clearcoat: f32,           // [0, 1]
    pub clearcoat_roughness: f32, // [0.04, 1]
    pub clearcoat_ior: f32,       // [1.0, 2.5]
    // Microfiber sheen (Estevez & Kulla 2017)
    pub sheen_color: [f32; 3], // [0, 1] linear
    pub sheen_roughness: f32,  // [0.04, 1]
    // Thin-film iridescence (Belcour & Barla 2017)
    pub iridescence: f32,              // [0, 1]
    pub iridescence_ior: f32,          // [1.0, 2.5]
    pub iridescence_thickness_nm: f32, // [100, 1200] nm
    // Subsurface wrap + back-scattering
    pub subsurface: f32,            // [0, 1]
    pub subsurface_color: [f32; 3], // [0, 1] linear
    // Physical HDR emission
    pub emissive: [f32; 3], // >= 0
}
impl Default for PbrMaterial {
    fn default() -> Self {
        PbrMaterial {
            base_color: [1.0, 0.766, 0.336].map(srgb_to_linear),
            hue: 45.0,
            metallic: 1.0,
            roughness: 0.22,
            ior: 1.5,
            specular_weight: 1.0,
            specular_tint: [1.0, 1.0, 1.0],
            anisotropy: 0.0,
            anisotropy_rotation: 0.0,
            clearcoat: 0.0,
            clearcoat_roughness: 0.1,
            clearcoat_ior: 1.5,
            sheen_color: [0.0, 0.0, 0.0],
            sheen_roughness: 0.5,
            iridescence: 0.0,
            iridescence_ior: 1.3,
            iridescence_thickness_nm: 400.0,
            subsurface: 0.0,
            subsurface_color: [1.0, 0.4, 0.3],
            emissive: [0.0; 3],
        }
    }
}
impl PbrMaterial {
    pub fn set_hue(&mut self, h: f32) {
        self.hue = ((h % 360.0) + 360.0) % 360.0;
        self.base_color = hsv_to_linear_rgb(self.hue, 0.75, 0.95);
    }
    pub fn chrome() -> Self {
        PbrMaterial {
            base_color: [0.92, 0.94, 0.97].map(srgb_to_linear),
            hue: 210.0,
            metallic: 1.0,
            roughness: 0.06,
            ..Default::default()
        }
    }
    pub fn gold() -> Self {
        PbrMaterial {
            base_color: [1.0, 0.766, 0.336].map(srgb_to_linear),
            hue: 45.0,
            metallic: 1.0,
            roughness: 0.18,
            ..Default::default()
        }
    }
    pub fn matte() -> Self {
        PbrMaterial {
            base_color: hsv_to_linear_rgb(195.0, 0.65, 0.85),
            hue: 195.0,
            metallic: 0.0,
            roughness: 0.78,
            ..Default::default()
        }
    }
}

pub const MAT_FIELDS: [&str; 30] = [
    "base_r",
    "base_g",
    "base_b",
    "base_hue",
    "metallic",
    "roughness",
    "clearcoat",
    "cc_rough",
    "ior",
    "emit_r",
    "emit_g",
    "emit_b",
    "cc_ior",
    "spec_wt",
    "spec_r",
    "spec_g",
    "spec_b",
    "aniso",
    "aniso_rot",
    "sheen_r",
    "sheen_g",
    "sheen_b",
    "sheen_rgh",
    "irid",
    "irid_ior",
    "irid_nm",
    "sss",
    "sss_r",
    "sss_g",
    "sss_b",
];

const MAT_SCHEMA: &[FieldMeta] = &[
    FieldMeta::float("base_r", 0.0, 1.0),
    FieldMeta::float("base_g", 0.0, 1.0),
    FieldMeta::float("base_b", 0.0, 1.0),
    FieldMeta::float("base_hue", 0.0, 360.0),
    FieldMeta::float("metallic", 0.0, 1.0),
    FieldMeta::float("roughness", 0.04, 1.0),
    FieldMeta::float("clearcoat", 0.0, 1.0),
    FieldMeta::float("cc_rough", 0.04, 1.0),
    FieldMeta::float("ior", 1.0, 2.5),
    FieldMeta::float("emit_r", 0.0, 100.0),
    FieldMeta::float("emit_g", 0.0, 100.0),
    FieldMeta::float("emit_b", 0.0, 100.0),
    FieldMeta::float("cc_ior", 1.0, 2.5),
    FieldMeta::float("spec_wt", 0.0, 2.0),
    FieldMeta::float("spec_r", 0.0, 1.0),
    FieldMeta::float("spec_g", 0.0, 1.0),
    FieldMeta::float("spec_b", 0.0, 1.0),
    FieldMeta::float("aniso", -1.0, 1.0),
    FieldMeta::float("aniso_rot", 0.0, 360.0),
    FieldMeta::float("sheen_r", 0.0, 1.0),
    FieldMeta::float("sheen_g", 0.0, 1.0),
    FieldMeta::float("sheen_b", 0.0, 1.0),
    FieldMeta::float("sheen_rgh", 0.04, 1.0),
    FieldMeta::float("irid", 0.0, 1.0),
    FieldMeta::float("irid_ior", 1.0, 2.5),
    FieldMeta::float("irid_nm", 100.0, 1200.0),
    FieldMeta::float("sss", 0.0, 1.0),
    FieldMeta::float("sss_r", 0.0, 1.0),
    FieldMeta::float("sss_g", 0.0, 1.0),
    FieldMeta::float("sss_b", 0.0, 1.0),
];

fn mat_read(s: &PbrMaterialStore, d: usize, i: u8) -> Option<FieldValue> {
    Some(FieldValue::Float(match i {
        0..=2 => s.base_color[d][i as usize],
        3 => s.hue[d],
        4 => s.metallic[d],
        5 => s.roughness[d],
        6 => s.clearcoat[d],
        7 => s.clearcoat_roughness[d],
        8 => s.ior[d],
        9..=11 => s.emissive[d][(i - 9) as usize],
        12 => s.clearcoat_ior[d],
        13 => s.specular_weight[d],
        14..=16 => s.specular_tint[d][(i - 14) as usize],
        17 => s.anisotropy[d],
        18 => s.anisotropy_rotation[d],
        19..=21 => s.sheen_color[d][(i - 19) as usize],
        22 => s.sheen_roughness[d],
        23 => s.iridescence[d],
        24 => s.iridescence_ior[d],
        25 => s.iridescence_thickness_nm[d],
        26 => s.subsurface[d],
        27..=29 => s.subsurface_color[d][(i - 27) as usize],
        _ => return None,
    }))
}

fn mat_write(s: &mut PbrMaterialStore, d: usize, i: u8, val: FieldValue) -> bool {
    let v = val.as_f32();
    match i {
        0..=2 => {
            s.base_color[d][i as usize] = v.clamp(0.0, 1.0);
            s.hue[d] = linear_rgb_to_hue(s.base_color[d]);
        }
        3 => {
            let h = v.rem_euclid(360.0);
            s.hue[d] = h;
            s.base_color[d] = hsv_to_linear_rgb(h, 0.85, 0.90);
        }
        4 => s.metallic[d] = v.clamp(0.0, 1.0),
        5 => s.roughness[d] = v.clamp(0.04, 1.0),
        6 => s.clearcoat[d] = v.clamp(0.0, 1.0),
        7 => s.clearcoat_roughness[d] = v.clamp(0.04, 1.0),
        8 => s.ior[d] = v.clamp(1.0, 2.5),
        9..=11 => s.emissive[d][(i - 9) as usize] = v.max(0.0),
        12 => s.clearcoat_ior[d] = v.clamp(1.0, 2.5),
        13 => s.specular_weight[d] = v.clamp(0.0, 2.0),
        14..=16 => s.specular_tint[d][(i - 14) as usize] = v.clamp(0.0, 1.0),
        17 => s.anisotropy[d] = v.clamp(-1.0, 1.0),
        18 => s.anisotropy_rotation[d] = v.clamp(0.0, 360.0),
        19..=21 => s.sheen_color[d][(i - 19) as usize] = v.clamp(0.0, 1.0),
        22 => s.sheen_roughness[d] = v.clamp(0.04, 1.0),
        23 => s.iridescence[d] = v.clamp(0.0, 1.0),
        24 => s.iridescence_ior[d] = v.clamp(1.0, 2.5),
        25 => s.iridescence_thickness_nm[d] = v.clamp(100.0, 1200.0),
        26 => s.subsurface[d] = v.clamp(0.0, 1.0),
        27..=29 => s.subsurface_color[d][(i - 27) as usize] = v.clamp(0.0, 1.0),
        _ => return false,
    }
    true
}

crate::define_soa_store!(PbrMaterialStore, PbrMaterial, {
    base_color: [f32; 3],
    hue: f32,
    metallic: f32,
    roughness: f32,
    ior: f32,
    specular_weight: f32,
    specular_tint: [f32; 3],
    anisotropy: f32,
    anisotropy_rotation: f32,
    clearcoat: f32,
    clearcoat_roughness: f32,
    clearcoat_ior: f32,
    sheen_color: [f32; 3],
    sheen_roughness: f32,
    iridescence: f32,
    iridescence_ior: f32,
    iridescence_thickness_nm: f32,
    subsurface: f32,
    subsurface_color: [f32; 3],
    emissive: [f32; 3],
}, reflect_table("PbrMaterial", MAT_SCHEMA, mat_read, mat_write));

/// Directional light. The direction TO the light is the entity Transform's local +Z axis in world
/// space (rotation only), so rotating the light entity in the Inspector rotates the light.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DirectionalLight {
    pub color: [f32; 3], // linear
    pub intensity: f32,
}
impl Default for DirectionalLight {
    fn default() -> Self {
        DirectionalLight {
            color: [1.0; 3],
            intensity: 1.0,
        }
    }
}

/// Rotation whose local +Z axis points along dir (direction to the light).
pub fn rotation_facing(dir: Vec3) -> Quat {
    let d = dir.normalize_or_zero();
    if d.length_squared() < 0.5 {
        return Quat::IDENTITY;
    }
    Quat::from_rotation_arc(Vec3::Z, d)
}

/// Azimuth (deg) / elevation (deg) of a direction-to-light vector.
pub fn dir_to_az_el(d: Vec3) -> (f32, f32) {
    let d = d.normalize_or_zero();
    (
        d.x.atan2(d.z).to_degrees().rem_euclid(360.0),
        d.y.clamp(-1.0, 1.0).asin().to_degrees(),
    )
}
pub fn az_el_to_dir(az_deg: f32, el_deg: f32) -> Vec3 {
    let (az, el) = (az_deg.to_radians(), el_deg.to_radians());
    Vec3::new(el.cos() * az.sin(), el.sin(), el.cos() * az.cos())
}

pub const LIGHT_FIELDS: [&str; 4] = ["color.r", "color.g", "color.b", "intensity"];

crate::define_soa_store!(DirectionalLightStore, DirectionalLight, {
    color: [f32; 3],
    intensity: f32,
}, reflect("DirectionalLight") {
    "color.r": FieldKind::Float { min: 0.0, max: 100.0 } => get(|s, d| FieldValue::Float(s.color[d][0])), set(|s, d, v| { s.color[d][0] = v.as_f32().max(0.0); }),
    "color.g": FieldKind::Float { min: 0.0, max: 100.0 } => get(|s, d| FieldValue::Float(s.color[d][1])), set(|s, d, v| { s.color[d][1] = v.as_f32().max(0.0); }),
    "color.b": FieldKind::Float { min: 0.0, max: 100.0 } => get(|s, d| FieldValue::Float(s.color[d][2])), set(|s, d, v| { s.color[d][2] = v.as_f32().max(0.0); }),
    "intensity": FieldKind::Float { min: 0.0, max: 100.0 } => get(|s, d| FieldValue::Float(s.intensity[d])), set(|s, d, v| { s.intensity[d] = v.as_f32().max(0.0); }),
});

/// Procedural studio environment used both as the background skybox and as the PBR image-based light.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Skybox {
    pub enabled: bool,
    pub zenith: [f32; 3],
    pub horizon: [f32; 3],
    pub ground: [f32; 3],
    pub nadir: [f32; 3],
    pub horizon_band: [f32; 3],
    pub top_softbox: [f32; 3],
    pub top_intensity: f32,
    pub key_softbox: [f32; 3],
    pub key_intensity: f32,
    pub key_sharpness: f32,
    pub rim_softbox: [f32; 3],
    pub rim_intensity: f32,
    pub strip: [f32; 3],
    pub strip_intensity: f32,
    pub floor_bounce: [f32; 3],
    pub floor_bounce_intensity: f32,
    pub intensity: f32,       // background sky brightness multiplier
    pub ibl_intensity: f32,   // environment lighting scale for PBR
    pub floor_darkening: f32, // 0 = none, 1 = full (background only)
}
impl Default for Skybox {
    fn default() -> Self {
        Skybox {
            enabled: true,
            zenith: [0.18, 0.26, 0.45],
            horizon: [0.55, 0.60, 0.70],
            ground: [0.30, 0.27, 0.24],
            nadir: [0.06, 0.055, 0.05],
            horizon_band: [0.35, 0.25, 0.15],
            top_softbox: [1.0, 0.98, 0.95],
            top_intensity: 2.2,
            key_softbox: [1.0, 0.86, 0.68],
            key_intensity: 3.5,
            key_sharpness: 0.30,
            rim_softbox: [0.55, 0.72, 1.0],
            rim_intensity: 2.8,
            strip: [1.0, 1.0, 1.0],
            strip_intensity: 2.0,
            floor_bounce: [0.9, 0.7, 0.5],
            floor_bounce_intensity: 0.6,
            intensity: 1.0,
            ibl_intensity: 0.75,
            floor_darkening: 1.0,
        }
    }
}

pub const SKY_FIELDS: [&str; 40] = [
    "enabled",
    "zenith.r",
    "zenith.g",
    "zenith.b",
    "horiz.r",
    "horiz.g",
    "horiz.b",
    "ground.r",
    "ground.g",
    "ground.b",
    "nadir.r",
    "nadir.g",
    "nadir.b",
    "band.r",
    "band.g",
    "band.b",
    "top.r",
    "top.g",
    "top.b",
    "top_int",
    "key.r",
    "key.g",
    "key.b",
    "key_int",
    "key_sharp",
    "rim.r",
    "rim.g",
    "rim.b",
    "rim_int",
    "strip.r",
    "strip.g",
    "strip.b",
    "strip_int",
    "floor.r",
    "floor.g",
    "floor.b",
    "floor_int",
    "sky_int",
    "ibl_int",
    "floor_dark",
];

const SKY_SCHEMA: &[FieldMeta] = &[
    FieldMeta::boolean("enabled"),
    FieldMeta::float("zenith.r", 0.0, 100.0),
    FieldMeta::float("zenith.g", 0.0, 100.0),
    FieldMeta::float("zenith.b", 0.0, 100.0),
    FieldMeta::float("horiz.r", 0.0, 100.0),
    FieldMeta::float("horiz.g", 0.0, 100.0),
    FieldMeta::float("horiz.b", 0.0, 100.0),
    FieldMeta::float("ground.r", 0.0, 100.0),
    FieldMeta::float("ground.g", 0.0, 100.0),
    FieldMeta::float("ground.b", 0.0, 100.0),
    FieldMeta::float("nadir.r", 0.0, 100.0),
    FieldMeta::float("nadir.g", 0.0, 100.0),
    FieldMeta::float("nadir.b", 0.0, 100.0),
    FieldMeta::float("band.r", 0.0, 100.0),
    FieldMeta::float("band.g", 0.0, 100.0),
    FieldMeta::float("band.b", 0.0, 100.0),
    FieldMeta::float("top.r", 0.0, 100.0),
    FieldMeta::float("top.g", 0.0, 100.0),
    FieldMeta::float("top.b", 0.0, 100.0),
    FieldMeta::float("top_int", 0.0, 100.0),
    FieldMeta::float("key.r", 0.0, 100.0),
    FieldMeta::float("key.g", 0.0, 100.0),
    FieldMeta::float("key.b", 0.0, 100.0),
    FieldMeta::float("key_int", 0.0, 100.0),
    FieldMeta::float("key_sharp", 0.01, 3.0),
    FieldMeta::float("rim.r", 0.0, 100.0),
    FieldMeta::float("rim.g", 0.0, 100.0),
    FieldMeta::float("rim.b", 0.0, 100.0),
    FieldMeta::float("rim_int", 0.0, 100.0),
    FieldMeta::float("strip.r", 0.0, 100.0),
    FieldMeta::float("strip.g", 0.0, 100.0),
    FieldMeta::float("strip.b", 0.0, 100.0),
    FieldMeta::float("strip_int", 0.0, 100.0),
    FieldMeta::float("floor.r", 0.0, 100.0),
    FieldMeta::float("floor.g", 0.0, 100.0),
    FieldMeta::float("floor.b", 0.0, 100.0),
    FieldMeta::float("floor_int", 0.0, 100.0),
    FieldMeta::float("sky_int", 0.0, 100.0),
    FieldMeta::float("ibl_int", 0.0, 100.0),
    FieldMeta::float("floor_dark", 0.0, 1.0),
];

fn sky_read(s: &SkyboxStore, d: usize, i: u8) -> Option<FieldValue> {
    let k = &s.data[d];
    if i == 0 {
        return Some(FieldValue::Int(i32::from(k.enabled)));
    }
    let c3 = |c: [f32; 3], base: u8| c[(i - base) as usize];
    Some(FieldValue::Float(match i {
        1..=3 => c3(k.zenith, 1),
        4..=6 => c3(k.horizon, 4),
        7..=9 => c3(k.ground, 7),
        10..=12 => c3(k.nadir, 10),
        13..=15 => c3(k.horizon_band, 13),
        16..=18 => c3(k.top_softbox, 16),
        19 => k.top_intensity,
        20..=22 => c3(k.key_softbox, 20),
        23 => k.key_intensity,
        24 => k.key_sharpness,
        25..=27 => c3(k.rim_softbox, 25),
        28 => k.rim_intensity,
        29..=31 => c3(k.strip, 29),
        32 => k.strip_intensity,
        33..=35 => c3(k.floor_bounce, 33),
        36 => k.floor_bounce_intensity,
        37 => k.intensity,
        38 => k.ibl_intensity,
        39 => k.floor_darkening,
        _ => return None,
    }))
}

fn sky_write(s: &mut SkyboxStore, d: usize, i: u8, val: FieldValue) -> bool {
    let k = &mut s.data[d];
    if i == 0 {
        k.enabled = val.as_i32() != 0;
        return true;
    }
    let v = val.as_f32();
    let col = v.max(0.0);
    let nn = v.max(0.0);
    match i {
        1..=3 => k.zenith[(i - 1) as usize] = col,
        4..=6 => k.horizon[(i - 4) as usize] = col,
        7..=9 => k.ground[(i - 7) as usize] = col,
        10..=12 => k.nadir[(i - 10) as usize] = col,
        13..=15 => k.horizon_band[(i - 13) as usize] = col,
        16..=18 => k.top_softbox[(i - 16) as usize] = col,
        19 => k.top_intensity = nn,
        20..=22 => k.key_softbox[(i - 20) as usize] = col,
        23 => k.key_intensity = nn,
        24 => k.key_sharpness = v.clamp(0.01, 3.0),
        25..=27 => k.rim_softbox[(i - 25) as usize] = col,
        28 => k.rim_intensity = nn,
        29..=31 => k.strip[(i - 29) as usize] = col,
        32 => k.strip_intensity = nn,
        33..=35 => k.floor_bounce[(i - 33) as usize] = col,
        36 => k.floor_bounce_intensity = nn,
        37 => k.intensity = nn,
        38 => k.ibl_intensity = nn,
        39 => k.floor_darkening = v.clamp(0.0, 1.0),
        _ => return false,
    }
    true
}

crate::define_packed_store!(
    SkyboxStore,
    Skybox,
    reflect_table("Skybox", SKY_SCHEMA, sky_read, sky_write)
);

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Camera {
    pub fov_y_deg: f32, // vertical field of view in degrees
    pub near: f32,
    pub far: f32,
    pub exposure: f32, // linear multiplier applied before ACES (1.0 = neutral)
    /// Eye height (m) above the capsule feet. The look rotation pivots about the vertical
    /// axis through the feet; the eye offset is applied upright in world space and is never
    /// swung by yaw or pitch.
    pub eye_height: f32,
}

/// Default vertical FOV (degrees).
pub const DEFAULT_FOV_Y_DEG: f32 = 90.0;
/// Distance from the player Transform origin down to the bottom of its capsule collider
/// (center.y -0.55 - half_height 0.45 - radius 0.30).
pub const DEFAULT_EYE_HEIGHT: f32 = 1.30;

impl Default for Camera {
    fn default() -> Self {
        Camera {
            fov_y_deg: DEFAULT_FOV_Y_DEG,
            near: 0.05,
            far: 300.0,
            exposure: 1.0,
            eye_height: DEFAULT_EYE_HEIGHT,
        }
    }
}

/// World-space eye position for a first-person body whose Transform origin is the eye anchor
/// and whose feet are eye_height below it along world up.
///
/// The feet pivot is body_pos - up * eye_height; the eye is feet + up * eye_height.
/// Because the offset is applied along world up (never rotated by the look quaternion),
/// yaw turns the view around the vertical axis through the feet and pitch only tilts the
/// view direction: the camera never translates horizontally while looking around.
#[inline]
pub fn camera_eye_from_feet_pivot(
    body_pos: glam::Vec3,
    look_rot: glam::Quat,
    eye_height: f32,
) -> glam::Vec3 {
    let _ = look_rot; // look rotation intentionally does not move the eye
    let h = if eye_height.is_finite() {
        eye_height.clamp(0.1, 5.0)
    } else {
        DEFAULT_EYE_HEIGHT
    };
    // Feet stay fixed relative to the capsule; the eye sits eye_height above the feet.
    let feet = body_pos - glam::Vec3::Y * DEFAULT_EYE_HEIGHT;
    feet + glam::Vec3::Y * h
}

crate::define_soa_store!(CameraStore, Camera, {
    fov_y_deg: f32,
    near: f32,
    far: f32,
    exposure: f32,
    eye_height: f32,
}, reflect("Camera") {
    "fov_deg": FieldKind::Float { min: 20.0, max: 120.0 } => get(|s, d| FieldValue::Float(s.fov_y_deg[d])), set(|s, d, v| { s.fov_y_deg[d] = v.as_f32().clamp(20.0, 120.0); }),
    "near": FieldKind::Float { min: 0.001, max: 100.0 } => get(|s, d| FieldValue::Float(s.near[d])), set(|s, d, v| { s.near[d] = v.as_f32().max(1e-3).min(s.far[d] * 0.5); }),
    "far": FieldKind::Float { min: 0.01, max: 10000.0 } => get(|s, d| FieldValue::Float(s.far[d])), set(|s, d, v| { s.far[d] = v.as_f32().max(s.near[d] * 2.0); }),
    "exposure": FieldKind::Float { min: 0.0, max: 16.0 } => get(|s, d| FieldValue::Float(s.exposure[d])), set(|s, d, v| { s.exposure[d] = v.as_f32().clamp(0.0, 16.0); }),
    "eye_h": FieldKind::Float { min: 0.1, max: 5.0 } => get(|s, d| FieldValue::Float(s.eye_height[d])), set(|s, d, v| { s.eye_height[d] = v.as_f32().clamp(0.1, 5.0); }),
});

// ------------------------------------------------------------------ Snapshot data (engine -> renderer)

pub const MAX_LIGHTS: usize = 4;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LightSnapshot {
    pub dir_to_light: [f32; 3],
    pub intensity: f32,
    pub color: [f32; 3],
}
impl Default for LightSnapshot {
    fn default() -> Self {
        LightSnapshot {
            dir_to_light: [0.0, 1.0, 0.0],
            intensity: 0.0,
            color: [1.0; 3],
        }
    }
}

/// Characteristic uniform player/camera scale derived from Transform.scale,
/// clamped to [1e-3, 1e3] so scale-aware GI (SSGI, SSR, VXGI, VXR) and camera near/far
/// remain well-conditioned from 0.001x micro scale to 1000x giant scale.
#[inline]
pub fn player_scale_from_transform(scale: Vec3) -> f32 {
    let sx = if scale.x.is_finite() {
        scale.x.abs()
    } else {
        1.0
    };
    let sy = if scale.y.is_finite() {
        scale.y.abs()
    } else {
        1.0
    };
    let sz = if scale.z.is_finite() {
        scale.z.abs()
    } else {
        1.0
    };
    let avg = (sx + sy + sz) / 3.0;
    if avg <= 0.0 || !avg.is_finite() {
        1.0
    } else {
        avg.clamp(1e-3, 1e3)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CameraSnapshot {
    pub pos: Vec3,
    pub rot: Quat,
    pub camera: Camera,
    /// Characteristic player scale (derived from Player Transform.scale, default 1.0).
    pub player_scale: f32,
}

/// Per-instance material written to the GPU instance storage buffer (16-byte aligned, 128 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct MaterialGpu {
    pub base_color: [f32; 4], // rgb linear albedo, w = metallic
    pub params: [f32; 4],     // x = roughness, y = clearcoat, z = clearcoat_roughness, w = ior
    pub emissive: [f32; 4],   // rgb HDR emission, w = clearcoat_ior
    pub specular: [f32; 4],   // rgb specular_tint, w = specular_weight
    pub aniso_irid: [f32; 4], // x = anisotropy, y = anisotropy_rotation (rad), z = iridescence, w = iridescence_ior
    pub sheen: [f32; 4],      // rgb sheen_color, w = sheen_roughness
    pub subsurface: [f32; 4], // rgb subsurface_color, w = subsurface
    pub extra: [f32; 4],      // x = iridescence_thickness_nm, yzw = reserved
}
impl Default for MaterialGpu {
    fn default() -> Self {
        Self::from(&PbrMaterial::default())
    }
}
impl From<&PbrMaterial> for MaterialGpu {
    fn from(m: &PbrMaterial) -> Self {
        MaterialGpu {
            base_color: [
                m.base_color[0],
                m.base_color[1],
                m.base_color[2],
                m.metallic,
            ],
            params: [m.roughness, m.clearcoat, m.clearcoat_roughness, m.ior],
            emissive: [m.emissive[0], m.emissive[1], m.emissive[2], m.clearcoat_ior],
            specular: [
                m.specular_tint[0],
                m.specular_tint[1],
                m.specular_tint[2],
                m.specular_weight,
            ],
            aniso_irid: [
                m.anisotropy,
                m.anisotropy_rotation.to_radians(),
                m.iridescence,
                m.iridescence_ior,
            ],
            sheen: [
                m.sheen_color[0],
                m.sheen_color[1],
                m.sheen_color[2],
                m.sheen_roughness,
            ],
            subsurface: [
                m.subsurface_color[0],
                m.subsurface_color[1],
                m.subsurface_color[2],
                m.subsurface,
            ],
            extra: [m.iridescence_thickness_nm, 0.0, 0.0, 0.0],
        }
    }
}

/// Hue (degrees) of a linear RGB color, used to display BaseHue after a base-color edit.
pub fn linear_rgb_to_hue(c: [f32; 3]) -> f32 {
    let s = c.map(|v| {
        let v = v.clamp(0.0, 1.0);
        if v <= 0.0031308 {
            v * 12.92
        } else {
            1.055 * v.powf(1.0 / 2.4) - 0.055
        }
    });
    let max = s[0].max(s[1]).max(s[2]);
    let min = s[0].min(s[1]).min(s[2]);
    let d = max - min;
    if d < 1e-6 {
        return 0.0;
    }
    let h = if max == s[0] {
        60.0 * (((s[1] - s[2]) / d) % 6.0)
    } else if max == s[1] {
        60.0 * ((s[2] - s[0]) / d + 2.0)
    } else {
        60.0 * ((s[0] - s[1]) / d + 4.0)
    };
    (h + 360.0) % 360.0
}

// ------------------------------------------------------------------ GlobalIllumination (v11)

/// 4-part scale-aware hybrid GI component:
///   - SSGI (visibility-bitmask near-field screen-space diffuse GI + GTAO)
///   - SSR  (linear-Z Hi-Z screen-space specular reflections)
///   - VXGI (single-bounce 5-cone voxel diffuse GI)
///   - VXR  (single-bounce 1-cone voxel specular reflections)
///
/// Every tunable GI parameter lives here in the ECS — zero hidden hardcoded GI switches.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GlobalIllumination {
    pub enabled: bool,
    pub voxel_diffuse_intensity: f32,
    pub voxel_specular_intensity: f32,
    pub voxel_bounce_strength: f32,
    pub voxel_world_extent: f32,
    pub gtao_intensity: f32,
    pub gtao_radius: f32,
    pub bent_normal_strength: f32,
    pub ssr_intensity: f32,
    pub ssr_max_roughness: f32,
    pub ssr_thickness: f32,
    pub ssr_border_fade: f32,
    pub specular_occlusion_strength: f32,
    pub gtgi_intensity: f32,
    pub gtgi_thickness: f32,
    /// Automatically scale SSGI, SSR, VXGI, VXR, GTAO, and camera near/far with player scale.
    pub scale_aware: bool,
    /// Manual GI scale multiplier (0.001..1000.0); multiplied with player scale when scale_aware is true.
    pub gi_scale: f32,
    /// Screen-Space Contact/Detail Shadow (SSCS) blend strength (0.0 disables SSCS, 1.0 full contact grounding).
    pub contact_shadow_strength: f32,
    /// Base world-space SSCS ray march distance in meters (scaled dynamically by effective gi_scale).
    pub contact_shadow_length: f32,
    /// Base world-space SSCS depth slab thickness in meters (scaled dynamically by effective gi_scale).
    pub contact_shadow_thickness: f32,
}
impl Default for GlobalIllumination {
    fn default() -> Self {
        // Default base extent 28.0 m over 64^3 (frustum-biased +0.22*extent forward -> ~20.2 m ahead, ~7.8 m behind).
        // All meter quantities are scaled dynamically by effective gi_scale when scale_aware is enabled.
        GlobalIllumination {
            enabled: true,
            voxel_diffuse_intensity: 2.5,
            voxel_specular_intensity: 2.5,
            voxel_bounce_strength: 2.0,
            voxel_world_extent: 28.0,
            gtao_intensity: 1.0,
            gtao_radius: 0.34,
            bent_normal_strength: 0.75,
            ssr_intensity: 1.0,
            ssr_max_roughness: 0.45,
            ssr_thickness: 0.15,
            ssr_border_fade: 0.10,
            specular_occlusion_strength: 1.0,
            gtgi_intensity: 1.5,
            gtgi_thickness: 0.25,
            scale_aware: true,
            gi_scale: 1.0,
            contact_shadow_strength: 1.0,
            contact_shadow_length: 0.75,
            contact_shadow_thickness: 0.08,
        }
    }
}

pub const GI_FIELDS: [&str; 20] = [
    "enabled",
    "vox_diff",
    "vox_spec",
    "vox_bounce",
    "vox_extent",
    "gtao_int",
    "gtao_rad",
    "bent_nrm",
    "ssr_int",
    "ssr_max_r",
    "ssr_thick",
    "ssr_fade",
    "spec_occ",
    "gtgi_int",
    "gtgi_thick",
    "scale_aware",
    "gi_scale",
    "contact_str",
    "contact_len",
    "contact_thick",
];

crate::define_packed_store!(GlobalIlluminationStore, GlobalIllumination, reflect("GlobalIllumination") {
    "enabled": FieldKind::Bool => get(|s, d| FieldValue::Int(i32::from(s.data[d].enabled))), set(|s, d, v| { s.data[d].enabled = v.as_i32() != 0; }),
    "vox_diff": FieldKind::Float { min: 0.0, max: 8.0 } => get(|s, d| FieldValue::Float(s.data[d].voxel_diffuse_intensity)), set(|s, d, v| { s.data[d].voxel_diffuse_intensity = v.as_f32().clamp(0.0, 8.0); }),
    "vox_spec": FieldKind::Float { min: 0.0, max: 8.0 } => get(|s, d| FieldValue::Float(s.data[d].voxel_specular_intensity)), set(|s, d, v| { s.data[d].voxel_specular_intensity = v.as_f32().clamp(0.0, 8.0); }),
    "vox_bounce": FieldKind::Float { min: 0.0, max: 8.0 } => get(|s, d| FieldValue::Float(s.data[d].voxel_bounce_strength)), set(|s, d, v| { s.data[d].voxel_bounce_strength = v.as_f32().clamp(0.0, 8.0); }),
    "vox_extent": FieldKind::Float { min: 2.0, max: 128.0 } => get(|s, d| FieldValue::Float(s.data[d].voxel_world_extent)), set(|s, d, v| { s.data[d].voxel_world_extent = v.as_f32().clamp(2.0, 128.0); }),
    "gtao_int": FieldKind::Float { min: 0.0, max: 2.0 } => get(|s, d| FieldValue::Float(s.data[d].gtao_intensity)), set(|s, d, v| { s.data[d].gtao_intensity = v.as_f32().clamp(0.0, 2.0); }),
    "gtao_rad": FieldKind::Float { min: 0.05, max: 4.0 } => get(|s, d| FieldValue::Float(s.data[d].gtao_radius)), set(|s, d, v| { s.data[d].gtao_radius = v.as_f32().clamp(0.05, 4.0); }),
    "bent_nrm": FieldKind::Float { min: 0.0, max: 1.0 } => get(|s, d| FieldValue::Float(s.data[d].bent_normal_strength)), set(|s, d, v| { s.data[d].bent_normal_strength = v.as_f32().clamp(0.0, 1.0); }),
    "ssr_int": FieldKind::Float { min: 0.0, max: 4.0 } => get(|s, d| FieldValue::Float(s.data[d].ssr_intensity)), set(|s, d, v| { s.data[d].ssr_intensity = v.as_f32().clamp(0.0, 4.0); }),
    "ssr_max_r": FieldKind::Float { min: 0.05, max: 1.0 } => get(|s, d| FieldValue::Float(s.data[d].ssr_max_roughness)), set(|s, d, v| { s.data[d].ssr_max_roughness = v.as_f32().clamp(0.05, 1.0); }),
    "ssr_thick": FieldKind::Float { min: 0.01, max: 2.0 } => get(|s, d| FieldValue::Float(s.data[d].ssr_thickness)), set(|s, d, v| { s.data[d].ssr_thickness = v.as_f32().clamp(0.01, 2.0); }),
    "ssr_fade": FieldKind::Float { min: 0.01, max: 0.45 } => get(|s, d| FieldValue::Float(s.data[d].ssr_border_fade)), set(|s, d, v| { s.data[d].ssr_border_fade = v.as_f32().clamp(0.01, 0.45); }),
    "spec_occ": FieldKind::Float { min: 0.0, max: 2.0 } => get(|s, d| FieldValue::Float(s.data[d].specular_occlusion_strength)), set(|s, d, v| { s.data[d].specular_occlusion_strength = v.as_f32().clamp(0.0, 2.0); }),
    "gtgi_int": FieldKind::Float { min: 0.0, max: 8.0 } => get(|s, d| FieldValue::Float(s.data[d].gtgi_intensity)), set(|s, d, v| { s.data[d].gtgi_intensity = v.as_f32().clamp(0.0, 8.0); }),
    "gtgi_thick": FieldKind::Float { min: 0.02, max: 2.0 } => get(|s, d| FieldValue::Float(s.data[d].gtgi_thickness)), set(|s, d, v| { s.data[d].gtgi_thickness = v.as_f32().clamp(0.02, 2.0); }),
    "scale_aware": FieldKind::Bool => get(|s, d| FieldValue::Int(i32::from(s.data[d].scale_aware))), set(|s, d, v| { s.data[d].scale_aware = v.as_i32() != 0; }),
    "gi_scale": FieldKind::Float { min: 0.001, max: 1000.0 } => get(|s, d| FieldValue::Float(s.data[d].gi_scale)), set(|s, d, v| { s.data[d].gi_scale = v.as_f32().clamp(1e-3, 1e3); }),
    "contact_str": FieldKind::Float { min: 0.0, max: 1.0 } => get(|s, d| FieldValue::Float(s.data[d].contact_shadow_strength)), set(|s, d, v| { s.data[d].contact_shadow_strength = v.as_f32().clamp(0.0, 1.0); }),
    "contact_len": FieldKind::Float { min: 0.05, max: 4.0 } => get(|s, d| FieldValue::Float(s.data[d].contact_shadow_length)), set(|s, d, v| { s.data[d].contact_shadow_length = v.as_f32().clamp(0.05, 4.0); }),
    "contact_thick": FieldKind::Float { min: 0.01, max: 1.0 } => get(|s, d| FieldValue::Float(s.data[d].contact_shadow_thickness)), set(|s, d, v| { s.data[d].contact_shadow_thickness = v.as_f32().clamp(0.01, 1.0); }),
});

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ecs::Entity;

    #[test]
    fn pbr_material_gpu_packing_and_hue() {
        let m = PbrMaterial {
            base_color: [0.8, 0.2, 0.1],
            metallic: 0.7,
            roughness: 0.25,
            ior: 1.6,
            specular_weight: 0.9,
            specular_tint: [1.0, 0.9, 0.8],
            anisotropy: 0.4,
            anisotropy_rotation: 0.5,
            clearcoat: 0.6,
            clearcoat_roughness: 0.1,
            clearcoat_ior: 1.5,
            sheen_color: [0.3, 0.4, 0.5],
            sheen_roughness: 0.6,
            iridescence: 0.5,
            iridescence_ior: 1.3,
            iridescence_thickness_nm: 420.0,
            subsurface: 0.2,
            subsurface_color: [0.9, 0.3, 0.2],
            emissive: [1.0, 0.5, 0.25],
            hue: 0.0,
        };
        let gpu = MaterialGpu::from(&m);
        assert_eq!(gpu.base_color, [0.8, 0.2, 0.1, 0.7]);
        assert_eq!(gpu.params, [0.25, 0.6, 0.1, 1.6]);
        assert_eq!(gpu.emissive, [1.0, 0.5, 0.25, 1.5]);
        assert_eq!(gpu.specular, [1.0, 0.9, 0.8, 0.9]);
        assert!((gpu.aniso_irid[0] - 0.4).abs() < 1e-6);
        assert!((gpu.aniso_irid[1] - 0.5_f32.to_radians()).abs() < 1e-6);
        assert_eq!((gpu.aniso_irid[2], gpu.aniso_irid[3]), (0.5, 1.3));
        assert_eq!(gpu.sheen, [0.3, 0.4, 0.5, 0.6]);
        assert_eq!(gpu.subsurface, [0.9, 0.3, 0.2, 0.2]);
        assert_eq!(gpu.extra[0], 420.0);

        let def_gpu = MaterialGpu::default();
        assert_eq!(def_gpu.params[3], PbrMaterial::default().ior);

        // Hue tests across all RGB sectors + achromatic
        assert_eq!(linear_rgb_to_hue([0.5, 0.5, 0.5]), 0.0);
        assert!(linear_rgb_to_hue([1.0, 0.0, 0.0]).abs() < 1e-4);
        assert!((linear_rgb_to_hue([0.0, 1.0, 0.0]) - 120.0).abs() < 1e-3);
        assert!((linear_rgb_to_hue([0.0, 0.0, 1.0]) - 240.0).abs() < 1e-3);
        assert!((linear_rgb_to_hue([1.0, 0.0, 1.0]) - 300.0).abs() < 1e-3);
    }

    #[test]
    fn directional_light_angles_and_stores() {
        let dir = az_el_to_dir(135.0, 30.0);
        let (az, el) = dir_to_az_el(dir);
        assert!((az - 135.0).abs() < 1e-3);
        assert!((el - 30.0).abs() < 1e-3);

        let rot = rotation_facing(dir);
        assert!((rot * Vec3::Z - dir.normalize()).length() < 1e-4);
        assert_eq!(rotation_facing(Vec3::ZERO), Quat::IDENTITY);

        let e0 = Entity {
            index: 0,
            generation: 1,
        };
        let e1 = Entity {
            index: 1,
            generation: 1,
        };

        let mut mats = PbrMaterialStore::default();
        mats.insert(e0, PbrMaterial::default());
        mats.insert(
            e1,
            PbrMaterial {
                metallic: 1.0,
                ..Default::default()
            },
        );
        assert_eq!(mats.len(), 2);
        assert_eq!(mats.get(e1).unwrap().metallic, 1.0);
        mats.remove(e0);
        assert_eq!(mats.len(), 1);
        assert!(mats.get(e0).is_none());

        let mut lights = DirectionalLightStore::default();
        lights.insert(e0, DirectionalLight::default());
        assert_eq!(lights.get(e0).unwrap().intensity, 1.0);
        lights.remove(e0);
        assert_eq!(lights.len(), 0);

        let mut skies = SkyboxStore::default();
        skies.insert(e0, Skybox::default());
        assert!(skies.get(e0).unwrap().enabled);

        let mut cams = CameraStore::default();
        cams.insert(e0, Camera::default());
        assert_eq!(cams.get(e0).unwrap().fov_y_deg, 90.0);

        let mut gis = GlobalIlluminationStore::default();
        gis.insert(e0, GlobalIllumination::default());
        assert!(gis.get(e0).unwrap().enabled);

        let ls = LightSnapshot::default();
        assert_eq!(ls.intensity, 0.0);
    }
}
