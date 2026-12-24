//! PBR material component, reflection schema, color helpers, and GPU packing.

use crate::ecs::{FieldMeta, FieldValue};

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
