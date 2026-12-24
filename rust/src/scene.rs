//! v10 scene components promoted from hardcoded renderer / shader state:
//! PbrMaterial (per renderable), DirectionalLight, Skybox (procedural studio environment + IBL),
//! and Camera. Sparse-set SoA, same pattern as the other stores.

use glam::{Quat, Vec3};

#[inline]
pub fn srgb_to_linear(c: f32) -> f32 {
    if c <= 0.04045 { c / 12.92 } else { ((c + 0.055) / 1.055).powf(2.4) }
}

pub fn hsv_to_linear_rgb(h: f32, sat: f32, v: f32) -> [f32; 3] {
    let h = ((h % 360.0) + 360.0) % 360.0;
    let c = v * sat;
    let x = c * (1.0 - ((h / 60.0) % 2.0 - 1.0).abs());
    let m = v - c;
    let (r, g, b) = match (h / 60.0) as i32 {
        0 => (c, x, 0.0), 1 => (x, c, 0.0), 2 => (0.0, c, x),
        3 => (0.0, x, c), 4 => (x, 0.0, c), _ => (c, 0.0, x),
    };
    [r + m, g + m, b + m].map(srgb_to_linear)
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PbrMaterial {
    pub base_color: [f32; 3],       // linear RGB
    pub hue: f32,                   // degrees (drives base_color when edited via slider / inspector)
    pub metallic: f32,              // [0, 1]
    pub roughness: f32,             // [0.04, 1]
    pub ior: f32,                   // [1.0, 2.5]
    // KHR_materials_specular
    pub specular_weight: f32,       // [0, 2]
    pub specular_tint: [f32; 3],    // [0, 1] linear
    // Anisotropy (Burley 2012 / Heitz 2014)
    pub anisotropy: f32,            // [-1, 1]
    pub anisotropy_rotation: f32,   // [0, 360] degrees
    // Clearcoat layer
    pub clearcoat: f32,             // [0, 1]
    pub clearcoat_roughness: f32,   // [0.04, 1]
    pub clearcoat_ior: f32,         // [1.0, 2.5]
    // Microfiber sheen (Estevez & Kulla 2017)
    pub sheen_color: [f32; 3],      // [0, 1] linear
    pub sheen_roughness: f32,       // [0.04, 1]
    // Thin-film iridescence (Belcour & Barla 2017)
    pub iridescence: f32,           // [0, 1]
    pub iridescence_ior: f32,       // [1.0, 2.5]
    pub iridescence_thickness_nm: f32, // [100, 1200] nm
    // Subsurface wrap + back-scattering
    pub subsurface: f32,            // [0, 1]
    pub subsurface_color: [f32; 3], // [0, 1] linear
    // Physical HDR emission
    pub emissive: [f32; 3],         // >= 0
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
        PbrMaterial { base_color: [0.92, 0.94, 0.97].map(srgb_to_linear), hue: 210.0, metallic: 1.0, roughness: 0.06, ..Default::default() }
    }
    pub fn gold() -> Self {
        PbrMaterial { base_color: [1.0, 0.766, 0.336].map(srgb_to_linear), hue: 45.0, metallic: 1.0, roughness: 0.18, ..Default::default() }
    }
    pub fn matte() -> Self {
        PbrMaterial { base_color: hsv_to_linear_rgb(195.0, 0.65, 0.85), hue: 195.0, metallic: 0.0, roughness: 0.78, ..Default::default() }
    }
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
});

/// Directional light. The direction TO the light is the entity Transform's local +Z axis in world
/// space (rotation only), so rotating the light entity in the Inspector rotates the light.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DirectionalLight {
    pub color: [f32; 3], // linear
    pub intensity: f32,
}
impl Default for DirectionalLight {
    fn default() -> Self { DirectionalLight { color: [1.0; 3], intensity: 1.0 } }
}

/// Rotation whose local +Z axis points along dir (direction to the light).
pub fn rotation_facing(dir: Vec3) -> Quat {
    let d = dir.normalize_or_zero();
    if d.length_squared() < 0.5 { return Quat::IDENTITY; }
    Quat::from_rotation_arc(Vec3::Z, d)
}

/// Azimuth (deg) / elevation (deg) of a direction-to-light vector.
pub fn dir_to_az_el(d: Vec3) -> (f32, f32) {
    let d = d.normalize_or_zero();
    (d.x.atan2(d.z).to_degrees().rem_euclid(360.0), d.y.clamp(-1.0, 1.0).asin().to_degrees())
}
pub fn az_el_to_dir(az_deg: f32, el_deg: f32) -> Vec3 {
    let (az, el) = (az_deg.to_radians(), el_deg.to_radians());
    Vec3::new(el.cos() * az.sin(), el.sin(), el.cos() * az.cos())
}

crate::define_soa_store!(DirectionalLightStore, DirectionalLight, {
    color: [f32; 3],
    intensity: f32,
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
    pub intensity: f32,      // background sky brightness multiplier
    pub ibl_intensity: f32,  // environment lighting scale for PBR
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
            top_intensity: 5.0,
            key_softbox: [1.0, 0.86, 0.68],
            key_intensity: 9.0,
            key_sharpness: 0.30,
            rim_softbox: [0.55, 0.72, 1.0],
            rim_intensity: 7.0,
            strip: [1.0, 1.0, 1.0],
            strip_intensity: 6.0,
            floor_bounce: [0.9, 0.7, 0.5],
            floor_bounce_intensity: 0.8,
            intensity: 1.0,
            ibl_intensity: 1.0,
            floor_darkening: 1.0,
        }
    }
}

crate::define_packed_store!(SkyboxStore, Skybox);

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Camera {
    pub fov_y_deg: f32,
    pub near: f32,
    pub far: f32,
    pub exposure: f32, // linear multiplier applied before ACES (1.0 = neutral)
}
impl Default for Camera {
    fn default() -> Self { Camera { fov_y_deg: 45.0, near: 0.05, far: 200.0, exposure: 1.0 } }
}

crate::define_soa_store!(CameraStore, Camera, {
    fov_y_deg: f32,
    near: f32,
    far: f32,
    exposure: f32,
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
    fn default() -> Self { LightSnapshot { dir_to_light: [0.0, 1.0, 0.0], intensity: 0.0, color: [1.0; 3] } }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CameraSnapshot {
    pub pos: Vec3,
    pub rot: Quat,
    pub camera: Camera,
}

/// Per-instance material written to the GPU instance storage buffer (16-byte aligned, 128 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct MaterialGpu {
    pub base_color: [f32; 4],  // rgb linear albedo, w = metallic
    pub params: [f32; 4],      // x = roughness, y = clearcoat, z = clearcoat_roughness, w = ior
    pub emissive: [f32; 4],    // rgb HDR emission, w = clearcoat_ior
    pub specular: [f32; 4],    // rgb specular_tint, w = specular_weight
    pub aniso_irid: [f32; 4],  // x = anisotropy, y = anisotropy_rotation (rad), z = iridescence, w = iridescence_ior
    pub sheen: [f32; 4],       // rgb sheen_color, w = sheen_roughness
    pub subsurface: [f32; 4],  // rgb subsurface_color, w = subsurface
    pub extra: [f32; 4],       // x = iridescence_thickness_nm, yzw = reserved
}
impl Default for MaterialGpu {
    fn default() -> Self { Self::from(&PbrMaterial::default()) }
}
impl From<&PbrMaterial> for MaterialGpu {
    fn from(m: &PbrMaterial) -> Self {
        MaterialGpu {
            base_color: [m.base_color[0], m.base_color[1], m.base_color[2], m.metallic],
            params: [m.roughness, m.clearcoat, m.clearcoat_roughness, m.ior],
            emissive: [m.emissive[0], m.emissive[1], m.emissive[2], m.clearcoat_ior],
            specular: [m.specular_tint[0], m.specular_tint[1], m.specular_tint[2], m.specular_weight],
            aniso_irid: [m.anisotropy, m.anisotropy_rotation.to_radians(), m.iridescence, m.iridescence_ior],
            sheen: [m.sheen_color[0], m.sheen_color[1], m.sheen_color[2], m.sheen_roughness],
            subsurface: [m.subsurface_color[0], m.subsurface_color[1], m.subsurface_color[2], m.subsurface],
            extra: [m.iridescence_thickness_nm, 0.0, 0.0, 0.0],
        }
    }
}

/// Hue (degrees) of a linear RGB color, used to display BaseHue after a base-color edit.
pub fn linear_rgb_to_hue(c: [f32; 3]) -> f32 {
    let s = c.map(|v| {
        let v = v.clamp(0.0, 1.0);
        if v <= 0.0031308 { v * 12.92 } else { 1.055 * v.powf(1.0 / 2.4) - 0.055 }
    });
    let max = s[0].max(s[1]).max(s[2]);
    let min = s[0].min(s[1]).min(s[2]);
    let d = max - min;
    if d < 1e-6 { return 0.0; }
    let h = if max == s[0] { 60.0 * (((s[1] - s[2]) / d) % 6.0) }
        else if max == s[1] { 60.0 * ((s[2] - s[0]) / d + 2.0) }
        else { 60.0 * ((s[0] - s[1]) / d + 4.0) };
    (h + 360.0) % 360.0
}


// ------------------------------------------------------------------ GlobalIllumination (v11)

/// 4-part hybrid diffuse + specular GI component (GTAO + 5-cone VXGI diffuse + Hi-Z SSR + 1-cone VXGI specular).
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
}
impl Default for GlobalIllumination {
    fn default() -> Self {
        // Default extent 12.0 over 64^3 -> voxel_size = 0.1875; gtao_radius = 0.34 (~1.8 * voxel_size).
        GlobalIllumination {
            enabled: true,
            voxel_diffuse_intensity: 1.0,
            voxel_specular_intensity: 1.0,
            voxel_bounce_strength: 0.45,
            voxel_world_extent: 12.0,
            gtao_intensity: 1.0,
            gtao_radius: 0.34,
            bent_normal_strength: 0.75,
            ssr_intensity: 1.0,
            ssr_max_roughness: 0.45,
            ssr_thickness: 0.15,
            ssr_border_fade: 0.10,
            specular_occlusion_strength: 1.0,
            gtgi_intensity: 1.0,
            gtgi_thickness: 0.25,
        }
    }
}

crate::define_packed_store!(GlobalIlluminationStore, GlobalIllumination);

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

        let e0 = Entity { index: 0, generation: 1 };
        let e1 = Entity { index: 1, generation: 1 };

        let mut mats = PbrMaterialStore::default();
        mats.insert(e0, PbrMaterial::default());
        mats.insert(e1, PbrMaterial { metallic: 1.0, ..Default::default() });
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
        assert_eq!(cams.get(e0).unwrap().fov_y_deg, 45.0);

        let mut gis = GlobalIlluminationStore::default();
        gis.insert(e0, GlobalIllumination::default());
        assert!(gis.get(e0).unwrap().enabled);

        let ls = LightSnapshot::default();
        assert_eq!(ls.intensity, 0.0);
    }
}
