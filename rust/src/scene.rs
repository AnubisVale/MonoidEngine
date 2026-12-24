//! v10 scene components promoted from hardcoded renderer / shader state:
//! PbrMaterial (per renderable), DirectionalLight, Skybox (procedural studio environment + IBL),
//! and Camera. Sparse-set SoA, same pattern as the other stores.

use crate::ecs::{sparse_lookup, sparse_set, Entity, NONE};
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

#[derive(Default, Debug)]
pub struct PbrMaterialStore {
    pub sparse: Vec<u32>,
    pub dense_entities: Vec<u32>,
    pub base_color: Vec<[f32; 3]>,
    pub hue: Vec<f32>,
    pub metallic: Vec<f32>,
    pub roughness: Vec<f32>,
    pub ior: Vec<f32>,
    pub specular_weight: Vec<f32>,
    pub specular_tint: Vec<[f32; 3]>,
    pub anisotropy: Vec<f32>,
    pub anisotropy_rotation: Vec<f32>,
    pub clearcoat: Vec<f32>,
    pub clearcoat_roughness: Vec<f32>,
    pub clearcoat_ior: Vec<f32>,
    pub sheen_color: Vec<[f32; 3]>,
    pub sheen_roughness: Vec<f32>,
    pub iridescence: Vec<f32>,
    pub iridescence_ior: Vec<f32>,
    pub iridescence_thickness_nm: Vec<f32>,
    pub subsurface: Vec<f32>,
    pub subsurface_color: Vec<[f32; 3]>,
    pub emissive: Vec<[f32; 3]>,
}
impl PbrMaterialStore {
    pub fn new() -> Self { Self::default() }
    pub fn len(&self) -> usize { self.dense_entities.len() }
    #[inline] pub fn dense_of(&self, e: Entity) -> Option<usize> { sparse_lookup(&self.sparse, e.index) }
    pub fn get(&self, e: Entity) -> Option<PbrMaterial> {
        self.dense_of(e).map(|d| PbrMaterial {
            base_color: self.base_color[d],
            hue: self.hue[d],
            metallic: self.metallic[d],
            roughness: self.roughness[d],
            ior: self.ior[d],
            specular_weight: self.specular_weight[d],
            specular_tint: self.specular_tint[d],
            anisotropy: self.anisotropy[d],
            anisotropy_rotation: self.anisotropy_rotation[d],
            clearcoat: self.clearcoat[d],
            clearcoat_roughness: self.clearcoat_roughness[d],
            clearcoat_ior: self.clearcoat_ior[d],
            sheen_color: self.sheen_color[d],
            sheen_roughness: self.sheen_roughness[d],
            iridescence: self.iridescence[d],
            iridescence_ior: self.iridescence_ior[d],
            iridescence_thickness_nm: self.iridescence_thickness_nm[d],
            subsurface: self.subsurface[d],
            subsurface_color: self.subsurface_color[d],
            emissive: self.emissive[d],
        })
    }
    pub fn insert(&mut self, e: Entity, m: PbrMaterial) {
        let d = match self.dense_of(e) {
            Some(d) => d,
            None => {
                sparse_set(&mut self.sparse, e.index, self.dense_entities.len() as u32);
                self.dense_entities.push(e.index);
                self.base_color.push([0.0; 3]);
                self.hue.push(0.0);
                self.metallic.push(0.0);
                self.roughness.push(0.0);
                self.ior.push(1.5);
                self.specular_weight.push(1.0);
                self.specular_tint.push([1.0; 3]);
                self.anisotropy.push(0.0);
                self.anisotropy_rotation.push(0.0);
                self.clearcoat.push(0.0);
                self.clearcoat_roughness.push(0.1);
                self.clearcoat_ior.push(1.5);
                self.sheen_color.push([0.0; 3]);
                self.sheen_roughness.push(0.5);
                self.iridescence.push(0.0);
                self.iridescence_ior.push(1.3);
                self.iridescence_thickness_nm.push(400.0);
                self.subsurface.push(0.0);
                self.subsurface_color.push([1.0, 0.4, 0.3]);
                self.emissive.push([0.0; 3]);
                self.dense_entities.len() - 1
            }
        };
        self.base_color[d] = m.base_color;
        self.hue[d] = m.hue;
        self.metallic[d] = m.metallic;
        self.roughness[d] = m.roughness;
        self.ior[d] = m.ior;
        self.specular_weight[d] = m.specular_weight;
        self.specular_tint[d] = m.specular_tint;
        self.anisotropy[d] = m.anisotropy;
        self.anisotropy_rotation[d] = m.anisotropy_rotation;
        self.clearcoat[d] = m.clearcoat;
        self.clearcoat_roughness[d] = m.clearcoat_roughness;
        self.clearcoat_ior[d] = m.clearcoat_ior;
        self.sheen_color[d] = m.sheen_color;
        self.sheen_roughness[d] = m.sheen_roughness;
        self.iridescence[d] = m.iridescence;
        self.iridescence_ior[d] = m.iridescence_ior;
        self.iridescence_thickness_nm[d] = m.iridescence_thickness_nm;
        self.subsurface[d] = m.subsurface;
        self.subsurface_color[d] = m.subsurface_color;
        self.emissive[d] = m.emissive;
    }
    pub fn remove(&mut self, e: Entity) -> bool {
        let d = match self.dense_of(e) { Some(d) => d, None => return false };
        self.sparse[e.index as usize] = NONE;
        let last = self.dense_entities.len() - 1;
        self.dense_entities.swap_remove(d);
        self.base_color.swap_remove(d);
        self.hue.swap_remove(d);
        self.metallic.swap_remove(d);
        self.roughness.swap_remove(d);
        self.ior.swap_remove(d);
        self.specular_weight.swap_remove(d);
        self.specular_tint.swap_remove(d);
        self.anisotropy.swap_remove(d);
        self.anisotropy_rotation.swap_remove(d);
        self.clearcoat.swap_remove(d);
        self.clearcoat_roughness.swap_remove(d);
        self.clearcoat_ior.swap_remove(d);
        self.sheen_color.swap_remove(d);
        self.sheen_roughness.swap_remove(d);
        self.iridescence.swap_remove(d);
        self.iridescence_ior.swap_remove(d);
        self.iridescence_thickness_nm.swap_remove(d);
        self.subsurface.swap_remove(d);
        self.subsurface_color.swap_remove(d);
        self.emissive.swap_remove(d);
        if d != last { self.sparse[self.dense_entities[d] as usize] = d as u32; }
        true
    }
}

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

#[derive(Default, Debug)]
pub struct DirectionalLightStore {
    pub sparse: Vec<u32>,
    pub dense_entities: Vec<u32>,
    pub color: Vec<[f32; 3]>,
    pub intensity: Vec<f32>,
}
impl DirectionalLightStore {
    pub fn new() -> Self { Self::default() }
    pub fn len(&self) -> usize { self.dense_entities.len() }
    #[inline] pub fn dense_of(&self, e: Entity) -> Option<usize> { sparse_lookup(&self.sparse, e.index) }
    pub fn insert(&mut self, e: Entity, l: DirectionalLight) {
        if let Some(d) = self.dense_of(e) { self.color[d] = l.color; self.intensity[d] = l.intensity; return; }
        sparse_set(&mut self.sparse, e.index, self.dense_entities.len() as u32);
        self.dense_entities.push(e.index);
        self.color.push(l.color);
        self.intensity.push(l.intensity);
    }
    pub fn remove(&mut self, e: Entity) -> bool {
        let d = match self.dense_of(e) { Some(d) => d, None => return false };
        self.sparse[e.index as usize] = NONE;
        let last = self.dense_entities.len() - 1;
        self.dense_entities.swap_remove(d);
        self.color.swap_remove(d);
        self.intensity.swap_remove(d);
        if d != last { self.sparse[self.dense_entities[d] as usize] = d as u32; }
        true
    }
}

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

#[derive(Default, Debug)]
pub struct SkyboxStore {
    pub sparse: Vec<u32>,
    pub dense_entities: Vec<u32>,
    pub data: Vec<Skybox>,
}
impl SkyboxStore {
    pub fn new() -> Self { Self::default() }
    pub fn len(&self) -> usize { self.dense_entities.len() }
    #[inline] pub fn dense_of(&self, e: Entity) -> Option<usize> { sparse_lookup(&self.sparse, e.index) }
    pub fn insert(&mut self, e: Entity, s: Skybox) {
        if let Some(d) = self.dense_of(e) { self.data[d] = s; return; }
        sparse_set(&mut self.sparse, e.index, self.dense_entities.len() as u32);
        self.dense_entities.push(e.index);
        self.data.push(s);
    }
    pub fn remove(&mut self, e: Entity) -> bool {
        let d = match self.dense_of(e) { Some(d) => d, None => return false };
        self.sparse[e.index as usize] = NONE;
        let last = self.dense_entities.len() - 1;
        self.dense_entities.swap_remove(d);
        self.data.swap_remove(d);
        if d != last { self.sparse[self.dense_entities[d] as usize] = d as u32; }
        true
    }
}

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

#[derive(Default, Debug)]
pub struct CameraStore {
    pub sparse: Vec<u32>,
    pub dense_entities: Vec<u32>,
    pub fov_y_deg: Vec<f32>,
    pub near: Vec<f32>,
    pub far: Vec<f32>,
    pub exposure: Vec<f32>,
}
impl CameraStore {
    pub fn new() -> Self { Self::default() }
    pub fn len(&self) -> usize { self.dense_entities.len() }
    #[inline] pub fn dense_of(&self, e: Entity) -> Option<usize> { sparse_lookup(&self.sparse, e.index) }
    pub fn get(&self, e: Entity) -> Option<Camera> {
        self.dense_of(e).map(|d| Camera { fov_y_deg: self.fov_y_deg[d], near: self.near[d], far: self.far[d], exposure: self.exposure[d] })
    }
    pub fn insert(&mut self, e: Entity, c: Camera) {
        if let Some(d) = self.dense_of(e) {
            self.fov_y_deg[d] = c.fov_y_deg; self.near[d] = c.near; self.far[d] = c.far; self.exposure[d] = c.exposure; return;
        }
        sparse_set(&mut self.sparse, e.index, self.dense_entities.len() as u32);
        self.dense_entities.push(e.index);
        self.fov_y_deg.push(c.fov_y_deg);
        self.near.push(c.near);
        self.far.push(c.far);
        self.exposure.push(c.exposure);
    }
    pub fn remove(&mut self, e: Entity) -> bool {
        let d = match self.dense_of(e) { Some(d) => d, None => return false };
        self.sparse[e.index as usize] = NONE;
        let last = self.dense_entities.len() - 1;
        self.dense_entities.swap_remove(d);
        self.fov_y_deg.swap_remove(d);
        self.near.swap_remove(d);
        self.far.swap_remove(d);
        self.exposure.swap_remove(d);
        if d != last { self.sparse[self.dense_entities[d] as usize] = d as u32; }
        true
    }
}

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

#[derive(Default, Debug)]
pub struct GlobalIlluminationStore {
    pub sparse: Vec<u32>,
    pub dense_entities: Vec<u32>,
    pub data: Vec<GlobalIllumination>,
}
impl GlobalIlluminationStore {
    pub fn new() -> Self { Self::default() }
    pub fn len(&self) -> usize { self.dense_entities.len() }
    #[inline] pub fn dense_of(&self, e: Entity) -> Option<usize> { sparse_lookup(&self.sparse, e.index) }
    pub fn get(&self, e: Entity) -> Option<GlobalIllumination> { self.dense_of(e).map(|d| self.data[d]) }
    pub fn insert(&mut self, e: Entity, g: GlobalIllumination) {
        if let Some(d) = self.dense_of(e) { self.data[d] = g; return; }
        sparse_set(&mut self.sparse, e.index, self.dense_entities.len() as u32);
        self.dense_entities.push(e.index);
        self.data.push(g);
    }
    pub fn remove(&mut self, e: Entity) -> bool {
        let d = match self.dense_of(e) { Some(d) => d, None => return false };
        self.sparse[e.index as usize] = NONE;
        let last = self.dense_entities.len() - 1;
        self.dense_entities.swap_remove(d);
        self.data.swap_remove(d);
        if d != last { self.sparse[self.dense_entities[d] as usize] = d as u32; }
        true
    }
}
