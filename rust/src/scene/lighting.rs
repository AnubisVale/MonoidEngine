//! Directional and local (point/spot) light ECS components and GPU snapshots.

use crate::ecs::{FieldKind, FieldValue};
use glam::{Quat, Vec3};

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

// ------------------------------------------------------------------ LocalLight (2.5D Tiled Forward+)

/// Maximum local (point + spot) lights culled per frame by 2.5D Tiled Forward+ (4 x u32 bitmask = 128).
pub const MAX_LOCAL_LIGHTS: usize = 128;
/// Screen-space tile edge length in pixels for 2.5D Tiled Forward+ light culling.
pub const FORWARD_PLUS_TILE_SIZE: u32 = 16;
/// Number of u32 bitmask words stored per tile (4 * 32 = 128 local lights).
pub const LIGHT_MASK_WORDS: usize = 4;

/// Physically based local light (point or spot) culled in 16x16 screen tiles via 2.5D Forward+.
/// World position is taken from the entity's Transform; when `is_spot` is true, the spot beam
/// points along the entity Transform's local +Z axis in world space.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LocalLight {
    pub color: [f32; 3],
    pub intensity: f32,
    pub range: f32,
    pub is_spot: bool,
    pub inner_cone_deg: f32,
    pub outer_cone_deg: f32,
    pub enabled: bool,
}

impl Default for LocalLight {
    fn default() -> Self {
        Self {
            color: [1.0, 0.92, 0.78],
            intensity: 12.0,
            range: 10.0,
            is_spot: false,
            inner_cone_deg: 20.0,
            outer_cone_deg: 35.0,
            enabled: true,
        }
    }
}

impl LocalLight {
    /// Pack this local light and its world-space position/forward direction into a 64-byte GPU record.
    #[inline]
    pub fn to_gpu(&self, world_pos: Vec3, world_dir: Vec3) -> LocalLightGpu {
        let dir = world_dir.normalize_or_zero();
        let dir = if dir.length_squared() < 0.5 {
            Vec3::NEG_Y
        } else {
            dir
        };
        let inner = self.inner_cone_deg.clamp(1.0, 85.0);
        let outer = self.outer_cone_deg.clamp(inner + 0.5, 89.0);
        LocalLightGpu {
            pos_range: [
                world_pos.x,
                world_pos.y,
                world_pos.z,
                self.range.clamp(0.25, 128.0),
            ],
            color_int: [
                self.color[0].max(0.0),
                self.color[1].max(0.0),
                self.color[2].max(0.0),
                self.intensity.max(0.0),
            ],
            dir_inner: [dir.x, dir.y, dir.z, inner.to_radians().cos()],
            spot_outer: [
                if self.is_spot { 1.0 } else { 0.0 },
                outer.to_radians().cos(),
                0.0,
                0.0,
            ],
        }
    }
}

pub const LOCAL_LIGHT_FIELDS: [&str; 9] = [
    "enabled",
    "color.r",
    "color.g",
    "color.b",
    "intensity",
    "range",
    "is_spot",
    "inner_deg",
    "outer_deg",
];

crate::define_soa_store!(LocalLightStore, LocalLight, {
    color: [f32; 3],
    intensity: f32,
    range: f32,
    is_spot: bool,
    inner_cone_deg: f32,
    outer_cone_deg: f32,
    enabled: bool,
}, reflect("LocalLight") {
    "enabled": FieldKind::Bool => get(|s, d| FieldValue::Int(i32::from(s.enabled[d]))), set(|s, d, v| { s.enabled[d] = v.as_i32() != 0; }),
    "color.r": FieldKind::Float { min: 0.0, max: 100.0 } => get(|s, d| FieldValue::Float(s.color[d][0])), set(|s, d, v| { s.color[d][0] = v.as_f32().max(0.0); }),
    "color.g": FieldKind::Float { min: 0.0, max: 100.0 } => get(|s, d| FieldValue::Float(s.color[d][1])), set(|s, d, v| { s.color[d][1] = v.as_f32().max(0.0); }),
    "color.b": FieldKind::Float { min: 0.0, max: 100.0 } => get(|s, d| FieldValue::Float(s.color[d][2])), set(|s, d, v| { s.color[d][2] = v.as_f32().max(0.0); }),
    "intensity": FieldKind::Float { min: 0.0, max: 500.0 } => get(|s, d| FieldValue::Float(s.intensity[d])), set(|s, d, v| { s.intensity[d] = v.as_f32().clamp(0.0, 500.0); }),
    "range": FieldKind::Float { min: 0.25, max: 128.0 } => get(|s, d| FieldValue::Float(s.range[d])), set(|s, d, v| { s.range[d] = v.as_f32().clamp(0.25, 128.0); }),
    "is_spot": FieldKind::Bool => get(|s, d| FieldValue::Int(i32::from(s.is_spot[d]))), set(|s, d, v| { s.is_spot[d] = v.as_i32() != 0; }),
    "inner_deg": FieldKind::Float { min: 1.0, max: 85.0 } => get(|s, d| FieldValue::Float(s.inner_cone_deg[d])), set(|s, d, v| { s.inner_cone_deg[d] = v.as_f32().clamp(1.0, 85.0); }),
    "outer_deg": FieldKind::Float { min: 2.0, max: 89.0 } => get(|s, d| FieldValue::Float(s.outer_cone_deg[d])), set(|s, d, v| { s.outer_cone_deg[d] = v.as_f32().clamp(2.0, 89.0); }),
});

/// GPU-packed local light record (64 bytes, 16-byte aligned) for 2.5D Tiled Forward+ culling & PBR shading.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, bytemuck::Pod, bytemuck::Zeroable)]
pub struct LocalLightGpu {
    /// xyz = world position (meters), w = cutoff range (meters)
    pub pos_range: [f32; 4],
    /// rgb = linear light color, w = luminous intensity
    pub color_int: [f32; 4],
    /// xyz = normalized spot beam direction, w = cos(inner_cone_rad)
    pub dir_inner: [f32; 4],
    /// x = is_spot (1.0 spot, 0.0 point), y = cos(outer_cone_rad), zw = reserved
    pub spot_outer: [f32; 4],
}

impl Default for LocalLightGpu {
    fn default() -> Self {
        Self {
            pos_range: [0.0, 0.0, 0.0, 1.0],
            color_int: [0.0, 0.0, 0.0, 0.0],
            dir_inner: [0.0, -1.0, 0.0, 1.0],
            spot_outer: [0.0, 0.0, 0.0, 0.0],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ecs::{Entity, ErasedStore};

    #[test]
    fn local_light_store_and_gpu_packing() {
        let e = Entity {
            index: 0,
            generation: 1,
        };
        let mut store = LocalLightStore::default();
        store.insert(e, LocalLight::default());
        assert_eq!(store.len(), 1);
        assert_eq!(store.field_schema().len(), LOCAL_LIGHT_FIELDS.len());
        for i in 0..LOCAL_LIGHT_FIELDS.len() as u8 {
            assert!(store.read_field(e, i).is_some());
        }
        store.write_field(e, 0, FieldValue::Int(0)).unwrap();
        store.write_field(e, 1, FieldValue::Float(0.5)).unwrap();
        store.write_field(e, 2, FieldValue::Float(0.6)).unwrap();
        store.write_field(e, 3, FieldValue::Float(0.7)).unwrap();
        store.write_field(e, 4, FieldValue::Float(25.0)).unwrap();
        store.write_field(e, 5, FieldValue::Float(15.0)).unwrap();
        store.write_field(e, 6, FieldValue::Int(1)).unwrap();
        store.write_field(e, 7, FieldValue::Float(18.0)).unwrap();
        store.write_field(e, 8, FieldValue::Float(32.0)).unwrap();
        let ll = store.get(e).unwrap();
        assert!(!ll.enabled && ll.is_spot);
        let gpu = ll.to_gpu(Vec3::new(1.0, 2.0, 3.0), Vec3::ZERO);
        assert_eq!(gpu.pos_range, [1.0, 2.0, 3.0, 15.0]);
        assert_eq!(gpu.spot_outer[0], 1.0);
        assert_eq!(gpu.dir_inner[1], -1.0);
        let def_gpu = LocalLightGpu::default();
        assert_eq!(def_gpu.color_int[3], 0.0);
        store.remove(e);
        assert_eq!(store.len(), 0);
    }
}
