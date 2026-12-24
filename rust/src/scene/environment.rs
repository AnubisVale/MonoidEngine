//! Procedural studio Skybox/IBL and Camera ECS components and snapshots.

use crate::ecs::{FieldKind, FieldMeta, FieldValue};
use glam::{Quat, Vec3};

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
