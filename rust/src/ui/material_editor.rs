//! Material Editor parameter helpers driving per-entity `PbrMaterial`, `Camera`, and key light.

use crate::ecs::{Entity, World};
use glam::Vec3;

// ------------------------------------------------------------------ Material Editor params (v10: drive per-entity PbrMaterial, Camera, Key Light)

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MaterialParam {
    Metallic,
    Roughness,
    BaseHue,
    Exposure,
    LightAzimuth,
}

use crate::scene::{
    az_el_to_dir, dir_to_az_el, rotation_facing, Camera, DirectionalLight, PbrMaterial,
};
pub use crate::scene::{hsv_to_linear_rgb, srgb_to_linear};

pub fn format_param_value(p: MaterialParam, v: f32) -> String {
    match p {
        MaterialParam::Metallic | MaterialParam::Roughness | MaterialParam::Exposure => {
            format!("{v:.2}")
        }
        MaterialParam::BaseHue | MaterialParam::LightAzimuth => format!("{:.0}", v),
    }
}

/// Entity whose PbrMaterial the Material Editor edits: the Inspector selection if it has a
/// PbrMaterial, otherwise the Main Cube.
pub fn material_editor_target(world: &World) -> Option<Entity> {
    if let Some(sel) = world.inspector.selected_entity {
        if world.entities.is_alive(sel) && world.materials().dense_of(sel).is_some() {
            return Some(sel);
        }
    }
    if world.entities.is_alive(world.main_cube)
        && world.materials().dense_of(world.main_cube).is_some()
    {
        return Some(world.main_cube);
    }
    world.materials().dense_entities.first().map(|&i| Entity {
        index: i,
        generation: world.entities.generations[i as usize],
    })
}

/// The active camera: the Player's Camera, else the first Camera component.
pub fn active_camera_entity(world: &World) -> Option<Entity> {
    if world.cameras().dense_of(world.player).is_some() {
        return Some(world.player);
    }
    world.cameras().dense_entities.first().map(|&i| Entity {
        index: i,
        generation: world.entities.generations[i as usize],
    })
}

fn key_light_dir(world: &World) -> Option<Vec3> {
    let e = world.key_light;
    world.lights().dense_of(e)?;
    let td = world.transforms().dense_of(e)?;
    Some((world.transforms().rot[td] * Vec3::Z).normalize_or_zero())
}

/// Read a Material Editor slider value from the ECS components it drives.
pub fn get_editor_param(world: &World, p: MaterialParam) -> f32 {
    let mat = material_editor_target(world)
        .and_then(|e| world.materials().get(e))
        .unwrap_or_default();
    match p {
        MaterialParam::Metallic => mat.metallic,
        MaterialParam::Roughness => mat.roughness,
        MaterialParam::BaseHue => mat.hue,
        MaterialParam::Exposure => active_camera_entity(world)
            .and_then(|e| world.cameras().get(e))
            .map(|c| c.exposure)
            .unwrap_or(1.0),
        MaterialParam::LightAzimuth => key_light_dir(world)
            .map(|d| dir_to_az_el(d).0)
            .unwrap_or(35.0),
    }
}

/// Write a Material Editor slider value into the ECS components it drives.
pub fn set_editor_param(world: &mut World, p: MaterialParam, v: f32) {
    if !v.is_finite() {
        return;
    }
    match p {
        MaterialParam::Metallic | MaterialParam::Roughness | MaterialParam::BaseHue => {
            let Some(e) = material_editor_target(world) else {
                return;
            };
            let Some(mut m) = world.materials().get(e) else {
                return;
            };
            match p {
                MaterialParam::Metallic => m.metallic = v.clamp(0.0, 1.0),
                MaterialParam::Roughness => m.roughness = v.clamp(0.04, 1.0),
                _ => m.set_hue(v.clamp(0.0, 360.0)),
            }
            world.insert_material(e, m);
        }
        MaterialParam::Exposure => {
            if let Some(c) = active_camera_entity(world) {
                if let Some(d) = world.cameras().dense_of(c) {
                    world.cameras_mut().exposure[d] = v.clamp(0.0, 16.0);
                }
            }
        }
        MaterialParam::LightAzimuth => {
            let e = world.key_light;
            if world.lights().dense_of(e).is_none() {
                return;
            }
            let el = key_light_dir(world)
                .map(|d| dir_to_az_el(d).1)
                .unwrap_or(40.0);
            let rot = rotation_facing(az_el_to_dir(v.rem_euclid(360.0), el));
            if let Some(td) = world.transforms().dense_of(e) {
                world.transforms_mut().rot[td] = rot;
                world.parenting_mut().dirty = true;
            }
        }
    }
}

/// Apply a preset PbrMaterial to the Material Editor target (keeps that entity's emissive).
pub fn apply_preset_to_target(world: &mut World, preset: PbrMaterial) {
    if let Some(e) = material_editor_target(world) {
        let emissive = world
            .materials()
            .get(e)
            .map(|m| m.emissive)
            .unwrap_or([0.0; 3]);
        world.insert_material(e, PbrMaterial { emissive, ..preset });
    }
}

/// Reset: target PbrMaterial, Camera exposure and the Key Light back to their defaults.
pub fn reset_editor(world: &mut World) {
    apply_preset_to_target(world, PbrMaterial::default());
    if let Some(c) = active_camera_entity(world) {
        if let Some(d) = world.cameras().dense_of(c) {
            world.cameras_mut().exposure[d] = Camera::default().exposure;
        }
    }
    let k = world.key_light;
    if world.lights().dense_of(k).is_some() {
        world.insert_light(k, default_key_light());
        if let Some(td) = world.transforms().dense_of(k) {
            world.transforms_mut().rot[td] = default_key_light_rotation();
            world.parenting_mut().dirty = true;
        }
    }
}

pub const KEY_LIGHT_AZIMUTH_DEG: f32 = 35.0;
pub const KEY_LIGHT_ELEVATION_DEG: f32 = 40.0;
pub const KEY_LIGHT_KELVIN: f32 = 5600.0;

pub fn kelvin_to_rgb(k: f32) -> [f32; 3] {
    let t = (k / 100.0).clamp(10.0, 400.0);
    let r = if t <= 66.0 {
        255.0
    } else {
        329.698_73 * (t - 60.0).powf(-0.133_204_76)
    };
    let g = if t <= 66.0 {
        99.470_8 * t.ln() - 161.119_57
    } else {
        288.122_16 * (t - 60.0).powf(-0.075_514_846)
    };
    let b = if t >= 66.0 {
        255.0
    } else if t <= 19.0 {
        0.0
    } else {
        138.517_73 * (t - 10.0).ln() - 305.044_8
    };
    [r, g, b].map(|c| srgb_to_linear(c.clamp(0.0, 255.0) / 255.0))
}
pub fn default_key_light() -> DirectionalLight {
    DirectionalLight {
        color: kelvin_to_rgb(KEY_LIGHT_KELVIN),
        intensity: 3.0,
    }
}
pub fn default_key_light_rotation() -> glam::Quat {
    rotation_facing(az_el_to_dir(KEY_LIGHT_AZIMUTH_DEG, KEY_LIGHT_ELEVATION_DEG))
}
