//! In-world ECS Inspector: sparse-set NameStore, static field reflection, two-pane PBR Canvas
//! (collapsible entity hierarchy + component/field editor), and lock-free Android IME edit bridge.

use crate::ecs::{sparse_lookup, sparse_set, Entity, Transform, World, MAX_PITCH, MIN_PITCH, NONE};
use crate::ui::{
    srgb_to_linear, Canvas, RectTransform, TextAlign, UIButton, UIButtonAction, UIImage, UIText,
};
use glam::{EulerRot, Quat, Vec2, Vec3A};
use std::cell::UnsafeCell;
use std::collections::HashSet;
use std::mem::MaybeUninit;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

// ------------------------------------------------------------------ NameStore (sparse-set SoA)

#[derive(Default, Debug)]
pub struct NameStore {
    pub sparse: Vec<u32>,
    pub dense_entities: Vec<u32>,
    pub entity: Vec<Entity>,
    pub name: Vec<String>,
}

impl NameStore {
    pub fn new() -> Self { Self::default() }
    pub fn len(&self) -> usize { self.dense_entities.len() }
    pub fn is_empty(&self) -> bool { self.dense_entities.is_empty() }
    #[inline]
    pub fn dense_of(&self, e: Entity) -> Option<usize> {
        sparse_lookup(&self.sparse, e.index).filter(|&d| self.entity[d] == e)
    }
    pub fn insert(&mut self, e: Entity, label: impl Into<String>) {
        if let Some(d) = self.dense_of(e) {
            self.name[d] = label.into();
            return;
        }
        if let Some(d) = sparse_lookup(&self.sparse, e.index) {
            self.remove_row(d);
        }
        sparse_set(&mut self.sparse, e.index, self.dense_entities.len() as u32);
        self.dense_entities.push(e.index);
        self.entity.push(e);
        self.name.push(label.into());
    }
    pub fn get(&self, e: Entity) -> Option<&str> {
        self.dense_of(e).map(|d| self.name[d].as_str())
    }
    pub fn display_name(&self, e: Entity) -> String {
        self.get(e)
            .map(|s| s.to_string())
            .unwrap_or_else(|| format!("Entity #{}", e.index))
    }
    fn remove_row(&mut self, d: usize) {
        let idx = self.dense_entities[d];
        self.sparse[idx as usize] = NONE;
        let last = self.dense_entities.len() - 1;
        self.dense_entities.swap_remove(d);
        self.entity.swap_remove(d);
        self.name.swap_remove(d);
        if d != last {
            self.sparse[self.dense_entities[d] as usize] = d as u32;
        }
    }
    pub fn remove(&mut self, e: Entity) -> bool {
        let d = match self.dense_of(e) { Some(d) => d, None => return false };
        self.remove_row(d);
        true
    }
}

// ------------------------------------------------------------------ Static Field Reflection

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FieldKind {
    Float,
    Int,
}

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ComponentKind {
    Transform = 0,
    Spinner = 1,
    Button = 2,
    CharacterController = 3,
    Parenting = 4,
    Renderable = 5,
    Canvas = 6,
    RectTransform = 7,
    UserInput = 8,
    PbrMaterial = 9,
    DirectionalLight = 10,
    Skybox = 11,
    Camera = 12,
    GlobalIllumination = 13,
}

impl ComponentKind {
    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::Transform),
            1 => Some(Self::Spinner),
            2 => Some(Self::Button),
            3 => Some(Self::CharacterController),
            4 => Some(Self::Parenting),
            5 => Some(Self::Renderable),
            6 => Some(Self::Canvas),
            7 => Some(Self::RectTransform),
            8 => Some(Self::UserInput),
            9 => Some(Self::PbrMaterial),
            10 => Some(Self::DirectionalLight),
            11 => Some(Self::Skybox),
            12 => Some(Self::Camera),
            13 => Some(Self::GlobalIllumination),
            _ => None,
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Self::Transform => "Transform",
            Self::Spinner => "Spinner",
            Self::Button => "Button",
            Self::CharacterController => "Controller",
            Self::Parenting => "Parenting",
            Self::Renderable => "Renderable",
            Self::Canvas => "Canvas",
            Self::RectTransform => "RectTransform",
            Self::UserInput => "UserInput",
            Self::PbrMaterial => "PbrMaterial",
            Self::DirectionalLight => "DirectionalLight",
            Self::Skybox => "Skybox",
            Self::Camera => "Camera",
            Self::GlobalIllumination => "GlobalIllumination",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct FieldId {
    pub entity: Entity,
    pub component: ComponentKind,
    pub field_idx: u8,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum FieldValue {
    Float(f32),
    Int(i32),
}

impl FieldValue {
    pub fn format(self) -> String {
        match self {
            FieldValue::Float(v) => format!("{v:.2}"),
            FieldValue::Int(v) => format!("{v}"),
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct FieldDescriptor {
    pub id: FieldId,
    pub name: &'static str,
    pub kind: FieldKind,
    pub value: FieldValue,
    pub editable: bool,
}

#[derive(Clone, Debug)]
pub struct ComponentInspect {
    pub kind: ComponentKind,
    pub fields: Vec<FieldDescriptor>,
}


pub const GI_FIELDS: [&str; 15] = [
    "enabled", "vox_diff", "vox_spec", "vox_bounce", "vox_extent",
    "gtao_int", "gtao_rad", "bent_nrm",
    "ssr_int", "ssr_max_r", "ssr_thick", "ssr_fade", "spec_occ",
    "gtgi_int", "gtgi_thick",
];
pub const MAT_FIELDS: [&str; 30] = [
    "base_r", "base_g", "base_b", "base_hue", "metallic", "roughness",
    "clearcoat", "cc_rough", "ior", "emit_r", "emit_g", "emit_b",
    "cc_ior", "spec_wt", "spec_r", "spec_g", "spec_b",
    "aniso", "aniso_rot",
    "sheen_r", "sheen_g", "sheen_b", "sheen_rgh",
    "irid", "irid_ior", "irid_nm",
    "sss", "sss_r", "sss_g", "sss_b",
];
pub const LIGHT_FIELDS: [&str; 4] = ["color.r", "color.g", "color.b", "intensity"];
/// Skybox fields 1..39 (field 0 is the enabled flag).
pub const SKY_FIELDS: [&str; 40] = [
    "", "zenith.r", "zenith.g", "zenith.b", "horiz.r", "horiz.g", "horiz.b", "ground.r", "ground.g", "ground.b",
    "nadir.r", "nadir.g", "nadir.b", "band.r", "band.g", "band.b", "top.r", "top.g", "top.b", "top_int",
    "key.r", "key.g", "key.b", "key_int", "key_sharp", "rim.r", "rim.g", "rim.b", "rim_int",
    "strip.r", "strip.g", "strip.b", "strip_int", "floor.r", "floor.g", "floor.b", "floor_int",
    "sky_int", "ibl_int", "floor_dark",
];

/// Skybox scalar/color mapping: returns (slot) where slot indexes a flat view.
fn sky_get(k: &crate::scene::Skybox, i: u8) -> Option<f32> {
    let c3 = |c: [f32; 3], base: u8| c[(i - base) as usize];
    Some(match i {
        1..=3 => c3(k.zenith, 1), 4..=6 => c3(k.horizon, 4), 7..=9 => c3(k.ground, 7), 10..=12 => c3(k.nadir, 10),
        13..=15 => c3(k.horizon_band, 13), 16..=18 => c3(k.top_softbox, 16), 19 => k.top_intensity,
        20..=22 => c3(k.key_softbox, 20), 23 => k.key_intensity, 24 => k.key_sharpness,
        25..=27 => c3(k.rim_softbox, 25), 28 => k.rim_intensity, 29..=31 => c3(k.strip, 29), 32 => k.strip_intensity,
        33..=35 => c3(k.floor_bounce, 33), 36 => k.floor_bounce_intensity, 37 => k.intensity, 38 => k.ibl_intensity,
        39 => k.floor_darkening,
        _ => return None,
    })
}
fn sky_set(k: &mut crate::scene::Skybox, i: u8, v: f32) -> bool {
    let col = v.max(0.0);
    let nn = v.max(0.0);
    match i {
        1..=3 => k.zenith[(i - 1) as usize] = col, 4..=6 => k.horizon[(i - 4) as usize] = col,
        7..=9 => k.ground[(i - 7) as usize] = col, 10..=12 => k.nadir[(i - 10) as usize] = col,
        13..=15 => k.horizon_band[(i - 13) as usize] = col, 16..=18 => k.top_softbox[(i - 16) as usize] = col,
        19 => k.top_intensity = nn, 20..=22 => k.key_softbox[(i - 20) as usize] = col, 23 => k.key_intensity = nn,
        24 => k.key_sharpness = v.clamp(0.01, 3.0), 25..=27 => k.rim_softbox[(i - 25) as usize] = col, 28 => k.rim_intensity = nn,
        29..=31 => k.strip[(i - 29) as usize] = col, 32 => k.strip_intensity = nn,
        33..=35 => k.floor_bounce[(i - 33) as usize] = col, 36 => k.floor_bounce_intensity = nn,
        37 => k.intensity = nn, 38 => k.ibl_intensity = nn, 39 => k.floor_darkening = v.clamp(0.0, 1.0),
        _ => return false,
    }
    true
}

pub fn field_meta(component: ComponentKind, field_idx: u8) -> Option<(&'static str, FieldKind, bool)> {
    match (component, field_idx) {
        (ComponentKind::Transform, 0) => Some(("pos.x", FieldKind::Float, true)),
        (ComponentKind::Transform, 1) => Some(("pos.y", FieldKind::Float, true)),
        (ComponentKind::Transform, 2) => Some(("pos.z", FieldKind::Float, true)),
        (ComponentKind::Transform, 3) => Some(("rot.x", FieldKind::Float, true)),
        (ComponentKind::Transform, 4) => Some(("rot.y", FieldKind::Float, true)),
        (ComponentKind::Transform, 5) => Some(("rot.z", FieldKind::Float, true)),
        (ComponentKind::Transform, 6) => Some(("scale.x", FieldKind::Float, true)),
        (ComponentKind::Transform, 7) => Some(("scale.y", FieldKind::Float, true)),
        (ComponentKind::Transform, 8) => Some(("scale.z", FieldKind::Float, true)),
        (ComponentKind::Spinner, 0) => Some(("axis.x", FieldKind::Float, true)),
        (ComponentKind::Spinner, 1) => Some(("axis.y", FieldKind::Float, true)),
        (ComponentKind::Spinner, 2) => Some(("axis.z", FieldKind::Float, true)),
        (ComponentKind::Spinner, 3) => Some(("speed", FieldKind::Float, true)),
        (ComponentKind::Button, 0) => Some(("toggled", FieldKind::Int, true)),
        (ComponentKind::Button, 1) => Some(("trans_spd", FieldKind::Float, true)),
        (ComponentKind::Button, 2) => Some(("hit_rad", FieldKind::Float, true)),
        (ComponentKind::CharacterController, 0) => Some(("move_spd", FieldKind::Float, true)),
        (ComponentKind::CharacterController, 1) => Some(("look_sens", FieldKind::Float, true)),
        (ComponentKind::CharacterController, 2) => Some(("yaw_deg", FieldKind::Float, true)),
        (ComponentKind::CharacterController, 3) => Some(("pitch_deg", FieldKind::Float, true)),
        (ComponentKind::Parenting, 0) => Some(("depth", FieldKind::Int, false)),
        (ComponentKind::Parenting, 1) => Some(("children", FieldKind::Int, false)),
        (ComponentKind::Canvas, 0) => Some(("width_px", FieldKind::Float, true)),
        (ComponentKind::Canvas, 1) => Some(("height_px", FieldKind::Float, true)),
        (ComponentKind::Canvas, 2) => Some(("ppu", FieldKind::Float, true)),
        (ComponentKind::RectTransform, 0) => Some(("anch_x", FieldKind::Float, true)),
        (ComponentKind::RectTransform, 1) => Some(("anch_y", FieldKind::Float, true)),
        (ComponentKind::RectTransform, 2) => Some(("size_x", FieldKind::Float, true)),
        (ComponentKind::RectTransform, 3) => Some(("size_y", FieldKind::Float, true)),
        (ComponentKind::PbrMaterial, i) if (i as usize) < MAT_FIELDS.len() => Some((MAT_FIELDS[i as usize], if i == 255 { FieldKind::Int } else { FieldKind::Float }, true)),
        (ComponentKind::DirectionalLight, i) if (i as usize) < LIGHT_FIELDS.len() => Some((LIGHT_FIELDS[i as usize], FieldKind::Float, true)),
        (ComponentKind::Camera, 0) => Some(("fov_deg", FieldKind::Float, true)),
        (ComponentKind::Camera, 1) => Some(("near", FieldKind::Float, true)),
        (ComponentKind::Camera, 2) => Some(("far", FieldKind::Float, true)),
        (ComponentKind::Camera, 3) => Some(("exposure", FieldKind::Float, true)),
        (ComponentKind::Skybox, 0) => Some(("enabled", FieldKind::Int, true)),
        (ComponentKind::GlobalIllumination, 0) => Some(("enabled", FieldKind::Int, true)),
        (ComponentKind::GlobalIllumination, i) if (i as usize) < GI_FIELDS.len() => Some((GI_FIELDS[i as usize], FieldKind::Float, true)),
        (ComponentKind::Skybox, i) if (i as usize) < SKY_FIELDS.len() => Some((SKY_FIELDS[i as usize], FieldKind::Float, true)),
        _ => None,
    }
}

pub fn read_field_value(world: &World, id: FieldId) -> Option<FieldValue> {
    if !world.entities.is_alive(id.entity) { return None; }
    let e = id.entity;
    match id.component {
        ComponentKind::Transform => {
            let d = world.transforms.dense_of(e)?;
            let p = world.transforms.pos[d];
            let s = world.transforms.scale[d];
            let (ry, rx, rz) = world.transforms.rot[d].to_euler(EulerRot::YXZ);
            match id.field_idx {
                0 => Some(FieldValue::Float(p.x)),
                1 => Some(FieldValue::Float(p.y)),
                2 => Some(FieldValue::Float(p.z)),
                3 => Some(FieldValue::Float(rx.to_degrees())),
                4 => Some(FieldValue::Float(ry.to_degrees())),
                5 => Some(FieldValue::Float(rz.to_degrees())),
                6 => Some(FieldValue::Float(s.x)),
                7 => Some(FieldValue::Float(s.y)),
                8 => Some(FieldValue::Float(s.z)),
                _ => None,
            }
        }
        ComponentKind::Spinner => {
            let d = world.spinners.dense_of(e)?;
            let a = world.spinners.axis[d];
            match id.field_idx {
                0 => Some(FieldValue::Float(a.x)),
                1 => Some(FieldValue::Float(a.y)),
                2 => Some(FieldValue::Float(a.z)),
                3 => Some(FieldValue::Float(world.spinners.speed[d])),
                _ => None,
            }
        }
        ComponentKind::Button => {
            let d = world.buttons.dense_of(e)?;
            match id.field_idx {
                0 => Some(FieldValue::Int(world.buttons.toggled[d] as i32)),
                1 => Some(FieldValue::Float(world.buttons.transition_speed[d])),
                2 => Some(FieldValue::Float(world.buttons.hit_radius[d])),
                _ => None,
            }
        }
        ComponentKind::CharacterController => {
            let d = world.controllers.dense_of(e)?;
            match id.field_idx {
                0 => Some(FieldValue::Float(world.controllers.move_speed[d])),
                1 => Some(FieldValue::Float(world.controllers.look_sensitivity[d])),
                2 => Some(FieldValue::Float(world.controllers.yaw[d].to_degrees())),
                3 => Some(FieldValue::Float(world.controllers.pitch[d].to_degrees())),
                _ => None,
            }
        }
        ComponentKind::Parenting => match id.field_idx {
            0 => Some(FieldValue::Int(world.parenting.depth_of(e) as i32)),
            1 => Some(FieldValue::Int(world.parenting.child_count_of(e) as i32)),
            _ => None,
        },
        ComponentKind::Canvas => {
            let d = world.canvases.dense_of(e)?;
            match id.field_idx {
                0 => Some(FieldValue::Float(world.canvases.width_px[d])),
                1 => Some(FieldValue::Float(world.canvases.height_px[d])),
                2 => Some(FieldValue::Float(world.canvases.pixels_per_unit[d])),
                _ => None,
            }
        }
        ComponentKind::RectTransform => {
            let d = world.rects.dense_of(e)?;
            match id.field_idx {
                0 => Some(FieldValue::Float(world.rects.anchored_pos[d].x)),
                1 => Some(FieldValue::Float(world.rects.anchored_pos[d].y)),
                2 => Some(FieldValue::Float(world.rects.size_delta[d].x)),
                3 => Some(FieldValue::Float(world.rects.size_delta[d].y)),
                _ => None,
            }
        }
        ComponentKind::PbrMaterial => {
            let m = world.materials.get(e)?;
            let i = id.field_idx;
            Some(FieldValue::Float(match i {
                0..=2 => m.base_color[i as usize],
                3 => m.hue,
                4 => m.metallic,
                5 => m.roughness,
                6 => m.clearcoat,
                7 => m.clearcoat_roughness,
                8 => m.ior,
                9..=11 => m.emissive[(i - 9) as usize],
                12 => m.clearcoat_ior,
                13 => m.specular_weight,
                14..=16 => m.specular_tint[(i - 14) as usize],
                17 => m.anisotropy,
                18 => m.anisotropy_rotation,
                19..=21 => m.sheen_color[(i - 19) as usize],
                22 => m.sheen_roughness,
                23 => m.iridescence,
                24 => m.iridescence_ior,
                25 => m.iridescence_thickness_nm,
                26 => m.subsurface,
                27..=29 => m.subsurface_color[(i - 27) as usize],
                _ => return None,
            }))
        }
        ComponentKind::DirectionalLight => {
            let d = world.lights.dense_of(e)?;
            let i = id.field_idx;
            Some(FieldValue::Float(match i {
                0..=2 => world.lights.color[d][i as usize],
                3 => world.lights.intensity[d],
                _ => return None,
            }))
        }
        ComponentKind::Camera => {
            let c = world.cameras.get(e)?;
            Some(FieldValue::Float(match id.field_idx {
                0 => c.fov_y_deg, 1 => c.near, 2 => c.far, 3 => c.exposure, _ => return None,
            }))
        }
        ComponentKind::Skybox => {
            let d = world.skyboxes.dense_of(e)?;
            let k = &world.skyboxes.data[d];
            if id.field_idx == 0 { return Some(FieldValue::Int(k.enabled as i32)); }
            sky_get(k, id.field_idx).map(FieldValue::Float)
        }
        ComponentKind::GlobalIllumination => {
            let g = world.gi.get(e)?;
            match id.field_idx {
                0 => Some(FieldValue::Int(g.enabled as i32)),
                1 => Some(FieldValue::Float(g.voxel_diffuse_intensity)),
                2 => Some(FieldValue::Float(g.voxel_specular_intensity)),
                3 => Some(FieldValue::Float(g.voxel_bounce_strength)),
                4 => Some(FieldValue::Float(g.voxel_world_extent)),
                5 => Some(FieldValue::Float(g.gtao_intensity)),
                6 => Some(FieldValue::Float(g.gtao_radius)),
                7 => Some(FieldValue::Float(g.bent_normal_strength)),
                8 => Some(FieldValue::Float(g.ssr_intensity)),
                9 => Some(FieldValue::Float(g.ssr_max_roughness)),
                10 => Some(FieldValue::Float(g.ssr_thickness)),
                11 => Some(FieldValue::Float(g.ssr_border_fade)),
                12 => Some(FieldValue::Float(g.specular_occlusion_strength)),
                13 => Some(FieldValue::Float(g.gtgi_intensity)),
                14 => Some(FieldValue::Float(g.gtgi_thickness)),
                _ => None,
            }
        }
        ComponentKind::Renderable | ComponentKind::UserInput => None,
    }
}

/// Inspect all components and live fields on an entity.
pub fn inspect_entity(world: &World, entity: Entity) -> Vec<ComponentInspect> {
    if !world.entities.is_alive(entity) { return Vec::new(); }
    let mut out = Vec::new();

    let push_comp = |out: &mut Vec<ComponentInspect>, kind: ComponentKind, count: u8| {
        let mut fields = Vec::with_capacity(count as usize);
        for idx in 0..count {
            if let (Some((name, fkind, editable)), Some(value)) = (
                field_meta(kind, idx),
                read_field_value(world, FieldId { entity, component: kind, field_idx: idx }),
            ) {
                fields.push(FieldDescriptor {
                    id: FieldId { entity, component: kind, field_idx: idx },
                    name,
                    kind: fkind,
                    value,
                    editable,
                });
            }
        }
        out.push(ComponentInspect { kind, fields });
    };

    if world.transforms.dense_of(entity).is_some() { push_comp(&mut out, ComponentKind::Transform, 9); }
    if world.spinners.dense_of(entity).is_some() { push_comp(&mut out, ComponentKind::Spinner, 4); }
    if world.buttons.dense_of(entity).is_some() { push_comp(&mut out, ComponentKind::Button, 3); }
    if world.controllers.dense_of(entity).is_some() { push_comp(&mut out, ComponentKind::CharacterController, 4); }
    if world.canvases.dense_of(entity).is_some() { push_comp(&mut out, ComponentKind::Canvas, 3); }
    if world.rects.dense_of(entity).is_some() { push_comp(&mut out, ComponentKind::RectTransform, 4); }
    if world.parenting.dense_of(entity).is_some() { push_comp(&mut out, ComponentKind::Parenting, 2); }
    if world.materials.dense_of(entity).is_some() { push_comp(&mut out, ComponentKind::PbrMaterial, 30); }
    if world.lights.dense_of(entity).is_some() { push_comp(&mut out, ComponentKind::DirectionalLight, 4); }
    if world.skyboxes.dense_of(entity).is_some() { push_comp(&mut out, ComponentKind::Skybox, 40); }
    if world.cameras.dense_of(entity).is_some() { push_comp(&mut out, ComponentKind::Camera, 4); }
    if world.gi.dense_of(entity).is_some() { push_comp(&mut out, ComponentKind::GlobalIllumination, 15); }
    if world.renderables.dense_of(entity).is_some() { push_comp(&mut out, ComponentKind::Renderable, 0); }
    if world.inputs.dense_of(entity).is_some() { push_comp(&mut out, ComponentKind::UserInput, 0); }

    out
}

/// Apply a numeric field edit directly to the entity's SoA component store.
pub fn apply_field_edit(world: &mut World, id: FieldId, val: FieldValue) -> bool {
    if !world.entities.is_alive(id.entity) { return false; }
    let e = id.entity;
    let as_f32 = match val { FieldValue::Float(v) => v, FieldValue::Int(v) => v as f32 };
    let as_i32 = match val { FieldValue::Int(v) => v, FieldValue::Float(v) => v.round() as i32 };
    if as_f32.is_nan() || !as_f32.is_finite() { return false; }

    match id.component {
        ComponentKind::Transform => {
            let d = match world.transforms.dense_of(e) { Some(d) => d, None => return false };
            match id.field_idx {
                0 => world.transforms.pos[d].x = as_f32,
                1 => world.transforms.pos[d].y = as_f32,
                2 => world.transforms.pos[d].z = as_f32,
                3 | 4 | 5 => {
                    let (mut ry, mut rx, mut rz) = world.transforms.rot[d].to_euler(EulerRot::YXZ);
                    match id.field_idx {
                        3 => rx = as_f32.to_radians(),
                        4 => ry = as_f32.to_radians(),
                        _ => rz = as_f32.to_radians(),
                    }
                    world.transforms.rot[d] = Quat::from_euler(EulerRot::YXZ, ry, rx, rz);
                }
                6 => world.transforms.scale[d].x = as_f32,
                7 => world.transforms.scale[d].y = as_f32,
                8 => world.transforms.scale[d].z = as_f32,
                _ => return false,
            }
            world.transforms.revision = world.transforms.revision.wrapping_add(1);
            world.parenting.dirty = true;
            if e == world.key_light && (3..=5).contains(&id.field_idx) { crate::ui::sync_all_sliders_from_material(world); }
            true
        }
        ComponentKind::Spinner => {
            let d = match world.spinners.dense_of(e) { Some(d) => d, None => return false };
            match id.field_idx {
                0 | 1 | 2 => {
                    let mut a = world.spinners.axis[d];
                    match id.field_idx {
                        0 => a.x = as_f32,
                        1 => a.y = as_f32,
                        _ => a.z = as_f32,
                    }
                    if a.length_squared() > 1e-10 {
                        world.spinners.axis[d] = a.normalize();
                    }
                    true
                }
                3 => { world.spinners.speed[d] = as_f32; true }
                _ => false,
            }
        }
        ComponentKind::Button => {
            let d = match world.buttons.dense_of(e) { Some(d) => d, None => return false };
            match id.field_idx {
                0 => { world.buttons.toggled[d] = (as_i32 != 0) as u8; true }
                1 => { world.buttons.transition_speed[d] = as_f32.max(0.05); true }
                2 => { world.buttons.hit_radius[d] = as_f32.max(0.05); true }
                _ => false,
            }
        }
        ComponentKind::CharacterController => {
            let d = match world.controllers.dense_of(e) { Some(d) => d, None => return false };
            match id.field_idx {
                0 => { world.controllers.move_speed[d] = as_f32.max(0.0); true }
                1 => { world.controllers.look_sensitivity[d] = as_f32.max(0.01); true }
                2 => { world.controllers.yaw[d] = as_f32.to_radians().rem_euclid(std::f32::consts::TAU); true }
                3 => { world.controllers.pitch[d] = as_f32.to_radians().clamp(MIN_PITCH, MAX_PITCH); true }
                _ => false,
            }
        }
        ComponentKind::Canvas => {
            let d = match world.canvases.dense_of(e) { Some(d) => d, None => return false };
            match id.field_idx {
                0 => { world.canvases.width_px[d] = as_f32.max(64.0); true }
                1 => { world.canvases.height_px[d] = as_f32.max(64.0); true }
                2 => { world.canvases.pixels_per_unit[d] = as_f32.max(10.0); true }
                _ => false,
            }
        }
        ComponentKind::RectTransform => {
            let d = match world.rects.dense_of(e) { Some(d) => d, None => return false };
            match id.field_idx {
                0 => { world.rects.anchored_pos[d].x = as_f32; true }
                1 => { world.rects.anchored_pos[d].y = as_f32; true }
                2 => { world.rects.size_delta[d].x = as_f32; true }
                3 => { world.rects.size_delta[d].y = as_f32; true }
                _ => false,
            }
        }
        ComponentKind::PbrMaterial => {
            let Some(mut m) = world.materials.get(e) else { return false };
            let i = id.field_idx;
            let v = as_f32;
            match i {
                0..=2 => { m.base_color[i as usize] = v.clamp(0.0, 1.0); m.hue = crate::scene::linear_rgb_to_hue(m.base_color); }
                3 => m.set_hue(v),
                4 => m.metallic = v.clamp(0.0, 1.0),
                5 => m.roughness = v.clamp(0.04, 1.0),
                6 => m.clearcoat = v.clamp(0.0, 1.0),
                7 => m.clearcoat_roughness = v.clamp(0.04, 1.0),
                8 => m.ior = v.clamp(1.0, 2.5),
                9..=11 => m.emissive[(i - 9) as usize] = v.max(0.0),
                12 => m.clearcoat_ior = v.clamp(1.0, 2.5),
                13 => m.specular_weight = v.clamp(0.0, 2.0),
                14..=16 => m.specular_tint[(i - 14) as usize] = v.clamp(0.0, 1.0),
                17 => m.anisotropy = v.clamp(-1.0, 1.0),
                18 => m.anisotropy_rotation = v.clamp(0.0, 360.0),
                19..=21 => m.sheen_color[(i - 19) as usize] = v.clamp(0.0, 1.0),
                22 => m.sheen_roughness = v.clamp(0.04, 1.0),
                23 => m.iridescence = v.clamp(0.0, 1.0),
                24 => m.iridescence_ior = v.clamp(1.0, 2.5),
                25 => m.iridescence_thickness_nm = v.clamp(100.0, 1200.0),
                26 => m.subsurface = v.clamp(0.0, 1.0),
                27..=29 => m.subsurface_color[(i - 27) as usize] = v.clamp(0.0, 1.0),
                _ => return false,
            }
            world.materials.insert(e, m);
            crate::ui::sync_all_sliders_from_material(world);
            true
        }
        ComponentKind::DirectionalLight => {
            let d = match world.lights.dense_of(e) { Some(d) => d, None => return false };
            match id.field_idx {
                0..=2 => world.lights.color[d][id.field_idx as usize] = as_f32.max(0.0),
                3 => world.lights.intensity[d] = as_f32.max(0.0),
                _ => return false,
            }
            true
        }
        ComponentKind::Camera => {
            let Some(mut c) = world.cameras.get(e) else { return false };
            match id.field_idx {
                0 => c.fov_y_deg = as_f32.clamp(20.0, 120.0),
                1 => c.near = as_f32.max(1e-3).min(c.far * 0.5),
                2 => c.far = as_f32.max(c.near * 2.0),
                3 => { c.exposure = as_f32.clamp(0.0, 16.0); }
                _ => return false,
            }
            world.cameras.insert(e, c);
            if id.field_idx == 3 { crate::ui::sync_all_sliders_from_material(world); }
            true
        }
        ComponentKind::Skybox => {
            let d = match world.skyboxes.dense_of(e) { Some(d) => d, None => return false };
            if id.field_idx == 0 { world.skyboxes.data[d].enabled = as_i32 != 0; return true; }
            sky_set(&mut world.skyboxes.data[d], id.field_idx, as_f32)
        }
        ComponentKind::GlobalIllumination => {
            let Some(mut g) = world.gi.get(e) else { return false };
            match id.field_idx {
                0 => g.enabled = as_i32 != 0,
                1 => g.voxel_diffuse_intensity = as_f32.clamp(0.0, 8.0),
                2 => g.voxel_specular_intensity = as_f32.clamp(0.0, 8.0),
                3 => g.voxel_bounce_strength = as_f32.clamp(0.0, 0.85),
                4 => g.voxel_world_extent = as_f32.clamp(2.0, 64.0),
                5 => g.gtao_intensity = as_f32.clamp(0.0, 2.0),
                6 => g.gtao_radius = as_f32.clamp(0.05, 4.0),
                7 => g.bent_normal_strength = as_f32.clamp(0.0, 1.0),
                8 => g.ssr_intensity = as_f32.clamp(0.0, 4.0),
                9 => g.ssr_max_roughness = as_f32.clamp(0.05, 1.0),
                10 => g.ssr_thickness = as_f32.clamp(0.01, 2.0),
                11 => g.ssr_border_fade = as_f32.clamp(0.01, 0.45),
                12 => g.specular_occlusion_strength = as_f32.clamp(0.0, 2.0),
                13 => g.gtgi_intensity = as_f32.clamp(0.0, 4.0),
                14 => g.gtgi_thickness = as_f32.clamp(0.02, 2.0),
                _ => return false,
            }
            world.gi.insert(e, g);
            true
        }
        ComponentKind::Parenting | ComponentKind::Renderable | ComponentKind::UserInput => false,
    }
}

// ------------------------------------------------------------------ Lock-free Keyboard Edit Bridge

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KeyboardEditRequest {
    pub seq: u64,
    pub entity_idx: u32,
    pub entity_gen: u32,
    pub component: u8,
    pub field_idx: u8,
    pub is_int: bool,
    pub label: String,
    pub current_text: String,
}

/// Thread-safe mailbox: engine writes on field-pill click; UI thread polls with a single atomic load when idle.
pub struct KeyboardRequestMailbox {
    seq: AtomicU64,
    taken_seq: AtomicU64,
    req: Mutex<Option<KeyboardEditRequest>>,
}

impl Default for KeyboardRequestMailbox {
    fn default() -> Self {
        KeyboardRequestMailbox {
            seq: AtomicU64::new(0),
            taken_seq: AtomicU64::new(0),
            req: Mutex::new(None),
        }
    }
}

impl KeyboardRequestMailbox {
    pub fn new() -> Self { Self::default() }
    pub fn publish(&self, r: KeyboardEditRequest) {
        let s = r.seq;
        *self.req.lock().unwrap_or_else(|p| p.into_inner()) = Some(r);
        self.seq.store(s, Ordering::Release);
    }
    /// Fast path: 1 atomic load when nothing new is pending.
    pub fn take_pending(&self) -> Option<KeyboardEditRequest> {
        let s = self.seq.load(Ordering::Acquire);
        if s == self.taken_seq.load(Ordering::Relaxed) { return None; }
        self.taken_seq.store(s, Ordering::Relaxed);
        self.req.lock().unwrap_or_else(|p| p.into_inner()).take()
    }
}

#[derive(Clone, Copy, Debug)]
pub struct FieldEdit {
    pub id: FieldId,
    pub value: FieldValue,
}

const EDIT_CAP: usize = 32;

struct EditRing {
    slots: [UnsafeCell<MaybeUninit<FieldEdit>>; EDIT_CAP],
    head: AtomicUsize,
    tail: AtomicUsize,
}
unsafe impl Send for EditRing {}
unsafe impl Sync for EditRing {}

pub struct FieldEditProducer(Arc<EditRing>);
pub struct FieldEditConsumer(Arc<EditRing>);
unsafe impl Send for FieldEditProducer {}
unsafe impl Send for FieldEditConsumer {}

pub fn field_edit_queue() -> (FieldEditProducer, FieldEditConsumer) {
    let r = Arc::new(EditRing {
        slots: std::array::from_fn(|_| UnsafeCell::new(MaybeUninit::uninit())),
        head: AtomicUsize::new(0),
        tail: AtomicUsize::new(0),
    });
    (FieldEditProducer(r.clone()), FieldEditConsumer(r))
}

impl FieldEditProducer {
    pub fn push(&self, ev: FieldEdit) -> bool {
        let r = &*self.0;
        let tail = r.tail.load(Ordering::Relaxed);
        let head = r.head.load(Ordering::Acquire);
        if tail.wrapping_sub(head) >= EDIT_CAP { return false; }
        unsafe { (*r.slots[tail & (EDIT_CAP - 1)].get()).write(ev); }
        r.tail.store(tail.wrapping_add(1), Ordering::Release);
        true
    }
}

impl FieldEditConsumer {
    pub fn drain(&self, out: &mut Vec<FieldEdit>) {
        out.clear();
        let r = &*self.0;
        let mut head = r.head.load(Ordering::Relaxed);
        let tail = r.tail.load(Ordering::Acquire);
        while head != tail {
            out.push(unsafe { (*r.slots[head & (EDIT_CAP - 1)].get()).assume_init() });
            head = head.wrapping_add(1);
        }
        r.head.store(head, Ordering::Release);
    }
}

// ------------------------------------------------------------------ Inspector State & Hierarchy Builder

#[derive(Debug)]
pub struct InspectorState {
    pub canvas: Entity,
    pub left_list: Entity,
    pub right_list: Entity,
    pub right_title_text: Entity,
    pub selected_entity: Option<Entity>,
    pub collapsed: HashSet<Entity>,
    pub collapsed_components: HashSet<(Entity, ComponentKind)>,
    pub left_scroll: usize,
    pub right_scroll: usize,
    pub dirty: bool,
    pub live_field_texts: Vec<(FieldId, Entity)>,
    pub dynamic_left: Vec<Entity>,
    pub dynamic_right: Vec<Entity>,
    pub pending_keyboard_request: Option<KeyboardEditRequest>,
    pub seq_counter: u64,
    pub refresh_tick: u32,
    pub last_entity_count: u32,
    pub last_parenting_rev: u64,
}

impl Default for InspectorState {
    fn default() -> Self {
        InspectorState {
            canvas: Entity::NULL,
            left_list: Entity::NULL,
            right_list: Entity::NULL,
            right_title_text: Entity::NULL,
            selected_entity: None,
            collapsed: HashSet::new(),
            collapsed_components: HashSet::new(),
            left_scroll: 0,
            right_scroll: 0,
            dirty: false,
            live_field_texts: Vec::new(),
            dynamic_left: Vec::new(),
            dynamic_right: Vec::new(),
            pending_keyboard_request: None,
            seq_counter: 0,
            refresh_tick: 0,
            last_entity_count: 0,
            last_parenting_rev: u64::MAX,
        }
    }
}

/// Visible hierarchy rows in tree order: (entity, depth, has_children).
pub fn build_visible_hierarchy(world: &World) -> Vec<(Entity, u16, bool)> {
    let mut roots: Vec<Entity> = Vec::new();
    for (idx, &gen) in world.entities.generations.iter().enumerate() {
        if gen != 0 && (gen & 1) == 1 {
            let e = Entity { index: idx as u32, generation: gen };
            if world.parent_of(e).is_none() {
                roots.push(e);
            }
        }
    }
    roots.sort_by_key(|e| e.index);

    let mut out = Vec::new();
    fn visit(world: &World, e: Entity, depth: u16, out: &mut Vec<(Entity, u16, bool)>) {
        let mut kids: Vec<Entity> = world.children_of(e).collect();
        kids.reverse(); // ParentingStore links newest at front; reverse restores spawn order
        let has_kids = !kids.is_empty();
        out.push((e, depth, has_kids));
        if has_kids && !world.inspector.collapsed.contains(&e) {
            for k in kids {
                visit(world, k, depth.saturating_add(1), out);
            }
        }
    }
    for r in roots {
        visit(world, r, 0, &mut out);
    }
    out
}

/// Trigger a native Android keyboard edit request for a clicked field pill.
pub fn request_field_keyboard_edit(world: &mut World, id: FieldId) {
    let (fname, fkind, editable) = match field_meta(id.component, id.field_idx) {
        Some(m) => m,
        None => return,
    };
    if !editable { return; }
    let val = match read_field_value(world, id) {
        Some(v) => v,
        None => return,
    };
    world.inspector.seq_counter = world.inspector.seq_counter.wrapping_add(1);
    let ename = world.names.display_name(id.entity);
    world.inspector.pending_keyboard_request = Some(KeyboardEditRequest {
        seq: world.inspector.seq_counter,
        entity_idx: id.entity.index,
        entity_gen: id.entity.generation,
        component: id.component as u8,
        field_idx: id.field_idx,
        is_int: fkind == FieldKind::Int,
        label: format!("{} · {}.{}", ename, id.component.name(), fname),
        current_text: val.format(),
    });
}

// ------------------------------------------------------------------ Two-Pane PBR Inspector Canvas

const MAX_VISIBLE_LEFT: usize = 15;
const MAX_VISIBLE_RIGHT: usize = 15;
const ROW_H: f32 = 36.0;
const ROW_STEP: f32 = 41.0;

pub fn spawn_inspector_canvas(world: &mut World, main_cube: Entity, material_canvas: Entity) -> Entity {
    let canvas_w = 860.0f32;
    let canvas_h = 780.0f32;
    let ppu = 400.0f32;

    let canvas = world.spawn();
    world.insert_name(canvas, "Inspector");
    world.insert_transform(canvas, Transform {
        pos: Vec3A::new(2.45, 0.0, 0.6),
        rot: Quat::from_rotation_y(-0.42),
        scale: Vec3A::ONE,
    });
    world.insert_canvas(canvas, Canvas { width_px: canvas_w, height_px: canvas_h, pixels_per_unit: ppu });

    // Frosted dark anodized PBR backing panel (matches Material Editor)
    let panel = world.spawn();
    world.insert_name(panel, "Inspector Panel");
    world.insert_transform(panel, Transform::default());
    world.insert_rect(panel, RectTransform {
        anchor_min: Vec2::ZERO, anchor_max: Vec2::ONE, pivot: Vec2::splat(0.5),
        anchored_pos: Vec2::ZERO, size_delta: Vec2::ZERO, z_layer: 0.0, clips_children: true,
    });
    world.insert_ui_image(panel, UIImage {
        color: [0.025, 0.032, 0.048, 0.90],
        emissive: [0.008, 0.012, 0.022],
        border_color: [0.28, 0.38, 0.54, 0.95],
        metallic: 0.15, roughness: 0.25, corner_radius: 24.0, border_width: 3.0,
    });
    world.set_parent(panel, canvas).unwrap();

    // ---- Left Pane: Hierarchy ----
    let left_pane = world.spawn();
    world.insert_name(left_pane, "Hierarchy Pane");
    world.insert_transform(left_pane, Transform::default());
    world.insert_rect(left_pane, RectTransform {
        anchor_min: Vec2::new(0.0, 0.0), anchor_max: Vec2::new(0.42, 1.0), pivot: Vec2::new(0.0, 0.5),
        anchored_pos: Vec2::new(18.0, 0.0), size_delta: Vec2::new(-24.0, -36.0), z_layer: 1.0, clips_children: true,
    });
    world.insert_ui_image(left_pane, UIImage {
        color: [0.016, 0.022, 0.034, 0.92],
        emissive: [0.004, 0.007, 0.012],
        border_color: [0.20, 0.28, 0.40, 0.90],
        metallic: 0.15, roughness: 0.30, corner_radius: 16.0, border_width: 2.0,
    });
    world.set_parent(left_pane, panel).unwrap();

    // Left header + scroll buttons
    let lh = world.spawn();
    world.insert_transform(lh, Transform::default());
    world.insert_rect(lh, RectTransform {
        anchor_min: Vec2::new(0.0, 1.0), anchor_max: Vec2::new(1.0, 1.0), pivot: Vec2::new(0.0, 1.0),
        anchored_pos: Vec2::new(14.0, -14.0), size_delta: Vec2::new(-100.0, 34.0), z_layer: 1.0, clips_children: false,
    });
    world.insert_ui_text(lh, UIText {
        text: "HIERARCHY".into(), font_size: 24.0,
        color: [0.90, 0.95, 1.0, 1.0], emissive: [0.55, 0.78, 1.05],
        metallic: 0.1, roughness: 0.25, align: TextAlign::Left,
    });
    world.set_parent(lh, left_pane).unwrap();

    spawn_small_btn(world, left_pane, "^", Vec2::new(-52.0, -14.0), UIButtonAction::InspectorScrollLeft(-1));
    spawn_small_btn(world, left_pane, "v", Vec2::new(-14.0, -14.0), UIButtonAction::InspectorScrollLeft(1));

    let left_list = world.spawn();
    world.insert_transform(left_list, Transform::default());
    world.insert_rect(left_list, RectTransform {
        anchor_min: Vec2::new(0.0, 0.0), anchor_max: Vec2::new(1.0, 1.0), pivot: Vec2::new(0.5, 0.0),
        anchored_pos: Vec2::new(0.0, 12.0), size_delta: Vec2::new(-18.0, -70.0), z_layer: 1.0, clips_children: true,
    });
    world.set_parent(left_list, left_pane).unwrap();

    // ---- Right Pane: Selected Entity Components & Fields ----
    let right_pane = world.spawn();
    world.insert_name(right_pane, "Components Pane");
    world.insert_transform(right_pane, Transform::default());
    world.insert_rect(right_pane, RectTransform {
        anchor_min: Vec2::new(0.42, 0.0), anchor_max: Vec2::new(1.0, 1.0), pivot: Vec2::new(1.0, 0.5),
        anchored_pos: Vec2::new(-18.0, 0.0), size_delta: Vec2::new(-24.0, -36.0), z_layer: 1.0, clips_children: true,
    });
    world.insert_ui_image(right_pane, UIImage {
        color: [0.016, 0.022, 0.034, 0.92],
        emissive: [0.004, 0.007, 0.012],
        border_color: [0.20, 0.28, 0.40, 0.90],
        metallic: 0.15, roughness: 0.30, corner_radius: 16.0, border_width: 2.0,
    });
    world.set_parent(right_pane, panel).unwrap();

    let rh = world.spawn();
    world.insert_transform(rh, Transform::default());
    world.insert_rect(rh, RectTransform {
        anchor_min: Vec2::new(0.0, 1.0), anchor_max: Vec2::new(1.0, 1.0), pivot: Vec2::new(0.0, 1.0),
        anchored_pos: Vec2::new(14.0, -14.0), size_delta: Vec2::new(-100.0, 34.0), z_layer: 1.0, clips_children: false,
    });
    world.insert_ui_text(rh, UIText {
        text: "INSPECTOR".into(), font_size: 24.0,
        color: [0.92, 0.96, 1.0, 1.0], emissive: [0.65, 0.85, 1.10],
        metallic: 0.1, roughness: 0.25, align: TextAlign::Left,
    });
    world.set_parent(rh, right_pane).unwrap();

    spawn_small_btn(world, right_pane, "^", Vec2::new(-52.0, -14.0), UIButtonAction::InspectorScrollRight(-1));
    spawn_small_btn(world, right_pane, "v", Vec2::new(-14.0, -14.0), UIButtonAction::InspectorScrollRight(1));

    let right_list = world.spawn();
    world.insert_transform(right_list, Transform::default());
    world.insert_rect(right_list, RectTransform {
        anchor_min: Vec2::new(0.0, 0.0), anchor_max: Vec2::new(1.0, 1.0), pivot: Vec2::new(0.5, 0.0),
        anchored_pos: Vec2::new(0.0, 12.0), size_delta: Vec2::new(-18.0, -70.0), z_layer: 1.0, clips_children: true,
    });
    world.set_parent(right_list, right_pane).unwrap();

    world.inspector.canvas = canvas;
    world.inspector.left_list = left_list;
    world.inspector.right_list = right_list;
    world.inspector.right_title_text = rh;
    world.inspector.selected_entity = Some(main_cube);
    world.inspector.collapsed.insert(material_canvas);
    world.inspector.collapsed.insert(canvas);
    world.inspector.dirty = true;

    rebuild_inspector_ui(world);
    canvas
}

fn spawn_small_btn(world: &mut World, parent: Entity, label: &str, pos: Vec2, action: UIButtonAction) {
    let b = world.spawn();
    world.insert_transform(b, Transform::default());
    world.insert_rect(b, RectTransform {
        anchor_min: Vec2::new(1.0, 1.0), anchor_max: Vec2::new(1.0, 1.0), pivot: Vec2::new(1.0, 1.0),
        anchored_pos: pos, size_delta: Vec2::new(32.0, 32.0), z_layer: 2.0, clips_children: false,
    });
    let col = [srgb_to_linear(0.14), srgb_to_linear(0.19), srgb_to_linear(0.28), 0.96];
    let em = [0.16, 0.24, 0.38];
    world.insert_ui_image(b, UIImage {
        color: col, emissive: em, border_color: [0.40, 0.54, 0.76, 0.95],
        metallic: 0.3, roughness: 0.25, corner_radius: 8.0, border_width: 1.5,
    });
    world.insert_ui_button(b, UIButton { action, image_entity: b, base_color: col, base_emissive: em });
    world.set_parent(b, parent).unwrap();

    let t = world.spawn();
    world.insert_transform(t, Transform::default());
    world.insert_rect(t, RectTransform {
        anchor_min: Vec2::ZERO, anchor_max: Vec2::ONE, pivot: Vec2::splat(0.5),
        anchored_pos: Vec2::ZERO, size_delta: Vec2::ZERO, z_layer: 1.0, clips_children: false,
    });
    world.insert_ui_text(t, UIText {
        text: label.into(), font_size: 20.0,
        color: [0.95, 0.98, 1.0, 1.0], emissive: [0.60, 0.75, 0.95],
        metallic: 0.1, roughness: 0.25, align: TextAlign::Center,
    });
    world.set_parent(t, b).unwrap();
}

enum RightRow {
    CompHeader { kind: ComponentKind, collapsed: bool },
    Field(FieldDescriptor),
}

/// Rebuild only the dynamic Inspector rows when hierarchy / collapse / selection / scroll changes.
pub fn rebuild_inspector_ui(world: &mut World) {
    if world.inspector.canvas.is_null() || !world.entities.is_alive(world.inspector.canvas) {
        return;
    }

    // Clear previous dynamic rows cleanly
    let old_left = std::mem::take(&mut world.inspector.dynamic_left);
    for e in old_left { world.despawn_recursive(e); }
    let old_right = std::mem::take(&mut world.inspector.dynamic_right);
    for e in old_right { world.despawn_recursive(e); }
    world.inspector.live_field_texts.clear();

    // ---- Build Left Pane (Hierarchy) ----
    let rows = build_visible_hierarchy(world);
    let max_left_scroll = rows.len().saturating_sub(MAX_VISIBLE_LEFT);
    if world.inspector.left_scroll > max_left_scroll {
        world.inspector.left_scroll = max_left_scroll;
    }
    let left_list = world.inspector.left_list;
    let selected = world.inspector.selected_entity;
    let mut new_left = Vec::new();

    for (vis_i, &(e, depth, has_kids)) in rows.iter().skip(world.inspector.left_scroll).take(MAX_VISIBLE_LEFT).enumerate() {
        let y = -(vis_i as f32) * ROW_STEP;
        let indent = (depth as f32 * 18.0).min(120.0);
        let is_sel = selected == Some(e);

        let row = world.spawn();
        world.insert_transform(row, Transform::default());
        world.insert_rect(row, RectTransform {
            anchor_min: Vec2::new(0.0, 1.0), anchor_max: Vec2::new(1.0, 1.0), pivot: Vec2::new(0.5, 1.0),
            anchored_pos: Vec2::new(0.0, y), size_delta: Vec2::new(0.0, ROW_H), z_layer: 1.0, clips_children: false,
        });
        world.set_parent(row, left_list).unwrap();
        new_left.push(row);

        let mut text_x = indent;
        if has_kids {
            let is_col = world.inspector.collapsed.contains(&e);
            let tb = world.spawn();
            world.insert_transform(tb, Transform::default());
            world.insert_rect(tb, RectTransform {
                anchor_min: Vec2::new(0.0, 0.5), anchor_max: Vec2::new(0.0, 0.5), pivot: Vec2::new(0.0, 0.5),
                anchored_pos: Vec2::new(indent, 0.0), size_delta: Vec2::new(34.0, 30.0), z_layer: 2.0, clips_children: false,
            });
            let col = [srgb_to_linear(0.12), srgb_to_linear(0.16), srgb_to_linear(0.24), 0.96];
            let em = [0.14, 0.22, 0.34];
            world.insert_ui_image(tb, UIImage {
                color: col, emissive: em, border_color: [0.35, 0.48, 0.68, 0.9],
                metallic: 0.25, roughness: 0.3, corner_radius: 7.0, border_width: 1.5,
            });
            world.insert_ui_button(tb, UIButton {
                action: UIButtonAction::InspectorToggleCollapse(e),
                image_entity: tb, base_color: col, base_emissive: em,
            });
            world.set_parent(tb, row).unwrap();

            let tt = world.spawn();
            world.insert_transform(tt, Transform::default());
            world.insert_rect(tt, RectTransform {
                anchor_min: Vec2::ZERO, anchor_max: Vec2::ONE, pivot: Vec2::splat(0.5),
                anchored_pos: Vec2::ZERO, size_delta: Vec2::ZERO, z_layer: 1.0, clips_children: false,
            });
            world.insert_ui_text(tt, UIText {
                text: if is_col { ">".into() } else { "v".into() },
                font_size: 19.0, color: [0.95, 0.98, 1.0, 1.0], emissive: [0.55, 0.85, 1.1],
                metallic: 0.1, roughness: 0.25, align: TextAlign::Center,
            });
            world.set_parent(tt, tb).unwrap();
            text_x += 38.0;
        }

        // Selectable entity pill
        let sb = world.spawn();
        world.insert_transform(sb, Transform::default());
        world.insert_rect(sb, RectTransform {
            anchor_min: Vec2::new(0.0, 0.0), anchor_max: Vec2::new(1.0, 1.0), pivot: Vec2::new(0.0, 0.5),
            anchored_pos: Vec2::new(text_x, 0.0), size_delta: Vec2::new(-text_x, 0.0), z_layer: 1.0, clips_children: false,
        });
        let (col, em, bcol) = if is_sel {
            ([srgb_to_linear(0.14), srgb_to_linear(0.32), srgb_to_linear(0.46), 0.96],
             [0.18, 0.52, 0.82],
             [0.45, 0.85, 1.0, 1.0])
        } else {
            ([srgb_to_linear(0.07), srgb_to_linear(0.09), srgb_to_linear(0.14), 0.90],
             [0.03, 0.05, 0.08],
             [0.22, 0.28, 0.38, 0.80])
        };
        world.insert_ui_image(sb, UIImage {
            color: col, emissive: em, border_color: bcol,
            metallic: 0.2, roughness: 0.28, corner_radius: 8.0, border_width: if is_sel { 2.0 } else { 1.0 },
        });
        world.insert_ui_button(sb, UIButton {
            action: UIButtonAction::InspectorSelect(e),
            image_entity: sb, base_color: col, base_emissive: em,
        });
        world.set_parent(sb, row).unwrap();

        let st = world.spawn();
        world.insert_transform(st, Transform::default());
        world.insert_rect(st, RectTransform {
            anchor_min: Vec2::ZERO, anchor_max: Vec2::ONE, pivot: Vec2::splat(0.5),
            anchored_pos: Vec2::new(6.0, 0.0), size_delta: Vec2::new(-12.0, 0.0), z_layer: 1.0, clips_children: false,
        });
        let mut label = world.names.display_name(e);
        if label.len() > 16 { label.truncate(16); }
        world.insert_ui_text(st, UIText {
            text: label, font_size: 18.0,
            color: [0.92, 0.96, 1.0, 1.0],
            emissive: if is_sel { [0.70, 0.95, 1.20] } else { [0.35, 0.45, 0.62] },
            metallic: 0.1, roughness: 0.28, align: TextAlign::Left,
        });
        world.set_parent(st, sb).unwrap();
    }
    world.inspector.dynamic_left = new_left;

    // ---- Build Right Pane (Components & Fields of Selected Entity) ----
    let right_list = world.inspector.right_list;
    let right_title = world.inspector.right_title_text;
    let mut new_right = Vec::new();

    if let Some(sel) = selected.filter(|&e| world.entities.is_alive(e)) {
        if let Some(td) = world.ui_texts.dense_of(right_title) {
            let mut hdr = format!("{} #{}", world.names.display_name(sel), sel.index);
            if hdr.len() > 22 { hdr.truncate(22); }
            world.ui_texts.text[td] = hdr;
        }
        let comps = inspect_entity(world, sel);
        let mut flat: Vec<RightRow> = Vec::new();
        for c in comps {
            let collapsed = world.inspector.collapsed_components.contains(&(sel, c.kind));
            flat.push(RightRow::CompHeader { kind: c.kind, collapsed });
            if !collapsed {
                for f in c.fields {
                    flat.push(RightRow::Field(f));
                }
            }
        }
        let max_right_scroll = flat.len().saturating_sub(MAX_VISIBLE_RIGHT);
        if world.inspector.right_scroll > max_right_scroll {
            world.inspector.right_scroll = max_right_scroll;
        }

        for (vis_i, item) in flat.iter().skip(world.inspector.right_scroll).take(MAX_VISIBLE_RIGHT).enumerate() {
            let y = -(vis_i as f32) * ROW_STEP;
            match item {
                RightRow::CompHeader { kind, collapsed } => {
                    let hb = world.spawn();
                    world.insert_transform(hb, Transform::default());
                    world.insert_rect(hb, RectTransform {
                        anchor_min: Vec2::new(0.0, 1.0), anchor_max: Vec2::new(1.0, 1.0), pivot: Vec2::new(0.5, 1.0),
                        anchored_pos: Vec2::new(0.0, y), size_delta: Vec2::new(0.0, ROW_H), z_layer: 1.0, clips_children: false,
                    });
                    let col = [srgb_to_linear(0.11), srgb_to_linear(0.16), srgb_to_linear(0.26), 0.96];
                    let em = [0.10, 0.22, 0.36];
                    world.insert_ui_image(hb, UIImage {
                        color: col, emissive: em, border_color: [0.32, 0.48, 0.72, 0.95],
                        metallic: 0.25, roughness: 0.25, corner_radius: 8.0, border_width: 1.5,
                    });
                    world.insert_ui_button(hb, UIButton {
                        action: UIButtonAction::InspectorToggleComponent(sel, *kind as u8),
                        image_entity: hb, base_color: col, base_emissive: em,
                    });
                    world.set_parent(hb, right_list).unwrap();
                    new_right.push(hb);

                    let ht = world.spawn();
                    world.insert_transform(ht, Transform::default());
                    world.insert_rect(ht, RectTransform {
                        anchor_min: Vec2::ZERO, anchor_max: Vec2::ONE, pivot: Vec2::splat(0.5),
                        anchored_pos: Vec2::new(8.0, 0.0), size_delta: Vec2::new(-16.0, 0.0), z_layer: 1.0, clips_children: false,
                    });
                    let prefix = if *collapsed { ">" } else { "v" };
                    world.insert_ui_text(ht, UIText {
                        text: format!("[{prefix}] {}", kind.name()),
                        font_size: 19.0, color: [0.92, 0.96, 1.0, 1.0], emissive: [0.55, 0.80, 1.05],
                        metallic: 0.1, roughness: 0.25, align: TextAlign::Left,
                    });
                    world.set_parent(ht, hb).unwrap();
                }
                RightRow::Field(f) => {
                    let row = world.spawn();
                    world.insert_transform(row, Transform::default());
                    world.insert_rect(row, RectTransform {
                        anchor_min: Vec2::new(0.0, 1.0), anchor_max: Vec2::new(1.0, 1.0), pivot: Vec2::new(0.5, 1.0),
                        anchored_pos: Vec2::new(0.0, y), size_delta: Vec2::new(0.0, ROW_H), z_layer: 1.0, clips_children: false,
                    });
                    world.set_parent(row, right_list).unwrap();
                    new_right.push(row);

                    let lbl = world.spawn();
                    world.insert_transform(lbl, Transform::default());
                    world.insert_rect(lbl, RectTransform {
                        anchor_min: Vec2::new(0.0, 0.0), anchor_max: Vec2::new(0.48, 1.0), pivot: Vec2::new(0.0, 0.5),
                        anchored_pos: Vec2::new(12.0, 0.0), size_delta: Vec2::new(-12.0, 0.0), z_layer: 1.0, clips_children: false,
                    });
                    world.insert_ui_text(lbl, UIText {
                        text: f.name.into(), font_size: 18.0,
                        color: [0.80, 0.86, 0.95, 1.0], emissive: [0.32, 0.42, 0.58],
                        metallic: 0.1, roughness: 0.3, align: TextAlign::Left,
                    });
                    world.set_parent(lbl, row).unwrap();

                    // Value pill (clickable if editable)
                    let pill = world.spawn();
                    world.insert_transform(pill, Transform::default());
                    world.insert_rect(pill, RectTransform {
                        anchor_min: Vec2::new(0.50, 0.0), anchor_max: Vec2::new(1.0, 1.0), pivot: Vec2::new(1.0, 0.5),
                        anchored_pos: Vec2::new(-4.0, 0.0), size_delta: Vec2::new(-8.0, -4.0), z_layer: 2.0, clips_children: false,
                    });
                    let (col, em, bcol) = if f.editable {
                        ([srgb_to_linear(0.06), srgb_to_linear(0.11), srgb_to_linear(0.18), 0.96],
                         [0.06, 0.18, 0.30],
                         [0.32, 0.62, 0.92, 0.95])
                    } else {
                        ([srgb_to_linear(0.05), srgb_to_linear(0.06), srgb_to_linear(0.09), 0.88],
                         [0.02, 0.02, 0.03],
                         [0.20, 0.22, 0.28, 0.70])
                    };
                    world.insert_ui_image(pill, UIImage {
                        color: col, emissive: em, border_color: bcol,
                        metallic: 0.2, roughness: 0.25, corner_radius: 8.0, border_width: 1.5,
                    });
                    if f.editable {
                        world.insert_ui_button(pill, UIButton {
                            action: UIButtonAction::InspectorEditField(f.id.entity, f.id.component as u8, f.id.field_idx),
                            image_entity: pill, base_color: col, base_emissive: em,
                        });
                    }
                    world.set_parent(pill, row).unwrap();

                    let vt = world.spawn();
                    world.insert_transform(vt, Transform::default());
                    world.insert_rect(vt, RectTransform {
                        anchor_min: Vec2::ZERO, anchor_max: Vec2::ONE, pivot: Vec2::splat(0.5),
                        anchored_pos: Vec2::ZERO, size_delta: Vec2::new(-12.0, 0.0), z_layer: 1.0, clips_children: false,
                    });
                    world.insert_ui_text(vt, UIText {
                        text: f.value.format(), font_size: 18.0,
                        color: [0.95, 0.98, 1.0, 1.0],
                        emissive: if f.editable { [0.45, 0.85, 1.15] } else { [0.35, 0.38, 0.44] },
                        metallic: 0.1, roughness: 0.25, align: TextAlign::Right,
                    });
                    world.set_parent(vt, pill).unwrap();
                    world.inspector.live_field_texts.push((f.id, vt));
                }
            }
        }
    } else if let Some(td) = world.ui_texts.dense_of(right_title) {
        world.ui_texts.text[td] = "NO SELECTION".into();
    }

    world.inspector.dynamic_right = new_right;
    world.inspector.dirty = false;
    world.inspector.last_entity_count = world.entities.alive_count;
    world.inspector.last_parenting_rev = world.parenting.revision;
}

/// Steady-state Inspector update: rebuilds only when dirty/hierarchy changed; otherwise refreshes
/// visible field value strings in place at ~15 Hz (every 8 ticks at 120 Hz) with zero entity churn.
pub fn inspector_tick_system(world: &mut World) {
    if world.inspector.canvas.is_null() || !world.entities.is_alive(world.inspector.canvas) {
        return;
    }
    let struct_changed = world.inspector.dirty
        || world.entities.alive_count != world.inspector.last_entity_count
        || world.parenting.revision != world.inspector.last_parenting_rev;
    if struct_changed {
        rebuild_inspector_ui(world);
        return;
    }
    world.inspector.refresh_tick = world.inspector.refresh_tick.wrapping_add(1);
    if world.inspector.refresh_tick % 8 == 0 {
        let len = world.inspector.live_field_texts.len();
        for i in 0..len {
            let (fid, txt_e) = world.inspector.live_field_texts[i];
            if let (Some(val), Some(td)) = (read_field_value(world, fid), world.ui_texts.dense_of(txt_e)) {
                world.ui_texts.text[td] = val.format();
            }
        }
    }
}
