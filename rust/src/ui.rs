//! In-world physical PBR + emission UI system (sparse-set SoA, Parenting-driven, depth-parallel).
//! Zero stencils, zero unlit shaders, zero screenspace overlays: every panel, slider, button, and
//! SDF text glyph is a real 3D entity in the ECS world shaded by the PBR + emission pipeline.

use crate::ecs::{
    sparse_lookup, sparse_set, Entity, ParentingStore, SendPtr, TransformStore, World, NONE,
};
use crate::font_sdf::{glyph_uv, CELL_H, CELL_W};
use crate::scheduler::{BatchPool, BATCH_SIZE};
use crate::tap_queue::Ray;
use glam::{Mat4, Quat, Vec2, Vec3, Vec3A};
use std::cell::UnsafeCell;
use std::mem::MaybeUninit;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

// ------------------------------------------------------------------ Material Editor params (v10: drive per-entity PbrMaterial, Camera, Key Light)

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MaterialParam {
    Metallic,
    Roughness,
    BaseHue,
    Exposure,
    LightAzimuth,
}

pub use crate::scene::{hsv_to_linear_rgb, srgb_to_linear};
use crate::scene::{az_el_to_dir, dir_to_az_el, rotation_facing, Camera, DirectionalLight, PbrMaterial};

pub fn format_param_value(p: MaterialParam, v: f32) -> String {
    match p {
        MaterialParam::Metallic | MaterialParam::Roughness | MaterialParam::Exposure => format!("{v:.2}"),
        MaterialParam::BaseHue | MaterialParam::LightAzimuth => format!("{:.0}", v),
    }
}

/// Entity whose PbrMaterial the Material Editor edits: the Inspector selection if it has a
/// PbrMaterial, otherwise the Main Cube.
pub fn material_editor_target(world: &World) -> Option<Entity> {
    if let Some(sel) = world.inspector.selected_entity {
        if world.entities.is_alive(sel) && world.materials.dense_of(sel).is_some() { return Some(sel); }
    }
    if world.entities.is_alive(world.main_cube) && world.materials.dense_of(world.main_cube).is_some() {
        return Some(world.main_cube);
    }
    world.materials.dense_entities.first().map(|&i| Entity { index: i, generation: world.entities.generations[i as usize] })
}

/// The active camera: the Player's Camera, else the first Camera component.
pub fn active_camera_entity(world: &World) -> Option<Entity> {
    if world.cameras.dense_of(world.player).is_some() { return Some(world.player); }
    world.cameras.dense_entities.first().map(|&i| Entity { index: i, generation: world.entities.generations[i as usize] })
}

fn key_light_dir(world: &World) -> Option<Vec3> {
    let e = world.key_light;
    world.lights.dense_of(e)?;
    let td = world.transforms.dense_of(e)?;
    Some((world.transforms.rot[td] * Vec3::Z).normalize_or_zero())
}

/// Read a Material Editor slider value from the ECS components it drives.
pub fn get_editor_param(world: &World, p: MaterialParam) -> f32 {
    let mat = material_editor_target(world).and_then(|e| world.materials.get(e)).unwrap_or_default();
    match p {
        MaterialParam::Metallic => mat.metallic,
        MaterialParam::Roughness => mat.roughness,
        MaterialParam::BaseHue => mat.hue,
        MaterialParam::Exposure => active_camera_entity(world).and_then(|e| world.cameras.get(e)).map(|c| c.exposure).unwrap_or(1.0),
        MaterialParam::LightAzimuth => key_light_dir(world).map(|d| dir_to_az_el(d).0).unwrap_or(35.0),
    }
}

/// Write a Material Editor slider value into the ECS components it drives.
pub fn set_editor_param(world: &mut World, p: MaterialParam, v: f32) {
    if !v.is_finite() { return; }
    match p {
        MaterialParam::Metallic | MaterialParam::Roughness | MaterialParam::BaseHue => {
            let Some(e) = material_editor_target(world) else { return };
            let Some(mut m) = world.materials.get(e) else { return };
            match p {
                MaterialParam::Metallic => m.metallic = v.clamp(0.0, 1.0),
                MaterialParam::Roughness => m.roughness = v.clamp(0.04, 1.0),
                _ => m.set_hue(v.clamp(0.0, 360.0)),
            }
            world.materials.insert(e, m);
        }
        MaterialParam::Exposure => {
            if let Some(c) = active_camera_entity(world) {
                if let Some(d) = world.cameras.dense_of(c) { world.cameras.exposure[d] = v.clamp(0.0, 16.0); }
            }
        }
        MaterialParam::LightAzimuth => {
            let e = world.key_light;
            if world.lights.dense_of(e).is_none() { return; }
            let el = key_light_dir(world).map(|d| dir_to_az_el(d).1).unwrap_or(40.0);
            let rot = rotation_facing(az_el_to_dir(v.rem_euclid(360.0), el));
            if let Some(td) = world.transforms.dense_of(e) {
                world.transforms.rot[td] = rot;
                world.parenting.dirty = true;
            }
        }
    }
}

/// Apply a preset PbrMaterial to the Material Editor target (keeps that entity's emissive).
pub fn apply_preset_to_target(world: &mut World, preset: PbrMaterial) {
    if let Some(e) = material_editor_target(world) {
        let emissive = world.materials.get(e).map(|m| m.emissive).unwrap_or([0.0; 3]);
        world.materials.insert(e, PbrMaterial { emissive, ..preset });
    }
}

/// Reset: target PbrMaterial, Camera exposure and the Key Light back to their defaults.
pub fn reset_editor(world: &mut World) {
    apply_preset_to_target(world, PbrMaterial::default());
    if let Some(c) = active_camera_entity(world) {
        if let Some(d) = world.cameras.dense_of(c) { world.cameras.exposure[d] = Camera::default().exposure; }
    }
    let k = world.key_light;
    if world.lights.dense_of(k).is_some() {
        world.lights.insert(k, default_key_light());
        if let Some(td) = world.transforms.dense_of(k) { world.transforms.rot[td] = default_key_light_rotation(); world.parenting.dirty = true; }
    }
}

pub const KEY_LIGHT_AZIMUTH_DEG: f32 = 35.0;
pub const KEY_LIGHT_ELEVATION_DEG: f32 = 40.0;
pub const KEY_LIGHT_KELVIN: f32 = 5600.0;

pub fn kelvin_to_rgb(k: f32) -> [f32; 3] {
    let t = (k / 100.0).clamp(10.0, 400.0);
    let r = if t <= 66.0 { 255.0 } else { 329.698_73 * (t - 60.0).powf(-0.133_204_76) };
    let g = if t <= 66.0 { 99.470_8 * t.ln() - 161.119_57 } else { 288.122_16 * (t - 60.0).powf(-0.075_514_846) };
    let b = if t >= 66.0 { 255.0 } else if t <= 19.0 { 0.0 } else { 138.517_73 * (t - 10.0).ln() - 305.044_8 };
    [r, g, b].map(|c| srgb_to_linear(c.clamp(0.0, 255.0) / 255.0))
}
pub fn default_key_light() -> DirectionalLight { DirectionalLight { color: kelvin_to_rgb(KEY_LIGHT_KELVIN), intensity: 3.0 } }
pub fn default_key_light_rotation() -> glam::Quat { rotation_facing(az_el_to_dir(KEY_LIGHT_AZIMUTH_DEG, KEY_LIGHT_ELEVATION_DEG)) }

// ------------------------------------------------------------------ GPU instance & hit target

/// Per-quad instance uploaded to the PBR + emission UI pipeline (11 x Float32x4 = 176 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct UiInstance {
    pub model: [[f32; 4]; 4],    // world matrix scaled to quad meters
    pub color: [f32; 4],         // linear albedo RGB + alpha
    pub emissive: [f32; 4],      // physical HDR emissive RGB + mode (0 = rounded rect SDF, 1 = SDF text)
    pub pbr_params: [f32; 4],    // [metallic, roughness, corner_radius_px, border_width_px]
    pub rect_size_uv: [f32; 4],  // [width_px, height_px, uv_min_x, uv_min_y]
    pub uv_max_pos: [f32; 4],    // [uv_max_x, uv_max_y, canvas_center_x_px, canvas_center_y_px]
    pub clip_rect: [f32; 4],     // [min_x, min_y, max_x, max_y] in Canvas local 2D px
    pub border_color: [f32; 4],  // linear border albedo RGB + alpha
}

/// Compact world-space hit region published in RenderSnapshot so MainActivity can synchronously
/// decide on ACTION_DOWN whether a finger hit a world-space UISlider or UIButton.
#[derive(Clone, Copy, Debug)]
pub struct UiHitTarget {
    pub canvas_inv_world: Mat4,
    pub canvas_size_px: [f32; 2],
    pub pixels_per_unit: f32,
    pub rect_px: [f32; 4], // [min_x, min_y, max_x, max_y] clipped
}

/// Ray vs Canvas plane intersection -> Canvas local 2D pixel coords (origin bottom-left) + ray t > 0.
pub fn ray_to_canvas_px(ray: Ray, canvas_inv_world: Mat4, canvas_size_px: [f32; 2], ppu: f32) -> Option<(Vec2, f32)> {
    let lo = canvas_inv_world.transform_point3(ray.0);
    let ld = canvas_inv_world.transform_vector3(ray.1);
    if ld.z.abs() < 1e-6 { return None; }
    let t = -lo.z / ld.z;
    if t <= 0.0 { return None; }
    let hit = lo + ld * t;
    let px = Vec2::new(
        hit.x * ppu + canvas_size_px[0] * 0.5,
        hit.y * ppu + canvas_size_px[1] * 0.5,
    );
    Some((px, t))
}

#[inline]
pub fn rect_contains(r: [f32; 4], p: Vec2) -> bool {
    p.x >= r[0] && p.x <= r[2] && p.y >= r[1] && p.y <= r[3]
}

#[inline]
pub fn rect_intersect(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    [a[0].max(b[0]), a[1].max(b[1]), a[2].min(b[2]), a[3].min(b[3])]
}

pub fn hit_test_targets(ray: Ray, targets: &[UiHitTarget]) -> bool {
    for t in targets {
        if let Some((px, _)) = ray_to_canvas_px(ray, t.canvas_inv_world, t.canvas_size_px, t.pixels_per_unit) {
            if rect_contains(t.rect_px, px) { return true; }
        }
    }
    false
}

// ------------------------------------------------------------------ Lock-free PointerQueue (SPSC)

#[derive(Clone, Copy, Debug)]
pub enum PointerEvent {
    Down(Ray),
    Drag(Ray),
    Up,
}

const PTR_CAP: usize = 64;

struct PtrRing {
    slots: [UnsafeCell<MaybeUninit<PointerEvent>>; PTR_CAP],
    head: AtomicUsize,
    tail: AtomicUsize,
}
unsafe impl Send for PtrRing {}
unsafe impl Sync for PtrRing {}

pub struct PointerProducer(Arc<PtrRing>);
pub struct PointerConsumer(Arc<PtrRing>);
unsafe impl Send for PointerProducer {}
unsafe impl Send for PointerConsumer {}

pub fn pointer_queue() -> (PointerProducer, PointerConsumer) {
    let r = Arc::new(PtrRing {
        slots: std::array::from_fn(|_| UnsafeCell::new(MaybeUninit::uninit())),
        head: AtomicUsize::new(0),
        tail: AtomicUsize::new(0),
    });
    (PointerProducer(r.clone()), PointerConsumer(r))
}

impl PointerProducer {
    pub fn push(&self, ev: PointerEvent) -> bool {
        let r = &*self.0;
        let tail = r.tail.load(Ordering::Relaxed);
        let head = r.head.load(Ordering::Acquire);
        if tail.wrapping_sub(head) >= PTR_CAP { return false; }
        unsafe { (*r.slots[tail & (PTR_CAP - 1)].get()).write(ev); }
        r.tail.store(tail.wrapping_add(1), Ordering::Release);
        true
    }
}

impl PointerConsumer {
    pub fn drain(&self, out: &mut Vec<PointerEvent>) {
        out.clear();
        let r = &*self.0;
        let mut head = r.head.load(Ordering::Relaxed);
        let tail = r.tail.load(Ordering::Acquire);
        while head != tail {
            out.push(unsafe { (*r.slots[head & (PTR_CAP - 1)].get()).assume_init() });
            head = head.wrapping_add(1);
        }
        r.head.store(head, Ordering::Release);
    }
}

// ------------------------------------------------------------------ Canvas (SoA)

#[derive(Clone, Copy, Debug)]
pub struct Canvas {
    pub width_px: f32,
    pub height_px: f32,
    pub pixels_per_unit: f32,
}
impl Default for Canvas {
    fn default() -> Self { Canvas { width_px: 640.0, height_px: 760.0, pixels_per_unit: 400.0 } }
}

#[derive(Default, Debug)]
pub struct CanvasStore {
    pub sparse: Vec<u32>,
    pub dense_entities: Vec<u32>,
    pub entity: Vec<Entity>,
    pub width_px: Vec<f32>,
    pub height_px: Vec<f32>,
    pub pixels_per_unit: Vec<f32>,
}

impl CanvasStore {
    pub fn new() -> Self { Self::default() }
    pub fn len(&self) -> usize { self.dense_entities.len() }
    pub fn is_empty(&self) -> bool { self.dense_entities.is_empty() }
    #[inline] pub fn dense_of(&self, e: Entity) -> Option<usize> { sparse_lookup(&self.sparse, e.index) }
    pub fn insert(&mut self, e: Entity, c: Canvas) {
        if let Some(d) = self.dense_of(e) {
            self.entity[d] = e; self.width_px[d] = c.width_px; self.height_px[d] = c.height_px;
            self.pixels_per_unit[d] = c.pixels_per_unit;
            return;
        }
        sparse_set(&mut self.sparse, e.index, self.dense_entities.len() as u32);
        self.dense_entities.push(e.index);
        self.entity.push(e);
        self.width_px.push(c.width_px);
        self.height_px.push(c.height_px);
        self.pixels_per_unit.push(c.pixels_per_unit);
    }
    pub fn remove(&mut self, e: Entity) -> bool {
        let d = match self.dense_of(e) { Some(d) => d, None => return false };
        self.sparse[e.index as usize] = NONE;
        let last = self.dense_entities.len() - 1;
        self.dense_entities.swap_remove(d);
        self.entity.swap_remove(d);
        self.width_px.swap_remove(d);
        self.height_px.swap_remove(d);
        self.pixels_per_unit.swap_remove(d);
        if d != last { self.sparse[self.dense_entities[d] as usize] = d as u32; }
        true
    }
}

// ------------------------------------------------------------------ RectTransform (SoA)

#[derive(Clone, Copy, Debug)]
pub struct RectTransform {
    pub anchor_min: Vec2,
    pub anchor_max: Vec2,
    pub pivot: Vec2,
    pub anchored_pos: Vec2,
    pub size_delta: Vec2,
    pub z_layer: f32,
    pub clips_children: bool,
}
impl Default for RectTransform {
    fn default() -> Self {
        RectTransform {
            anchor_min: Vec2::splat(0.5),
            anchor_max: Vec2::splat(0.5),
            pivot: Vec2::splat(0.5),
            anchored_pos: Vec2::ZERO,
            size_delta: Vec2::new(100.0, 40.0),
            z_layer: 0.0,
            clips_children: false,
        }
    }
}

#[derive(Default, Debug)]
pub struct RectTransformStore {
    pub sparse: Vec<u32>,
    pub dense_entities: Vec<u32>,
    pub entity: Vec<Entity>,
    pub anchor_min: Vec<Vec2>,
    pub anchor_max: Vec<Vec2>,
    pub pivot: Vec<Vec2>,
    pub anchored_pos: Vec<Vec2>,
    pub size_delta: Vec<Vec2>,
    pub z_layer: Vec<f32>,
    pub clips_children: Vec<u8>,
    // Resolved outputs (updated by ui_layout_system)
    pub local_rect: Vec<[f32; 4]>,
    pub clip_rect: Vec<[f32; 4]>,
    pub children_clip_rect: Vec<[f32; 4]>,
    pub canvas_entity: Vec<Entity>,
}

impl RectTransformStore {
    pub fn new() -> Self { Self::default() }
    pub fn len(&self) -> usize { self.dense_entities.len() }
    pub fn is_empty(&self) -> bool { self.dense_entities.is_empty() }
    #[inline] pub fn dense_of(&self, e: Entity) -> Option<usize> { sparse_lookup(&self.sparse, e.index) }
    pub fn insert(&mut self, e: Entity, r: RectTransform) {
        if let Some(d) = self.dense_of(e) {
            self.entity[d] = e;
            self.anchor_min[d] = r.anchor_min; self.anchor_max[d] = r.anchor_max;
            self.pivot[d] = r.pivot; self.anchored_pos[d] = r.anchored_pos;
            self.size_delta[d] = r.size_delta; self.z_layer[d] = r.z_layer;
            self.clips_children[d] = r.clips_children as u8;
            return;
        }
        sparse_set(&mut self.sparse, e.index, self.dense_entities.len() as u32);
        self.dense_entities.push(e.index);
        self.entity.push(e);
        self.anchor_min.push(r.anchor_min);
        self.anchor_max.push(r.anchor_max);
        self.pivot.push(r.pivot);
        self.anchored_pos.push(r.anchored_pos);
        self.size_delta.push(r.size_delta);
        self.z_layer.push(r.z_layer);
        self.clips_children.push(r.clips_children as u8);
        self.local_rect.push([0.0; 4]);
        self.clip_rect.push([0.0, 0.0, 1e6, 1e6]);
        self.children_clip_rect.push([0.0, 0.0, 1e6, 1e6]);
        self.canvas_entity.push(Entity::NULL);
    }
    pub fn remove(&mut self, e: Entity) -> bool {
        let d = match self.dense_of(e) { Some(d) => d, None => return false };
        self.sparse[e.index as usize] = NONE;
        let last = self.dense_entities.len() - 1;
        self.dense_entities.swap_remove(d);
        self.entity.swap_remove(d);
        self.anchor_min.swap_remove(d);
        self.anchor_max.swap_remove(d);
        self.pivot.swap_remove(d);
        self.anchored_pos.swap_remove(d);
        self.size_delta.swap_remove(d);
        self.z_layer.swap_remove(d);
        self.clips_children.swap_remove(d);
        self.local_rect.swap_remove(d);
        self.clip_rect.swap_remove(d);
        self.children_clip_rect.swap_remove(d);
        self.canvas_entity.swap_remove(d);
        if d != last { self.sparse[self.dense_entities[d] as usize] = d as u32; }
        true
    }
}

// ------------------------------------------------------------------ UIImage (SoA)

#[derive(Clone, Copy, Debug)]
pub struct UIImage {
    pub color: [f32; 4],        // linear albedo RGB + alpha
    pub emissive: [f32; 3],     // physical HDR emissive RGB
    pub border_color: [f32; 4], // linear border albedo RGB + alpha
    pub metallic: f32,
    pub roughness: f32,
    pub corner_radius: f32,
    pub border_width: f32,
}
impl Default for UIImage {
    fn default() -> Self {
        UIImage {
            color: [0.05, 0.06, 0.09, 0.92],
            emissive: [0.0; 3],
            border_color: [0.22, 0.28, 0.38, 0.95],
            metallic: 0.15,
            roughness: 0.25,
            corner_radius: 12.0,
            border_width: 2.0,
        }
    }
}

#[derive(Default, Debug)]
pub struct UIImageStore {
    pub sparse: Vec<u32>,
    pub dense_entities: Vec<u32>,
    pub color: Vec<[f32; 4]>,
    pub emissive: Vec<[f32; 3]>,
    pub border_color: Vec<[f32; 4]>,
    pub metallic: Vec<f32>,
    pub roughness: Vec<f32>,
    pub corner_radius: Vec<f32>,
    pub border_width: Vec<f32>,
}

impl UIImageStore {
    pub fn new() -> Self { Self::default() }
    pub fn len(&self) -> usize { self.dense_entities.len() }
    pub fn is_empty(&self) -> bool { self.dense_entities.is_empty() }
    #[inline] pub fn dense_of(&self, e: Entity) -> Option<usize> { sparse_lookup(&self.sparse, e.index) }
    pub fn insert(&mut self, e: Entity, img: UIImage) {
        if let Some(d) = self.dense_of(e) {
            self.color[d] = img.color; self.emissive[d] = img.emissive; self.border_color[d] = img.border_color;
            self.metallic[d] = img.metallic; self.roughness[d] = img.roughness;
            self.corner_radius[d] = img.corner_radius; self.border_width[d] = img.border_width;
            return;
        }
        sparse_set(&mut self.sparse, e.index, self.dense_entities.len() as u32);
        self.dense_entities.push(e.index);
        self.color.push(img.color);
        self.emissive.push(img.emissive);
        self.border_color.push(img.border_color);
        self.metallic.push(img.metallic);
        self.roughness.push(img.roughness);
        self.corner_radius.push(img.corner_radius);
        self.border_width.push(img.border_width);
    }
    pub fn remove(&mut self, e: Entity) -> bool {
        let d = match self.dense_of(e) { Some(d) => d, None => return false };
        self.sparse[e.index as usize] = NONE;
        let last = self.dense_entities.len() - 1;
        self.dense_entities.swap_remove(d);
        self.color.swap_remove(d);
        self.emissive.swap_remove(d);
        self.border_color.swap_remove(d);
        self.metallic.swap_remove(d);
        self.roughness.swap_remove(d);
        self.corner_radius.swap_remove(d);
        self.border_width.swap_remove(d);
        if d != last { self.sparse[self.dense_entities[d] as usize] = d as u32; }
        true
    }
}

// ------------------------------------------------------------------ UIText (SoA)

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TextAlign {
    Left,
    Center,
    Right,
}

#[derive(Clone, Debug)]
pub struct UIText {
    pub text: String,
    pub font_size: f32,
    pub color: [f32; 4],
    pub emissive: [f32; 3],
    pub metallic: f32,
    pub roughness: f32,
    pub align: TextAlign,
}
impl Default for UIText {
    fn default() -> Self {
        UIText {
            text: String::new(),
            font_size: 24.0,
            color: [0.85, 0.90, 0.98, 1.0],
            emissive: [0.55, 0.65, 0.85],
            metallic: 0.1,
            roughness: 0.3,
            align: TextAlign::Left,
        }
    }
}

#[derive(Default, Debug)]
pub struct UITextStore {
    pub sparse: Vec<u32>,
    pub dense_entities: Vec<u32>,
    pub text: Vec<String>,
    pub font_size: Vec<f32>,
    pub color: Vec<[f32; 4]>,
    pub emissive: Vec<[f32; 3]>,
    pub metallic: Vec<f32>,
    pub roughness: Vec<f32>,
    pub align: Vec<TextAlign>,
}

impl UITextStore {
    pub fn new() -> Self { Self::default() }
    pub fn len(&self) -> usize { self.dense_entities.len() }
    pub fn is_empty(&self) -> bool { self.dense_entities.is_empty() }
    #[inline] pub fn dense_of(&self, e: Entity) -> Option<usize> { sparse_lookup(&self.sparse, e.index) }
    pub fn insert(&mut self, e: Entity, t: UIText) {
        if let Some(d) = self.dense_of(e) {
            self.text[d] = t.text; self.font_size[d] = t.font_size; self.color[d] = t.color;
            self.emissive[d] = t.emissive; self.metallic[d] = t.metallic; self.roughness[d] = t.roughness;
            self.align[d] = t.align;
            return;
        }
        sparse_set(&mut self.sparse, e.index, self.dense_entities.len() as u32);
        self.dense_entities.push(e.index);
        self.text.push(t.text);
        self.font_size.push(t.font_size);
        self.color.push(t.color);
        self.emissive.push(t.emissive);
        self.metallic.push(t.metallic);
        self.roughness.push(t.roughness);
        self.align.push(t.align);
    }
    pub fn remove(&mut self, e: Entity) -> bool {
        let d = match self.dense_of(e) { Some(d) => d, None => return false };
        self.sparse[e.index as usize] = NONE;
        let last = self.dense_entities.len() - 1;
        self.dense_entities.swap_remove(d);
        self.text.swap_remove(d);
        self.font_size.swap_remove(d);
        self.color.swap_remove(d);
        self.emissive.swap_remove(d);
        self.metallic.swap_remove(d);
        self.roughness.swap_remove(d);
        self.align.swap_remove(d);
        if d != last { self.sparse[self.dense_entities[d] as usize] = d as u32; }
        true
    }
}

// ------------------------------------------------------------------ UISlider (SoA)

#[derive(Clone, Copy, Debug)]
pub struct UISlider {
    pub min: f32,
    pub max: f32,
    pub value: f32,
    pub target_param: MaterialParam,
    pub fill_entity: Entity,
    pub knob_entity: Entity,
    pub value_text_entity: Entity,
}

#[derive(Default, Debug)]
pub struct UISliderStore {
    pub sparse: Vec<u32>,
    pub dense_entities: Vec<u32>,
    pub entity: Vec<Entity>,
    pub min: Vec<f32>,
    pub max: Vec<f32>,
    pub value: Vec<f32>,
    pub target_param: Vec<MaterialParam>,
    pub fill_entity: Vec<Entity>,
    pub knob_entity: Vec<Entity>,
    pub value_text_entity: Vec<Entity>,
}

impl UISliderStore {
    pub fn new() -> Self { Self::default() }
    pub fn len(&self) -> usize { self.dense_entities.len() }
    pub fn is_empty(&self) -> bool { self.dense_entities.is_empty() }
    #[inline] pub fn dense_of(&self, e: Entity) -> Option<usize> { sparse_lookup(&self.sparse, e.index) }
    pub fn insert(&mut self, e: Entity, s: UISlider) {
        if let Some(d) = self.dense_of(e) {
            self.entity[d] = e; self.min[d] = s.min; self.max[d] = s.max;
            self.value[d] = s.value.clamp(s.min, s.max); self.target_param[d] = s.target_param;
            self.fill_entity[d] = s.fill_entity; self.knob_entity[d] = s.knob_entity;
            self.value_text_entity[d] = s.value_text_entity;
            return;
        }
        sparse_set(&mut self.sparse, e.index, self.dense_entities.len() as u32);
        self.dense_entities.push(e.index);
        self.entity.push(e);
        self.min.push(s.min);
        self.max.push(s.max);
        self.value.push(s.value.clamp(s.min, s.max));
        self.target_param.push(s.target_param);
        self.fill_entity.push(s.fill_entity);
        self.knob_entity.push(s.knob_entity);
        self.value_text_entity.push(s.value_text_entity);
    }
    pub fn remove(&mut self, e: Entity) -> bool {
        let d = match self.dense_of(e) { Some(d) => d, None => return false };
        self.sparse[e.index as usize] = NONE;
        let last = self.dense_entities.len() - 1;
        self.dense_entities.swap_remove(d);
        self.entity.swap_remove(d);
        self.min.swap_remove(d);
        self.max.swap_remove(d);
        self.value.swap_remove(d);
        self.target_param.swap_remove(d);
        self.fill_entity.swap_remove(d);
        self.knob_entity.swap_remove(d);
        self.value_text_entity.swap_remove(d);
        if d != last { self.sparse[self.dense_entities[d] as usize] = d as u32; }
        true
    }
}

// ------------------------------------------------------------------ UIButton (SoA)

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UIButtonAction {
    PresetChrome,
    PresetGold,
    PresetMatte,
    ResetMaterial,
    ToggleMorph,
    InspectorSelect(Entity),
    InspectorToggleCollapse(Entity),
    InspectorToggleComponent(Entity, u8),
    InspectorScrollLeft(i8),
    InspectorScrollRight(i8),
    InspectorEditField(Entity, u8, u8),
    InspectorFocus(Option<Entity>),
    InspectorFocusOut,
}

#[derive(Clone, Copy, Debug)]
pub struct UIButton {
    pub action: UIButtonAction,
    pub image_entity: Entity,
    pub base_color: [f32; 4],
    pub base_emissive: [f32; 3],
}

#[derive(Default, Debug)]
pub struct UIButtonStore {
    pub sparse: Vec<u32>,
    pub dense_entities: Vec<u32>,
    pub entity: Vec<Entity>,
    pub action: Vec<UIButtonAction>,
    pub pressed: Vec<u8>,
    pub image_entity: Vec<Entity>,
    pub base_color: Vec<[f32; 4]>,
    pub base_emissive: Vec<[f32; 3]>,
}

impl UIButtonStore {
    pub fn new() -> Self { Self::default() }
    pub fn len(&self) -> usize { self.dense_entities.len() }
    pub fn is_empty(&self) -> bool { self.dense_entities.is_empty() }
    #[inline] pub fn dense_of(&self, e: Entity) -> Option<usize> { sparse_lookup(&self.sparse, e.index) }
    pub fn insert(&mut self, e: Entity, b: UIButton) {
        if let Some(d) = self.dense_of(e) {
            self.entity[d] = e; self.action[d] = b.action; self.image_entity[d] = b.image_entity;
            self.base_color[d] = b.base_color; self.base_emissive[d] = b.base_emissive;
            return;
        }
        sparse_set(&mut self.sparse, e.index, self.dense_entities.len() as u32);
        self.dense_entities.push(e.index);
        self.entity.push(e);
        self.action.push(b.action);
        self.pressed.push(0);
        self.image_entity.push(b.image_entity);
        self.base_color.push(b.base_color);
        self.base_emissive.push(b.base_emissive);
    }
    pub fn remove(&mut self, e: Entity) -> bool {
        let d = match self.dense_of(e) { Some(d) => d, None => return false };
        self.sparse[e.index as usize] = NONE;
        let last = self.dense_entities.len() - 1;
        self.dense_entities.swap_remove(d);
        self.entity.swap_remove(d);
        self.action.swap_remove(d);
        self.pressed.swap_remove(d);
        self.image_entity.swap_remove(d);
        self.base_color.swap_remove(d);
        self.base_emissive.swap_remove(d);
        if d != last { self.sparse[self.dense_entities[d] as usize] = d as u32; }
        true
    }
}


// ------------------------------------------------------------------ UIDraggable (SoA, v16)

/// Composable drag-handle component: dragging this UI rect moves `target` in 3D space
/// along the grab plane without jumping, respecting a tap-vs-drag threshold.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct UIDraggable {
    pub target: Entity,
    pub enabled: bool,
    pub face_camera: bool,
    pub damping: f32, // 0 = immediate, >0 = smooth damping rate
}
impl Default for UIDraggable {
    fn default() -> Self {
        UIDraggable { target: Entity::NULL, enabled: true, face_camera: false, damping: 0.0 }
    }
}

#[derive(Default, Debug)]
pub struct UIDraggableStore {
    pub sparse: Vec<u32>,
    pub dense_entities: Vec<u32>,
    pub entity: Vec<Entity>,
    pub target: Vec<Entity>,
    pub enabled: Vec<u8>,
    pub face_camera: Vec<u8>,
    pub damping: Vec<f32>,
}

impl UIDraggableStore {
    pub fn new() -> Self { Self::default() }
    pub fn len(&self) -> usize { self.dense_entities.len() }
    pub fn is_empty(&self) -> bool { self.dense_entities.is_empty() }
    #[inline] pub fn dense_of(&self, e: Entity) -> Option<usize> { sparse_lookup(&self.sparse, e.index) }
    pub fn get(&self, e: Entity) -> Option<UIDraggable> {
        self.dense_of(e).map(|d| UIDraggable {
            target: self.target[d],
            enabled: self.enabled[d] != 0,
            face_camera: self.face_camera[d] != 0,
            damping: self.damping[d],
        })
    }
    pub fn insert(&mut self, e: Entity, c: UIDraggable) {
        if let Some(d) = self.dense_of(e) {
            self.entity[d] = e;
            self.target[d] = c.target;
            self.enabled[d] = c.enabled as u8;
            self.face_camera[d] = c.face_camera as u8;
            self.damping[d] = c.damping.max(0.0);
            return;
        }
        sparse_set(&mut self.sparse, e.index, self.dense_entities.len() as u32);
        self.dense_entities.push(e.index);
        self.entity.push(e);
        self.target.push(c.target);
        self.enabled.push(c.enabled as u8);
        self.face_camera.push(c.face_camera as u8);
        self.damping.push(c.damping.max(0.0));
    }
    pub fn remove(&mut self, e: Entity) -> bool {
        let d = match self.dense_of(e) { Some(d) => d, None => return false };
        self.sparse[e.index as usize] = NONE;
        let last = self.dense_entities.len() - 1;
        self.dense_entities.swap_remove(d);
        self.entity.swap_remove(d);
        self.target.swap_remove(d);
        self.enabled.swap_remove(d);
        self.face_camera.swap_remove(d);
        self.damping.swap_remove(d);
        if d != last { self.sparse[self.dense_entities[d] as usize] = d as u32; }
        true
    }
}

// ------------------------------------------------------------------ UIScrollView (SoA, v16)

/// Composable vertical scroll-viewport component: ray-dragging inside this RectTransform
/// smoothly scrolls direct children with clamping and inertial velocity decay.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct UIScrollView {
    pub scroll_y: f32,
    pub content_height: f32,
    pub viewport_height: f32,
    pub velocity_y: f32,
    pub damping: f32,
    pub sensitivity: f32,
    pub enabled: bool,
}
impl Default for UIScrollView {
    fn default() -> Self {
        UIScrollView {
            scroll_y: 0.0,
            content_height: 0.0,
            viewport_height: 0.0,
            velocity_y: 0.0,
            damping: 8.0,
            sensitivity: 1.0,
            enabled: true,
        }
    }
}
impl UIScrollView {
    #[inline]
    pub fn max_scroll(&self) -> f32 {
        (self.content_height - self.viewport_height).max(0.0)
    }
}

#[derive(Default, Debug)]
pub struct UIScrollViewStore {
    pub sparse: Vec<u32>,
    pub dense_entities: Vec<u32>,
    pub entity: Vec<Entity>,
    pub scroll_y: Vec<f32>,
    pub content_height: Vec<f32>,
    pub viewport_height: Vec<f32>,
    pub velocity_y: Vec<f32>,
    pub damping: Vec<f32>,
    pub sensitivity: Vec<f32>,
    pub enabled: Vec<u8>,
}

impl UIScrollViewStore {
    pub fn new() -> Self { Self::default() }
    pub fn len(&self) -> usize { self.dense_entities.len() }
    pub fn is_empty(&self) -> bool { self.dense_entities.is_empty() }
    #[inline] pub fn dense_of(&self, e: Entity) -> Option<usize> { sparse_lookup(&self.sparse, e.index) }
    pub fn get(&self, e: Entity) -> Option<UIScrollView> {
        self.dense_of(e).map(|d| UIScrollView {
            scroll_y: self.scroll_y[d],
            content_height: self.content_height[d],
            viewport_height: self.viewport_height[d],
            velocity_y: self.velocity_y[d],
            damping: self.damping[d],
            sensitivity: self.sensitivity[d],
            enabled: self.enabled[d] != 0,
        })
    }
    pub fn insert(&mut self, e: Entity, s: UIScrollView) {
        let max_s = (s.content_height - s.viewport_height).max(0.0);
        let sy = s.scroll_y.clamp(0.0, max_s);
        if let Some(d) = self.dense_of(e) {
            self.entity[d] = e;
            self.scroll_y[d] = sy;
            self.content_height[d] = s.content_height.max(0.0);
            self.viewport_height[d] = s.viewport_height.max(0.0);
            self.velocity_y[d] = s.velocity_y;
            self.damping[d] = s.damping.max(0.0);
            self.sensitivity[d] = s.sensitivity.clamp(0.1, 5.0);
            self.enabled[d] = s.enabled as u8;
            return;
        }
        sparse_set(&mut self.sparse, e.index, self.dense_entities.len() as u32);
        self.dense_entities.push(e.index);
        self.entity.push(e);
        self.scroll_y.push(sy);
        self.content_height.push(s.content_height.max(0.0));
        self.viewport_height.push(s.viewport_height.max(0.0));
        self.velocity_y.push(s.velocity_y);
        self.damping.push(s.damping.max(0.0));
        self.sensitivity.push(s.sensitivity.clamp(0.1, 5.0));
        self.enabled.push(s.enabled as u8);
    }
    pub fn remove(&mut self, e: Entity) -> bool {
        let d = match self.dense_of(e) { Some(d) => d, None => return false };
        self.sparse[e.index as usize] = NONE;
        let last = self.dense_entities.len() - 1;
        self.dense_entities.swap_remove(d);
        self.entity.swap_remove(d);
        self.scroll_y.swap_remove(d);
        self.content_height.swap_remove(d);
        self.viewport_height.swap_remove(d);
        self.velocity_y.swap_remove(d);
        self.damping.swap_remove(d);
        self.sensitivity.swap_remove(d);
        self.enabled.swap_remove(d);
        if d != last { self.sparse[self.dense_entities[d] as usize] = d as u32; }
        true
    }
    #[inline]
    pub fn max_scroll_at(&self, d: usize) -> f32 {
        (self.content_height[d] - self.viewport_height[d]).max(0.0)
    }
}

// ------------------------------------------------------------------ Depth-parallel UI Layout System

/// Local Z step per hierarchy depth (meters) so child layers sort cleanly in the depth buffer.
pub const UI_DEPTH_Z_STEP: f32 = 0.003;

/// Resolve every RectTransform top-down by Parenting depth in parallel on BatchPool,
/// writing local_rect, inherited clip_rect, and each non-root element's local Transform.pos
/// (keeping unit rot/scale so children never inherit non-uniform scale).
pub fn ui_layout_system(
    pool: &BatchPool,
    transforms: &mut TransformStore,
    parenting: &mut ParentingStore,
    canvases: &CanvasStore,
    rects: &mut RectTransformStore,
    scroll_views: &UIScrollViewStore,
) {
    if rects.is_empty() && canvases.is_empty() { return; }
    parenting.ensure_order(transforms);
    let order = &parenting.ordered_transform_dense;
    let porder = &parenting.ordered_parent_transform_dense;
    let td_entities = &transforms.dense_entities;

    let pos_ptr = SendPtr(transforms.pos.as_mut_ptr());
    let rot_ptr = SendPtr(transforms.rot.as_mut_ptr());
    let scale_ptr = SendPtr(transforms.scale.as_mut_ptr());

    let local_rect_ptr = SendPtr(rects.local_rect.as_mut_ptr());
    let clip_rect_ptr = SendPtr(rects.clip_rect.as_mut_ptr());
    let children_clip_ptr = SendPtr(rects.children_clip_rect.as_mut_ptr());
    let canvas_ent_ptr = SendPtr(rects.canvas_entity.as_mut_ptr());

    let r_sparse = &rects.sparse;
    let r_entity = &rects.entity;
    let r_amin = &rects.anchor_min;
    let r_amax = &rects.anchor_max;
    let r_pivot = &rects.pivot;
    let r_apos = &rects.anchored_pos;
    let r_sdelta = &rects.size_delta;
    let r_zlayer = &rects.z_layer;
    let r_clips = &rects.clips_children;

    for (level, lr) in parenting.level_ranges.iter().enumerate() {
        let len = lr.len();
        if len == 0 { continue; }
        let base = lr.start;
        pool.parallel_for_batches(len, BATCH_SIZE, &|_worker, range| {
            for k in range {
                let o = base + k;
                let td = order[o] as usize;
                let e_idx = td_entities[td];
                let rd = match sparse_lookup(r_sparse, e_idx) { Some(d) => d, None => continue };

                // Canvas root?
                if let Some(cd) = sparse_lookup(&canvases.sparse, e_idx) {
                    let full = [0.0, 0.0, canvases.width_px[cd], canvases.height_px[cd]];
                    // SAFETY: each entity appears at most once in the level order.
                    unsafe {
                        *local_rect_ptr.get().add(rd) = full;
                        *clip_rect_ptr.get().add(rd) = full;
                        *children_clip_ptr.get().add(rd) = full;
                        *canvas_ent_ptr.get().add(rd) = canvases.entity[cd];
                    }
                    continue;
                }

                // Child RectTransform: read parent's resolved rect & clip from strictly shallower level.
                if level == 0 { continue; }
                let pt = porder[o];
                if pt == NONE { continue; }
                let p_idx = td_entities[pt as usize];
                let prd = match sparse_lookup(r_sparse, p_idx) { Some(d) => d, None => continue };

                // SAFETY: parent is at depth < level, already finalized; child slot rd and td are unique.
                unsafe {
                    let parent_rect = *local_rect_ptr.get().add(prd);
                    let parent_clip = *children_clip_ptr.get().add(prd);
                    let canvas_e = *canvas_ent_ptr.get().add(prd);
                    let ppu = canvases.dense_of(canvas_e).map(|cd| canvases.pixels_per_unit[cd]).unwrap_or(400.0);

                    let pw = parent_rect[2] - parent_rect[0];
                    let ph = parent_rect[3] - parent_rect[1];
                    let amin = r_amin[rd];
                    let amax = r_amax[rd];
                    let piv = r_pivot[rd];
                    let ax0 = parent_rect[0] + amin.x * pw;
                    let ay0 = parent_rect[1] + amin.y * ph;
                    let ax1 = parent_rect[0] + amax.x * pw;
                    let ay1 = parent_rect[1] + amax.y * ph;

                    let w = ((ax1 - ax0) + r_sdelta[rd].x).max(0.0);
                    let h = ((ay1 - ay0) + r_sdelta[rd].y).max(0.0);
                    let anchor_ref = Vec2::new(ax0 + (ax1 - ax0) * piv.x, ay0 + (ay1 - ay0) * piv.y);
                    let piv_pos = anchor_ref + r_apos[rd];
                    let scroll_off_y = sparse_lookup(&scroll_views.sparse, p_idx)
                        .map(|sd| scroll_views.scroll_y[sd])
                        .unwrap_or(0.0);
                    let min_x = piv_pos.x - piv.x * w;
                    let min_y = piv_pos.y - piv.y * h + scroll_off_y;
                    let my_rect = [min_x, min_y, min_x + w, min_y + h];

                    let child_clip = if r_clips[rd] != 0 {
                        rect_intersect(parent_clip, my_rect)
                    } else {
                        parent_clip
                    };

                    *local_rect_ptr.get().add(rd) = my_rect;
                    *clip_rect_ptr.get().add(rd) = parent_clip;
                    *children_clip_ptr.get().add(rd) = child_clip;
                    *canvas_ent_ptr.get().add(rd) = canvas_e;

                    // Local 3D offset relative to parent center in meters + depth Z step.
                    let p_center = Vec2::new((parent_rect[0] + parent_rect[2]) * 0.5, (parent_rect[1] + parent_rect[3]) * 0.5);
                    let m_center = Vec2::new(min_x + w * 0.5, min_y + h * 0.5);
                    let dpx = m_center - p_center;
                    *pos_ptr.get().add(td) = Vec3A::new(dpx.x / ppu, dpx.y / ppu, UI_DEPTH_Z_STEP + r_zlayer[rd] * 0.001);
                    *rot_ptr.get().add(td) = Quat::IDENTITY;
                    *scale_ptr.get().add(td) = Vec3A::ONE;
                    let _ = r_entity[rd];
                }
            }
        });
    }
}

// ------------------------------------------------------------------ UI Pointer Interaction

/// Minimum pointer movement in canvas pixels to promote a tap into a drag/scroll.
pub const UI_DRAG_THRESHOLD_PX: f32 = 10.0;

#[derive(Default, Debug)]
pub struct UiPointerState {
    pub active_slider: Option<Entity>,
    pub pressed_button: Option<Entity>,
    pub down_canvas: Option<Entity>,
    pub down_px: Vec2,
    pub last_px: Vec2,
    pub drag_exceeded: bool,
    // Active UIDraggable state
    pub active_drag: Option<Entity>,
    pub drag_plane_point: Vec3,
    pub drag_plane_normal: Vec3,
    pub drag_grab_offset: Vec3,
    // Active UIScrollView state
    pub active_scroll: Option<Entity>,
}

/// Sync a single slider's fill bar width, knob X position, and value text to its current value.
pub fn sync_slider_visuals(world: &mut World, sd: usize) {
    let min = world.ui_sliders.min[sd];
    let max = world.ui_sliders.max[sd];
    let val = world.ui_sliders.value[sd].clamp(min, max);
    let param = world.ui_sliders.target_param[sd];
    let fill_e = world.ui_sliders.fill_entity[sd];
    let knob_e = world.ui_sliders.knob_entity[sd];
    let text_e = world.ui_sliders.value_text_entity[sd];
    let t = if (max - min).abs() > 1e-6 { ((val - min) / (max - min)).clamp(0.0, 1.0) } else { 0.0 };

    if let Some(fd) = world.rects.dense_of(fill_e) {
        world.rects.anchor_max[fd].x = t;
    }
    if let Some(kd) = world.rects.dense_of(knob_e) {
        world.rects.anchor_min[kd].x = t;
        world.rects.anchor_max[kd].x = t;
    }
    if let Some(td) = world.ui_texts.dense_of(text_e) {
        world.ui_texts.text[td] = format_param_value(param, val);
    }
}

/// Sync every UISlider in the world from its target ECS component.
pub fn sync_all_sliders_from_material(world: &mut World) {
    let n = world.ui_sliders.len();
    for sd in 0..n {
        let param = world.ui_sliders.target_param[sd];
        let v = get_editor_param(world, param);
        let lo = world.ui_sliders.min[sd];
        let hi = world.ui_sliders.max[sd];
        world.ui_sliders.value[sd] = v.clamp(lo, hi);
        sync_slider_visuals(world, sd);
    }
}

fn canvas_ray_hit(world: &World, canvas_e: Entity, ray: Ray) -> Option<(Vec2, f32)> {
    let cd = world.canvases.dense_of(canvas_e)?;
    let td = world.transforms.dense_of(canvas_e)?;
    let inv = world.transforms.world_mat[td].inverse();
    let sz = [world.canvases.width_px[cd], world.canvases.height_px[cd]];
    let ppu = world.canvases.pixels_per_unit[cd];
    ray_to_canvas_px(ray, inv, sz, ppu)
}

fn intersect_ray_plane(ray: Ray, plane_pt: Vec3, plane_n: Vec3) -> Option<Vec3> {
    let denom = ray.1.dot(plane_n);
    if denom.abs() < 1e-5 { return None; }
    let t = (plane_pt - ray.0).dot(plane_n) / denom;
    if !(0.0..=200.0).contains(&t) { return None; }
    Some(ray.0 + ray.1 * t)
}

fn update_slider_from_ray(world: &mut World, slider_e: Entity, ray: Ray) {
    let sd = match world.ui_sliders.dense_of(slider_e) { Some(d) => d, None => return };
    let rd = match world.rects.dense_of(slider_e) { Some(d) => d, None => return };
    let canvas_e = world.rects.canvas_entity[rd];
    let rect = world.rects.local_rect[rd];
    if let Some((px, _)) = canvas_ray_hit(world, canvas_e, ray) {
        let w = (rect[2] - rect[0]).max(1.0);
        let t = ((px.x - rect[0]) / w).clamp(0.0, 1.0);
        let min = world.ui_sliders.min[sd];
        let max = world.ui_sliders.max[sd];
        let val = min + t * (max - min);
        world.ui_sliders.value[sd] = val;
        let param = world.ui_sliders.target_param[sd];
        set_editor_param(world, param, val);
        sync_slider_visuals(world, sd);
    }
}

fn apply_button_visual(world: &mut World, bd: usize, pressed: bool) {
    world.ui_buttons.pressed[bd] = pressed as u8;
    let img_e = world.ui_buttons.image_entity[bd];
    let base_col = world.ui_buttons.base_color[bd];
    let base_em = world.ui_buttons.base_emissive[bd];
    if let Some(id) = world.ui_images.dense_of(img_e) {
        if pressed {
            world.ui_images.color[id] = [
                (base_col[0] + 0.14).min(1.0),
                (base_col[1] + 0.18).min(1.0),
                (base_col[2] + 0.24).min(1.0),
                base_col[3],
            ];
            world.ui_images.emissive[id] = [base_em[0] + 0.35, base_em[1] + 0.55, base_em[2] + 0.85];
        } else {
            world.ui_images.color[id] = base_col;
            world.ui_images.emissive[id] = base_em;
        }
    }
}

fn scroll_inspector_pane(world: &mut World, pane_e: Entity, delta_px: f32) {
    if let Some(sd) = world.ui_scroll_views.dense_of(pane_e) {
        let max_s = world.ui_scroll_views.max_scroll_at(sd);
        world.ui_scroll_views.scroll_y[sd] = (world.ui_scroll_views.scroll_y[sd] + delta_px).clamp(0.0, max_s);
        world.ui_scroll_views.velocity_y[sd] = 0.0;
    }
}

fn execute_button_action(world: &mut World, action: UIButtonAction) {
    match action {
        UIButtonAction::PresetChrome => { apply_preset_to_target(world, PbrMaterial::chrome()); sync_all_sliders_from_material(world); }
        UIButtonAction::PresetGold => { apply_preset_to_target(world, PbrMaterial::gold()); sync_all_sliders_from_material(world); }
        UIButtonAction::PresetMatte => { apply_preset_to_target(world, PbrMaterial::matte()); sync_all_sliders_from_material(world); }
        UIButtonAction::ResetMaterial => { reset_editor(world); sync_all_sliders_from_material(world); }
        UIButtonAction::ToggleMorph => {
            for t in &mut world.buttons.toggled { *t ^= 1; }
        }
        UIButtonAction::InspectorSelect(e) => {
            world.inspector.selected_entity = Some(e);
            world.inspector.right_scroll = 0;
            if let Some(sd) = world.ui_scroll_views.dense_of(world.inspector.right_list) {
                world.ui_scroll_views.scroll_y[sd] = 0.0;
                world.ui_scroll_views.velocity_y[sd] = 0.0;
            }
            world.inspector.dirty = true;
        }
        UIButtonAction::InspectorToggleCollapse(e) => {
            if !world.inspector.collapsed.remove(&e) {
                world.inspector.collapsed.insert(e);
            }
            world.inspector.dirty = true;
        }
        UIButtonAction::InspectorToggleComponent(e, comp_u8) => {
            if let Some(c) = crate::inspector::ComponentKind::from_u8(comp_u8) {
                if !world.inspector.collapsed_components.remove(&(e, c)) {
                    world.inspector.collapsed_components.insert((e, c));
                }
                world.inspector.dirty = true;
            }
        }
        UIButtonAction::InspectorScrollLeft(delta) => {
            let pane = world.inspector.left_list;
            scroll_inspector_pane(world, pane, (delta as f32) * 120.0);
        }
        UIButtonAction::InspectorScrollRight(delta) => {
            let pane = world.inspector.right_list;
            scroll_inspector_pane(world, pane, (delta as f32) * 120.0);
        }
        UIButtonAction::InspectorEditField(e, comp_u8, field_idx) => {
            if let Some(component) = crate::inspector::ComponentKind::from_u8(comp_u8) {
                crate::inspector::request_field_keyboard_edit(
                    world,
                    crate::inspector::FieldId { entity: e, component, field_idx },
                );
            }
        }
        UIButtonAction::InspectorFocus(target) => {
            world.inspector.focus_root = target.filter(|&e| world.entities.is_alive(e));
            if let Some(e) = world.inspector.focus_root {
                world.inspector.selected_entity = Some(e);
            }
            if let Some(sd) = world.ui_scroll_views.dense_of(world.inspector.left_list) {
                world.ui_scroll_views.scroll_y[sd] = 0.0;
                world.ui_scroll_views.velocity_y[sd] = 0.0;
            }
            world.inspector.dirty = true;
        }
        UIButtonAction::InspectorFocusOut => {
            if let Some(cur) = world.inspector.focus_root {
                let parent = world.parent_of(cur);
                world.inspector.focus_root = parent;
                if let Some(p) = parent {
                    world.inspector.selected_entity = Some(p);
                }
                if let Some(sd) = world.ui_scroll_views.dense_of(world.inspector.left_list) {
                    world.ui_scroll_views.scroll_y[sd] = 0.0;
                    world.ui_scroll_views.velocity_y[sd] = 0.0;
                }
                world.inspector.dirty = true;
            }
        }
    }
}

/// Integrate inertial scroll velocity for every UIScrollView not actively being dragged.
pub fn ui_scroll_inertia_system(dt: f32, world: &mut World) {
    if dt <= 0.0 || world.ui_scroll_views.is_empty() { return; }
    let active = world.ui_pointer.active_scroll;
    for sd in 0..world.ui_scroll_views.len() {
        if world.ui_scroll_views.enabled[sd] == 0 { continue; }
        let e = world.ui_scroll_views.entity[sd];
        if active == Some(e) { continue; }
        let v = world.ui_scroll_views.velocity_y[sd];
        if v.abs() < 0.5 {
            world.ui_scroll_views.velocity_y[sd] = 0.0;
            continue;
        }
        let max_s = world.ui_scroll_views.max_scroll_at(sd);
        let next = (world.ui_scroll_views.scroll_y[sd] + v * dt).clamp(0.0, max_s);
        world.ui_scroll_views.scroll_y[sd] = next;
        if next <= 0.0 || next >= max_s {
            world.ui_scroll_views.velocity_y[sd] = 0.0;
        } else {
            let damp = world.ui_scroll_views.damping[sd].max(0.0);
            world.ui_scroll_views.velocity_y[sd] = v * (-damp * dt).exp();
        }
    }
}

/// Process queued world-space pointer events (Down / Drag / Up) against UISliders,
/// UIButtons, UIDraggable handles, and UIScrollView viewports with tap-vs-drag disambiguation.
pub fn ui_pointer_system(events: &[PointerEvent], world: &mut World) {
    for &ev in events {
        match ev {
            PointerEvent::Down(ray) => {
                if let Some(prev_b) = world.ui_pointer.pressed_button.take() {
                    if let Some(bd) = world.ui_buttons.dense_of(prev_b) { apply_button_visual(world, bd, false); }
                }
                world.ui_pointer.active_slider = None;
                world.ui_pointer.active_drag = None;
                world.ui_pointer.active_scroll = None;
                world.ui_pointer.down_canvas = None;
                world.ui_pointer.drag_exceeded = false;

                // 1. Sliders capture immediately for comfortable finger dragging.
                let mut best_slider: Option<(f32, Entity)> = None;
                for sd in 0..world.ui_sliders.len() {
                    let e = world.ui_sliders.entity[sd];
                    let rd = match world.rects.dense_of(e) { Some(d) => d, None => continue };
                    let canvas_e = world.rects.canvas_entity[rd];
                    let r = rect_intersect(world.rects.local_rect[rd], world.rects.clip_rect[rd]);
                    let hit_r = [r[0] - 12.0, r[1] - 14.0, r[2] + 12.0, r[3] + 14.0];
                    if let Some((px, t)) = canvas_ray_hit(world, canvas_e, ray) {
                        if rect_contains(hit_r, px) && best_slider.map(|(bt, _)| t < bt).unwrap_or(true) {
                            best_slider = Some((t, e));
                        }
                    }
                }
                if let Some((_, slider_e)) = best_slider {
                    world.ui_pointer.active_slider = Some(slider_e);
                    update_slider_from_ray(world, slider_e, ray);
                    continue;
                }

                // 2. Test buttons (recorded as pending; fires on Up if not cancelled by a drag > 10 px).
                let mut best_btn: Option<(f32, Entity, usize, Entity, Vec2)> = None;
                for bd in 0..world.ui_buttons.len() {
                    let e = world.ui_buttons.entity[bd];
                    let rd = match world.rects.dense_of(e) { Some(d) => d, None => continue };
                    let canvas_e = world.rects.canvas_entity[rd];
                    let r = rect_intersect(world.rects.local_rect[rd], world.rects.clip_rect[rd]);
                    if r[2] <= r[0] || r[3] <= r[1] { continue; }
                    if let Some((px, t)) = canvas_ray_hit(world, canvas_e, ray) {
                        if rect_contains(r, px) && best_btn.map(|(bt, _, _, _, _)| t < bt).unwrap_or(true) {
                            best_btn = Some((t, e, bd, canvas_e, px));
                        }
                    }
                }
                if let Some((_, btn_e, bd, canvas_e, px)) = best_btn {
                    apply_button_visual(world, bd, true);
                    world.ui_pointer.pressed_button = Some(btn_e);
                    world.ui_pointer.down_canvas = Some(canvas_e);
                    world.ui_pointer.down_px = px;
                    world.ui_pointer.last_px = px;
                }

                // 3. Test UIDraggable handles (can coexist with title-bar buttons via tap threshold).
                let mut best_drag: Option<(f32, Entity, usize, Entity, Vec2)> = None;
                for dd in 0..world.ui_draggables.len() {
                    if world.ui_draggables.enabled[dd] == 0 { continue; }
                    let e = world.ui_draggables.entity[dd];
                    let rd = match world.rects.dense_of(e) { Some(d) => d, None => continue };
                    let canvas_e = world.rects.canvas_entity[rd];
                    let r = rect_intersect(world.rects.local_rect[rd], world.rects.clip_rect[rd]);
                    if r[2] <= r[0] || r[3] <= r[1] { continue; }
                    if let Some((px, t)) = canvas_ray_hit(world, canvas_e, ray) {
                        if rect_contains(r, px) && best_drag.map(|(bt, _, _, _, _)| t < bt).unwrap_or(true) {
                            best_drag = Some((t, e, dd, canvas_e, px));
                        }
                    }
                }
                if let Some((t_hit, drag_e, dd, canvas_e, px)) = best_drag {
                    let target = world.ui_draggables.target[dd];
                    if let (Some(ttd), Some(ctd)) = (world.transforms.dense_of(target), world.transforms.dense_of(canvas_e)) {
                        let grab_world = ray.0 + ray.1 * t_hit;
                        let plane_n = world.transforms.world_mat[ctd].transform_vector3(Vec3::Z).normalize_or_zero();
                        let target_pos = Vec3::from(world.transforms.pos[ttd]);
                        world.ui_pointer.active_drag = Some(drag_e);
                        world.ui_pointer.drag_plane_point = grab_world;
                        world.ui_pointer.drag_plane_normal = if plane_n.length_squared() > 0.5 { plane_n } else { Vec3::Z };
                        world.ui_pointer.drag_grab_offset = target_pos - grab_world;
                        world.ui_pointer.down_canvas = Some(canvas_e);
                        world.ui_pointer.down_px = px;
                        world.ui_pointer.last_px = px;
                        continue;
                    }
                }

                // 4. Test UIScrollView viewports (coexists with child buttons via tap-vs-drag threshold).
                let mut best_scroll: Option<(f32, Entity, usize, Entity, Vec2)> = None;
                for sd in 0..world.ui_scroll_views.len() {
                    if world.ui_scroll_views.enabled[sd] == 0 { continue; }
                    let e = world.ui_scroll_views.entity[sd];
                    let rd = match world.rects.dense_of(e) { Some(d) => d, None => continue };
                    let canvas_e = world.rects.canvas_entity[rd];
                    let r = rect_intersect(world.rects.local_rect[rd], world.rects.clip_rect[rd]);
                    if r[2] <= r[0] || r[3] <= r[1] { continue; }
                    if let Some((px, t)) = canvas_ray_hit(world, canvas_e, ray) {
                        if rect_contains(r, px) && best_scroll.map(|(bt, _, _, _, _)| t < bt).unwrap_or(true) {
                            best_scroll = Some((t, e, sd, canvas_e, px));
                        }
                    }
                }
                if let Some((_, scroll_e, sd, canvas_e, px)) = best_scroll {
                    world.ui_scroll_views.velocity_y[sd] = 0.0;
                    world.ui_pointer.active_scroll = Some(scroll_e);
                    world.ui_pointer.down_canvas = Some(canvas_e);
                    world.ui_pointer.down_px = px;
                    world.ui_pointer.last_px = px;
                }
            }
            PointerEvent::Drag(ray) => {
                if let Some(slider_e) = world.ui_pointer.active_slider {
                    update_slider_from_ray(world, slider_e, ray);
                    continue;
                }

                // Track canvas-space displacement to disambiguate tap vs drag/scroll.
                let mut cur_px: Option<Vec2> = None;
                if let Some(canvas_e) = world.ui_pointer.down_canvas {
                    if let Some((px, _)) = canvas_ray_hit(world, canvas_e, ray) {
                        cur_px = Some(px);
                        if !world.ui_pointer.drag_exceeded && px.distance(world.ui_pointer.down_px) >= UI_DRAG_THRESHOLD_PX {
                            world.ui_pointer.drag_exceeded = true;
                            if let Some(btn_e) = world.ui_pointer.pressed_button.take() {
                                if let Some(bd) = world.ui_buttons.dense_of(btn_e) {
                                    apply_button_visual(world, bd, false);
                                }
                            }
                        }
                    }
                }

                // Handle UIDraggable target motion once drag threshold is exceeded.
                if let Some(drag_e) = world.ui_pointer.active_drag {
                    if let Some(dd) = world.ui_draggables.dense_of(drag_e) {
                        let target = world.ui_draggables.target[dd];
                        let face_cam = world.ui_draggables.face_camera[dd] != 0;
                        let damping = world.ui_draggables.damping[dd];
                        if let Some(hit_w) = intersect_ray_plane(ray, world.ui_pointer.drag_plane_point, world.ui_pointer.drag_plane_normal) {
                            let move_world = (hit_w - world.ui_pointer.drag_plane_point).length();
                            if !world.ui_pointer.drag_exceeded && move_world >= 0.025 {
                                world.ui_pointer.drag_exceeded = true;
                                if let Some(btn_e) = world.ui_pointer.pressed_button.take() {
                                    if let Some(bd) = world.ui_buttons.dense_of(btn_e) {
                                        apply_button_visual(world, bd, false);
                                    }
                                }
                            }
                            if world.ui_pointer.drag_exceeded {
                                if let Some(ttd) = world.transforms.dense_of(target) {
                                    let desired = hit_w + world.ui_pointer.drag_grab_offset;
                                    let cur = Vec3::from(world.transforms.pos[ttd]);
                                    let next = if damping <= 0.001 {
                                        desired
                                    } else {
                                        let alpha = (1.0 - (-damping * (1.0 / 60.0)).exp()).clamp(0.05, 1.0);
                                        cur.lerp(desired, alpha)
                                    };
                                    world.transforms.pos[ttd] = Vec3A::from(next);
                                    if face_cam {
                                        if let Some(ptd) = world.transforms.dense_of(world.player) {
                                            let to_cam = Vec3::from(world.transforms.pos[ptd]) - next;
                                            if to_cam.x * to_cam.x + to_cam.z * to_cam.z > 1e-4 {
                                                let yaw = to_cam.x.atan2(to_cam.z);
                                                world.transforms.rot[ttd] = Quat::from_rotation_y(yaw);
                                            }
                                        }
                                    }
                                    world.transforms.revision = world.transforms.revision.wrapping_add(1);
                                    world.parenting.dirty = true;
                                }
                            }
                        }
                    }
                    if let Some(px) = cur_px { world.ui_pointer.last_px = px; }
                    continue;
                }

                // Handle UIScrollView vertical scrolling once drag threshold is exceeded.
                if let Some(scroll_e) = world.ui_pointer.active_scroll {
                    if let (Some(px), Some(sd)) = (cur_px, world.ui_scroll_views.dense_of(scroll_e)) {
                        let dy = px.y - world.ui_pointer.last_px.y;
                        world.ui_pointer.last_px = px;
                        if world.ui_pointer.drag_exceeded {
                            let sens = world.ui_scroll_views.sensitivity[sd];
                            let delta = dy * sens;
                            let max_s = world.ui_scroll_views.max_scroll_at(sd);
                            world.ui_scroll_views.scroll_y[sd] = (world.ui_scroll_views.scroll_y[sd] + delta).clamp(0.0, max_s);
                            // Exponentially smoothed velocity estimate (px/s at ~60 Hz touch rate)
                            world.ui_scroll_views.velocity_y[sd] = world.ui_scroll_views.velocity_y[sd] * 0.4 + (delta * 60.0) * 0.6;
                        }
                    }
                }
            }
            PointerEvent::Up => {
                world.ui_pointer.active_slider = None;
                world.ui_pointer.active_drag = None;
                world.ui_pointer.active_scroll = None;
                world.ui_pointer.down_canvas = None;
                let was_drag = world.ui_pointer.drag_exceeded;
                world.ui_pointer.drag_exceeded = false;
                if let Some(btn_e) = world.ui_pointer.pressed_button.take() {
                    if let Some(bd) = world.ui_buttons.dense_of(btn_e) {
                        let action = world.ui_buttons.action[bd];
                        apply_button_visual(world, bd, false);
                        if !was_drag {
                            execute_button_action(world, action);
                        }
                    }
                }
            }
        }
    }
}

// ------------------------------------------------------------------ Snapshot collection (zero alloc steady-state)

/// Populate `out_instances` (in back-to-front hierarchy depth order) and `out_targets` from the World.
pub fn collect_ui_instances(
    world: &World,
    out_instances: &mut Vec<UiInstance>,
    out_targets: &mut Vec<UiHitTarget>,
) {
    out_instances.clear();
    out_targets.clear();
    if world.rects.is_empty() { return; }

    let order = &world.parenting.ordered_transform_dense;
    let td_entities = &world.transforms.dense_entities;

    for &td_u32 in order {
        let td = td_u32 as usize;
        if td >= world.transforms.len() { continue; }
        let e_idx = td_entities[td];
        let rd = match sparse_lookup(&world.rects.sparse, e_idx) { Some(d) => d, None => continue };
        let canvas_e = world.rects.canvas_entity[rd];
        let cd = match world.canvases.dense_of(canvas_e) { Some(d) => d, None => continue };
        let ppu = world.canvases.pixels_per_unit[cd];
        let rect = world.rects.local_rect[rd];
        let clip = world.rects.clip_rect[rd];
        let w_px = rect[2] - rect[0];
        let h_px = rect[3] - rect[1];
        if w_px <= 0.0 || h_px <= 0.0 { continue; }
        let cx_px = (rect[0] + rect[2]) * 0.5;
        let cy_px = (rect[1] + rect[3]) * 0.5;
        let world_m = world.transforms.world_mat[td];

        // True 2D viewport culling: skip elements completely outside their ancestor clip rect.
        let vis_rect = rect_intersect(rect, clip);
        if vis_rect[2] <= vis_rect[0] || vis_rect[3] <= vis_rect[1] {
            continue;
        }

        // UIImage -> 1 instanced rounded-rect SDF quad
        if let Some(id) = sparse_lookup(&world.ui_images.sparse, e_idx) {
            let quad_m = world_m * Mat4::from_scale(Vec3::new(w_px / ppu, h_px / ppu, 1.0));
            let em = world.ui_images.emissive[id];
            out_instances.push(UiInstance {
                model: quad_m.to_cols_array_2d(),
                color: world.ui_images.color[id],
                emissive: [em[0], em[1], em[2], 0.0], // mode 0 = rounded rect SDF
                pbr_params: [
                    world.ui_images.metallic[id],
                    world.ui_images.roughness[id],
                    world.ui_images.corner_radius[id],
                    world.ui_images.border_width[id],
                ],
                rect_size_uv: [w_px, h_px, 0.0, 0.0],
                uv_max_pos: [1.0, 1.0, cx_px, cy_px],
                clip_rect: clip,
                border_color: world.ui_images.border_color[id],
            });
        }

        // UIText -> 1 instanced SDF glyph quad per visible non-space character (clipped against viewport)
        if let Some(tid) = sparse_lookup(&world.ui_texts.sparse, e_idx) {
            let txt = &world.ui_texts.text[tid];
            if !txt.is_empty() {
                let font_h = world.ui_texts.font_size[tid];
                let glyph_w = font_h * (CELL_W as f32 / CELL_H as f32);
                let advance = glyph_w * 0.78;
                let n_chars = txt.chars().count();
                let total_w = if n_chars == 0 { 0.0 } else { (n_chars - 1) as f32 * advance + glyph_w };
                let start_x = match world.ui_texts.align[tid] {
                    TextAlign::Left => rect[0] + glyph_w * 0.5,
                    TextAlign::Center => cx_px - total_w * 0.5 + glyph_w * 0.5,
                    TextAlign::Right => rect[2] - total_w + glyph_w * 0.5,
                };
                let em = world.ui_texts.emissive[tid];
                let col = world.ui_texts.color[tid];
                let met = world.ui_texts.metallic[tid];
                let rgh = world.ui_texts.roughness[tid];

                for (ci, ch) in txt.chars().enumerate() {
                    if ch == ' ' { continue; }
                    let gx_px = start_x + ci as f32 * advance;
                    let gy_px = cy_px;
                    let g_rect = [gx_px - glyph_w * 0.5, gy_px - font_h * 0.5, gx_px + glyph_w * 0.5, gy_px + font_h * 0.5];
                    let g_vis = rect_intersect(g_rect, clip);
                    if g_vis[2] <= g_vis[0] || g_vis[3] <= g_vis[1] { continue; }

                    let off_x = (gx_px - cx_px) / ppu;
                    let off_y = (gy_px - cy_px) / ppu;
                    let glyph_m = world_m
                        * Mat4::from_translation(Vec3::new(off_x, off_y, 0.0005))
                        * Mat4::from_scale(Vec3::new(glyph_w / ppu, font_h / ppu, 1.0));
                    let (uv_min, uv_max) = glyph_uv(ch);
                    out_instances.push(UiInstance {
                        model: glyph_m.to_cols_array_2d(),
                        color: col,
                        emissive: [em[0], em[1], em[2], 1.0], // mode 1 = SDF text glyph
                        pbr_params: [met, rgh, 0.0, 0.0],
                        rect_size_uv: [glyph_w, font_h, uv_min[0], uv_min[1]],
                        uv_max_pos: [uv_max[0], uv_max[1], gx_px, gy_px],
                        clip_rect: clip,
                        border_color: [0.0; 4],
                    });
                }
            }
        }

        // UIScrollView -> matte PBR scrollbar indicator thumb on the right edge when content overflows
        if let Some(sd) = sparse_lookup(&world.ui_scroll_views.sparse, e_idx) {
            let content_h = world.ui_scroll_views.content_height[sd];
            let view_h = world.ui_scroll_views.viewport_height[sd].max(h_px);
            if content_h > view_h + 1.0 && h_px > 12.0 {
                let bar_w = 5.0f32;
                let max_s = (content_h - view_h).max(1.0);
                let scroll_t = (world.ui_scroll_views.scroll_y[sd] / max_s).clamp(0.0, 1.0);
                let thumb_h = ((view_h / content_h) * h_px).clamp(24.0, h_px);
                let track_travel = (h_px - thumb_h).max(0.0);
                let thumb_top = rect[3] - scroll_t * track_travel;
                let thumb_cy = thumb_top - thumb_h * 0.5;
                let thumb_cx = rect[2] - bar_w * 0.5 - 2.0;
                let off_x = (thumb_cx - cx_px) / ppu;
                let off_y = (thumb_cy - cy_px) / ppu;
                let thumb_m = world_m
                    * Mat4::from_translation(Vec3::new(off_x, off_y, 0.008))
                    * Mat4::from_scale(Vec3::new(bar_w / ppu, thumb_h / ppu, 1.0));
                out_instances.push(UiInstance {
                    model: thumb_m.to_cols_array_2d(),
                    color: [0.35, 0.55, 0.85, 0.90],
                    emissive: [0.18, 0.32, 0.55, 0.0],
                    pbr_params: [0.05, 0.78, 2.5, 0.0],
                    rect_size_uv: [bar_w, thumb_h, 0.0, 0.0],
                    uv_max_pos: [1.0, 1.0, thumb_cx, thumb_cy],
                    clip_rect: vis_rect,
                    border_color: [0.0; 4],
                });
            }
        }
    }

    // Precompute each Canvas's inverse world matrix once (eliminates ~100 redundant Mat4::inverse() calls/frame).
    let mut canvas_cache: [(Entity, Mat4, [f32; 2], f32); 8] = [(Entity::NULL, Mat4::IDENTITY, [0.0; 2], 400.0); 8];
    let mut n_canvases = 0usize;
    for cd in 0..world.canvases.len().min(8) {
        let ce = world.canvases.entity[cd];
        if let Some(ctd) = world.transforms.dense_of(ce) {
            canvas_cache[n_canvases] = (
                ce,
                world.transforms.world_mat[ctd].inverse(),
                [world.canvases.width_px[cd], world.canvases.height_px[cd]],
                world.canvases.pixels_per_unit[cd],
            );
            n_canvases += 1;
        }
    }

    // Collect interactive hit targets (sliders, buttons, draggables, scroll views) for ACTION_DOWN capture.
    let mut push_target = |e: Entity, pad_x: f32, pad_y: f32| {
        if let Some(rd) = world.rects.dense_of(e) {
            let canvas_e = world.rects.canvas_entity[rd];
            let cached = canvas_cache[..n_canvases].iter().find(|c| c.0 == canvas_e);
            if let Some(&(_, inv_world, size_px, ppu)) = cached {
                let r = rect_intersect(world.rects.local_rect[rd], world.rects.clip_rect[rd]);
                if r[2] > r[0] && r[3] > r[1] {
                    out_targets.push(UiHitTarget {
                        canvas_inv_world: inv_world,
                        canvas_size_px: size_px,
                        pixels_per_unit: ppu,
                        rect_px: [r[0] - pad_x, r[1] - pad_y, r[2] + pad_x, r[3] + pad_y],
                    });
                }
            }
        }
    };
    for &e in world.ui_sliders.entity.iter().take(world.ui_sliders.len()) { push_target(e, 12.0, 14.0); }
    for &e in world.ui_buttons.entity.iter().take(world.ui_buttons.len()) { push_target(e, 0.0, 0.0); }
    for dd in 0..world.ui_draggables.len() {
        if world.ui_draggables.enabled[dd] != 0 { push_target(world.ui_draggables.entity[dd], 0.0, 0.0); }
    }
    for sd in 0..world.ui_scroll_views.len() {
        if world.ui_scroll_views.enabled[sd] != 0 { push_target(world.ui_scroll_views.entity[sd], 0.0, 0.0); }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::spawn_scene;
    use crate::scheduler::{BatchPool, Scheduler, TickContext};

    #[test]
    fn rect_math_kelvin_and_pointer_queue() {
        assert!(rect_contains([0.0, 0.0, 100.0, 50.0], Vec2::new(50.0, 25.0)));
        assert!(!rect_contains([0.0, 0.0, 100.0, 50.0], Vec2::new(150.0, 25.0)));
        let inter = rect_intersect([0.0, 0.0, 100.0, 100.0], [50.0, 50.0, 150.0, 150.0]);
        assert_eq!(inter, [50.0, 50.0, 100.0, 100.0]);

        let warm = kelvin_to_rgb(2500.0);
        let cool = kelvin_to_rgb(9000.0);
        assert!(warm[0] > warm[2]);
        assert!(cool[2] > cool[0]);

        let (tx, rx) = pointer_queue();
        assert!(tx.push(PointerEvent::Down((Vec3::ZERO, Vec3::NEG_Z))));
        assert!(tx.push(PointerEvent::Up));
        let mut out = Vec::new();
        rx.drain(&mut out);
        assert_eq!(out.len(), 2);
    }

    #[test]
    fn ui_layout_collect_drag_scroll_and_editor_helpers() {
        let mut w = World::default();
        let scene = spawn_scene(&mut w);
        let mut pool = BatchPool::new();
        let sched = Scheduler::engine_default();
        let mut ctx = TickContext::new(pool.num_workers());
        w.tick(1.0 / 60.0, &pool, &sched, &mut ctx);

        assert_eq!(material_editor_target(&w), Some(scene.main_cube));
        assert_eq!(active_camera_entity(&w), Some(scene.player));
        for p in [
            MaterialParam::Metallic, MaterialParam::Roughness,
            MaterialParam::BaseHue, MaterialParam::Exposure, MaterialParam::LightAzimuth,
        ] {
            let v = get_editor_param(&w, p);
            assert!(!format_param_value(p, v).is_empty());
            set_editor_param(&mut w, p, v);
        }
        apply_preset_to_target(&mut w, PbrMaterial::default());
        reset_editor(&mut w);

        let mut instances = Vec::new();
        let mut targets = Vec::new();
        collect_ui_instances(&w, &mut instances, &mut targets);
        assert!(!instances.is_empty());
        assert!(!targets.is_empty());

        let canvas_pos = w.transforms.get(scene.inspector_canvas).unwrap().pos;
        let ray_origin = Vec3::from(canvas_pos) + Vec3::Z * 1.5;
        let ray_dir = (Vec3::from(canvas_pos) - ray_origin).normalize();
        let _hit = hit_test_targets((ray_origin, ray_dir), &targets);
        ui_pointer_system(&[
            PointerEvent::Down((ray_origin, ray_dir)),
            PointerEvent::Drag((ray_origin + Vec3::new(0.05, 0.05, 0.0), ray_dir)),
            PointerEvent::Up,
        ], &mut w);

        for d in 0..w.ui_scroll_views.len() {
            w.ui_scroll_views.velocity_y[d] = 120.0;
        }
        ui_scroll_inertia_system(1.0 / 60.0, &mut w);
        pool.shutdown();
    }

    #[test]
    fn ui_draggable_scrollview_slider_and_button_actions() {
        let mut w = World::default();
        let scene = spawn_scene(&mut w);
        let mut pool = BatchPool::new();
        let sched = Scheduler::engine_default();
        let mut ctx = TickContext::new(pool.num_workers());
        w.tick(1.0 / 60.0, &pool, &sched, &mut ctx);

        // Exercise UIDraggable on the Inspector title bar via real world-space raycast
        assert!(!w.ui_draggables.is_empty());
        let drag_entity = w.ui_draggables.entity[0];
        let drag_rd = w.rects.dense_of(drag_entity).unwrap();
        let drag_rect = w.rects.local_rect[drag_rd];
        let canvas_d = w.canvases.dense_of(scene.inspector_canvas).unwrap();
        let canvas_size = [w.canvases.width_px[canvas_d], w.canvases.height_px[canvas_d]];
        let ppu = w.canvases.pixels_per_unit[canvas_d];
        let canvas_td = w.transforms.dense_of(scene.inspector_canvas).unwrap();
        let canvas_mat = w.transforms.world_mat[canvas_td];

        let px_to_world = |px: Vec2| -> Vec3 {
            let lx = (px.x - 0.5 * canvas_size[0]) / ppu;
            let ly = (px.y - 0.5 * canvas_size[1]) / ppu;
            canvas_mat.transform_point3(Vec3::new(lx, ly, 0.0))
        };
        let ray_to = |target: Vec3| -> Ray {
            let normal = canvas_mat.transform_vector3(Vec3::Z).normalize();
            let origin = target + normal * 1.0;
            (origin, -normal)
        };

        let title_center = Vec2::new(
            0.5 * (drag_rect[0] + drag_rect[2]),
            0.5 * (drag_rect[1] + drag_rect[3]),
        );
        let p0 = px_to_world(title_center);
        let p1 = p0 + Vec3::new(0.15, 0.10, 0.0);
        let pos_before = Vec3::from(w.transforms.get(scene.inspector_canvas).unwrap().pos);
        ui_pointer_system(&[
            PointerEvent::Down(ray_to(p0)),
            PointerEvent::Drag(ray_to(p1)),
            PointerEvent::Up,
        ], &mut w);
        let pos_after = Vec3::from(w.transforms.get(scene.inspector_canvas).unwrap().pos);
        assert!((pos_after - pos_before).length() > 0.05, "dragging title bar should move canvas");

        // Exercise UIScrollView drag gesture
        if !w.ui_scroll_views.is_empty() {
            let sv_entity = w.ui_scroll_views.entity[0];
            w.ui_scroll_views.content_height[0] = 900.0;
            let sv_rd = w.rects.dense_of(sv_entity).unwrap();
            let sv_rect = w.rects.local_rect[sv_rd];
            let sv_c = Vec2::new(
                0.5 * (sv_rect[0] + sv_rect[2]),
                0.5 * (sv_rect[1] + sv_rect[3]),
            );
            let s0 = px_to_world(sv_c);
            let s1 = px_to_world(sv_c - Vec2::new(0.0, 60.0));
            ui_pointer_system(&[
                PointerEvent::Down(ray_to(s0)),
                PointerEvent::Drag(ray_to(s1)),
                PointerEvent::Up,
            ], &mut w);
            ui_scroll_inertia_system(1.0 / 60.0, &mut w);
        }

        // Spawn a standalone UISlider on the Inspector canvas and exercise sync_slider_visuals
        let slider_e = w.spawn();
        let fill_e = w.spawn();
        let knob_e = w.spawn();
        let val_e = w.spawn();
        w.insert_rect(slider_e, RectTransform { size_delta: Vec2::new(120.0, 20.0), ..Default::default() });
        w.insert_rect(fill_e, RectTransform { size_delta: Vec2::new(60.0, 20.0), ..Default::default() });
        w.insert_rect(knob_e, RectTransform { size_delta: Vec2::new(12.0, 20.0), ..Default::default() });
        w.insert_rect(val_e, RectTransform { size_delta: Vec2::new(40.0, 20.0), ..Default::default() });
        let _ = w.set_parent(slider_e, scene.inspector_canvas);
        let _ = w.set_parent(fill_e, slider_e);
        let _ = w.set_parent(knob_e, slider_e);
        let _ = w.set_parent(val_e, slider_e);
        w.insert_ui_text(val_e, UIText { text: "0.50".into(), ..Default::default() });
        w.insert_ui_slider(slider_e, UISlider {
            target_param: MaterialParam::Metallic,
            min: 0.0,
            max: 1.0,
            value: 0.5,
            fill_entity: fill_e,
            knob_entity: knob_e,
            value_text_entity: val_e,
        });
        sync_all_sliders_from_material(&mut w);
        let sd = w.ui_sliders.dense_of(slider_e).unwrap();
        sync_slider_visuals(&mut w, sd);

        for action in [
            UIButtonAction::PresetChrome,
            UIButtonAction::PresetGold,
            UIButtonAction::PresetMatte,
            UIButtonAction::ResetMaterial,
            UIButtonAction::ToggleMorph,
            UIButtonAction::InspectorSelect(scene.child_cube),
            UIButtonAction::InspectorToggleCollapse(scene.main_cube),
            UIButtonAction::InspectorToggleComponent(scene.main_cube, 0),
            UIButtonAction::InspectorScrollLeft(1),
            UIButtonAction::InspectorScrollRight(1),
            UIButtonAction::InspectorFocus(Some(scene.main_cube)),
            UIButtonAction::InspectorFocusOut,
            UIButtonAction::InspectorEditField(scene.main_cube, 0, 0),
        ] {
            execute_button_action(&mut w, action);
        }
        pool.shutdown();
    }
}
