//! Sparse-set SoA UI component stores with declarative reflection metadata.

use super::material_editor::MaterialParam;
use crate::ecs::{sparse_lookup, sparse_set, ComponentId, Entity, FieldKind, FieldValue, NONE};
use glam::Vec2;

// ------------------------------------------------------------------ Canvas (SoA)

#[derive(Clone, Copy, Debug)]
pub struct Canvas {
    pub width_px: f32,
    pub height_px: f32,
    pub pixels_per_unit: f32,
}
impl Default for Canvas {
    fn default() -> Self {
        Canvas {
            width_px: 640.0,
            height_px: 760.0,
            pixels_per_unit: 400.0,
        }
    }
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
    pub fn new() -> Self {
        Self::default()
    }
    pub fn len(&self) -> usize {
        self.dense_entities.len()
    }
    pub fn is_empty(&self) -> bool {
        self.dense_entities.is_empty()
    }
    #[inline]
    pub fn dense_of(&self, e: Entity) -> Option<usize> {
        sparse_lookup(&self.sparse, e.index)
    }
    pub fn insert(&mut self, e: Entity, c: Canvas) {
        if let Some(d) = self.dense_of(e) {
            self.entity[d] = e;
            self.width_px[d] = c.width_px;
            self.height_px[d] = c.height_px;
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
        let d = match self.dense_of(e) {
            Some(d) => d,
            None => return false,
        };
        self.sparse[e.index as usize] = NONE;
        let last = self.dense_entities.len() - 1;
        self.dense_entities.swap_remove(d);
        self.entity.swap_remove(d);
        self.width_px.swap_remove(d);
        self.height_px.swap_remove(d);
        self.pixels_per_unit.swap_remove(d);
        if d != last {
            self.sparse[self.dense_entities[d] as usize] = d as u32;
        }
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
    pub fn new() -> Self {
        Self::default()
    }
    pub fn len(&self) -> usize {
        self.dense_entities.len()
    }
    pub fn is_empty(&self) -> bool {
        self.dense_entities.is_empty()
    }
    #[inline]
    pub fn dense_of(&self, e: Entity) -> Option<usize> {
        sparse_lookup(&self.sparse, e.index)
    }
    pub fn insert(&mut self, e: Entity, r: RectTransform) {
        if let Some(d) = self.dense_of(e) {
            self.entity[d] = e;
            self.anchor_min[d] = r.anchor_min;
            self.anchor_max[d] = r.anchor_max;
            self.pivot[d] = r.pivot;
            self.anchored_pos[d] = r.anchored_pos;
            self.size_delta[d] = r.size_delta;
            self.z_layer[d] = r.z_layer;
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
        let d = match self.dense_of(e) {
            Some(d) => d,
            None => return false,
        };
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
        if d != last {
            self.sparse[self.dense_entities[d] as usize] = d as u32;
        }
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
    pub fn new() -> Self {
        Self::default()
    }
    pub fn len(&self) -> usize {
        self.dense_entities.len()
    }
    pub fn is_empty(&self) -> bool {
        self.dense_entities.is_empty()
    }
    #[inline]
    pub fn dense_of(&self, e: Entity) -> Option<usize> {
        sparse_lookup(&self.sparse, e.index)
    }
    pub fn insert(&mut self, e: Entity, img: UIImage) {
        if let Some(d) = self.dense_of(e) {
            self.color[d] = img.color;
            self.emissive[d] = img.emissive;
            self.border_color[d] = img.border_color;
            self.metallic[d] = img.metallic;
            self.roughness[d] = img.roughness;
            self.corner_radius[d] = img.corner_radius;
            self.border_width[d] = img.border_width;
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
        let d = match self.dense_of(e) {
            Some(d) => d,
            None => return false,
        };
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
        if d != last {
            self.sparse[self.dense_entities[d] as usize] = d as u32;
        }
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
    pub fn new() -> Self {
        Self::default()
    }
    pub fn len(&self) -> usize {
        self.dense_entities.len()
    }
    pub fn is_empty(&self) -> bool {
        self.dense_entities.is_empty()
    }
    #[inline]
    pub fn dense_of(&self, e: Entity) -> Option<usize> {
        sparse_lookup(&self.sparse, e.index)
    }
    pub fn insert(&mut self, e: Entity, t: UIText) {
        if let Some(d) = self.dense_of(e) {
            self.text[d] = t.text;
            self.font_size[d] = t.font_size;
            self.color[d] = t.color;
            self.emissive[d] = t.emissive;
            self.metallic[d] = t.metallic;
            self.roughness[d] = t.roughness;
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
        let d = match self.dense_of(e) {
            Some(d) => d,
            None => return false,
        };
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
        if d != last {
            self.sparse[self.dense_entities[d] as usize] = d as u32;
        }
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
    pub fn new() -> Self {
        Self::default()
    }
    pub fn len(&self) -> usize {
        self.dense_entities.len()
    }
    pub fn is_empty(&self) -> bool {
        self.dense_entities.is_empty()
    }
    #[inline]
    pub fn dense_of(&self, e: Entity) -> Option<usize> {
        sparse_lookup(&self.sparse, e.index)
    }
    pub fn insert(&mut self, e: Entity, s: UISlider) {
        if let Some(d) = self.dense_of(e) {
            self.entity[d] = e;
            self.min[d] = s.min;
            self.max[d] = s.max;
            self.value[d] = s.value.clamp(s.min, s.max);
            self.target_param[d] = s.target_param;
            self.fill_entity[d] = s.fill_entity;
            self.knob_entity[d] = s.knob_entity;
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
        let d = match self.dense_of(e) {
            Some(d) => d,
            None => return false,
        };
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
        if d != last {
            self.sparse[self.dense_entities[d] as usize] = d as u32;
        }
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
    InspectorToggleComponent(Entity, ComponentId),
    InspectorScrollLeft(i8),
    InspectorScrollRight(i8),
    InspectorEditField(Entity, ComponentId, u8),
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
    pub fn new() -> Self {
        Self::default()
    }
    pub fn len(&self) -> usize {
        self.dense_entities.len()
    }
    pub fn is_empty(&self) -> bool {
        self.dense_entities.is_empty()
    }
    #[inline]
    pub fn dense_of(&self, e: Entity) -> Option<usize> {
        sparse_lookup(&self.sparse, e.index)
    }
    pub fn insert(&mut self, e: Entity, b: UIButton) {
        if let Some(d) = self.dense_of(e) {
            self.entity[d] = e;
            self.action[d] = b.action;
            self.image_entity[d] = b.image_entity;
            self.base_color[d] = b.base_color;
            self.base_emissive[d] = b.base_emissive;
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
        let d = match self.dense_of(e) {
            Some(d) => d,
            None => return false,
        };
        self.sparse[e.index as usize] = NONE;
        let last = self.dense_entities.len() - 1;
        self.dense_entities.swap_remove(d);
        self.entity.swap_remove(d);
        self.action.swap_remove(d);
        self.pressed.swap_remove(d);
        self.image_entity.swap_remove(d);
        self.base_color.swap_remove(d);
        self.base_emissive.swap_remove(d);
        if d != last {
            self.sparse[self.dense_entities[d] as usize] = d as u32;
        }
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
        UIDraggable {
            target: Entity::NULL,
            enabled: true,
            face_camera: false,
            damping: 0.0,
        }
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
    pub fn new() -> Self {
        Self::default()
    }
    pub fn len(&self) -> usize {
        self.dense_entities.len()
    }
    pub fn is_empty(&self) -> bool {
        self.dense_entities.is_empty()
    }
    #[inline]
    pub fn dense_of(&self, e: Entity) -> Option<usize> {
        sparse_lookup(&self.sparse, e.index)
    }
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
        let d = match self.dense_of(e) {
            Some(d) => d,
            None => return false,
        };
        self.sparse[e.index as usize] = NONE;
        let last = self.dense_entities.len() - 1;
        self.dense_entities.swap_remove(d);
        self.entity.swap_remove(d);
        self.target.swap_remove(d);
        self.enabled.swap_remove(d);
        self.face_camera.swap_remove(d);
        self.damping.swap_remove(d);
        if d != last {
            self.sparse[self.dense_entities[d] as usize] = d as u32;
        }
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
    pub fn new() -> Self {
        Self::default()
    }
    pub fn len(&self) -> usize {
        self.dense_entities.len()
    }
    pub fn is_empty(&self) -> bool {
        self.dense_entities.is_empty()
    }
    #[inline]
    pub fn dense_of(&self, e: Entity) -> Option<usize> {
        sparse_lookup(&self.sparse, e.index)
    }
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
        let d = match self.dense_of(e) {
            Some(d) => d,
            None => return false,
        };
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
        if d != last {
            self.sparse[self.dense_entities[d] as usize] = d as u32;
        }
        true
    }
    #[inline]
    pub fn max_scroll_at(&self, d: usize) -> f32 {
        (self.content_height[d] - self.viewport_height[d]).max(0.0)
    }
}

// ------------------------------------------------------------------ Declarative ErasedStore reflection

crate::impl_erased_store!(
    CanvasStore,
    "Canvas",
    reflect {
        "width_px": FieldKind::Float { min: 64.0, max: 8192.0 } =>
            get(|s, d| FieldValue::Float(s.width_px[d])),
            set(|s, d, v| { s.width_px[d] = v.as_f32().max(64.0); }),
        "height_px": FieldKind::Float { min: 64.0, max: 8192.0 } =>
            get(|s, d| FieldValue::Float(s.height_px[d])),
            set(|s, d, v| { s.height_px[d] = v.as_f32().max(64.0); }),
        "ppu": FieldKind::Float { min: 10.0, max: 2000.0 } =>
            get(|s, d| FieldValue::Float(s.pixels_per_unit[d])),
            set(|s, d, v| { s.pixels_per_unit[d] = v.as_f32().max(10.0); }),
    }
);

crate::impl_erased_store!(
    RectTransformStore,
    "RectTransform",
    reflect {
        "anch_x": FieldKind::Float { min: -4096.0, max: 4096.0 } =>
            get(|s, d| FieldValue::Float(s.anchored_pos[d].x)),
            set(|s, d, v| { s.anchored_pos[d].x = v.as_f32(); }),
        "anch_y": FieldKind::Float { min: -4096.0, max: 4096.0 } =>
            get(|s, d| FieldValue::Float(s.anchored_pos[d].y)),
            set(|s, d, v| { s.anchored_pos[d].y = v.as_f32(); }),
        "size_x": FieldKind::Float { min: -4096.0, max: 4096.0 } =>
            get(|s, d| FieldValue::Float(s.size_delta[d].x)),
            set(|s, d, v| { s.size_delta[d].x = v.as_f32(); }),
        "size_y": FieldKind::Float { min: -4096.0, max: 4096.0 } =>
            get(|s, d| FieldValue::Float(s.size_delta[d].y)),
            set(|s, d, v| { s.size_delta[d].y = v.as_f32(); }),
    }
);

crate::impl_erased_store!(UIImageStore, "UIImage");
crate::impl_erased_store!(UITextStore, "UIText");
crate::impl_erased_store!(UISliderStore, "UISlider");
crate::impl_erased_store!(UIButtonStore, "UIButton");

crate::impl_erased_store!(
    UIDraggableStore,
    "UIDraggable",
    reflect {
        "enabled": FieldKind::Bool =>
            get(|s, d| FieldValue::Int(i32::from(s.enabled[d]))),
            set(|s, d, v| { s.enabled[d] = u8::from(v.as_i32() != 0); }),
        "face_cam": FieldKind::Bool =>
            get(|s, d| FieldValue::Int(i32::from(s.face_camera[d]))),
            set(|s, d, v| { s.face_camera[d] = u8::from(v.as_i32() != 0); }),
        "damping": FieldKind::Float { min: 0.0, max: 40.0 } =>
            get(|s, d| FieldValue::Float(s.damping[d])),
            set(|s, d, v| { s.damping[d] = v.as_f32().clamp(0.0, 40.0); }),
        "target": readonly(FieldKind::Int { min: 0, max: i32::MAX }) =>
            get(|s, d| FieldValue::Int(s.target[d].index as i32)),
    }
);

crate::impl_erased_store!(
    UIScrollViewStore,
    "UIScrollView",
    reflect {
        "enabled": FieldKind::Bool =>
            get(|s, d| FieldValue::Int(i32::from(s.enabled[d]))),
            set(|s, d, v| { s.enabled[d] = u8::from(v.as_i32() != 0); }),
        "scroll_y": FieldKind::Float { min: 0.0, max: 100000.0 } =>
            get(|s, d| FieldValue::Float(s.scroll_y[d])),
            set(|s, d, v| {
                let max_s = (s.content_height[d] - s.viewport_height[d]).max(0.0);
                s.scroll_y[d] = v.as_f32().clamp(0.0, max_s);
            }),
        "content_h": readonly(FieldKind::Float { min: 0.0, max: 100000.0 }) =>
            get(|s, d| FieldValue::Float(s.content_height[d])),
        "viewport_h": readonly(FieldKind::Float { min: 0.0, max: 100000.0 }) =>
            get(|s, d| FieldValue::Float(s.viewport_height[d])),
        "damping": FieldKind::Float { min: 0.0, max: 40.0 } =>
            get(|s, d| FieldValue::Float(s.damping[d])),
            set(|s, d, v| { s.damping[d] = v.as_f32().clamp(0.0, 40.0); }),
        "sensitivity": FieldKind::Float { min: 0.1, max: 5.0 } =>
            get(|s, d| FieldValue::Float(s.sensitivity[d])),
            set(|s, d, v| { s.sensitivity[d] = v.as_f32().clamp(0.1, 5.0); }),
    }
);
