//! Two-pane in-world PBR Inspector canvas, hierarchy builder, and live tick system.

use std::collections::HashSet;

use glam::{Quat, Vec2, Vec3A};

use super::bridge::KeyboardEditRequest;
use super::reflect::{field_meta, inspect_entity, read_field_value, FieldDescriptor, FieldId};
use crate::ecs::{ComponentId, Entity, FieldValue, Transform, World};
use crate::scene::srgb_to_linear;
use crate::ui::{
    Canvas, RectTransform, TextAlign, UIButton, UIButtonAction, UIImage, UIText,
};

// ------------------------------------------------------------------ Inspector State & Hierarchy Builder

#[derive(Debug)]
pub struct InspectorState {
    pub canvas: Entity,
    pub title_bar: Entity,
    pub breadcrumb_bar: Entity,
    pub left_list: Entity,
    pub right_list: Entity,
    pub right_title_text: Entity,
    pub selected_entity: Option<Entity>,
    pub focus_root: Option<Entity>,
    pub collapsed: HashSet<Entity>,
    pub collapsed_components: HashSet<(Entity, ComponentId)>,
    pub left_scroll: usize,
    pub right_scroll: usize,
    pub dirty: bool,
    pub live_field_texts: Vec<(FieldId, Entity, FieldValue)>,
    pub dynamic_breadcrumbs: Vec<Entity>,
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
            title_bar: Entity::NULL,
            breadcrumb_bar: Entity::NULL,
            left_list: Entity::NULL,
            right_list: Entity::NULL,
            right_title_text: Entity::NULL,
            selected_entity: None,
            focus_root: None,
            collapsed: HashSet::new(),
            collapsed_components: HashSet::new(),
            left_scroll: 0,
            right_scroll: 0,
            dirty: false,
            live_field_texts: Vec::new(),
            dynamic_breadcrumbs: Vec::new(),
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

/// Ancestor breadcrumb chain from outermost ancestor down to `focus_root`.
pub fn focus_breadcrumb_chain(world: &World) -> Vec<Entity> {
    let mut chain = Vec::new();
    let mut cur = world.inspector.focus_root.filter(|&e| world.entities.is_alive(e));
    let mut guard = 0usize;
    while let Some(e) = cur {
        chain.push(e);
        cur = world.parent_of(e);
        guard += 1;
        if guard > 64 { break; }
    }
    chain.reverse();
    chain
}

/// Visible hierarchy rows in tree order: (entity, depth, has_children).
/// When `focus_root` is `Some(e)`, displays `e`'s direct children at depth 0 (full width).
pub fn build_visible_hierarchy(world: &World) -> Vec<(Entity, u16, bool)> {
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

    let mut out = Vec::new();
    if let Some(focus) = world.inspector.focus_root.filter(|&e| world.entities.is_alive(e)) {
        let mut kids: Vec<Entity> = world.children_of(focus).collect();
        kids.reverse();
        for k in kids {
            visit(world, k, 0, &mut out);
        }
        return out;
    }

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
    for r in roots {
        visit(world, r, 0, &mut out);
    }
    out
}

/// Trigger a native Android keyboard edit request for a clicked field pill.
pub fn request_field_keyboard_edit(world: &mut World, id: FieldId) {
    let Some(meta) = field_meta(world, id.component, id.field_idx) else { return };
    if !meta.editable { return; }
    let Some(val) = read_field_value(world, id) else { return };
    let comp_name = world.store_by_id(id.component).map_or("<unknown>", |s| s.type_name());
    world.inspector.seq_counter = world.inspector.seq_counter.wrapping_add(1);
    let ename = world.names().display_name(id.entity);
    world.inspector.pending_keyboard_request = Some(KeyboardEditRequest {
        seq: world.inspector.seq_counter,
        entity_idx: id.entity.index,
        entity_gen: id.entity.generation,
        component: id.component.raw(),
        field_idx: id.field_idx,
        is_int: meta.kind.is_int_like(),
        label: format!("{} · {}.{}", ename, comp_name, meta.name),
        current_text: val.format(),
    });
}

// ------------------------------------------------------------------ Two-Pane PBR Inspector Canvas

const ROW_H: f32 = 36.0;
const ROW_STEP: f32 = 41.0;

// =========================================================================
// Composable World-Space UI Widget Builders (matte PBR >= 0.78 roughness)
// =========================================================================

const UI_TEXT_WHITE: [f32; 4] = [0.95, 0.98, 1.0, 1.0];
const UI_TEXT_SOFT: [f32; 4] = [0.92, 0.96, 1.0, 1.0];

fn rect_fill(z_layer: f32, clips_children: bool) -> RectTransform {
    RectTransform {
        anchor_min: Vec2::ZERO, anchor_max: Vec2::ONE, pivot: Vec2::splat(0.5),
        anchored_pos: Vec2::ZERO, size_delta: Vec2::ZERO, z_layer, clips_children,
    }
}

fn rect_inset(x_off: f32, x_pad: f32, z_layer: f32) -> RectTransform {
    RectTransform {
        anchor_min: Vec2::ZERO, anchor_max: Vec2::ONE, pivot: Vec2::splat(0.5),
        anchored_pos: Vec2::new(x_off, 0.0), size_delta: Vec2::new(x_pad, 0.0),
        z_layer, clips_children: false,
    }
}

fn spawn_ui_node(world: &mut World, parent: Entity, name: Option<&str>, rect: RectTransform) -> Entity {
    let e = world.spawn();
    if let Some(n) = name { world.insert_name(e, n); }
    world.insert_transform(e, Transform::default());
    world.insert_rect(e, rect);
    world.set_parent(e, parent).unwrap();
    e
}

fn spawn_ui_box(world: &mut World, parent: Entity, name: Option<&str>, rect: RectTransform, img: UIImage) -> Entity {
    let e = spawn_ui_node(world, parent, name, rect);
    world.insert_ui_image(e, img);
    e
}

#[allow(clippy::too_many_arguments)]
fn spawn_ui_label(
    world: &mut World,
    parent: Entity,
    rect: RectTransform,
    text: impl Into<String>,
    font_size: f32,
    color: [f32; 4],
    emissive: [f32; 3],
    align: TextAlign,
) -> Entity {
    let e = spawn_ui_node(world, parent, None, rect);
    world.insert_ui_text(e, UIText {
        text: text.into(), font_size, color, emissive,
        metallic: 0.05, roughness: 0.78, align,
    });
    e
}

#[allow(clippy::too_many_arguments)]
fn spawn_ui_pill_btn(
    world: &mut World,
    parent: Entity,
    rect: RectTransform,
    color: [f32; 4],
    emissive: [f32; 3],
    border_color: [f32; 4],
    corner_radius: f32,
    border_width: f32,
    action: UIButtonAction,
    label: impl Into<String>,
    font_size: f32,
    label_emissive: [f32; 3],
    align: TextAlign,
    label_rect: RectTransform,
) -> Entity {
    let b = spawn_ui_box(world, parent, None, rect, UIImage {
        color, emissive, border_color,
        metallic: 0.08, roughness: 0.78, corner_radius, border_width,
    });
    world.insert_ui_button(b, UIButton { action, image_entity: b, base_color: color, base_emissive: emissive });
    spawn_ui_label(world, b, label_rect, label, font_size, UI_TEXT_WHITE, label_emissive, align);
    b
}

fn spawn_scroll_btn(world: &mut World, parent: Entity, label: &str, anchored_pos: Vec2, action: UIButtonAction) {
    let col = [srgb_to_linear(0.10), srgb_to_linear(0.15), srgb_to_linear(0.24), 0.94];
    let em = [0.08, 0.14, 0.24];
    spawn_ui_pill_btn(
        world, parent,
        RectTransform {
            anchor_min: Vec2::new(1.0, 1.0), anchor_max: Vec2::new(1.0, 1.0), pivot: Vec2::new(1.0, 1.0),
            anchored_pos, size_delta: Vec2::new(30.0, 30.0), z_layer: 1.0, clips_children: false,
        },
        col, em, [0.32, 0.45, 0.65, 0.90], 7.0, 1.5,
        action, label, 19.0, [0.60, 0.80, 1.05], TextAlign::Center, rect_fill(1.0, false),
    );
}

fn matte_pane_style() -> UIImage {
    UIImage {
        color: [0.016, 0.022, 0.034, 0.92],
        emissive: [0.004, 0.007, 0.012],
        border_color: [0.20, 0.28, 0.40, 0.90],
        metallic: 0.08, roughness: 0.78, corner_radius: 16.0, border_width: 2.0,
    }
}

/// Spawn the dual-pane, draggable, scrollable world-space Scene Inspector.
/// Returns the Canvas entity.
pub fn spawn_inspector_canvas(world: &mut World, initial_selection: Entity) -> Entity {
    let canvas_w = 880.0f32;
    let canvas_h = 820.0f32;
    let ppu = 400.0f32;

    let canvas = world.spawn();
    world.insert_name(canvas, "Inspector");
    world.insert_transform(canvas, Transform {
        pos: Vec3A::new(2.65, 0.35, 0.65),
        rot: Quat::from_rotation_y(-0.42),
        scale: Vec3A::ONE,
    });
    world.insert_canvas(canvas, Canvas { width_px: canvas_w, height_px: canvas_h, pixels_per_unit: ppu });

    // Frosted dark anodized matte PBR backing panel (roughness 0.78 -> zero SSR smear)
    let panel = spawn_ui_box(world, canvas, Some("Inspector Panel"), rect_fill(0.0, true), UIImage {
        color: [0.025, 0.032, 0.048, 0.92],
        emissive: [0.008, 0.012, 0.022],
        border_color: [0.28, 0.38, 0.54, 0.95],
        metallic: 0.08, roughness: 0.78, corner_radius: 24.0, border_width: 3.0,
    });

    // ---- Top Draggable Title Bar (UIDraggable -> moves Inspector Canvas in 3D space) ----
    let title_bar = spawn_ui_box(
        world, panel, Some("Inspector Title Bar"),
        RectTransform {
            anchor_min: Vec2::new(0.0, 1.0), anchor_max: Vec2::new(1.0, 1.0), pivot: Vec2::new(0.5, 1.0),
            anchored_pos: Vec2::new(0.0, -10.0), size_delta: Vec2::new(-32.0, 38.0), z_layer: 1.0, clips_children: false,
        },
        UIImage {
            color: [0.035, 0.052, 0.082, 0.96],
            emissive: [0.015, 0.028, 0.048],
            border_color: [0.30, 0.45, 0.68, 0.90],
            metallic: 0.08, roughness: 0.78, corner_radius: 12.0, border_width: 1.5,
        },
    );
    world.insert_ui_draggable(title_bar, crate::ui::UIDraggable {
        target: canvas, enabled: true, face_camera: false, damping: 0.0,
    });
    // Subtle tactile grip pill centered near top of title bar
    spawn_ui_box(
        world, title_bar, None,
        RectTransform {
            anchor_min: Vec2::new(0.5, 1.0), anchor_max: Vec2::new(0.5, 1.0), pivot: Vec2::new(0.5, 1.0),
            anchored_pos: Vec2::new(0.0, -4.0), size_delta: Vec2::new(56.0, 4.0), z_layer: 1.0, clips_children: false,
        },
        UIImage {
            color: [0.35, 0.50, 0.72, 0.85], emissive: [0.18, 0.34, 0.56],
            border_color: [0.0; 4], metallic: 0.08, roughness: 0.78, corner_radius: 2.0, border_width: 0.0,
        },
    );
    spawn_ui_label(
        world, title_bar, rect_inset(14.0, -28.0, 1.0),
        ":::  SCENE INSPECTOR  (DRAG TO MOVE)", 19.0,
        [0.85, 0.92, 1.0, 1.0], [0.38, 0.58, 0.85], TextAlign::Center,
    );

    // ---- Left Pane: Hierarchy + Breadcrumb Focus Navigation + UIScrollView ----
    let left_pane = spawn_ui_box(
        world, panel, Some("Hierarchy Pane"),
        RectTransform {
            anchor_min: Vec2::new(0.0, 0.0), anchor_max: Vec2::new(0.44, 1.0), pivot: Vec2::new(0.0, 0.0),
            anchored_pos: Vec2::new(16.0, 16.0), size_delta: Vec2::new(-22.0, -72.0), z_layer: 1.0, clips_children: true,
        },
        matte_pane_style(),
    );
    spawn_ui_label(
        world, left_pane,
        RectTransform {
            anchor_min: Vec2::new(0.0, 1.0), anchor_max: Vec2::new(1.0, 1.0), pivot: Vec2::new(0.0, 1.0),
            anchored_pos: Vec2::new(12.0, -10.0), size_delta: Vec2::new(-96.0, 32.0), z_layer: 1.0, clips_children: false,
        },
        "HIERARCHY", 22.0, [0.90, 0.95, 1.0, 1.0], [0.55, 0.78, 1.05], TextAlign::Left,
    );
    spawn_scroll_btn(world, left_pane, "^", Vec2::new(-48.0, -10.0), UIButtonAction::InspectorScrollLeft(-1));
    spawn_scroll_btn(world, left_pane, "v", Vec2::new(-12.0, -10.0), UIButtonAction::InspectorScrollLeft(1));

    let breadcrumb_bar = spawn_ui_node(world, left_pane, Some("Breadcrumb Bar"), RectTransform {
        anchor_min: Vec2::new(0.0, 1.0), anchor_max: Vec2::new(1.0, 1.0), pivot: Vec2::new(0.5, 1.0),
        anchored_pos: Vec2::new(0.0, -46.0), size_delta: Vec2::new(-16.0, 30.0), z_layer: 1.0, clips_children: true,
    });
    let left_list = spawn_ui_node(world, left_pane, Some("Hierarchy ScrollView"), RectTransform {
        anchor_min: Vec2::new(0.0, 0.0), anchor_max: Vec2::new(1.0, 1.0), pivot: Vec2::new(0.5, 0.0),
        anchored_pos: Vec2::new(0.0, 10.0), size_delta: Vec2::new(-16.0, -92.0), z_layer: 1.0, clips_children: true,
    });
    world.insert_ui_scroll_view(left_list, crate::ui::UIScrollView { viewport_height: 640.0, ..Default::default() });

    // ---- Right Pane: Selected Entity Properties + UIScrollView ----
    let right_pane = spawn_ui_box(
        world, panel, Some("Properties Pane"),
        RectTransform {
            anchor_min: Vec2::new(0.44, 0.0), anchor_max: Vec2::new(1.0, 1.0), pivot: Vec2::new(0.0, 0.0),
            anchored_pos: Vec2::new(8.0, 16.0), size_delta: Vec2::new(-24.0, -72.0), z_layer: 1.0, clips_children: true,
        },
        matte_pane_style(),
    );
    let rh = spawn_ui_label(
        world, right_pane,
        RectTransform {
            anchor_min: Vec2::new(0.0, 1.0), anchor_max: Vec2::new(1.0, 1.0), pivot: Vec2::new(0.0, 1.0),
            anchored_pos: Vec2::new(12.0, -10.0), size_delta: Vec2::new(-96.0, 32.0), z_layer: 1.0, clips_children: false,
        },
        "INSPECTOR", 22.0, UI_TEXT_SOFT, [0.65, 0.85, 1.10], TextAlign::Left,
    );
    spawn_scroll_btn(world, right_pane, "^", Vec2::new(-48.0, -10.0), UIButtonAction::InspectorScrollRight(-1));
    spawn_scroll_btn(world, right_pane, "v", Vec2::new(-12.0, -10.0), UIButtonAction::InspectorScrollRight(1));

    let right_list = spawn_ui_node(world, right_pane, Some("Properties ScrollView"), RectTransform {
        anchor_min: Vec2::new(0.0, 0.0), anchor_max: Vec2::new(1.0, 1.0), pivot: Vec2::new(0.5, 0.0),
        anchored_pos: Vec2::new(0.0, 10.0), size_delta: Vec2::new(-16.0, -60.0), z_layer: 1.0, clips_children: true,
    });
    world.insert_ui_scroll_view(right_list, crate::ui::UIScrollView { viewport_height: 670.0, ..Default::default() });

    world.inspector.canvas = canvas;
    world.inspector.title_bar = title_bar;
    world.inspector.breadcrumb_bar = breadcrumb_bar;
    world.inspector.left_list = left_list;
    world.inspector.right_list = right_list;
    world.inspector.right_title_text = rh;
    world.inspector.selected_entity = Some(initial_selection);
    world.inspector.focus_root = None;
    world.inspector.collapsed.insert(canvas);
    world.inspector.dirty = true;

    rebuild_inspector_ui(world);
    canvas
}

enum RightRow {
    CompHeader { component: ComponentId, name: &'static str, collapsed: bool },
    Field(FieldDescriptor),
}

fn sync_scroll_content_height(world: &mut World, scroll_entity: Entity, row_count: usize) {
    if let Some(sd) = world.ui_scroll_views().dense_of(scroll_entity) {
        world.ui_scroll_views_mut().content_height[sd]  = row_count as f32 * ROW_STEP;
        let max_s = world.ui_scroll_views().max_scroll_at(sd);
        world.ui_scroll_views_mut().scroll_y[sd]  = world.ui_scroll_views().scroll_y[sd].clamp(0.0, max_s);
    }
}

fn rebuild_breadcrumb_bar(world: &mut World) {
    let bc_bar = world.inspector.breadcrumb_bar;
    let mut new_bc = Vec::new();
    if !bc_bar.is_null() && world.entities.is_alive(bc_bar) {
        let chain = focus_breadcrumb_chain(world);
        let mut cursor_x = 0.0f32;

        if !chain.is_empty() {
            let out_w = 56.0f32;
            let col = [srgb_to_linear(0.18), srgb_to_linear(0.24), srgb_to_linear(0.36), 0.96];
            let ob = spawn_ui_pill_btn(
                world, bc_bar,
                RectTransform {
                    anchor_min: Vec2::new(0.0, 0.0), anchor_max: Vec2::new(0.0, 1.0), pivot: Vec2::new(0.0, 0.5),
                    anchored_pos: Vec2::new(cursor_x, 0.0), size_delta: Vec2::new(out_w, 0.0), z_layer: 1.0, clips_children: false,
                },
                col, [0.14, 0.28, 0.48], [0.40, 0.65, 0.92, 0.95], 6.0, 1.2,
                UIButtonAction::InspectorFocusOut, "< Out", 16.0, [0.55, 0.85, 1.1], TextAlign::Center, rect_fill(1.0, false),
            );
            new_bc.push(ob);
            cursor_x += out_w + 6.0;
        }

        let mut crumbs: Vec<(Option<Entity>, String)> = vec![(None, "Root".into())];
        let start = chain.len().saturating_sub(2);
        for &anc in &chain[start..] {
            let mut n = world.names().display_name(anc);
            if n.len() > 10 { n.truncate(10); }
            crumbs.push((Some(anc), format!("> {n}")));
        }

        for (idx, (target, text)) in crumbs.into_iter().enumerate() {
            let is_active = target == world.inspector.focus_root;
            let pill_w = (text.len() as f32 * 9.5 + 18.0).clamp(52.0, 130.0);
            let (col, em, bcol, lbl_em) = if is_active {
                ([srgb_to_linear(0.14), srgb_to_linear(0.30), srgb_to_linear(0.45), 0.96],
                 [0.16, 0.44, 0.72], [0.45, 0.80, 1.0, 1.0], [0.60, 0.90, 1.15])
            } else {
                ([srgb_to_linear(0.07), srgb_to_linear(0.10), srgb_to_linear(0.16), 0.92],
                 [0.04, 0.08, 0.14], [0.24, 0.34, 0.48, 0.85], [0.35, 0.50, 0.70])
            };
            let pb = spawn_ui_pill_btn(
                world, bc_bar,
                RectTransform {
                    anchor_min: Vec2::new(0.0, 0.0), anchor_max: Vec2::new(0.0, 1.0), pivot: Vec2::new(0.0, 0.5),
                    anchored_pos: Vec2::new(cursor_x, 0.0), size_delta: Vec2::new(pill_w, 0.0), z_layer: 1.0, clips_children: false,
                },
                col, em, bcol, 6.0, if is_active { 1.5 } else { 1.0 },
                UIButtonAction::InspectorFocus(target), text, 16.0, lbl_em, TextAlign::Center, rect_fill(1.0, false),
            );
            new_bc.push(pb);
            cursor_x += pill_w + 5.0;
            if idx >= 2 { break; }
        }
    }
    world.inspector.dynamic_breadcrumbs = new_bc;
}

fn rebuild_hierarchy_rows(world: &mut World) {
    let rows = build_visible_hierarchy(world);
    let left_list = world.inspector.left_list;
    let selected = world.inspector.selected_entity;
    let mut new_left = Vec::with_capacity(rows.len());

    sync_scroll_content_height(world, left_list, rows.len());

    for (vis_i, &(e, depth, has_kids)) in rows.iter().enumerate() {
        let y = -(vis_i as f32) * ROW_STEP;
        let indent = (depth as f32 * 16.0).min(96.0);
        let is_sel = selected == Some(e);

        let row = spawn_ui_node(world, left_list, None, RectTransform {
            anchor_min: Vec2::new(0.0, 1.0), anchor_max: Vec2::new(1.0, 1.0), pivot: Vec2::new(0.5, 1.0),
            anchored_pos: Vec2::new(-4.0, y), size_delta: Vec2::new(-8.0, ROW_H), z_layer: 1.0, clips_children: false,
        });
        new_left.push(row);

        let mut text_x = indent;
        if has_kids {
            let is_col = world.inspector.collapsed.contains(&e);
            spawn_ui_pill_btn(
                world, row,
                RectTransform {
                    anchor_min: Vec2::new(0.0, 0.0), anchor_max: Vec2::new(0.0, 1.0), pivot: Vec2::new(0.0, 0.5),
                    anchored_pos: Vec2::new(text_x, 0.0), size_delta: Vec2::new(30.0, 0.0), z_layer: 1.0, clips_children: false,
                },
                [srgb_to_linear(0.10), srgb_to_linear(0.14), srgb_to_linear(0.22), 0.94],
                [0.08, 0.14, 0.24], [0.30, 0.42, 0.62, 0.90], 7.0, 1.5,
                UIButtonAction::InspectorToggleCollapse(e),
                if is_col { ">" } else { "v" }, 18.0, [0.55, 0.85, 1.1], TextAlign::Center, rect_fill(1.0, false),
            );
            text_x += 34.0;
        }

        let right_pad = if has_kids { 38.0 } else { 0.0 };
        let (col, em, bcol, lbl_em) = if is_sel {
            ([srgb_to_linear(0.14), srgb_to_linear(0.32), srgb_to_linear(0.46), 0.96],
             [0.18, 0.52, 0.82], [0.45, 0.85, 1.0, 1.0], [0.70, 0.95, 1.20])
        } else {
            ([srgb_to_linear(0.07), srgb_to_linear(0.09), srgb_to_linear(0.14), 0.90],
             [0.03, 0.05, 0.08], [0.22, 0.28, 0.38, 0.80], [0.35, 0.45, 0.62])
        };
        let mut label = world.names().display_name(e);
        if label.len() > 15 { label.truncate(15); }
        spawn_ui_pill_btn(
            world, row,
            RectTransform {
                anchor_min: Vec2::new(0.0, 0.0), anchor_max: Vec2::new(1.0, 1.0), pivot: Vec2::new(0.0, 0.5),
                anchored_pos: Vec2::new(text_x, 0.0), size_delta: Vec2::new(-(text_x + right_pad), 0.0), z_layer: 1.0, clips_children: false,
            },
            col, em, bcol, 8.0, if is_sel { 2.0 } else { 1.0 },
            UIButtonAction::InspectorSelect(e), label, 18.0, lbl_em, TextAlign::Left, rect_inset(6.0, -12.0, 1.0),
        );

        if has_kids {
            spawn_ui_pill_btn(
                world, row,
                RectTransform {
                    anchor_min: Vec2::new(1.0, 0.0), anchor_max: Vec2::new(1.0, 1.0), pivot: Vec2::new(1.0, 0.5),
                    anchored_pos: Vec2::ZERO, size_delta: Vec2::new(34.0, 0.0), z_layer: 1.0, clips_children: false,
                },
                [srgb_to_linear(0.11), srgb_to_linear(0.20), srgb_to_linear(0.32), 0.95],
                [0.10, 0.24, 0.44], [0.35, 0.58, 0.85, 0.90], 7.0, 1.2,
                UIButtonAction::InspectorFocus(Some(e)), ">>", 16.0, [0.55, 0.85, 1.1], TextAlign::Center, rect_fill(1.0, false),
            );
        }
    }
    world.inspector.dynamic_left = new_left;
}

fn rebuild_property_rows(world: &mut World) {
    let right_list = world.inspector.right_list;
    let right_title = world.inspector.right_title_text;
    let selected = world.inspector.selected_entity;
    let mut new_right = Vec::new();

    if let Some(sel) = selected.filter(|&e| world.entities.is_alive(e)) {
        if let Some(td) = world.ui_texts().dense_of(right_title) {
            let mut hdr = format!("{} #{}", world.names().display_name(sel), sel.index);
            if hdr.len() > 22 { hdr.truncate(22); }
            world.ui_texts_mut().text[td]  = hdr;
        }
        let comps = inspect_entity(world, sel);
        let mut flat: Vec<RightRow> = Vec::new();
        for c in comps {
            let collapsed = world.inspector.collapsed_components.contains(&(sel, c.component));
            flat.push(RightRow::CompHeader { component: c.component, name: c.name, collapsed });
            if !collapsed {
                for f in c.fields { flat.push(RightRow::Field(f)); }
            }
        }
        sync_scroll_content_height(world, right_list, flat.len());

        for (vis_i, item) in flat.iter().enumerate() {
            let y = -(vis_i as f32) * ROW_STEP;
            match item {
                RightRow::CompHeader { component, name, collapsed } => {
                    let prefix = if *collapsed { ">" } else { "v" };
                    let hb = spawn_ui_pill_btn(
                        world, right_list,
                        RectTransform {
                            anchor_min: Vec2::new(0.0, 1.0), anchor_max: Vec2::new(1.0, 1.0), pivot: Vec2::new(0.5, 1.0),
                            anchored_pos: Vec2::new(-4.0, y), size_delta: Vec2::new(-8.0, ROW_H), z_layer: 1.0, clips_children: false,
                        },
                        [srgb_to_linear(0.11), srgb_to_linear(0.15), srgb_to_linear(0.24), 0.95],
                        [0.08, 0.14, 0.24], [0.30, 0.44, 0.68, 0.90], 8.0, 1.5,
                        UIButtonAction::InspectorToggleComponent(sel, *component),
                        format!("[{prefix}] {}", name), 19.0, [0.55, 0.80, 1.05], TextAlign::Left, rect_inset(10.0, -20.0, 1.0),
                    );
                    new_right.push(hb);
                }
                RightRow::Field(f) => {
                    let row = spawn_ui_node(world, right_list, None, RectTransform {
                        anchor_min: Vec2::new(0.0, 1.0), anchor_max: Vec2::new(1.0, 1.0), pivot: Vec2::new(0.5, 1.0),
                        anchored_pos: Vec2::new(-4.0, y), size_delta: Vec2::new(-8.0, ROW_H), z_layer: 1.0, clips_children: false,
                    });
                    new_right.push(row);

                    spawn_ui_label(
                        world, row,
                        RectTransform {
                            anchor_min: Vec2::new(0.0, 0.0), anchor_max: Vec2::new(0.48, 1.0), pivot: Vec2::new(0.0, 0.5),
                            anchored_pos: Vec2::new(12.0, 0.0), size_delta: Vec2::new(-12.0, 0.0), z_layer: 1.0, clips_children: false,
                        },
                        f.name, 18.0, [0.80, 0.86, 0.95, 1.0], [0.32, 0.42, 0.58], TextAlign::Left,
                    );

                    let (col, em, bcol, val_em) = if f.editable {
                        ([srgb_to_linear(0.06), srgb_to_linear(0.11), srgb_to_linear(0.18), 0.96],
                         [0.06, 0.18, 0.30], [0.32, 0.62, 0.92, 0.95], [0.45, 0.85, 1.15])
                    } else {
                        ([srgb_to_linear(0.05), srgb_to_linear(0.06), srgb_to_linear(0.09), 0.88],
                         [0.02, 0.02, 0.03], [0.20, 0.22, 0.28, 0.70], [0.35, 0.38, 0.44])
                    };
                    let pill = spawn_ui_box(
                        world, row, None,
                        RectTransform {
                            anchor_min: Vec2::new(0.50, 0.0), anchor_max: Vec2::new(1.0, 1.0), pivot: Vec2::new(1.0, 0.5),
                            anchored_pos: Vec2::new(-4.0, 0.0), size_delta: Vec2::new(-8.0, -4.0), z_layer: 2.0, clips_children: false,
                        },
                        UIImage {
                            color: col, emissive: em, border_color: bcol,
                            metallic: 0.08, roughness: 0.78, corner_radius: 8.0, border_width: 1.5,
                        },
                    );
                    if f.editable {
                        world.insert_ui_button(pill, UIButton {
                            action: UIButtonAction::InspectorEditField(f.id.entity, f.id.component, f.id.field_idx),
                            image_entity: pill, base_color: col, base_emissive: em,
                        });
                    }
                    let vt = spawn_ui_label(
                        world, pill, rect_inset(-8.0, -16.0, 1.0),
                        f.value.format(), 18.0, UI_TEXT_WHITE, val_em, TextAlign::Right,
                    );
                    world.inspector.live_field_texts.push((f.id, vt, f.value));
                }
            }
        }
    } else if let Some(td) = world.ui_texts().dense_of(right_title) {
        world.ui_texts_mut().text[td]  = "NO SELECTION".into();
    }
    world.inspector.dynamic_right = new_right;
}

/// Rebuild dynamic Inspector rows + breadcrumb bar when hierarchy / collapse / focus / selection changes.
pub fn rebuild_inspector_ui(world: &mut World) {
    if world.inspector.canvas.is_null() || !world.entities.is_alive(world.inspector.canvas) {
        return;
    }

    for e in std::mem::take(&mut world.inspector.dynamic_breadcrumbs) { world.despawn_recursive(e); }
    for e in std::mem::take(&mut world.inspector.dynamic_left) { world.despawn_recursive(e); }
    for e in std::mem::take(&mut world.inspector.dynamic_right) { world.despawn_recursive(e); }
    world.inspector.live_field_texts.clear();

    if let Some(f) = world.inspector.focus_root {
        if !world.entities.is_alive(f) { world.inspector.focus_root = None; }
    }

    rebuild_breadcrumb_bar(world);
    rebuild_hierarchy_rows(world);
    rebuild_property_rows(world);

    world.inspector.dirty = false;
    world.inspector.last_entity_count = world.entities.alive_count;
    world.inspector.last_parenting_rev = world.parenting().revision;
}

/// Steady-state Inspector update: rebuilds only when dirty/hierarchy changed; otherwise refreshes
/// changed field value strings in place at ~15 Hz (zero String allocation for unchanged fields!).
pub fn inspector_tick_system(world: &mut World) {
    if world.inspector.canvas.is_null() || !world.entities.is_alive(world.inspector.canvas) {
        return;
    }
    let struct_changed = world.inspector.dirty
        || world.entities.alive_count != world.inspector.last_entity_count
        || world.parenting().revision != world.inspector.last_parenting_rev;
    if struct_changed {
        rebuild_inspector_ui(world);
        return;
    }
    world.inspector.refresh_tick = world.inspector.refresh_tick.wrapping_add(1);
    if world.inspector.refresh_tick & 7 == 0 {
        let len = world.inspector.live_field_texts.len();
        for i in 0..len {
            let (fid, txt_e, prev_val) = world.inspector.live_field_texts[i];
            if let Some(val) = read_field_value(world, fid) {
                let changed = match (prev_val, val) {
                    (FieldValue::Float(a), FieldValue::Float(b)) => (a - b).abs() > 1e-4,
                    (FieldValue::Int(a), FieldValue::Int(b)) => a != b,
                    _ => true,
                };
                if changed {
                    world.inspector.live_field_texts[i].2 = val;
                    if let Some(td) = world.ui_texts().dense_of(txt_e) {
                        use std::fmt::Write;
                        let s = &mut world.ui_texts_mut().text[td];
                        s.clear();
                        match val {
                            FieldValue::Float(v) => { let _ = write!(s, "{v:.2}"); }
                            FieldValue::Int(v) => { let _ = write!(s, "{v}"); }
                        }
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ecs::{Button, CharacterController, Spinner};
    use crate::inspector::{apply_field_edit, field_edit_queue, try_apply_field_edit, FieldEdit, KeyboardRequestMailbox};

    #[test]
    fn name_store_and_display_name() {
        let mut w = World::default();
        let e = w.spawn();
        assert_eq!(w.names().display_name(e), format!("Entity #{}", e.index));
        w.insert_name(e, "Player");
        assert_eq!(w.names().display_name(e), "Player");
        w.insert_name(e, "Hero");
        assert_eq!(w.names().display_name(e), "Hero");
        assert!(w.names_mut().remove(e));
        assert!(!w.names_mut().remove(e));
    }

    #[test]
    fn generic_reflection_reads_and_edits_builtin_stores() {
        let mut w = World::default();
        let e = w.spawn();
        w.insert_transform(e, Transform::default());
        w.insert_spinner(e, Spinner { axis: Vec3A::Y, speed: 1.5 });
        w.insert_button(e, Button::default());
        w.insert_controller(e, CharacterController::default());

        let comps = inspect_entity(&w, e);
        assert!(comps.len() >= 4);
        assert!(comps.iter().any(|c| c.name == "Transform" && c.fields.len() == 9));
        assert!(comps.iter().any(|c| c.name == "Spinner" && c.fields.len() == 4));

        // Edit Transform pos.x and rot.y via ComponentId
        let tid = w.builtins.transform;
        assert!(apply_field_edit(&mut w, FieldId { entity: e, component: tid, field_idx: 0 }, FieldValue::Float(4.5)));
        assert_eq!(read_field_value(&w, FieldId { entity: e, component: tid, field_idx: 0 }), Some(FieldValue::Float(4.5)));

        // Non-finite rejected with InvalidValue
        let err = try_apply_field_edit(&mut w, FieldId { entity: e, component: tid, field_idx: 0 }, FieldValue::Float(f32::NAN));
        assert!(matches!(err, Err(crate::error::EcsError::InvalidValue { .. })));

        // Dead entity rejected with DeadEntity
        w.despawn(e);
        let dead_err = try_apply_field_edit(&mut w, FieldId { entity: e, component: tid, field_idx: 0 }, FieldValue::Float(1.0));
        assert!(matches!(dead_err, Err(crate::error::EcsError::DeadEntity(_))));
    }

    #[test]
    fn keyboard_mailbox_and_field_edit_queue() {
        let mb = KeyboardRequestMailbox::new();
        assert!(mb.take_pending().is_none());
        let req = KeyboardEditRequest {
            seq: 1,
            entity_idx: 3,
            entity_gen: 0,
            component: 0,
            field_idx: 2,
            is_int: false,
            label: "Cube · Transform.pos.z".into(),
            current_text: "0.00".into(),
        };
        mb.publish(req.clone());
        assert_eq!(mb.take_pending(), Some(req));
        assert!(mb.take_pending().is_none());

        let (prod, cons) = field_edit_queue();
        let edit = FieldEdit {
            id: FieldId { entity: Entity { index: 1, generation: 0 }, component: ComponentId(0), field_idx: 0 },
            value: FieldValue::Float(2.5),
        };
        assert!(prod.push(edit));
        let mut out = Vec::new();
        cons.drain(&mut out);
        assert_eq!(out.len(), 1);
        assert_eq!(out[0].value, FieldValue::Float(2.5));
    }

    #[test]
    fn spawn_inspector_canvas_and_tick() {
        let mut w = World::default();
        let root = w.spawn();
        w.insert_name(root, "Root");
        w.insert_transform(root, Transform::default());
        let child = w.spawn();
        w.insert_name(child, "Child");
        w.insert_transform(child, Transform::default());
        let _ = w.set_parent(child, root);

        let canvas = spawn_inspector_canvas(&mut w, root);
        assert!(w.entities.is_alive(canvas));
        w.inspector.dirty = true;
        inspector_tick_system(&mut w);
        assert!(!w.inspector.dirty);
        w.inspector.focus_root = Some(root);
        assert!(!build_visible_hierarchy(&w).is_empty());

        let tid = w.builtins.transform;
        request_field_keyboard_edit(&mut w, FieldId { entity: root, component: tid, field_idx: 0 });
        assert!(w.inspector.pending_keyboard_request.is_some());
    }
}
