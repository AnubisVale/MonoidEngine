//! Two-pane PBR Inspector canvas construction and composable world-space UI widget builders.

use super::*;

// ------------------------------------------------------------------ Two-Pane PBR Inspector Canvas

pub(super) const ROW_H: f32 = 36.0;
pub(super) const ROW_STEP: f32 = 41.0;

// =========================================================================
// Composable World-Space UI Widget Builders (matte PBR >= 0.78 roughness)
// =========================================================================

pub(super) const UI_TEXT_WHITE: [f32; 4] = [0.95, 0.98, 1.0, 1.0];
pub(super) const UI_TEXT_SOFT: [f32; 4] = [0.92, 0.96, 1.0, 1.0];

pub(super) fn rect_fill(z_layer: f32, clips_children: bool) -> RectTransform {
    RectTransform {
        anchor_min: Vec2::ZERO,
        anchor_max: Vec2::ONE,
        pivot: Vec2::splat(0.5),
        anchored_pos: Vec2::ZERO,
        size_delta: Vec2::ZERO,
        z_layer,
        clips_children,
    }
}

pub(super) fn rect_inset(x_off: f32, x_pad: f32, z_layer: f32) -> RectTransform {
    RectTransform {
        anchor_min: Vec2::ZERO,
        anchor_max: Vec2::ONE,
        pivot: Vec2::splat(0.5),
        anchored_pos: Vec2::new(x_off, 0.0),
        size_delta: Vec2::new(x_pad, 0.0),
        z_layer,
        clips_children: false,
    }
}

pub(super) fn spawn_ui_node(
    world: &mut World,
    parent: Entity,
    name: Option<&str>,
    rect: RectTransform,
) -> Entity {
    let e = world.spawn();
    if let Some(n) = name {
        world.insert_name(e, n);
    }
    world.insert_transform(e, Transform::default());
    world.insert_rect(e, rect);
    world.set_parent(e, parent).unwrap();
    e
}

pub(super) fn spawn_ui_box(
    world: &mut World,
    parent: Entity,
    name: Option<&str>,
    rect: RectTransform,
    img: UIImage,
) -> Entity {
    let e = spawn_ui_node(world, parent, name, rect);
    world.insert_ui_image(e, img);
    e
}

#[allow(clippy::too_many_arguments)]
pub(super) fn spawn_ui_label(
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
    world.insert_ui_text(
        e,
        UIText {
            text: text.into(),
            font_size,
            color,
            emissive,
            metallic: 0.05,
            roughness: 0.78,
            align,
        },
    );
    e
}

#[allow(clippy::too_many_arguments)]
pub(super) fn spawn_ui_pill_btn(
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
    let b = spawn_ui_box(
        world,
        parent,
        None,
        rect,
        UIImage {
            color,
            emissive,
            border_color,
            metallic: 0.08,
            roughness: 0.78,
            corner_radius,
            border_width,
        },
    );
    world.insert_ui_button(
        b,
        UIButton {
            action,
            image_entity: b,
            base_color: color,
            base_emissive: emissive,
        },
    );
    spawn_ui_label(
        world,
        b,
        label_rect,
        label,
        font_size,
        UI_TEXT_WHITE,
        label_emissive,
        align,
    );
    b
}

pub(super) fn spawn_scroll_btn(
    world: &mut World,
    parent: Entity,
    label: &str,
    anchored_pos: Vec2,
    action: UIButtonAction,
) {
    let col = [
        srgb_to_linear(0.10),
        srgb_to_linear(0.15),
        srgb_to_linear(0.24),
        0.94,
    ];
    let em = [0.08, 0.14, 0.24];
    spawn_ui_pill_btn(
        world,
        parent,
        RectTransform {
            anchor_min: Vec2::new(1.0, 1.0),
            anchor_max: Vec2::new(1.0, 1.0),
            pivot: Vec2::new(1.0, 1.0),
            anchored_pos,
            size_delta: Vec2::new(30.0, 30.0),
            z_layer: 1.0,
            clips_children: false,
        },
        col,
        em,
        [0.32, 0.45, 0.65, 0.90],
        7.0,
        1.5,
        action,
        label,
        19.0,
        [0.60, 0.80, 1.05],
        TextAlign::Center,
        rect_fill(1.0, false),
    );
}

pub(super) fn matte_pane_style() -> UIImage {
    UIImage {
        color: [0.016, 0.022, 0.034, 0.92],
        emissive: [0.004, 0.007, 0.012],
        border_color: [0.20, 0.28, 0.40, 0.90],
        metallic: 0.08,
        roughness: 0.78,
        corner_radius: 16.0,
        border_width: 2.0,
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
    world.insert_transform(
        canvas,
        Transform {
            pos: Vec3A::new(2.65, 0.35, 0.65),
            rot: Quat::from_rotation_y(-0.42),
            scale: Vec3A::ONE,
        },
    );
    world.insert_canvas(
        canvas,
        Canvas {
            width_px: canvas_w,
            height_px: canvas_h,
            pixels_per_unit: ppu,
        },
    );

    // Frosted dark anodized matte PBR backing panel (roughness 0.78 -> zero SSR smear)
    let panel = spawn_ui_box(
        world,
        canvas,
        Some("Inspector Panel"),
        rect_fill(0.0, true),
        UIImage {
            color: [0.025, 0.032, 0.048, 0.92],
            emissive: [0.008, 0.012, 0.022],
            border_color: [0.28, 0.38, 0.54, 0.95],
            metallic: 0.08,
            roughness: 0.78,
            corner_radius: 24.0,
            border_width: 3.0,
        },
    );

    // ---- Top Draggable Title Bar (UIDraggable -> moves Inspector Canvas in 3D space) ----
    let title_bar = spawn_ui_box(
        world,
        panel,
        Some("Inspector Title Bar"),
        RectTransform {
            anchor_min: Vec2::new(0.0, 1.0),
            anchor_max: Vec2::new(1.0, 1.0),
            pivot: Vec2::new(0.5, 1.0),
            anchored_pos: Vec2::new(0.0, -10.0),
            size_delta: Vec2::new(-32.0, 38.0),
            z_layer: 1.0,
            clips_children: false,
        },
        UIImage {
            color: [0.035, 0.052, 0.082, 0.96],
            emissive: [0.015, 0.028, 0.048],
            border_color: [0.30, 0.45, 0.68, 0.90],
            metallic: 0.08,
            roughness: 0.78,
            corner_radius: 12.0,
            border_width: 1.5,
        },
    );
    world.insert_ui_draggable(
        title_bar,
        crate::ui::UIDraggable {
            target: canvas,
            enabled: true,
            face_camera: false,
            damping: 0.0,
        },
    );
    // Subtle tactile grip pill centered near top of title bar
    spawn_ui_box(
        world,
        title_bar,
        None,
        RectTransform {
            anchor_min: Vec2::new(0.5, 1.0),
            anchor_max: Vec2::new(0.5, 1.0),
            pivot: Vec2::new(0.5, 1.0),
            anchored_pos: Vec2::new(0.0, -4.0),
            size_delta: Vec2::new(56.0, 4.0),
            z_layer: 1.0,
            clips_children: false,
        },
        UIImage {
            color: [0.35, 0.50, 0.72, 0.85],
            emissive: [0.18, 0.34, 0.56],
            border_color: [0.0; 4],
            metallic: 0.08,
            roughness: 0.78,
            corner_radius: 2.0,
            border_width: 0.0,
        },
    );
    spawn_ui_label(
        world,
        title_bar,
        rect_inset(14.0, -28.0, 1.0),
        ":::  SCENE INSPECTOR  (DRAG TO MOVE)",
        19.0,
        [0.85, 0.92, 1.0, 1.0],
        [0.38, 0.58, 0.85],
        TextAlign::Center,
    );

    // ---- Left Pane: Hierarchy + Breadcrumb Focus Navigation + UIScrollView ----
    let left_pane = spawn_ui_box(
        world,
        panel,
        Some("Hierarchy Pane"),
        RectTransform {
            anchor_min: Vec2::new(0.0, 0.0),
            anchor_max: Vec2::new(0.44, 1.0),
            pivot: Vec2::new(0.0, 0.0),
            anchored_pos: Vec2::new(16.0, 16.0),
            size_delta: Vec2::new(-22.0, -72.0),
            z_layer: 1.0,
            clips_children: true,
        },
        matte_pane_style(),
    );
    spawn_ui_label(
        world,
        left_pane,
        RectTransform {
            anchor_min: Vec2::new(0.0, 1.0),
            anchor_max: Vec2::new(1.0, 1.0),
            pivot: Vec2::new(0.0, 1.0),
            anchored_pos: Vec2::new(12.0, -10.0),
            size_delta: Vec2::new(-96.0, 32.0),
            z_layer: 1.0,
            clips_children: false,
        },
        "HIERARCHY",
        22.0,
        [0.90, 0.95, 1.0, 1.0],
        [0.55, 0.78, 1.05],
        TextAlign::Left,
    );
    spawn_scroll_btn(
        world,
        left_pane,
        "^",
        Vec2::new(-48.0, -10.0),
        UIButtonAction::InspectorScrollLeft(-1),
    );
    spawn_scroll_btn(
        world,
        left_pane,
        "v",
        Vec2::new(-12.0, -10.0),
        UIButtonAction::InspectorScrollLeft(1),
    );

    let breadcrumb_bar = spawn_ui_node(
        world,
        left_pane,
        Some("Breadcrumb Bar"),
        RectTransform {
            anchor_min: Vec2::new(0.0, 1.0),
            anchor_max: Vec2::new(1.0, 1.0),
            pivot: Vec2::new(0.5, 1.0),
            anchored_pos: Vec2::new(0.0, -46.0),
            size_delta: Vec2::new(-16.0, 30.0),
            z_layer: 1.0,
            clips_children: true,
        },
    );
    let left_list = spawn_ui_node(
        world,
        left_pane,
        Some("Hierarchy ScrollView"),
        RectTransform {
            anchor_min: Vec2::new(0.0, 0.0),
            anchor_max: Vec2::new(1.0, 1.0),
            pivot: Vec2::new(0.5, 0.0),
            anchored_pos: Vec2::new(0.0, 10.0),
            size_delta: Vec2::new(-16.0, -92.0),
            z_layer: 1.0,
            clips_children: true,
        },
    );
    world.insert_ui_scroll_view(
        left_list,
        crate::ui::UIScrollView {
            viewport_height: 640.0,
            ..Default::default()
        },
    );

    // ---- Right Pane: Selected Entity Properties + UIScrollView ----
    let right_pane = spawn_ui_box(
        world,
        panel,
        Some("Properties Pane"),
        RectTransform {
            anchor_min: Vec2::new(0.44, 0.0),
            anchor_max: Vec2::new(1.0, 1.0),
            pivot: Vec2::new(0.0, 0.0),
            anchored_pos: Vec2::new(8.0, 16.0),
            size_delta: Vec2::new(-24.0, -72.0),
            z_layer: 1.0,
            clips_children: true,
        },
        matte_pane_style(),
    );
    let rh = spawn_ui_label(
        world,
        right_pane,
        RectTransform {
            anchor_min: Vec2::new(0.0, 1.0),
            anchor_max: Vec2::new(1.0, 1.0),
            pivot: Vec2::new(0.0, 1.0),
            anchored_pos: Vec2::new(12.0, -10.0),
            size_delta: Vec2::new(-96.0, 32.0),
            z_layer: 1.0,
            clips_children: false,
        },
        "INSPECTOR",
        22.0,
        UI_TEXT_SOFT,
        [0.65, 0.85, 1.10],
        TextAlign::Left,
    );
    spawn_scroll_btn(
        world,
        right_pane,
        "^",
        Vec2::new(-48.0, -10.0),
        UIButtonAction::InspectorScrollRight(-1),
    );
    spawn_scroll_btn(
        world,
        right_pane,
        "v",
        Vec2::new(-12.0, -10.0),
        UIButtonAction::InspectorScrollRight(1),
    );

    let right_list = spawn_ui_node(
        world,
        right_pane,
        Some("Properties ScrollView"),
        RectTransform {
            anchor_min: Vec2::new(0.0, 0.0),
            anchor_max: Vec2::new(1.0, 1.0),
            pivot: Vec2::new(0.5, 0.0),
            anchored_pos: Vec2::new(0.0, 10.0),
            size_delta: Vec2::new(-16.0, -60.0),
            z_layer: 1.0,
            clips_children: true,
        },
    );
    world.insert_ui_scroll_view(
        right_list,
        crate::ui::UIScrollView {
            viewport_height: 670.0,
            ..Default::default()
        },
    );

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
