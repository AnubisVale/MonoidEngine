//! Dynamic Inspector rebuild: breadcrumb bar, hierarchy rows, and reflected property rows.

use super::canvas::*;
use super::*;

pub(super) enum RightRow {
    CompHeader {
        component: ComponentId,
        name: &'static str,
        collapsed: bool,
    },
    Field(FieldDescriptor),
}

pub(super) fn sync_scroll_content_height(
    world: &mut World,
    scroll_entity: Entity,
    row_count: usize,
) {
    if let Some(sd) = world.ui_scroll_views().dense_of(scroll_entity) {
        world.ui_scroll_views_mut().content_height[sd] = row_count as f32 * ROW_STEP;
        let max_s = world.ui_scroll_views().max_scroll_at(sd);
        world.ui_scroll_views_mut().scroll_y[sd] =
            world.ui_scroll_views().scroll_y[sd].clamp(0.0, max_s);
    }
}

pub(super) fn rebuild_breadcrumb_bar(world: &mut World) {
    let bc_bar = world.inspector.breadcrumb_bar;
    let mut new_bc = Vec::new();
    if !bc_bar.is_null() && world.entities.is_alive(bc_bar) {
        let chain = focus_breadcrumb_chain(world);
        let mut cursor_x = 0.0f32;

        if !chain.is_empty() {
            let out_w = 56.0f32;
            let col = [
                srgb_to_linear(0.18),
                srgb_to_linear(0.24),
                srgb_to_linear(0.36),
                0.96,
            ];
            let ob = spawn_ui_pill_btn(
                world,
                bc_bar,
                RectTransform {
                    anchor_min: Vec2::new(0.0, 0.0),
                    anchor_max: Vec2::new(0.0, 1.0),
                    pivot: Vec2::new(0.0, 0.5),
                    anchored_pos: Vec2::new(cursor_x, 0.0),
                    size_delta: Vec2::new(out_w, 0.0),
                    z_layer: 1.0,
                    clips_children: false,
                },
                col,
                [0.14, 0.28, 0.48],
                [0.40, 0.65, 0.92, 0.95],
                6.0,
                1.2,
                UIButtonAction::InspectorFocusOut,
                "< Out",
                16.0,
                [0.55, 0.85, 1.1],
                TextAlign::Center,
                rect_fill(1.0, false),
            );
            new_bc.push(ob);
            cursor_x += out_w + 6.0;
        }

        let mut crumbs: Vec<(Option<Entity>, String)> = vec![(None, "Root".into())];
        let start = chain.len().saturating_sub(2);
        for &anc in &chain[start..] {
            let mut n = world.names().display_name(anc);
            if n.len() > 10 {
                n.truncate(10);
            }
            crumbs.push((Some(anc), format!("> {n}")));
        }

        for (idx, (target, text)) in crumbs.into_iter().enumerate() {
            let is_active = target == world.inspector.focus_root;
            let pill_w = (text.len() as f32 * 9.5 + 18.0).clamp(52.0, 130.0);
            let (col, em, bcol, lbl_em) = if is_active {
                (
                    [
                        srgb_to_linear(0.14),
                        srgb_to_linear(0.30),
                        srgb_to_linear(0.45),
                        0.96,
                    ],
                    [0.16, 0.44, 0.72],
                    [0.45, 0.80, 1.0, 1.0],
                    [0.60, 0.90, 1.15],
                )
            } else {
                (
                    [
                        srgb_to_linear(0.07),
                        srgb_to_linear(0.10),
                        srgb_to_linear(0.16),
                        0.92,
                    ],
                    [0.04, 0.08, 0.14],
                    [0.24, 0.34, 0.48, 0.85],
                    [0.35, 0.50, 0.70],
                )
            };
            let pb = spawn_ui_pill_btn(
                world,
                bc_bar,
                RectTransform {
                    anchor_min: Vec2::new(0.0, 0.0),
                    anchor_max: Vec2::new(0.0, 1.0),
                    pivot: Vec2::new(0.0, 0.5),
                    anchored_pos: Vec2::new(cursor_x, 0.0),
                    size_delta: Vec2::new(pill_w, 0.0),
                    z_layer: 1.0,
                    clips_children: false,
                },
                col,
                em,
                bcol,
                6.0,
                if is_active { 1.5 } else { 1.0 },
                UIButtonAction::InspectorFocus(target),
                text,
                16.0,
                lbl_em,
                TextAlign::Center,
                rect_fill(1.0, false),
            );
            new_bc.push(pb);
            cursor_x += pill_w + 5.0;
            if idx >= 2 {
                break;
            }
        }
    }
    world.inspector.dynamic_breadcrumbs = new_bc;
}

pub(super) fn rebuild_hierarchy_rows(world: &mut World) {
    let rows = build_visible_hierarchy(world);
    let left_list = world.inspector.left_list;
    let selected = world.inspector.selected_entity;
    let mut new_left = Vec::with_capacity(rows.len());

    sync_scroll_content_height(world, left_list, rows.len());

    for (vis_i, &(e, depth, has_kids)) in rows.iter().enumerate() {
        let y = -(vis_i as f32) * ROW_STEP;
        let indent = (depth as f32 * 16.0).min(96.0);
        let is_sel = selected == Some(e);

        let row = spawn_ui_node(
            world,
            left_list,
            None,
            RectTransform {
                anchor_min: Vec2::new(0.0, 1.0),
                anchor_max: Vec2::new(1.0, 1.0),
                pivot: Vec2::new(0.5, 1.0),
                anchored_pos: Vec2::new(-4.0, y),
                size_delta: Vec2::new(-8.0, ROW_H),
                z_layer: 1.0,
                clips_children: false,
            },
        );
        new_left.push(row);

        let mut text_x = indent;
        if has_kids {
            let is_col = world.inspector.collapsed.contains(&e);
            spawn_ui_pill_btn(
                world,
                row,
                RectTransform {
                    anchor_min: Vec2::new(0.0, 0.0),
                    anchor_max: Vec2::new(0.0, 1.0),
                    pivot: Vec2::new(0.0, 0.5),
                    anchored_pos: Vec2::new(text_x, 0.0),
                    size_delta: Vec2::new(30.0, 0.0),
                    z_layer: 1.0,
                    clips_children: false,
                },
                [
                    srgb_to_linear(0.10),
                    srgb_to_linear(0.14),
                    srgb_to_linear(0.22),
                    0.94,
                ],
                [0.08, 0.14, 0.24],
                [0.30, 0.42, 0.62, 0.90],
                7.0,
                1.5,
                UIButtonAction::InspectorToggleCollapse(e),
                if is_col { ">" } else { "v" },
                18.0,
                [0.55, 0.85, 1.1],
                TextAlign::Center,
                rect_fill(1.0, false),
            );
            text_x += 34.0;
        }

        let right_pad = if has_kids { 38.0 } else { 0.0 };
        let (col, em, bcol, lbl_em) = if is_sel {
            (
                [
                    srgb_to_linear(0.14),
                    srgb_to_linear(0.32),
                    srgb_to_linear(0.46),
                    0.96,
                ],
                [0.18, 0.52, 0.82],
                [0.45, 0.85, 1.0, 1.0],
                [0.70, 0.95, 1.20],
            )
        } else {
            (
                [
                    srgb_to_linear(0.07),
                    srgb_to_linear(0.09),
                    srgb_to_linear(0.14),
                    0.90,
                ],
                [0.03, 0.05, 0.08],
                [0.22, 0.28, 0.38, 0.80],
                [0.35, 0.45, 0.62],
            )
        };
        let mut label = world.names().display_name(e);
        if label.len() > 15 {
            label.truncate(15);
        }
        spawn_ui_pill_btn(
            world,
            row,
            RectTransform {
                anchor_min: Vec2::new(0.0, 0.0),
                anchor_max: Vec2::new(1.0, 1.0),
                pivot: Vec2::new(0.0, 0.5),
                anchored_pos: Vec2::new(text_x, 0.0),
                size_delta: Vec2::new(-(text_x + right_pad), 0.0),
                z_layer: 1.0,
                clips_children: false,
            },
            col,
            em,
            bcol,
            8.0,
            if is_sel { 2.0 } else { 1.0 },
            UIButtonAction::InspectorSelect(e),
            label,
            18.0,
            lbl_em,
            TextAlign::Left,
            rect_inset(6.0, -12.0, 1.0),
        );

        if has_kids {
            spawn_ui_pill_btn(
                world,
                row,
                RectTransform {
                    anchor_min: Vec2::new(1.0, 0.0),
                    anchor_max: Vec2::new(1.0, 1.0),
                    pivot: Vec2::new(1.0, 0.5),
                    anchored_pos: Vec2::ZERO,
                    size_delta: Vec2::new(34.0, 0.0),
                    z_layer: 1.0,
                    clips_children: false,
                },
                [
                    srgb_to_linear(0.11),
                    srgb_to_linear(0.20),
                    srgb_to_linear(0.32),
                    0.95,
                ],
                [0.10, 0.24, 0.44],
                [0.35, 0.58, 0.85, 0.90],
                7.0,
                1.2,
                UIButtonAction::InspectorFocus(Some(e)),
                ">>",
                16.0,
                [0.55, 0.85, 1.1],
                TextAlign::Center,
                rect_fill(1.0, false),
            );
        }
    }
    world.inspector.dynamic_left = new_left;
}

pub(super) fn rebuild_property_rows(world: &mut World) {
    let right_list = world.inspector.right_list;
    let right_title = world.inspector.right_title_text;
    let selected = world.inspector.selected_entity;
    let mut new_right = Vec::new();

    if let Some(sel) = selected.filter(|&e| world.entities.is_alive(e)) {
        if let Some(td) = world.ui_texts().dense_of(right_title) {
            let mut hdr = format!("{} #{}", world.names().display_name(sel), sel.index);
            if hdr.len() > 22 {
                hdr.truncate(22);
            }
            world.ui_texts_mut().text[td] = hdr;
        }
        let comps = inspect_entity(world, sel);
        let mut flat: Vec<RightRow> = Vec::new();
        for c in comps {
            let collapsed = world
                .inspector
                .collapsed_components
                .contains(&(sel, c.component));
            flat.push(RightRow::CompHeader {
                component: c.component,
                name: c.name,
                collapsed,
            });
            if !collapsed {
                for f in c.fields {
                    flat.push(RightRow::Field(f));
                }
            }
        }
        sync_scroll_content_height(world, right_list, flat.len());

        for (vis_i, item) in flat.iter().enumerate() {
            let y = -(vis_i as f32) * ROW_STEP;
            match item {
                RightRow::CompHeader {
                    component,
                    name,
                    collapsed,
                } => {
                    let prefix = if *collapsed { ">" } else { "v" };
                    let hb = spawn_ui_pill_btn(
                        world,
                        right_list,
                        RectTransform {
                            anchor_min: Vec2::new(0.0, 1.0),
                            anchor_max: Vec2::new(1.0, 1.0),
                            pivot: Vec2::new(0.5, 1.0),
                            anchored_pos: Vec2::new(-4.0, y),
                            size_delta: Vec2::new(-8.0, ROW_H),
                            z_layer: 1.0,
                            clips_children: false,
                        },
                        [
                            srgb_to_linear(0.11),
                            srgb_to_linear(0.15),
                            srgb_to_linear(0.24),
                            0.95,
                        ],
                        [0.08, 0.14, 0.24],
                        [0.30, 0.44, 0.68, 0.90],
                        8.0,
                        1.5,
                        UIButtonAction::InspectorToggleComponent(sel, *component),
                        format!("[{prefix}] {}", name),
                        19.0,
                        [0.55, 0.80, 1.05],
                        TextAlign::Left,
                        rect_inset(10.0, -20.0, 1.0),
                    );
                    new_right.push(hb);
                }
                RightRow::Field(f) => {
                    let row = spawn_ui_node(
                        world,
                        right_list,
                        None,
                        RectTransform {
                            anchor_min: Vec2::new(0.0, 1.0),
                            anchor_max: Vec2::new(1.0, 1.0),
                            pivot: Vec2::new(0.5, 1.0),
                            anchored_pos: Vec2::new(-4.0, y),
                            size_delta: Vec2::new(-8.0, ROW_H),
                            z_layer: 1.0,
                            clips_children: false,
                        },
                    );
                    new_right.push(row);

                    spawn_ui_label(
                        world,
                        row,
                        RectTransform {
                            anchor_min: Vec2::new(0.0, 0.0),
                            anchor_max: Vec2::new(0.48, 1.0),
                            pivot: Vec2::new(0.0, 0.5),
                            anchored_pos: Vec2::new(12.0, 0.0),
                            size_delta: Vec2::new(-12.0, 0.0),
                            z_layer: 1.0,
                            clips_children: false,
                        },
                        f.name,
                        18.0,
                        [0.80, 0.86, 0.95, 1.0],
                        [0.32, 0.42, 0.58],
                        TextAlign::Left,
                    );

                    let (col, em, bcol, val_em) = if f.editable {
                        (
                            [
                                srgb_to_linear(0.06),
                                srgb_to_linear(0.11),
                                srgb_to_linear(0.18),
                                0.96,
                            ],
                            [0.06, 0.18, 0.30],
                            [0.32, 0.62, 0.92, 0.95],
                            [0.45, 0.85, 1.15],
                        )
                    } else {
                        (
                            [
                                srgb_to_linear(0.05),
                                srgb_to_linear(0.06),
                                srgb_to_linear(0.09),
                                0.88,
                            ],
                            [0.02, 0.02, 0.03],
                            [0.20, 0.22, 0.28, 0.70],
                            [0.35, 0.38, 0.44],
                        )
                    };
                    let pill = spawn_ui_box(
                        world,
                        row,
                        None,
                        RectTransform {
                            anchor_min: Vec2::new(0.50, 0.0),
                            anchor_max: Vec2::new(1.0, 1.0),
                            pivot: Vec2::new(1.0, 0.5),
                            anchored_pos: Vec2::new(-4.0, 0.0),
                            size_delta: Vec2::new(-8.0, -4.0),
                            z_layer: 2.0,
                            clips_children: false,
                        },
                        UIImage {
                            color: col,
                            emissive: em,
                            border_color: bcol,
                            metallic: 0.08,
                            roughness: 0.78,
                            corner_radius: 8.0,
                            border_width: 1.5,
                        },
                    );
                    if f.editable {
                        world.insert_ui_button(
                            pill,
                            UIButton {
                                action: UIButtonAction::InspectorEditField(
                                    f.id.entity,
                                    f.id.component,
                                    f.id.field_idx,
                                ),
                                image_entity: pill,
                                base_color: col,
                                base_emissive: em,
                            },
                        );
                    }
                    let vt = spawn_ui_label(
                        world,
                        pill,
                        rect_inset(-8.0, -16.0, 1.0),
                        f.value.format(),
                        18.0,
                        UI_TEXT_WHITE,
                        val_em,
                        TextAlign::Right,
                    );
                    world.inspector.live_field_texts.push((f.id, vt, f.value));
                }
            }
        }
    } else if let Some(td) = world.ui_texts().dense_of(right_title) {
        world.ui_texts_mut().text[td] = "NO SELECTION".into();
    }
    world.inspector.dynamic_right = new_right;
}
