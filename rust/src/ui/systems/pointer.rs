//! UI pointer interaction: taps, drags, slider adjustment, button actions, and scroll inertia.

use super::*;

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
    let min = world.ui_sliders().min[sd];
    let max = world.ui_sliders().max[sd];
    let val = world.ui_sliders().value[sd].clamp(min, max);
    let param = world.ui_sliders().target_param[sd];
    let fill_e = world.ui_sliders().fill_entity[sd];
    let knob_e = world.ui_sliders().knob_entity[sd];
    let text_e = world.ui_sliders().value_text_entity[sd];
    let t = if (max - min).abs() > 1e-6 {
        ((val - min) / (max - min)).clamp(0.0, 1.0)
    } else {
        0.0
    };

    if let Some(fd) = world.rects().dense_of(fill_e) {
        world.rects_mut().anchor_max[fd].x = t;
    }
    if let Some(kd) = world.rects().dense_of(knob_e) {
        world.rects_mut().anchor_min[kd].x = t;
        world.rects_mut().anchor_max[kd].x = t;
    }
    if let Some(td) = world.ui_texts().dense_of(text_e) {
        world.ui_texts_mut().text[td] = format_param_value(param, val);
    }
}

/// Sync every UISlider in the world from its target ECS component.
pub fn sync_all_sliders_from_material(world: &mut World) {
    let n = world.ui_sliders().len();
    for sd in 0..n {
        let param = world.ui_sliders().target_param[sd];
        let v = get_editor_param(world, param);
        let lo = world.ui_sliders().min[sd];
        let hi = world.ui_sliders().max[sd];
        world.ui_sliders_mut().value[sd] = v.clamp(lo, hi);
        sync_slider_visuals(world, sd);
    }
}

pub(super) fn canvas_ray_hit(world: &World, canvas_e: Entity, ray: Ray) -> Option<(Vec2, f32)> {
    let cd = world.canvases().dense_of(canvas_e)?;
    let td = world.transforms().dense_of(canvas_e)?;
    let inv = world.transforms().world_mat[td].inverse();
    let sz = [
        world.canvases().width_px[cd],
        world.canvases().height_px[cd],
    ];
    let ppu = world.canvases().pixels_per_unit[cd];
    ray_to_canvas_px(ray, inv, sz, ppu)
}

pub(super) fn intersect_ray_plane(ray: Ray, plane_pt: Vec3, plane_n: Vec3) -> Option<Vec3> {
    let denom = ray.1.dot(plane_n);
    if denom.abs() < 1e-5 {
        return None;
    }
    let t = (plane_pt - ray.0).dot(plane_n) / denom;
    if !(0.0..=200.0).contains(&t) {
        return None;
    }
    Some(ray.0 + ray.1 * t)
}

pub(super) fn update_slider_from_ray(world: &mut World, slider_e: Entity, ray: Ray) {
    let sd = match world.ui_sliders().dense_of(slider_e) {
        Some(d) => d,
        None => return,
    };
    let rd = match world.rects().dense_of(slider_e) {
        Some(d) => d,
        None => return,
    };
    let canvas_e = world.rects().canvas_entity[rd];
    let rect = world.rects().local_rect[rd];
    if let Some((px, _)) = canvas_ray_hit(world, canvas_e, ray) {
        let w = (rect[2] - rect[0]).max(1.0);
        let t = ((px.x - rect[0]) / w).clamp(0.0, 1.0);
        let min = world.ui_sliders().min[sd];
        let max = world.ui_sliders().max[sd];
        let val = min + t * (max - min);
        world.ui_sliders_mut().value[sd] = val;
        let param = world.ui_sliders().target_param[sd];
        set_editor_param(world, param, val);
        sync_slider_visuals(world, sd);
    }
}

pub(super) fn apply_button_visual(world: &mut World, bd: usize, pressed: bool) {
    world.ui_buttons_mut().pressed[bd] = pressed as u8;
    let img_e = world.ui_buttons().image_entity[bd];
    let base_col = world.ui_buttons().base_color[bd];
    let base_em = world.ui_buttons().base_emissive[bd];
    if let Some(id) = world.ui_images().dense_of(img_e) {
        if pressed {
            world.ui_images_mut().color[id] = [
                (base_col[0] + 0.14).min(1.0),
                (base_col[1] + 0.18).min(1.0),
                (base_col[2] + 0.24).min(1.0),
                base_col[3],
            ];
            world.ui_images_mut().emissive[id] =
                [base_em[0] + 0.35, base_em[1] + 0.55, base_em[2] + 0.85];
        } else {
            world.ui_images_mut().color[id] = base_col;
            world.ui_images_mut().emissive[id] = base_em;
        }
    }
}

pub(super) fn scroll_inspector_pane(world: &mut World, pane_e: Entity, delta_px: f32) {
    if let Some(sd) = world.ui_scroll_views().dense_of(pane_e) {
        let max_s = world.ui_scroll_views().max_scroll_at(sd);
        world.ui_scroll_views_mut().scroll_y[sd] =
            (world.ui_scroll_views().scroll_y[sd] + delta_px).clamp(0.0, max_s);
        world.ui_scroll_views_mut().velocity_y[sd] = 0.0;
    }
}

pub(super) fn execute_button_action(world: &mut World, action: UIButtonAction) {
    match action {
        UIButtonAction::PresetChrome => {
            apply_preset_to_target(world, PbrMaterial::chrome());
            sync_all_sliders_from_material(world);
        }
        UIButtonAction::PresetGold => {
            apply_preset_to_target(world, PbrMaterial::gold());
            sync_all_sliders_from_material(world);
        }
        UIButtonAction::PresetMatte => {
            apply_preset_to_target(world, PbrMaterial::matte());
            sync_all_sliders_from_material(world);
        }
        UIButtonAction::ResetMaterial => {
            reset_editor(world);
            sync_all_sliders_from_material(world);
        }
        UIButtonAction::ToggleMorph => {
            for t in &mut world.buttons_mut().toggled {
                *t ^= 1;
            }
        }
        UIButtonAction::InspectorSelect(e) => {
            world.inspector.selected_entity = Some(e);
            world.inspector.right_scroll = 0;
            if let Some(sd) = world.ui_scroll_views().dense_of(world.inspector.right_list) {
                world.ui_scroll_views_mut().scroll_y[sd] = 0.0;
                world.ui_scroll_views_mut().velocity_y[sd] = 0.0;
            }
            world.inspector.dirty = true;
        }
        UIButtonAction::InspectorToggleCollapse(e) => {
            if !world.inspector.collapsed.remove(&e) {
                world.inspector.collapsed.insert(e);
            }
            world.inspector.dirty = true;
        }
        UIButtonAction::InspectorToggleComponent(e, comp_id) => {
            if !world.inspector.collapsed_components.remove(&(e, comp_id)) {
                world.inspector.collapsed_components.insert((e, comp_id));
            }
            world.inspector.dirty = true;
        }
        UIButtonAction::InspectorScrollLeft(delta) => {
            let pane = world.inspector.left_list;
            scroll_inspector_pane(world, pane, (delta as f32) * 120.0);
        }
        UIButtonAction::InspectorScrollRight(delta) => {
            let pane = world.inspector.right_list;
            scroll_inspector_pane(world, pane, (delta as f32) * 120.0);
        }
        UIButtonAction::InspectorEditField(e, component, field_idx) => {
            crate::inspector::request_field_keyboard_edit(
                world,
                crate::inspector::FieldId {
                    entity: e,
                    component,
                    field_idx,
                },
            );
        }
        UIButtonAction::InspectorFocus(target) => {
            world.inspector.focus_root = target.filter(|&e| world.entities.is_alive(e));
            if let Some(e) = world.inspector.focus_root {
                world.inspector.selected_entity = Some(e);
            }
            if let Some(sd) = world.ui_scroll_views().dense_of(world.inspector.left_list) {
                world.ui_scroll_views_mut().scroll_y[sd] = 0.0;
                world.ui_scroll_views_mut().velocity_y[sd] = 0.0;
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
                if let Some(sd) = world.ui_scroll_views().dense_of(world.inspector.left_list) {
                    world.ui_scroll_views_mut().scroll_y[sd] = 0.0;
                    world.ui_scroll_views_mut().velocity_y[sd] = 0.0;
                }
                world.inspector.dirty = true;
            }
        }
    }
}

/// Integrate inertial scroll velocity for every UIScrollView not actively being dragged.
pub fn ui_scroll_inertia_system(dt: f32, world: &mut World) {
    if dt <= 0.0 || world.ui_scroll_views().is_empty() {
        return;
    }
    let active = world.ui_pointer.active_scroll;
    for sd in 0..world.ui_scroll_views().len() {
        if world.ui_scroll_views().enabled[sd] == 0 {
            continue;
        }
        let e = world.ui_scroll_views().entity[sd];
        if active == Some(e) {
            continue;
        }
        let v = world.ui_scroll_views().velocity_y[sd];
        if v.abs() < 0.5 {
            world.ui_scroll_views_mut().velocity_y[sd] = 0.0;
            continue;
        }
        let max_s = world.ui_scroll_views().max_scroll_at(sd);
        let next = (world.ui_scroll_views().scroll_y[sd] + v * dt).clamp(0.0, max_s);
        world.ui_scroll_views_mut().scroll_y[sd] = next;
        if next <= 0.0 || next >= max_s {
            world.ui_scroll_views_mut().velocity_y[sd] = 0.0;
        } else {
            let damp = world.ui_scroll_views().damping[sd].max(0.0);
            world.ui_scroll_views_mut().velocity_y[sd] = v * (-damp * dt).exp();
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
                    if let Some(bd) = world.ui_buttons().dense_of(prev_b) {
                        apply_button_visual(world, bd, false);
                    }
                }
                world.ui_pointer.active_slider = None;
                world.ui_pointer.active_drag = None;
                world.ui_pointer.active_scroll = None;
                world.ui_pointer.down_canvas = None;
                world.ui_pointer.drag_exceeded = false;

                // 1. Sliders capture immediately for comfortable finger dragging.
                let mut best_slider: Option<(f32, Entity)> = None;
                for sd in 0..world.ui_sliders().len() {
                    let e = world.ui_sliders().entity[sd];
                    let rd = match world.rects().dense_of(e) {
                        Some(d) => d,
                        None => continue,
                    };
                    let canvas_e = world.rects().canvas_entity[rd];
                    let r =
                        rect_intersect(world.rects().local_rect[rd], world.rects().clip_rect[rd]);
                    let hit_r = [r[0] - 12.0, r[1] - 14.0, r[2] + 12.0, r[3] + 14.0];
                    if let Some((px, t)) = canvas_ray_hit(world, canvas_e, ray) {
                        if rect_contains(hit_r, px)
                            && best_slider.map(|(bt, _)| t < bt).unwrap_or(true)
                        {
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
                for bd in 0..world.ui_buttons().len() {
                    let e = world.ui_buttons().entity[bd];
                    let rd = match world.rects().dense_of(e) {
                        Some(d) => d,
                        None => continue,
                    };
                    let canvas_e = world.rects().canvas_entity[rd];
                    let r =
                        rect_intersect(world.rects().local_rect[rd], world.rects().clip_rect[rd]);
                    if r[2] <= r[0] || r[3] <= r[1] {
                        continue;
                    }
                    if let Some((px, t)) = canvas_ray_hit(world, canvas_e, ray) {
                        if rect_contains(r, px)
                            && best_btn.map(|(bt, _, _, _, _)| t < bt).unwrap_or(true)
                        {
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
                for dd in 0..world.ui_draggables().len() {
                    if world.ui_draggables().enabled[dd] == 0 {
                        continue;
                    }
                    let e = world.ui_draggables().entity[dd];
                    let rd = match world.rects().dense_of(e) {
                        Some(d) => d,
                        None => continue,
                    };
                    let canvas_e = world.rects().canvas_entity[rd];
                    let r =
                        rect_intersect(world.rects().local_rect[rd], world.rects().clip_rect[rd]);
                    if r[2] <= r[0] || r[3] <= r[1] {
                        continue;
                    }
                    if let Some((px, t)) = canvas_ray_hit(world, canvas_e, ray) {
                        if rect_contains(r, px)
                            && best_drag.map(|(bt, _, _, _, _)| t < bt).unwrap_or(true)
                        {
                            best_drag = Some((t, e, dd, canvas_e, px));
                        }
                    }
                }
                if let Some((t_hit, drag_e, dd, canvas_e, px)) = best_drag {
                    let target = world.ui_draggables().target[dd];
                    if let (Some(ttd), Some(ctd)) = (
                        world.transforms().dense_of(target),
                        world.transforms().dense_of(canvas_e),
                    ) {
                        let grab_world = ray.0 + ray.1 * t_hit;
                        let plane_n = world.transforms().world_mat[ctd]
                            .transform_vector3(Vec3::Z)
                            .normalize_or_zero();
                        let target_pos = Vec3::from(world.transforms().pos[ttd]);
                        world.ui_pointer.active_drag = Some(drag_e);
                        world.ui_pointer.drag_plane_point = grab_world;
                        world.ui_pointer.drag_plane_normal = if plane_n.length_squared() > 0.5 {
                            plane_n
                        } else {
                            Vec3::Z
                        };
                        world.ui_pointer.drag_grab_offset = target_pos - grab_world;
                        world.ui_pointer.down_canvas = Some(canvas_e);
                        world.ui_pointer.down_px = px;
                        world.ui_pointer.last_px = px;
                        continue;
                    }
                }

                // 4. Test UIScrollView viewports (coexists with child buttons via tap-vs-drag threshold).
                let mut best_scroll: Option<(f32, Entity, usize, Entity, Vec2)> = None;
                for sd in 0..world.ui_scroll_views().len() {
                    if world.ui_scroll_views().enabled[sd] == 0 {
                        continue;
                    }
                    let e = world.ui_scroll_views().entity[sd];
                    let rd = match world.rects().dense_of(e) {
                        Some(d) => d,
                        None => continue,
                    };
                    let canvas_e = world.rects().canvas_entity[rd];
                    let r =
                        rect_intersect(world.rects().local_rect[rd], world.rects().clip_rect[rd]);
                    if r[2] <= r[0] || r[3] <= r[1] {
                        continue;
                    }
                    if let Some((px, t)) = canvas_ray_hit(world, canvas_e, ray) {
                        if rect_contains(r, px)
                            && best_scroll.map(|(bt, _, _, _, _)| t < bt).unwrap_or(true)
                        {
                            best_scroll = Some((t, e, sd, canvas_e, px));
                        }
                    }
                }
                if let Some((_, scroll_e, sd, canvas_e, px)) = best_scroll {
                    world.ui_scroll_views_mut().velocity_y[sd] = 0.0;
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
                        if !world.ui_pointer.drag_exceeded
                            && px.distance(world.ui_pointer.down_px) >= UI_DRAG_THRESHOLD_PX
                        {
                            world.ui_pointer.drag_exceeded = true;
                            if let Some(btn_e) = world.ui_pointer.pressed_button.take() {
                                if let Some(bd) = world.ui_buttons().dense_of(btn_e) {
                                    apply_button_visual(world, bd, false);
                                }
                            }
                        }
                    }
                }

                // Handle UIDraggable target motion once drag threshold is exceeded.
                if let Some(drag_e) = world.ui_pointer.active_drag {
                    if let Some(dd) = world.ui_draggables().dense_of(drag_e) {
                        let target = world.ui_draggables().target[dd];
                        let face_cam = world.ui_draggables().face_camera[dd] != 0;
                        let damping = world.ui_draggables().damping[dd];
                        if let Some(hit_w) = intersect_ray_plane(
                            ray,
                            world.ui_pointer.drag_plane_point,
                            world.ui_pointer.drag_plane_normal,
                        ) {
                            let move_world = (hit_w - world.ui_pointer.drag_plane_point).length();
                            if !world.ui_pointer.drag_exceeded && move_world >= 0.025 {
                                world.ui_pointer.drag_exceeded = true;
                                if let Some(btn_e) = world.ui_pointer.pressed_button.take() {
                                    if let Some(bd) = world.ui_buttons().dense_of(btn_e) {
                                        apply_button_visual(world, bd, false);
                                    }
                                }
                            }
                            if world.ui_pointer.drag_exceeded {
                                if let Some(ttd) = world.transforms().dense_of(target) {
                                    let desired = hit_w + world.ui_pointer.drag_grab_offset;
                                    let cur = Vec3::from(world.transforms().pos[ttd]);
                                    let next = if damping <= 0.001 {
                                        desired
                                    } else {
                                        let alpha = (1.0 - (-damping * (1.0 / 60.0)).exp())
                                            .clamp(0.05, 1.0);
                                        cur.lerp(desired, alpha)
                                    };
                                    world.transforms_mut().pos[ttd] = Vec3A::from(next);
                                    if face_cam {
                                        if let Some(ptd) = world.transforms().dense_of(world.player)
                                        {
                                            let to_cam =
                                                Vec3::from(world.transforms().pos[ptd]) - next;
                                            if to_cam.x * to_cam.x + to_cam.z * to_cam.z > 1e-4 {
                                                let yaw = to_cam.x.atan2(to_cam.z);
                                                world.transforms_mut().rot[ttd] =
                                                    Quat::from_rotation_y(yaw);
                                            }
                                        }
                                    }
                                    world.transforms_mut().revision =
                                        world.transforms().revision.wrapping_add(1);
                                    world.parenting_mut().dirty = true;
                                }
                            }
                        }
                    }
                    if let Some(px) = cur_px {
                        world.ui_pointer.last_px = px;
                    }
                    continue;
                }

                // Handle UIScrollView vertical scrolling once drag threshold is exceeded.
                if let Some(scroll_e) = world.ui_pointer.active_scroll {
                    if let (Some(px), Some(sd)) =
                        (cur_px, world.ui_scroll_views().dense_of(scroll_e))
                    {
                        let dy = px.y - world.ui_pointer.last_px.y;
                        world.ui_pointer.last_px = px;
                        if world.ui_pointer.drag_exceeded {
                            let sens = world.ui_scroll_views().sensitivity[sd];
                            let delta = dy * sens;
                            let max_s = world.ui_scroll_views().max_scroll_at(sd);
                            world.ui_scroll_views_mut().scroll_y[sd] =
                                (world.ui_scroll_views().scroll_y[sd] + delta).clamp(0.0, max_s);
                            // Exponentially smoothed velocity estimate (px/s at ~60 Hz touch rate)
                            world.ui_scroll_views_mut().velocity_y[sd] =
                                world.ui_scroll_views().velocity_y[sd] * 0.4 + (delta * 60.0) * 0.6;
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
                    if let Some(bd) = world.ui_buttons().dense_of(btn_e) {
                        let action = world.ui_buttons().action[bd];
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
