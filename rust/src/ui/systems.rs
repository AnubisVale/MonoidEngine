//! Depth-parallel UI layout system, pointer interaction, scroll inertia, and GPU snapshot collection.

use crate::ecs::{sparse_lookup, Entity, ParentingStore, SendPtr, TransformStore, World, NONE};
use crate::font_sdf::{glyph_uv, CELL_H, CELL_W};
use crate::scene::PbrMaterial;
use crate::scheduler::{BatchPool, BATCH_SIZE};
use crate::tap_queue::Ray;
use glam::{Mat4, Quat, Vec2, Vec3, Vec3A};

use super::material_editor::{
    apply_preset_to_target, format_param_value, get_editor_param, reset_editor, set_editor_param,
};
use super::pointer::{
    ray_to_canvas_px, rect_contains, rect_intersect, PointerEvent, UiHitTarget, UiInstance,
};
use super::stores::{
    CanvasStore, RectTransformStore, TextAlign, UIButtonAction, UIScrollViewStore,
};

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
    if rects.is_empty() && canvases.is_empty() {
        return;
    }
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
        if len == 0 {
            continue;
        }
        let base = lr.start;
        pool.parallel_for_batches(len, BATCH_SIZE, &|_worker, range| {
            for k in range {
                let o = base + k;
                let td = order[o] as usize;
                let e_idx = td_entities[td];
                let rd = match sparse_lookup(r_sparse, e_idx) {
                    Some(d) => d,
                    None => continue,
                };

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
                if level == 0 {
                    continue;
                }
                let pt = porder[o];
                if pt == NONE {
                    continue;
                }
                let p_idx = td_entities[pt as usize];
                let prd = match sparse_lookup(r_sparse, p_idx) {
                    Some(d) => d,
                    None => continue,
                };

                // SAFETY: parent is at depth < level, already finalized; child slot rd and td are unique.
                unsafe {
                    let parent_rect = *local_rect_ptr.get().add(prd);
                    let parent_clip = *children_clip_ptr.get().add(prd);
                    let canvas_e = *canvas_ent_ptr.get().add(prd);
                    let ppu = canvases
                        .dense_of(canvas_e)
                        .map(|cd| canvases.pixels_per_unit[cd])
                        .unwrap_or(400.0);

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
                    let anchor_ref =
                        Vec2::new(ax0 + (ax1 - ax0) * piv.x, ay0 + (ay1 - ay0) * piv.y);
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
                    let p_center = Vec2::new(
                        (parent_rect[0] + parent_rect[2]) * 0.5,
                        (parent_rect[1] + parent_rect[3]) * 0.5,
                    );
                    let m_center = Vec2::new(min_x + w * 0.5, min_y + h * 0.5);
                    let dpx = m_center - p_center;
                    *pos_ptr.get().add(td) = Vec3A::new(
                        dpx.x / ppu,
                        dpx.y / ppu,
                        UI_DEPTH_Z_STEP + r_zlayer[rd] * 0.001,
                    );
                    *rot_ptr.get().add(td) = Quat::IDENTITY;
                    *scale_ptr.get().add(td) = Vec3A::ONE;
                    let _ = r_entity[rd];
                }
            }
        });
    }
}

mod collect;
mod pointer;

pub use collect::collect_ui_instances;
#[cfg(test)]
use pointer::execute_button_action;
pub use pointer::{
    sync_all_sliders_from_material, sync_slider_visuals, ui_pointer_system,
    ui_scroll_inertia_system, UiPointerState, UI_DRAG_THRESHOLD_PX,
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ecs::ComponentId;
    use crate::engine::spawn_scene;
    use crate::scheduler::{BatchPool, Scheduler, TickContext};
    use crate::ui::*;

    #[test]
    fn rect_math_kelvin_and_pointer_queue() {
        assert!(rect_contains(
            [0.0, 0.0, 100.0, 50.0],
            Vec2::new(50.0, 25.0)
        ));
        assert!(!rect_contains(
            [0.0, 0.0, 100.0, 50.0],
            Vec2::new(150.0, 25.0)
        ));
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
            MaterialParam::Metallic,
            MaterialParam::Roughness,
            MaterialParam::BaseHue,
            MaterialParam::Exposure,
            MaterialParam::LightAzimuth,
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

        let canvas_pos = w.transforms().get(scene.inspector_canvas).unwrap().pos;
        let ray_origin = Vec3::from(canvas_pos) + Vec3::Z * 1.5;
        let ray_dir = (Vec3::from(canvas_pos) - ray_origin).normalize();
        let _hit = hit_test_targets((ray_origin, ray_dir), &targets);
        ui_pointer_system(
            &[
                PointerEvent::Down((ray_origin, ray_dir)),
                PointerEvent::Drag((ray_origin + Vec3::new(0.05, 0.05, 0.0), ray_dir)),
                PointerEvent::Up,
            ],
            &mut w,
        );

        for d in 0..w.ui_scroll_views().len() {
            w.ui_scroll_views_mut().velocity_y[d] = 120.0;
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
        assert!(!w.ui_draggables().is_empty());
        let drag_entity = w.ui_draggables().entity[0];
        let drag_rd = w.rects().dense_of(drag_entity).unwrap();
        let drag_rect = w.rects().local_rect[drag_rd];
        let canvas_d = w.canvases().dense_of(scene.inspector_canvas).unwrap();
        let canvas_size = [
            w.canvases().width_px[canvas_d],
            w.canvases().height_px[canvas_d],
        ];
        let ppu = w.canvases().pixels_per_unit[canvas_d];
        let canvas_td = w.transforms().dense_of(scene.inspector_canvas).unwrap();
        let canvas_mat = w.transforms().world_mat[canvas_td];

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
        let pos_before = Vec3::from(w.transforms().get(scene.inspector_canvas).unwrap().pos);
        ui_pointer_system(
            &[
                PointerEvent::Down(ray_to(p0)),
                PointerEvent::Drag(ray_to(p1)),
                PointerEvent::Up,
            ],
            &mut w,
        );
        let pos_after = Vec3::from(w.transforms().get(scene.inspector_canvas).unwrap().pos);
        assert!(
            (pos_after - pos_before).length() > 0.05,
            "dragging title bar should move canvas"
        );

        // Exercise UIScrollView drag gesture
        if !w.ui_scroll_views().is_empty() {
            let sv_entity = w.ui_scroll_views().entity[0];
            w.ui_scroll_views_mut().content_height[0] = 900.0;
            let sv_rd = w.rects().dense_of(sv_entity).unwrap();
            let sv_rect = w.rects().local_rect[sv_rd];
            let sv_c = Vec2::new(
                0.5 * (sv_rect[0] + sv_rect[2]),
                0.5 * (sv_rect[1] + sv_rect[3]),
            );
            let s0 = px_to_world(sv_c);
            let s1 = px_to_world(sv_c - Vec2::new(0.0, 60.0));
            ui_pointer_system(
                &[
                    PointerEvent::Down(ray_to(s0)),
                    PointerEvent::Drag(ray_to(s1)),
                    PointerEvent::Up,
                ],
                &mut w,
            );
            ui_scroll_inertia_system(1.0 / 60.0, &mut w);
        }

        // Spawn a standalone UISlider on the Inspector canvas and exercise sync_slider_visuals
        let slider_e = w.spawn();
        let fill_e = w.spawn();
        let knob_e = w.spawn();
        let val_e = w.spawn();
        w.insert_rect(
            slider_e,
            RectTransform {
                size_delta: Vec2::new(120.0, 20.0),
                ..Default::default()
            },
        );
        w.insert_rect(
            fill_e,
            RectTransform {
                size_delta: Vec2::new(60.0, 20.0),
                ..Default::default()
            },
        );
        w.insert_rect(
            knob_e,
            RectTransform {
                size_delta: Vec2::new(12.0, 20.0),
                ..Default::default()
            },
        );
        w.insert_rect(
            val_e,
            RectTransform {
                size_delta: Vec2::new(40.0, 20.0),
                ..Default::default()
            },
        );
        let _ = w.set_parent(slider_e, scene.inspector_canvas);
        let _ = w.set_parent(fill_e, slider_e);
        let _ = w.set_parent(knob_e, slider_e);
        let _ = w.set_parent(val_e, slider_e);
        w.insert_ui_text(
            val_e,
            UIText {
                text: "0.50".into(),
                ..Default::default()
            },
        );
        w.insert_ui_slider(
            slider_e,
            UISlider {
                target_param: MaterialParam::Metallic,
                min: 0.0,
                max: 1.0,
                value: 0.5,
                fill_entity: fill_e,
                knob_entity: knob_e,
                value_text_entity: val_e,
            },
        );
        sync_all_sliders_from_material(&mut w);
        let sd = w.ui_sliders().dense_of(slider_e).unwrap();
        sync_slider_visuals(&mut w, sd);

        for action in [
            UIButtonAction::PresetChrome,
            UIButtonAction::PresetGold,
            UIButtonAction::PresetMatte,
            UIButtonAction::ResetMaterial,
            UIButtonAction::ToggleMorph,
            UIButtonAction::InspectorSelect(scene.child_cube),
            UIButtonAction::InspectorToggleCollapse(scene.main_cube),
            UIButtonAction::InspectorToggleComponent(scene.main_cube, ComponentId(0)),
            UIButtonAction::InspectorScrollLeft(1),
            UIButtonAction::InspectorScrollRight(1),
            UIButtonAction::InspectorFocus(Some(scene.main_cube)),
            UIButtonAction::InspectorFocusOut,
            UIButtonAction::InspectorEditField(scene.main_cube, ComponentId(0), 0),
        ] {
            execute_button_action(&mut w, action);
        }
        pool.shutdown();
    }
}
