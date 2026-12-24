//! Snapshot collection: back-to-front UiInstance list and UiHitTarget list (zero alloc steady-state).

use super::*;

// ------------------------------------------------------------------ Snapshot collection (zero alloc steady-state)

/// Populate `out_instances` (in back-to-front hierarchy depth order) and `out_targets` from the World.
pub fn collect_ui_instances(
    world: &World,
    out_instances: &mut Vec<UiInstance>,
    out_targets: &mut Vec<UiHitTarget>,
) {
    out_instances.clear();
    out_targets.clear();
    if world.rects().is_empty() {
        return;
    }

    let order = &world.parenting().ordered_transform_dense;
    let td_entities = &world.transforms().dense_entities;

    for &td_u32 in order {
        let td = td_u32 as usize;
        if td >= world.transforms().len() {
            continue;
        }
        let e_idx = td_entities[td];
        let rd = match sparse_lookup(&world.rects().sparse, e_idx) {
            Some(d) => d,
            None => continue,
        };
        let canvas_e = world.rects().canvas_entity[rd];
        let cd = match world.canvases().dense_of(canvas_e) {
            Some(d) => d,
            None => continue,
        };
        let ppu = world.canvases().pixels_per_unit[cd];
        let rect = world.rects().local_rect[rd];
        let clip = world.rects().clip_rect[rd];
        let w_px = rect[2] - rect[0];
        let h_px = rect[3] - rect[1];
        if w_px <= 0.0 || h_px <= 0.0 {
            continue;
        }
        let cx_px = (rect[0] + rect[2]) * 0.5;
        let cy_px = (rect[1] + rect[3]) * 0.5;
        let world_m = world.transforms().world_mat[td];

        // True 2D viewport culling: skip elements completely outside their ancestor clip rect.
        let vis_rect = rect_intersect(rect, clip);
        if vis_rect[2] <= vis_rect[0] || vis_rect[3] <= vis_rect[1] {
            continue;
        }

        // UIImage -> 1 instanced rounded-rect SDF quad
        if let Some(id) = sparse_lookup(&world.ui_images().sparse, e_idx) {
            let quad_m = world_m * Mat4::from_scale(Vec3::new(w_px / ppu, h_px / ppu, 1.0));
            let em = world.ui_images().emissive[id];
            out_instances.push(UiInstance {
                model: quad_m.to_cols_array_2d(),
                color: world.ui_images().color[id],
                emissive: [em[0], em[1], em[2], 0.0], // mode 0 = rounded rect SDF
                pbr_params: [
                    world.ui_images().metallic[id],
                    world.ui_images().roughness[id],
                    world.ui_images().corner_radius[id],
                    world.ui_images().border_width[id],
                ],
                rect_size_uv: [w_px, h_px, 0.0, 0.0],
                uv_max_pos: [1.0, 1.0, cx_px, cy_px],
                clip_rect: clip,
                border_color: world.ui_images().border_color[id],
            });
        }

        // UIText -> 1 instanced SDF glyph quad per visible non-space character (clipped against viewport)
        if let Some(tid) = sparse_lookup(&world.ui_texts().sparse, e_idx) {
            let txt = &world.ui_texts().text[tid];
            if !txt.is_empty() {
                let font_h = world.ui_texts().font_size[tid];
                let glyph_w = font_h * (CELL_W as f32 / CELL_H as f32);
                let advance = glyph_w * 0.78;
                let n_chars = txt.chars().count();
                let total_w = if n_chars == 0 {
                    0.0
                } else {
                    (n_chars - 1) as f32 * advance + glyph_w
                };
                let start_x = match world.ui_texts().align[tid] {
                    TextAlign::Left => rect[0] + glyph_w * 0.5,
                    TextAlign::Center => cx_px - total_w * 0.5 + glyph_w * 0.5,
                    TextAlign::Right => rect[2] - total_w + glyph_w * 0.5,
                };
                let em = world.ui_texts().emissive[tid];
                let col = world.ui_texts().color[tid];
                let met = world.ui_texts().metallic[tid];
                let rgh = world.ui_texts().roughness[tid];

                for (ci, ch) in txt.chars().enumerate() {
                    if ch == ' ' {
                        continue;
                    }
                    let gx_px = start_x + ci as f32 * advance;
                    let gy_px = cy_px;
                    let g_rect = [
                        gx_px - glyph_w * 0.5,
                        gy_px - font_h * 0.5,
                        gx_px + glyph_w * 0.5,
                        gy_px + font_h * 0.5,
                    ];
                    let g_vis = rect_intersect(g_rect, clip);
                    if g_vis[2] <= g_vis[0] || g_vis[3] <= g_vis[1] {
                        continue;
                    }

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
        if let Some(sd) = sparse_lookup(&world.ui_scroll_views().sparse, e_idx) {
            let content_h = world.ui_scroll_views().content_height[sd];
            let view_h = world.ui_scroll_views().viewport_height[sd].max(h_px);
            if content_h > view_h + 1.0 && h_px > 12.0 {
                let bar_w = 5.0f32;
                let max_s = (content_h - view_h).max(1.0);
                let scroll_t = (world.ui_scroll_views().scroll_y[sd] / max_s).clamp(0.0, 1.0);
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
    let mut canvas_cache: [(Entity, Mat4, [f32; 2], f32); 8] =
        [(Entity::NULL, Mat4::IDENTITY, [0.0; 2], 400.0); 8];
    let mut n_canvases = 0usize;
    for cd in 0..world.canvases().len().min(8) {
        let ce = world.canvases().entity[cd];
        if let Some(ctd) = world.transforms().dense_of(ce) {
            canvas_cache[n_canvases] = (
                ce,
                world.transforms().world_mat[ctd].inverse(),
                [
                    world.canvases().width_px[cd],
                    world.canvases().height_px[cd],
                ],
                world.canvases().pixels_per_unit[cd],
            );
            n_canvases += 1;
        }
    }

    // Collect interactive hit targets (sliders, buttons, draggables, scroll views) for ACTION_DOWN capture.
    let mut push_target = |e: Entity, pad_x: f32, pad_y: f32| {
        if let Some(rd) = world.rects().dense_of(e) {
            let canvas_e = world.rects().canvas_entity[rd];
            let cached = canvas_cache[..n_canvases].iter().find(|c| c.0 == canvas_e);
            if let Some(&(_, inv_world, size_px, ppu)) = cached {
                let r = rect_intersect(world.rects().local_rect[rd], world.rects().clip_rect[rd]);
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
    for &e in world
        .ui_sliders()
        .entity
        .iter()
        .take(world.ui_sliders().len())
    {
        push_target(e, 12.0, 14.0);
    }
    for &e in world
        .ui_buttons()
        .entity
        .iter()
        .take(world.ui_buttons().len())
    {
        push_target(e, 0.0, 0.0);
    }
    for dd in 0..world.ui_draggables().len() {
        if world.ui_draggables().enabled[dd] != 0 {
            push_target(world.ui_draggables().entity[dd], 0.0, 0.0);
        }
    }
    for sd in 0..world.ui_scroll_views().len() {
        if world.ui_scroll_views().enabled[sd] != 0 {
            push_target(world.ui_scroll_views().entity[sd], 0.0, 0.0);
        }
    }
}
