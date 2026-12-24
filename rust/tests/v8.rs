use glam::{Quat, Vec2, Vec3, Vec3A};
use pbrviz::ecs::*;
use pbrviz::engine::spawn_scene;
use pbrviz::font_sdf::{generate_sdf_atlas, glyph_uv, ATLAS_H, ATLAS_W, CELL_H, CELL_W};
use pbrviz::scheduler::*;
use pbrviz::ui::*;

fn world_ray_to_canvas_px(w: &World, canvas: Entity, px: Vec2) -> (Vec3, Vec3) {
    let cd = w.canvases.dense_of(canvas).unwrap();
    let td = w.transforms.dense_of(canvas).unwrap();
    let wm = w.transforms.world_mat[td];
    let ppu = w.canvases.pixels_per_unit[cd];
    let lx = (px.x - w.canvases.width_px[cd] * 0.5) / ppu;
    let ly = (px.y - w.canvases.height_px[cd] * 0.5) / ppu;
    let target = wm.transform_point3(Vec3::new(lx, ly, 0.0));
    let normal = wm.transform_vector3(Vec3::Z).normalize();
    let origin = target + normal * 2.5;
    (origin, (target - origin).normalize())
}

#[test]
fn rect_transform_parenting_layout_clip_and_world_pos() {
    let pool = BatchPool::with_workers(4);
    let sched = Scheduler::engine_default();
    let mut ctx = TickContext::new(pool.num_workers());
    let mut w = World::default();

    let canvas = w.spawn();
    w.insert_transform(canvas, Transform {
        pos: Vec3A::new(-2.0, 0.5, 0.0),
        rot: Quat::from_rotation_y(0.5),
        scale: Vec3A::ONE,
    });
    w.insert_canvas(canvas, Canvas { width_px: 400.0, height_px: 200.0, pixels_per_unit: 200.0 });

    // Clipped container anchored to left half of canvas: [0..200, 0..200]
    let panel = w.spawn();
    w.insert_transform(panel, Transform::default());
    w.insert_rect(panel, RectTransform {
        anchor_min: Vec2::new(0.0, 0.0), anchor_max: Vec2::new(0.5, 1.0), pivot: Vec2::splat(0.5),
        anchored_pos: Vec2::ZERO, size_delta: Vec2::ZERO, z_layer: 0.0, clips_children: true,
    });
    w.set_parent(panel, canvas).unwrap();

    // Child inset 20px from left/right, centered vertically, 160x80
    let child = w.spawn();
    w.insert_transform(child, Transform::default());
    w.insert_rect(child, RectTransform {
        anchor_min: Vec2::new(0.0, 0.5), anchor_max: Vec2::new(1.0, 0.5), pivot: Vec2::splat(0.5),
        anchored_pos: Vec2::new(0.0, 10.0), size_delta: Vec2::new(-40.0, 80.0), z_layer: 0.0, clips_children: false,
    });
    w.set_parent(child, panel).unwrap();

    w.tick(0.0, &pool, &sched, &mut ctx);

    let pr = w.rects.local_rect[w.rects.dense_of(panel).unwrap()];
    assert_eq!(pr, [0.0, 0.0, 200.0, 200.0]);
    let cr = w.rects.local_rect[w.rects.dense_of(child).unwrap()];
    assert_eq!(cr, [20.0, 70.0, 180.0, 150.0]);
    // Child inherits panel's clip_rect [0, 0, 200, 200]
    let cclip = w.rects.clip_rect[w.rects.dense_of(child).unwrap()];
    assert_eq!(cclip, [0.0, 0.0, 200.0, 200.0]);

    // World position of child matches rotated Canvas transform + (delta_px / ppu, 2 * UI_DEPTH_Z_STEP)
    let c_world = w.transforms.world_mat[w.transforms.dense_of(child).unwrap()].w_axis.truncate();
    let canvas_m = w.transforms.world_mat[w.transforms.dense_of(canvas).unwrap()];
    let expect_local = Vec3::new((100.0 - 200.0) / 200.0, (110.0 - 100.0) / 200.0, 2.0 * UI_DEPTH_Z_STEP);
    let expect_world = canvas_m.transform_point3(expect_local);
    assert!((c_world - expect_world).length() < 1e-5, "{c_world:?} vs {expect_world:?}");
}

#[test]
fn ui_slider_world_space_ray_drag_updates_material_fill_knob_and_text() {
    let pool = BatchPool::new();
    let sched = Scheduler::engine_default();
    let mut ctx = TickContext::new(pool.num_workers());
    let mut w = World::default();
    let s = spawn_scene(&mut w);
    w.tick(0.0, &pool, &sched, &mut ctx);

    // Metallic slider (sliders[0], range 0.0..1.0)
    let met_e = s.sliders[0];
    let rd = w.rects.dense_of(met_e).unwrap();
    let rect = w.rects.local_rect[rd];
    let mid_y = (rect[1] + rect[3]) * 0.5;

    // PointerDown at 25% along track
    let ray_down = world_ray_to_canvas_px(&w, s.canvas, Vec2::new(rect[0] + (rect[2] - rect[0]) * 0.25, mid_y));
    ui_pointer_system(&[PointerEvent::Down(ray_down)], &mut w);
    w.tick(0.0, &pool, &sched, &mut ctx);
    assert!((w.materials.get(s.main_cube).unwrap().metallic - 0.25).abs() < 1e-3, "metallic={}", w.materials.get(s.main_cube).unwrap().metallic);

    let sd = w.ui_sliders.dense_of(met_e).unwrap();
    let fill_e = w.ui_sliders.fill_entity[sd];
    let knob_e = w.ui_sliders.knob_entity[sd];
    let txt_e = w.ui_sliders.value_text_entity[sd];
    assert!((w.rects.anchor_max[w.rects.dense_of(fill_e).unwrap()].x - 0.25).abs() < 1e-3);
    assert!((w.rects.anchor_min[w.rects.dense_of(knob_e).unwrap()].x - 0.25).abs() < 1e-3);
    assert_eq!(w.ui_texts.text[w.ui_texts.dense_of(txt_e).unwrap()], "0.25");

    // PointerDrag to 80% along track, then PointerUp
    let ray_drag = world_ray_to_canvas_px(&w, s.canvas, Vec2::new(rect[0] + (rect[2] - rect[0]) * 0.80, mid_y));
    ui_pointer_system(&[PointerEvent::Drag(ray_drag), PointerEvent::Up], &mut w);
    w.tick(0.0, &pool, &sched, &mut ctx);
    assert!((w.materials.get(s.main_cube).unwrap().metallic - 0.80).abs() < 1e-3, "metallic={}", w.materials.get(s.main_cube).unwrap().metallic);
    assert_eq!(w.ui_texts.text[w.ui_texts.dense_of(txt_e).unwrap()], "0.80");
    assert!(w.ui_pointer.active_slider.is_none());
}

#[test]
fn ui_button_world_space_ray_click_applies_presets_and_syncs_sliders() {
    let pool = BatchPool::new();
    let sched = Scheduler::engine_default();
    let mut ctx = TickContext::new(pool.num_workers());
    let mut w = World::default();
    let s = spawn_scene(&mut w);
    w.tick(0.0, &pool, &sched, &mut ctx);

    let click_btn = |w: &mut World, btn: Entity| {
        let r = w.rects.local_rect[w.rects.dense_of(btn).unwrap()];
        let center = Vec2::new((r[0] + r[2]) * 0.5, (r[1] + r[3]) * 0.5);
        let ray = world_ray_to_canvas_px(w, s.canvas, center);
        ui_pointer_system(&[PointerEvent::Down(ray)], w);
        assert_eq!(w.ui_buttons.pressed[w.ui_buttons.dense_of(btn).unwrap()], 1);
        ui_pointer_system(&[PointerEvent::Up], w);
        assert_eq!(w.ui_buttons.pressed[w.ui_buttons.dense_of(btn).unwrap()], 0);
    };

    // CHROME
    click_btn(&mut w, s.buttons[0]);
    assert!((w.materials.get(s.main_cube).unwrap().metallic - 1.0).abs() < 1e-5 && (w.materials.get(s.main_cube).unwrap().roughness - 0.06).abs() < 1e-5);
    assert!((w.ui_sliders.value[w.ui_sliders.dense_of(s.sliders[1]).unwrap()] - 0.06).abs() < 1e-5);

    // MATTE
    click_btn(&mut w, s.buttons[2]);
    assert!((w.materials.get(s.main_cube).unwrap().metallic - 0.0).abs() < 1e-5 && (w.materials.get(s.main_cube).unwrap().roughness - 0.78).abs() < 1e-5);
    assert!((w.ui_sliders.value[w.ui_sliders.dense_of(s.sliders[0]).unwrap()] - 0.0).abs() < 1e-5);

    // GOLD
    click_btn(&mut w, s.buttons[1]);
    assert!((w.materials.get(s.main_cube).unwrap().metallic - 1.0).abs() < 1e-5 && (w.materials.get(s.main_cube).unwrap().roughness - 0.18).abs() < 1e-5);

    // RESET
    click_btn(&mut w, s.buttons[3]);
    assert!((w.materials.get(s.main_cube).unwrap().roughness - 0.22).abs() < 1e-5 && (w.cameras.get(s.player).unwrap().exposure - 1.0).abs() < 1e-5);
}

#[test]
fn sdf_font_atlas_valid_distance_field_and_uvs() {
    let atlas = generate_sdf_atlas();
    assert_eq!(atlas.width, ATLAS_W);
    assert_eq!(atlas.height, ATLAS_H);
    assert_eq!(atlas.data.len(), (ATLAS_W * ATLAS_H) as usize);

    for ch in ['A', 'M', '0', '8', '#'] {
        let (u0, u1) = glyph_uv(ch);
        assert!(u0[0] < u1[0] && u0[1] < u1[1]);
        let x0 = (u0[0] * ATLAS_W as f32) as usize;
        let y0 = (u0[1] * ATLAS_H as f32) as usize;
        let mut min_v = 255u8;
        let mut max_v = 0u8;
        for y in y0..(y0 + CELL_H as usize - 1) {
            for x in x0..(x0 + CELL_W as usize - 1) {
                let v = atlas.data[y * ATLAS_W as usize + x];
                min_v = min_v.min(v);
                max_v = max_v.max(v);
            }
        }
        assert!(min_v < 90, "glyph {ch} missing outside SDF region: min={min_v}");
        assert!(max_v > 165, "glyph {ch} missing inside SDF region: max={max_v}");
    }
    // Space glyph should be entirely outside (< 128)
    let (u0, _) = glyph_uv(' ');
    let x0 = (u0[0] * ATLAS_W as f32) as usize;
    let y0 = (u0[1] * ATLAS_H as f32) as usize;
    for y in (y0 + 4)..(y0 + CELL_H as usize - 4) {
        for x in (x0 + 4)..(x0 + CELL_W as usize - 4) {
            assert!(atlas.data[y * ATLAS_W as usize + x] < 128, "space should be outside");
        }
    }
}

#[test]
fn collect_ui_instances_produces_pbr_quads_glyphs_and_hit_targets() {
    let pool = BatchPool::new();
    let sched = Scheduler::engine_default();
    let mut ctx = TickContext::new(pool.num_workers());
    let mut w = World::default();
    let s = spawn_scene(&mut w);
    w.tick(0.0, &pool, &sched, &mut ctx);

    let mut insts = Vec::new();
    let mut targets = Vec::new();
    collect_ui_instances(&w, &mut insts, &mut targets);

    let rect_quads = insts.iter().filter(|i| i.emissive[3] < 0.5).count();
    let glyph_quads = insts.iter().filter(|i| i.emissive[3] >= 0.5).count();
    assert!(rect_quads >= 20, "panel + 5*(track+fill+knob) + 4 buttons = {rect_quads}");
    assert!(glyph_quads >= 50, "header + labels + values + button titles = {glyph_quads}");
    assert!(targets.len() >= 9, "material editor (9) + inspector targets");

    // Hit test a slider center via UiHitTarget
    let r = w.rects.local_rect[w.rects.dense_of(s.sliders[2]).unwrap()];
    let ray = world_ray_to_canvas_px(&w, s.canvas, Vec2::new((r[0] + r[2]) * 0.5, (r[1] + r[3]) * 0.5));
    assert!(hit_test_targets(ray, &targets), "ray at slider should hit");

    // Ray pointing away from canvas misses
    assert!(!hit_test_targets((Vec3::new(0.0, 0.0, 5.0), Vec3::Z), &targets));
}
