use glam::{Quat, Vec2, Vec3, Vec3A};
use pbrviz::ecs::*;
use pbrviz::engine::spawn_scene;
use pbrviz::font_sdf::{generate_sdf_atlas, glyph_uv, ATLAS_H, ATLAS_W, CELL_H, CELL_W};
use pbrviz::scheduler::*;
use pbrviz::ui::*;

fn world_ray_to_canvas_px(w: &World, canvas: Entity, px: Vec2) -> (Vec3, Vec3) {
    let cd = w.canvases().dense_of(canvas).unwrap();
    let td = w.transforms().dense_of(canvas).unwrap();
    let wm = w.transforms().world_mat[td];
    let ppu = w.canvases().pixels_per_unit[cd];
    let lx = (px.x - w.canvases().width_px[cd] * 0.5) / ppu;
    let ly = (px.y - w.canvases().height_px[cd] * 0.5) / ppu;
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
    w.insert_transform(
        canvas,
        Transform {
            pos: Vec3A::new(-2.0, 0.5, 0.0),
            rot: Quat::from_rotation_y(0.5),
            scale: Vec3A::ONE,
        },
    );
    w.insert_canvas(
        canvas,
        Canvas {
            width_px: 400.0,
            height_px: 200.0,
            pixels_per_unit: 200.0,
        },
    );

    // Clipped container anchored to left half of canvas: [0..200, 0..200]
    let panel = w.spawn();
    w.insert_transform(panel, Transform::default());
    w.insert_rect(
        panel,
        RectTransform {
            anchor_min: Vec2::new(0.0, 0.0),
            anchor_max: Vec2::new(0.5, 1.0),
            pivot: Vec2::splat(0.5),
            anchored_pos: Vec2::ZERO,
            size_delta: Vec2::ZERO,
            z_layer: 0.0,
            clips_children: true,
        },
    );
    w.set_parent(panel, canvas).unwrap();

    // Child inset 20px from left/right, centered vertically, 160x80
    let child = w.spawn();
    w.insert_transform(child, Transform::default());
    w.insert_rect(
        child,
        RectTransform {
            anchor_min: Vec2::new(0.0, 0.5),
            anchor_max: Vec2::new(1.0, 0.5),
            pivot: Vec2::splat(0.5),
            anchored_pos: Vec2::new(0.0, 10.0),
            size_delta: Vec2::new(-40.0, 80.0),
            z_layer: 0.0,
            clips_children: false,
        },
    );
    w.set_parent(child, panel).unwrap();

    w.tick(0.0, &pool, &sched, &mut ctx);

    let pr = w.rects().local_rect[w.rects().dense_of(panel).unwrap()];
    assert_eq!(pr, [0.0, 0.0, 200.0, 200.0]);
    let cr = w.rects().local_rect[w.rects().dense_of(child).unwrap()];
    assert_eq!(cr, [20.0, 70.0, 180.0, 150.0]);
    // Child inherits panel's clip_rect [0, 0, 200, 200]
    let cclip = w.rects().clip_rect[w.rects().dense_of(child).unwrap()];
    assert_eq!(cclip, [0.0, 0.0, 200.0, 200.0]);

    // World position of child matches rotated Canvas transform + (delta_px / ppu, 2 * UI_DEPTH_Z_STEP)
    let c_world = w.transforms().world_mat[w.transforms().dense_of(child).unwrap()]
        .w_axis
        .truncate();
    let canvas_m = w.transforms().world_mat[w.transforms().dense_of(canvas).unwrap()];
    let expect_local = Vec3::new(
        (100.0 - 200.0) / 200.0,
        (110.0 - 100.0) / 200.0,
        2.0 * UI_DEPTH_Z_STEP,
    );
    let expect_world = canvas_m.transform_point3(expect_local);
    assert!(
        (c_world - expect_world).length() < 1e-5,
        "{c_world:?} vs {expect_world:?}"
    );
}

#[test]
fn generic_ui_slider_and_button_work_on_any_canvas() {
    let pool = BatchPool::new();
    let sched = Scheduler::engine_default();
    let mut ctx = TickContext::new(pool.num_workers());
    let mut w = World::default();
    let s = spawn_scene(&mut w);

    // Spawn a minimal test canvas exercising generic UISlider + UIButton (Material Editor was removed in v15)
    let c = w.spawn();
    w.insert_transform(
        c,
        Transform {
            pos: Vec3A::new(-2.0, 0.0, 0.6),
            ..Default::default()
        },
    );
    w.insert_canvas(
        c,
        Canvas {
            width_px: 400.0,
            height_px: 200.0,
            pixels_per_unit: 400.0,
        },
    );

    let track = w.spawn();
    w.insert_transform(track, Transform::default());
    w.insert_rect(
        track,
        RectTransform {
            anchor_min: Vec2::new(0.1, 0.6),
            anchor_max: Vec2::new(0.9, 0.75),
            pivot: Vec2::splat(0.5),
            anchored_pos: Vec2::ZERO,
            size_delta: Vec2::ZERO,
            z_layer: 1.0,
            clips_children: false,
        },
    );
    w.set_parent(track, c).unwrap();

    let fill = w.spawn();
    w.insert_transform(fill, Transform::default());
    w.insert_rect(
        fill,
        RectTransform {
            anchor_min: Vec2::ZERO,
            anchor_max: Vec2::ONE,
            pivot: Vec2::new(0.0, 0.5),
            anchored_pos: Vec2::ZERO,
            size_delta: Vec2::ZERO,
            z_layer: 1.0,
            clips_children: false,
        },
    );
    w.set_parent(fill, track).unwrap();

    let knob = w.spawn();
    w.insert_transform(knob, Transform::default());
    w.insert_rect(
        knob,
        RectTransform {
            anchor_min: Vec2::new(1.0, 0.5),
            anchor_max: Vec2::new(1.0, 0.5),
            pivot: Vec2::splat(0.5),
            anchored_pos: Vec2::ZERO,
            size_delta: Vec2::splat(16.0),
            z_layer: 2.0,
            clips_children: false,
        },
    );
    w.set_parent(knob, track).unwrap();

    let txt = w.spawn();
    w.insert_transform(txt, Transform::default());
    w.insert_rect(
        txt,
        RectTransform {
            anchor_min: Vec2::new(0.1, 0.8),
            anchor_max: Vec2::new(0.9, 0.95),
            pivot: Vec2::splat(0.5),
            anchored_pos: Vec2::ZERO,
            size_delta: Vec2::ZERO,
            z_layer: 1.0,
            clips_children: false,
        },
    );
    w.insert_ui_text(
        txt,
        UIText {
            text: "1.00".into(),
            font_size: 20.0,
            color: [1.0; 4],
            emissive: [0.0; 3],
            metallic: 0.0,
            roughness: 0.8,
            align: TextAlign::Left,
        },
    );
    w.set_parent(txt, c).unwrap();

    w.insert_ui_slider(
        track,
        UISlider {
            value: 1.0,
            min: 0.0,
            max: 1.0,
            target_param: MaterialParam::Metallic,
            fill_entity: fill,
            knob_entity: knob,
            value_text_entity: txt,
        },
    );
    w.tick(0.0, &pool, &sched, &mut ctx);

    let rect = w.rects().local_rect[w.rects().dense_of(track).unwrap()];
    let mid_y = (rect[1] + rect[3]) * 0.5;
    let ray_down = world_ray_to_canvas_px(
        &w,
        c,
        Vec2::new(rect[0] + (rect[2] - rect[0]) * 0.25, mid_y),
    );
    ui_pointer_system(&[PointerEvent::Down(ray_down)], &mut w);
    w.tick(0.0, &pool, &sched, &mut ctx);
    assert!((w.materials().get(s.main_cube).unwrap().metallic - 0.25).abs() < 1e-3);

    let ray_drag = world_ray_to_canvas_px(
        &w,
        c,
        Vec2::new(rect[0] + (rect[2] - rect[0]) * 0.80, mid_y),
    );
    ui_pointer_system(&[PointerEvent::Drag(ray_drag), PointerEvent::Up], &mut w);
    w.tick(0.0, &pool, &sched, &mut ctx);
    assert!((w.materials().get(s.main_cube).unwrap().metallic - 0.80).abs() < 1e-3);
    assert!(w.ui_pointer.active_slider.is_none());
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
        assert!(
            min_v < 90,
            "glyph {ch} missing outside SDF region: min={min_v}"
        );
        assert!(
            max_v > 165,
            "glyph {ch} missing inside SDF region: max={max_v}"
        );
    }
    // Space glyph should be entirely outside (< 128)
    let (u0, _) = glyph_uv(' ');
    let x0 = (u0[0] * ATLAS_W as f32) as usize;
    let y0 = (u0[1] * ATLAS_H as f32) as usize;
    for y in (y0 + 4)..(y0 + CELL_H as usize - 4) {
        for x in (x0 + 4)..(x0 + CELL_W as usize - 4) {
            assert!(
                atlas.data[y * ATLAS_W as usize + x] < 128,
                "space should be outside"
            );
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
    assert!(
        rect_quads >= 20,
        "panel + 5*(track+fill+knob) + 4 buttons = {rect_quads}"
    );
    assert!(
        glyph_quads >= 50,
        "header + labels + values + button titles = {glyph_quads}"
    );
    assert!(!targets.is_empty(), "inspector interactive targets present");

    // Hit test an actual interactive Inspector UIButton via UiHitTarget
    let btn_e = Entity {
        index: w.ui_buttons().dense_entities[0],
        generation: 1,
    };
    let r = w.rects().local_rect[w.rects().dense_of(btn_e).unwrap()];
    let ray = world_ray_to_canvas_px(
        &w,
        s.inspector_canvas,
        Vec2::new((r[0] + r[2]) * 0.5, (r[1] + r[3]) * 0.5),
    );
    assert!(
        hit_test_targets(ray, &targets),
        "ray at inspector button should hit"
    );

    // Ray pointing away from canvas misses
    assert!(!hit_test_targets(
        (Vec3::new(0.0, 0.0, 5.0), Vec3::Z),
        &targets
    ));
}
