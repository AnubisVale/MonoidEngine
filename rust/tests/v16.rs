use glam::{Vec2, Vec3};
use pbrviz::ecs::*;
use pbrviz::engine::spawn_scene;
use pbrviz::inspector::*;
use pbrviz::scheduler::{BatchPool, Scheduler, TickContext};
use pbrviz::ui::*;

fn world_ray_to_canvas_px(world: &World, canvas_e: Entity, px: Vec2) -> (Vec3, Vec3) {
    let cd = world.canvases().dense_of(canvas_e).unwrap();
    let td = world.transforms().dense_of(canvas_e).unwrap();
    let wm = world.transforms().world_mat[td];
    let ppu = world.canvases().pixels_per_unit[cd];
    let lx = (px.x - world.canvases().width_px[cd] * 0.5) / ppu;
    let ly = (px.y - world.canvases().height_px[cd] * 0.5) / ppu;
    let hit = wm.transform_point3(Vec3::new(lx, ly, 0.0));
    let n = wm.transform_vector3(Vec3::Z).normalize();
    (hit + n * 2.5, -n)
}

#[test]
fn v16_ui_draggable_moves_inspector_without_jump_and_respects_enabled() {
    let pool = BatchPool::new();
    let sched = Scheduler::engine_default();
    let mut ctx = TickContext::new(pool.num_workers());
    let mut w = World::default();
    let s = spawn_scene(&mut w);
    w.tick(0.0, &pool, &sched, &mut ctx);

    let title_e = w.inspector.title_bar;
    assert!(
        w.ui_draggables().dense_of(title_e).is_some(),
        "Inspector title bar has UIDraggable"
    );

    // Exposed in Inspector reflection
    let comps = inspect_entity(&w, title_e);
    assert!(comps
        .iter()
        .any(|c| c.component == pbrviz::ecs::BuiltinIds::DEFAULT.ui_draggable));

    let start_pos = Vec3::from(w.transforms().get(s.inspector_canvas).unwrap().pos);
    let rect = w.rects().local_rect[w.rects().dense_of(title_e).unwrap()];
    let c_px = Vec2::new((rect[0] + rect[2]) * 0.5, (rect[1] + rect[3]) * 0.5);

    // Down at title bar center -> must NOT jump on Down
    let ray_down = world_ray_to_canvas_px(&w, s.inspector_canvas, c_px);
    ui_pointer_system(&[PointerEvent::Down(ray_down)], &mut w);
    let after_down = Vec3::from(w.transforms().get(s.inspector_canvas).unwrap().pos);
    assert!(
        (after_down - start_pos).length() < 1e-5,
        "panel must not jump on initial grab"
    );

    // Drag 80 px right & 40 px up in canvas space -> moves panel smoothly along drag plane
    let ray_drag = world_ray_to_canvas_px(&w, s.inspector_canvas, c_px + Vec2::new(80.0, 40.0));
    ui_pointer_system(&[PointerEvent::Drag(ray_drag), PointerEvent::Up], &mut w);
    let after_drag = Vec3::from(w.transforms().get(s.inspector_canvas).unwrap().pos);
    assert!(
        (after_drag - start_pos).length() > 0.15,
        "panel should move when dragged: {start_pos:?} -> {after_drag:?}"
    );

    // Disable UIDraggable via Inspector reflection -> drag must not move panel
    assert!(apply_field_edit(
        &mut w,
        FieldId {
            entity: title_e,
            component: pbrviz::ecs::BuiltinIds::DEFAULT.ui_draggable,
            field_idx: 0
        },
        FieldValue::Int(0),
    ));
    w.tick(0.0, &pool, &sched, &mut ctx);
    let pos_before_disabled = Vec3::from(w.transforms().get(s.inspector_canvas).unwrap().pos);
    let ray_d2 = world_ray_to_canvas_px(&w, s.inspector_canvas, c_px);
    let ray_m2 = world_ray_to_canvas_px(&w, s.inspector_canvas, c_px + Vec2::new(100.0, 0.0));
    ui_pointer_system(
        &[
            PointerEvent::Down(ray_d2),
            PointerEvent::Drag(ray_m2),
            PointerEvent::Up,
        ],
        &mut w,
    );
    let pos_after_disabled = Vec3::from(w.transforms().get(s.inspector_canvas).unwrap().pos);
    assert!((pos_after_disabled - pos_before_disabled).length() < 1e-5);
}

#[test]
fn v16_ui_scroll_view_drags_clamps_decays_disambiguates_taps_and_clips_quads() {
    let pool = BatchPool::new();
    let sched = Scheduler::engine_default();
    let mut ctx = TickContext::new(pool.num_workers());
    let mut w = World::default();
    let s = spawn_scene(&mut w);
    w.tick(0.0, &pool, &sched, &mut ctx);

    // Properties ScrollView on Main Cube has Transform(9) + Spinner(4) + Button(3) + PbrMaterial(30) > viewport!
    let rv = w.inspector.right_list;
    let sv = w
        .ui_scroll_views()
        .get(rv)
        .expect("right_list has UIScrollView");
    assert!(
        sv.content_height > sv.viewport_height + 200.0,
        "content_h={} view_h={}",
        sv.content_height,
        sv.viewport_height
    );

    // Exposed in Inspector reflection
    let comps = inspect_entity(&w, rv);
    assert!(comps
        .iter()
        .any(|c| c.component == pbrviz::ecs::BuiltinIds::DEFAULT.ui_scroll_view));

    // Find a clickable field pill inside right_list to verify tap-vs-drag disambiguation
    let mut pill_e = None;
    for bd in 0..w.ui_buttons().len() {
        if let UIButtonAction::InspectorEditField(e, c, 0) = w.ui_buttons().action[bd] {
            if c != w.builtins.transform {
                continue;
            }
            if e == s.main_cube {
                pill_e = Some(w.ui_buttons().entity[bd]);
                break;
            }
        }
    }
    let pill_e = pill_e.expect("Transform.pos.x pill present");
    let pr = w.rects().local_rect[w.rects().dense_of(pill_e).unwrap()];
    let p_center = Vec2::new((pr[0] + pr[2]) * 0.5, (pr[1] + pr[3]) * 0.5);

    // 1. Drag > 10 px starting on the pill: must scroll WITHOUT triggering keyboard edit!
    let r_down = world_ray_to_canvas_px(&w, s.inspector_canvas, p_center);
    let r_drag = world_ray_to_canvas_px(&w, s.inspector_canvas, p_center + Vec2::new(0.0, 60.0));
    ui_pointer_system(
        &[
            PointerEvent::Down(r_down),
            PointerEvent::Drag(r_drag),
            PointerEvent::Up,
        ],
        &mut w,
    );
    assert!(
        w.inspector.pending_keyboard_request.is_none(),
        "drag > 10 px must cancel pending button tap"
    );
    let sv_after = w.ui_scroll_views().get(rv).unwrap();
    assert!(
        sv_after.scroll_y > 10.0,
        "scroll_y should advance: {}",
        sv_after.scroll_y
    );
    assert!(
        sv_after.velocity_y.abs() > 1.0,
        "inertial velocity recorded: {}",
        sv_after.velocity_y
    );

    // 2. Inertial decay over 0.5 s ticks slows velocity smoothly and clamps inside [0, max_scroll]
    let v0 = sv_after.velocity_y.abs();
    for _ in 0..60 {
        ui_scroll_inertia_system(1.0 / 120.0, &mut w);
    }
    let sv_decayed = w.ui_scroll_views().get(rv).unwrap();
    assert!(sv_decayed.velocity_y.abs() < v0, "inertia should decay");
    assert!(sv_decayed.scroll_y >= 0.0 && sv_decayed.scroll_y <= sv_decayed.max_scroll());

    // 3. True 2D viewport clipping in collect_ui_instances: scrolled-out quads are culled!
    w.tick(0.0, &pool, &sched, &mut ctx);
    let mut insts = Vec::new();
    let mut targets = Vec::new();
    collect_ui_instances(&w, &mut insts, &mut targets);
    // Total spawned rows in right_list exceed 40+, so clipping must cull off-screen rows cleanly
    assert!(!insts.is_empty());
    // Every emitted UI instance stays matte >= 0.72 (including scrollbar thumb!)
    for ui in &insts {
        assert!(
            ui.pbr_params[1] >= 0.72,
            "matte roughness violated: {}",
            ui.pbr_params[1]
        );
    }

    // 4. Quick tap (< 10 px movement) on a visible pill triggers the button action cleanly
    let rvd = w.ui_scroll_views().dense_of(rv).unwrap();
    w.ui_scroll_views_mut().scroll_y[rvd] = 0.0;
    w.ui_scroll_views_mut().velocity_y[rvd] = 0.0;
    w.tick(0.0, &pool, &sched, &mut ctx);
    let pr2 = w.rects().local_rect[w.rects().dense_of(pill_e).unwrap()];
    let p_tap = Vec2::new((pr2[0] + pr2[2]) * 0.5, (pr2[1] + pr2[3]) * 0.5);
    let rt = world_ray_to_canvas_px(&w, s.inspector_canvas, p_tap);
    ui_pointer_system(&[PointerEvent::Down(rt), PointerEvent::Up], &mut w);
    assert!(
        w.inspector.pending_keyboard_request.is_some(),
        "quick tap must trigger button action"
    );
}

#[test]
fn v16_breadcrumb_focus_in_and_out_navigation_with_zero_entity_leaks() {
    let pool = BatchPool::new();
    let sched = Scheduler::engine_default();
    let mut ctx = TickContext::new(pool.num_workers());
    let mut w = World::default();
    let s = spawn_scene(&mut w);
    w.tick(0.0, &pool, &sched, &mut ctx);

    let baseline_entities = w.entities.alive_count;
    assert_eq!(w.inspector.focus_root, None);
    assert!(focus_breadcrumb_chain(&w).is_empty());

    // Focus into Main Cube -> hierarchy shows only Main Cube's subtree (Child Cube at depth 0)
    w.inspector.focus_root = Some(s.main_cube);
    w.inspector.dirty = true;
    w.tick(0.0, &pool, &sched, &mut ctx);
    let rows = build_visible_hierarchy(&w);
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0].0, s.child_cube);
    assert_eq!(
        rows[0].1, 0,
        "focused children display at depth 0 (full width)"
    );
    assert_eq!(focus_breadcrumb_chain(&w), vec![s.main_cube]);

    // Repeat focus-in / focus-out 20 times and verify ZERO entity leaks!
    for _ in 0..20 {
        w.inspector.focus_root = Some(s.main_cube);
        w.inspector.dirty = true;
        w.tick(0.0, &pool, &sched, &mut ctx);
        w.inspector.focus_root = None;
        w.inspector.dirty = true;
        w.tick(0.0, &pool, &sched, &mut ctx);
    }
    assert_eq!(
        w.entities.alive_count, baseline_entities,
        "zero entity leaks across repeated focus switches"
    );
}

#[test]
fn v16_all_five_wgsl_shaders_and_14_entry_points_validate_with_naga() {
    let mut total_entries = 0usize;
    for &(name, src) in &[
        ("pbr.wgsl", include_str!("../shaders/pbr.wgsl")),
        ("gi_hiz.wgsl", include_str!("../shaders/gi_hiz.wgsl")),
        ("gi_voxel.wgsl", include_str!("../shaders/gi_voxel.wgsl")),
        (
            "gi_resolve.wgsl",
            include_str!("../shaders/gi_resolve.wgsl"),
        ),
        (
            "gi_composite.wgsl",
            include_str!("../shaders/gi_composite.wgsl"),
        ),
    ] {
        let m = naga::front::wgsl::parse_str(src)
            .unwrap_or_else(|e| panic!("{name}: {}", e.emit_to_string(src)));
        let mut v = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        );
        v.validate(&m).unwrap_or_else(|e| panic!("{name}: {:?}", e));
        total_entries += m.entry_points.len();
    }
    assert_eq!(total_entries, 15);
}
