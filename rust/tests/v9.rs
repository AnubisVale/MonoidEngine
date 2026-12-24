use glam::{Vec2, Vec3};
use pbrviz::ecs::*;
use pbrviz::engine::spawn_scene;
use pbrviz::inspector::*;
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
fn name_store_insert_get_remove_and_despawn_cleanup() {
    let mut w = World::default();
    let a = w.spawn();
    let b = w.spawn();
    w.insert_name(a, "Alpha");
    w.insert_name(b, "Beta");
    assert_eq!(w.names().get(a), Some("Alpha"));
    assert_eq!(w.names().get(b), Some("Beta"));
    w.insert_name(a, "Alpha2");
    assert_eq!(w.names().get(a), Some("Alpha2"));

    assert!(w.despawn(a));
    assert_eq!(w.names().get(a), None);
    assert_eq!(w.names().get(b), Some("Beta"));

    // Re-spawn into recycled slot: must not inherit old name
    let c = w.spawn();
    assert_eq!(c.index, a.index);
    assert_eq!(w.names().get(c), None);
    assert_eq!(w.names().display_name(c), format!("Entity #{}", c.index));
}

#[test]
fn static_field_reflection_read_write_all_components() {
    let mut w = World::default();
    let s = spawn_scene(&mut w);

    // Transform: pos, rot (Euler deg), scale
    assert!(apply_field_edit(
        &mut w,
        FieldId {
            entity: s.main_cube,
            component: pbrviz::ecs::BuiltinIds::DEFAULT.transform,
            field_idx: 0
        },
        FieldValue::Float(1.25)
    ));
    assert!(apply_field_edit(
        &mut w,
        FieldId {
            entity: s.main_cube,
            component: pbrviz::ecs::BuiltinIds::DEFAULT.transform,
            field_idx: 4
        },
        FieldValue::Float(45.0)
    ));
    assert!(apply_field_edit(
        &mut w,
        FieldId {
            entity: s.main_cube,
            component: pbrviz::ecs::BuiltinIds::DEFAULT.transform,
            field_idx: 6
        },
        FieldValue::Float(2.0)
    ));
    let td = w.transforms().dense_of(s.main_cube).unwrap();
    assert!((w.transforms().pos[td].x - 1.25).abs() < 1e-5);
    assert!((w.transforms().scale[td].x - 2.0).abs() < 1e-5);
    if let Some(FieldValue::Float(deg)) = read_field_value(
        &w,
        FieldId {
            entity: s.main_cube,
            component: pbrviz::ecs::BuiltinIds::DEFAULT.transform,
            field_idx: 4,
        },
    ) {
        assert!((deg - 45.0).abs() < 0.1, "rot.y deg={deg}");
    } else {
        panic!("expected float");
    }

    // Spinner: axis re-normalized + speed
    assert!(apply_field_edit(
        &mut w,
        FieldId {
            entity: s.main_cube,
            component: pbrviz::ecs::BuiltinIds::DEFAULT.spinner,
            field_idx: 0
        },
        FieldValue::Float(3.0)
    ));
    assert!(apply_field_edit(
        &mut w,
        FieldId {
            entity: s.main_cube,
            component: pbrviz::ecs::BuiltinIds::DEFAULT.spinner,
            field_idx: 3
        },
        FieldValue::Float(4.5)
    ));
    let sd = w.spinners().dense_of(s.main_cube).unwrap();
    assert!(
        (w.spinners().axis[sd].length() - 1.0).abs() < 1e-5,
        "spinner axis normalized"
    );
    assert!((w.spinners().speed[sd] - 4.5).abs() < 1e-5);

    // Button: toggled int + transition_speed
    assert!(apply_field_edit(
        &mut w,
        FieldId {
            entity: s.main_cube,
            component: pbrviz::ecs::BuiltinIds::DEFAULT.button,
            field_idx: 0
        },
        FieldValue::Int(1)
    ));
    assert!(apply_field_edit(
        &mut w,
        FieldId {
            entity: s.main_cube,
            component: pbrviz::ecs::BuiltinIds::DEFAULT.button,
            field_idx: 1
        },
        FieldValue::Float(5.0)
    ));
    let bd = w.buttons().dense_of(s.main_cube).unwrap();
    assert_eq!(w.buttons().toggled[bd], 1);
    assert!((w.buttons().transition_speed[bd] - 5.0).abs() < 1e-5);

    // CharacterController: move_speed + +/-85 deg pitch clamp enforced on edit!
    assert!(apply_field_edit(
        &mut w,
        FieldId {
            entity: s.player,
            component: pbrviz::ecs::BuiltinIds::DEFAULT.character_controller,
            field_idx: 0
        },
        FieldValue::Float(9.0)
    ));
    assert!(apply_field_edit(
        &mut w,
        FieldId {
            entity: s.player,
            component: pbrviz::ecs::BuiltinIds::DEFAULT.character_controller,
            field_idx: 3
        },
        FieldValue::Float(250.0)
    ));
    let cd = w.controllers().dense_of(s.player).unwrap();
    assert!((w.controllers().move_speed[cd] - 9.0).abs() < 1e-5);
    assert_eq!(
        w.controllers().pitch[cd],
        MAX_PITCH,
        "pitch clamped at +85 deg"
    );

    assert!(apply_field_edit(
        &mut w,
        FieldId {
            entity: s.player,
            component: pbrviz::ecs::BuiltinIds::DEFAULT.character_controller,
            field_idx: 3
        },
        FieldValue::Float(-250.0)
    ));
    assert_eq!(
        w.controllers().pitch[cd],
        MIN_PITCH,
        "pitch clamped at -85 deg"
    );

    // Read-only Parenting fields reject edits
    assert!(!apply_field_edit(
        &mut w,
        FieldId {
            entity: s.main_cube,
            component: pbrviz::ecs::BuiltinIds::DEFAULT.parenting,
            field_idx: 0
        },
        FieldValue::Int(5)
    ));

    // Inspect returns Transform, Spinner, Button, Parenting, Renderable on main_cube
    let comps = inspect_entity(&w, s.main_cube);
    let kinds: Vec<ComponentId> = comps.iter().map(|c| c.component).collect();
    assert!(kinds.contains(&pbrviz::ecs::BuiltinIds::DEFAULT.transform));
    assert!(kinds.contains(&pbrviz::ecs::BuiltinIds::DEFAULT.spinner));
    assert!(kinds.contains(&pbrviz::ecs::BuiltinIds::DEFAULT.button));
    assert!(kinds.contains(&pbrviz::ecs::BuiltinIds::DEFAULT.parenting));
    assert!(kinds.contains(&pbrviz::ecs::BuiltinIds::DEFAULT.mesh_renderer));
}

#[test]
fn inspector_hierarchy_collapse_expand_and_selection() {
    let pool = BatchPool::new();
    let sched = Scheduler::engine_default();
    let mut ctx = TickContext::new(pool.num_workers());
    let mut w = World::default();
    let s = spawn_scene(&mut w);
    w.tick(0.0, &pool, &sched, &mut ctx);

    // Default: Main Cube expanded (shows Child Cube), Inspector collapsed
    let rows = build_visible_hierarchy(&w);
    let ents: Vec<Entity> = rows.iter().map(|r| r.0).collect();
    assert!(ents.contains(&s.main_cube));
    assert!(
        ents.contains(&s.child_cube),
        "Main Cube starts expanded so Child Cube is visible"
    );
    assert!(ents.contains(&s.player));
    assert!(ents.contains(&s.inspector_canvas));

    // Collapse Main Cube -> Child Cube disappears
    w.inspector.collapsed.insert(s.main_cube);
    w.inspector.dirty = true;
    w.tick(0.0, &pool, &sched, &mut ctx);
    let rows2 = build_visible_hierarchy(&w);
    assert!(
        !rows2.iter().any(|r| r.0 == s.child_cube),
        "Child Cube hidden when Main Cube collapsed"
    );

    // Expand Main Cube -> Child Cube returns
    w.inspector.collapsed.remove(&s.main_cube);
    w.inspector.dirty = true;
    w.tick(0.0, &pool, &sched, &mut ctx);
    let rows3 = build_visible_hierarchy(&w);
    assert!(
        rows3.iter().any(|r| r.0 == s.child_cube),
        "Child Cube visible again"
    );

    // Expand Inspector -> its child UI hierarchy appears
    w.inspector.collapsed.remove(&s.inspector_canvas);
    let rows4 = build_visible_hierarchy(&w);
    assert!(
        rows4.len() > rows3.len() + 5,
        "expanding Inspector reveals its child UI hierarchy"
    );
}

#[test]
fn inspector_field_pill_click_emits_keyboard_request_and_queue_applies_edit() {
    let pool = BatchPool::new();
    let sched = Scheduler::engine_default();
    let mut ctx = TickContext::new(pool.num_workers());
    let mut w = World::default();
    let s = spawn_scene(&mut w);
    w.tick(0.0, &pool, &sched, &mut ctx);

    // Find the clickable UIButton pill for Main Cube's Transform.pos.x (component=0, field_idx=0)
    let mut pill_entity = None;
    for bd in 0..w.ui_buttons().len() {
        if let UIButtonAction::InspectorEditField(e, c, 0) = w.ui_buttons().action[bd] {
            if c != w.builtins.transform {
                continue;
            }
            if e == s.main_cube {
                pill_entity = Some(w.ui_buttons().entity[bd]);
                break;
            }
        }
    }
    let pill = pill_entity.expect("Transform.pos.x field pill should exist in Inspector");
    let r = w.rects().local_rect[w.rects().dense_of(pill).unwrap()];
    let center = Vec2::new((r[0] + r[2]) * 0.5, (r[1] + r[3]) * 0.5);

    // Click the 3D field pill on the angled Inspector Canvas via world-space ray
    let ray = world_ray_to_canvas_px(&w, s.inspector_canvas, center);
    ui_pointer_system(&[PointerEvent::Down(ray), PointerEvent::Up], &mut w);

    // Verify KeyboardEditRequest emitted with exact FieldId and current value
    let req = w
        .inspector
        .pending_keyboard_request
        .take()
        .expect("keyboard edit request emitted");
    assert_eq!(req.entity_idx, s.main_cube.index);
    assert_eq!(req.entity_gen, s.main_cube.generation);
    assert_eq!(
        req.component,
        pbrviz::ecs::BuiltinIds::DEFAULT.transform.raw()
    );
    assert_eq!(req.field_idx, 0);
    assert!(!req.is_int);
    assert_eq!(req.current_text, "0.00");
    assert!(req.label.contains("Main Cube") && req.label.contains("pos.x"));

    // Verify KeyboardRequestMailbox round-trip
    let mailbox = KeyboardRequestMailbox::new();
    assert!(mailbox.take_pending().is_none());
    mailbox.publish(req.clone());
    assert_eq!(mailbox.take_pending(), Some(req));
    assert!(mailbox.take_pending().is_none());

    // Push a FieldEdit through the lock-free FieldEditQueue, drain, apply, and verify live text updates!
    let (tx, rx) = field_edit_queue();
    assert!(tx.push(FieldEdit {
        id: FieldId {
            entity: s.main_cube,
            component: pbrviz::ecs::BuiltinIds::DEFAULT.transform,
            field_idx: 0
        },
        value: FieldValue::Float(3.75),
    }));
    let mut drained = Vec::new();
    rx.drain(&mut drained);
    assert_eq!(drained.len(), 1);
    assert!(apply_field_edit(&mut w, drained[0].id, drained[0].value));
    let td = w.transforms().dense_of(s.main_cube).unwrap();
    assert!((w.transforms().pos[td].x - 3.75).abs() < 1e-5);

    // Trigger 15 Hz live value refresh and confirm Inspector pill text shows "3.75"
    w.inspector.refresh_tick = 7;
    w.tick(0.0, &pool, &sched, &mut ctx);
    let txt_e = w
        .inspector
        .live_field_texts
        .iter()
        .find(|(fid, _, _)| {
            *fid == FieldId {
                entity: s.main_cube,
                component: pbrviz::ecs::BuiltinIds::DEFAULT.transform,
                field_idx: 0,
            }
        })
        .map(|&(_, te, _)| te)
        .expect("live text entry for pos.x");
    assert_eq!(
        w.ui_texts().text[w.ui_texts().dense_of(txt_e).unwrap()],
        "3.75"
    );
}
