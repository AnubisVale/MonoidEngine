//! Two-pane in-world PBR Inspector canvas, hierarchy builder, and live tick system.

use std::collections::HashSet;

use glam::{Quat, Vec2, Vec3A};

use super::bridge::KeyboardEditRequest;
use super::reflect::{field_meta, inspect_entity, read_field_value, FieldDescriptor, FieldId};
use crate::ecs::{ComponentId, Entity, FieldValue, Transform, World};
use crate::scene::srgb_to_linear;
use crate::ui::{Canvas, RectTransform, TextAlign, UIButton, UIButtonAction, UIImage, UIText};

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
    let mut cur = world
        .inspector
        .focus_root
        .filter(|&e| world.entities.is_alive(e));
    let mut guard = 0usize;
    while let Some(e) = cur {
        chain.push(e);
        cur = world.parent_of(e);
        guard += 1;
        if guard > 64 {
            break;
        }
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
    if let Some(focus) = world
        .inspector
        .focus_root
        .filter(|&e| world.entities.is_alive(e))
    {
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
            let e = Entity {
                index: idx as u32,
                generation: gen,
            };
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
    let Some(meta) = field_meta(world, id.component, id.field_idx) else {
        return;
    };
    if !meta.editable {
        return;
    }
    let Some(val) = read_field_value(world, id) else {
        return;
    };
    let comp_name = world
        .store_by_id(id.component)
        .map_or("<unknown>", |s| s.type_name());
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

mod canvas;
mod rebuild;

pub use canvas::spawn_inspector_canvas;
use rebuild::{rebuild_breadcrumb_bar, rebuild_hierarchy_rows, rebuild_property_rows};

/// Rebuild dynamic Inspector rows + breadcrumb bar when hierarchy / collapse / focus / selection changes.
pub fn rebuild_inspector_ui(world: &mut World) {
    if world.inspector.canvas.is_null() || !world.entities.is_alive(world.inspector.canvas) {
        return;
    }

    for e in std::mem::take(&mut world.inspector.dynamic_breadcrumbs) {
        world.despawn_recursive(e);
    }
    for e in std::mem::take(&mut world.inspector.dynamic_left) {
        world.despawn_recursive(e);
    }
    for e in std::mem::take(&mut world.inspector.dynamic_right) {
        world.despawn_recursive(e);
    }
    world.inspector.live_field_texts.clear();

    if let Some(f) = world.inspector.focus_root {
        if !world.entities.is_alive(f) {
            world.inspector.focus_root = None;
        }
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
                            FieldValue::Float(v) => {
                                let _ = write!(s, "{v:.2}");
                            }
                            FieldValue::Int(v) => {
                                let _ = write!(s, "{v}");
                            }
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
    use crate::inspector::{
        apply_field_edit, field_edit_queue, try_apply_field_edit, FieldEdit, KeyboardRequestMailbox,
    };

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
        w.insert_spinner(
            e,
            Spinner {
                axis: Vec3A::Y,
                speed: 1.5,
            },
        );
        w.insert_button(e, Button::default());
        w.insert_controller(e, CharacterController::default());

        let comps = inspect_entity(&w, e);
        assert!(comps.len() >= 4);
        assert!(comps
            .iter()
            .any(|c| c.name == "Transform" && c.fields.len() == 9));
        assert!(comps
            .iter()
            .any(|c| c.name == "Spinner" && c.fields.len() == 4));

        // Edit Transform pos.x and rot.y via ComponentId
        let tid = w.builtins.transform;
        assert!(apply_field_edit(
            &mut w,
            FieldId {
                entity: e,
                component: tid,
                field_idx: 0
            },
            FieldValue::Float(4.5)
        ));
        assert_eq!(
            read_field_value(
                &w,
                FieldId {
                    entity: e,
                    component: tid,
                    field_idx: 0
                }
            ),
            Some(FieldValue::Float(4.5))
        );

        // Non-finite rejected with InvalidValue
        let err = try_apply_field_edit(
            &mut w,
            FieldId {
                entity: e,
                component: tid,
                field_idx: 0,
            },
            FieldValue::Float(f32::NAN),
        );
        assert!(matches!(
            err,
            Err(crate::error::EcsError::InvalidValue { .. })
        ));

        // Dead entity rejected with DeadEntity
        w.despawn(e);
        let dead_err = try_apply_field_edit(
            &mut w,
            FieldId {
                entity: e,
                component: tid,
                field_idx: 0,
            },
            FieldValue::Float(1.0),
        );
        assert!(matches!(
            dead_err,
            Err(crate::error::EcsError::DeadEntity(_))
        ));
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
            id: FieldId {
                entity: Entity {
                    index: 1,
                    generation: 0,
                },
                component: ComponentId(0),
                field_idx: 0,
            },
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
        request_field_keyboard_edit(
            &mut w,
            FieldId {
                entity: root,
                component: tid,
                field_idx: 0,
            },
        );
        assert!(w.inspector.pending_keyboard_request.is_some());
    }
}
