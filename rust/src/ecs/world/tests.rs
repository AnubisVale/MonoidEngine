use super::*;
use crate::error::EcsError;
use crate::scheduler::{BatchPool, Scheduler, TickContext};
use glam::{Quat, Vec3, Vec3A};

#[test]
fn entity_lifecycle_generation_recycling_and_typed_errors() {
    let mut w = World::default();
    let e1 = w.spawn();
    let e2 = w.spawn();
    assert!(w.entities.is_alive(e1));
    assert_eq!(
        w.try_get_transform(e1).unwrap_err(),
        EcsError::MissingComponent {
            entity: e1,
            component: "Transform"
        }
    );

    w.insert_transform(
        e1,
        Transform {
            pos: Vec3A::new(1.0, 2.0, 3.0),
            ..Default::default()
        },
    );
    w.insert_transform(
        e2,
        Transform {
            pos: Vec3A::new(4.0, 0.0, 0.0),
            ..Default::default()
        },
    );
    assert_eq!(
        w.try_get_transform(e1).unwrap().pos,
        Vec3A::new(1.0, 2.0, 3.0)
    );

    assert_eq!(w.try_set_parent(e1, e1), Err(EcsError::SelfParent(e1)));
    w.try_set_parent(e2, e1).expect("e2 under e1");
    assert_eq!(
        w.try_set_parent(e1, e2),
        Err(EcsError::ParentCycle {
            child: e1,
            parent: e2
        })
    );
    w.parenting().check_invariants().expect("valid tree");

    let kids: Vec<Entity> = w.parenting().children_of(e1).collect();
    assert_eq!(kids, vec![e2]);
    let ancs: Vec<Entity> = w.parenting().ancestors_of(e2).collect();
    assert!(ancs.contains(&e1));

    w.try_despawn(e1).expect("despawn e1");
    assert!(!w.entities.is_alive(e1));
    assert!(w.entities.is_alive(e2));
    w.try_despawn(e2).expect("despawn e2");
    assert!(!w.entities.is_alive(e2));
    assert_eq!(w.try_despawn(e1), Err(EcsError::DeadEntity(e1)));
    assert_eq!(
        w.try_get_transform(e1).unwrap_err(),
        EcsError::DeadEntity(e1)
    );

    let e3 = w.spawn();
    assert_ne!(e3, e1);
    assert!(w.entities.is_alive(e3));
}

#[test]
fn spinner_button_controller_and_world_tick() {
    let mut w = World::default();
    let root = w.spawn();
    w.insert_transform(root, Transform::default());
    w.insert_spinner(
        root,
        Spinner {
            axis: Vec3A::Y,
            speed: 1.5,
        },
    );
    w.insert_button(root, Button::default());
    w.insert_renderable(root, 0);

    let child = w.spawn();
    w.insert_transform(
        child,
        Transform {
            pos: Vec3A::new(1.0, 0.0, 0.0),
            ..Default::default()
        },
    );
    w.insert_renderable(child, 0);
    w.try_set_parent(child, root).unwrap();

    let player = w.spawn();
    w.insert_transform(
        player,
        Transform {
            pos: Vec3A::new(0.0, 1.0, 4.0),
            ..Default::default()
        },
    );
    w.insert_user_input(player);
    w.insert_controller(player, CharacterController::default());
    w.player = player;

    let mut pool = BatchPool::new();
    let sched = Scheduler::engine_default();
    let mut ctx = TickContext::new(pool.num_workers());

    if let Some(bd) = w.buttons().dense_of(root) {
        w.buttons_mut().toggled[bd] = 1;
    }
    let d = w.inputs().dense_of(player).unwrap();
    w.inputs_mut().look_delta[d] = glam::Vec2::new(0.2, 0.1);
    w.inputs_mut().move_axes[d] = glam::Vec2::new(0.5, 0.5);
    for _ in 0..20 {
        w.tick(1.0 / 60.0, &pool, &sched, &mut ctx);
    }
    assert!(w.buttons().morph_for_transform_entity(root.index) > 0.0);
    assert!(w.transforms().get(root).unwrap().rot != Quat::IDENTITY);

    assert!(w.remove_transform(child));
    assert!(!w.remove_transform(child));
    pool.shutdown();
}

#[test]
fn reparent_despawn_recursive_and_store_removals() {
    let mut w = World::default();
    let a = w.spawn();
    let b = w.spawn();
    let c = w.spawn();
    w.insert_transform(
        a,
        Transform {
            pos: Vec3A::new(2.0, 0.0, 0.0),
            ..Default::default()
        },
    );
    w.insert_transform(
        b,
        Transform {
            pos: Vec3A::new(3.0, 1.0, 0.0),
            ..Default::default()
        },
    );
    w.insert_transform(
        c,
        Transform {
            pos: Vec3A::new(1.0, 0.0, 0.0),
            ..Default::default()
        },
    );
    w.insert_spinner(
        b,
        Spinner {
            axis: Vec3A::Y,
            speed: 1.0,
        },
    );
    w.insert_button(b, Button::default());
    w.insert_renderable(b, 0);
    w.insert_user_input(b);
    w.insert_controller(b, CharacterController::default());

    w.try_set_parent(b, a).expect("parent b under a");
    w.try_set_parent(c, b).expect("parent c under b");

    let mut pool = BatchPool::new();
    let sched = Scheduler::engine_default();
    let mut ctx = TickContext::new(pool.num_workers());
    w.tick(1.0 / 60.0, &pool, &sched, &mut ctx);
    let bd = w.transforms().dense_of(b).unwrap();
    let world_b = w.transforms().world_mat[bd].w_axis.truncate();
    assert!((world_b - Vec3::new(5.0, 1.0, 0.0)).length() < 1e-2);

    // Remove individual components from stores
    assert!(w.spinners_mut().remove(b));
    assert!(w.buttons_mut().remove(b));
    assert!(w.renderables_mut().remove(b));
    assert!(w.controllers_mut().remove(b));
    assert!(w.inputs_mut().remove(b));

    // Despawn recursive cascades to entire subtree a -> b -> c
    assert_eq!(w.despawn_recursive(a), 3);
    assert!(!w.entities.is_alive(a));
    assert!(!w.entities.is_alive(b));
    assert!(!w.entities.is_alive(c));
    pool.shutdown();
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PluginPulse {
    rate: f32,
    enabled: bool,
    ticks: i32,
}

crate::define_soa_store!(
    PluginPulseStore,
    PluginPulse,
    {
        rate: f32,
        enabled: bool,
        ticks: i32,
    },
    reflect("PluginPulse") {
        "rate": crate::ecs::FieldKind::Float { min: 0.0, max: 60.0 } =>
            get(|s, d| crate::ecs::FieldValue::Float(s.rate[d])),
            set(|s, d, v| { s.rate[d] = v.as_f32().clamp(0.0, 60.0); }),
        "enabled": crate::ecs::FieldKind::Bool =>
            get(|s, d| crate::ecs::FieldValue::Int(i32::from(s.enabled[d]))),
            set(|s, d, v| { s.enabled[d] = v.as_i32() != 0; }),
        "ticks": readonly(crate::ecs::FieldKind::Int { min: 0, max: i32::MAX }) =>
            get(|s, d| crate::ecs::FieldValue::Int(s.ticks[d])),
    }
);

#[test]
fn runtime_plugin_store_reflection_scheduler_and_bitset_despawn() {
    use crate::ecs::{ComponentId, ComponentMask, FieldValue};
    use crate::inspector::{
        apply_field_edit, inspect_entity, read_field_value, try_apply_field_edit, FieldId,
    };
    use crate::scheduler::{BatchPool, Scheduler, SystemAccess, SystemId, TickContext};

    // Multi-word ComponentMask coverage across both u64 words
    let high_id = ComponentId(95);
    let mut mask = ComponentMask::from_ids(&[ComponentId(3), high_id]);
    assert_eq!(mask.count(), 2);
    assert!(mask.contains(ComponentId(3)));
    assert!(mask.contains(high_id));
    let collected: Vec<ComponentId> = mask.iter().collect();
    assert_eq!(collected, vec![ComponentId(3), high_id]);
    mask.remove(high_id);
    assert!(!mask.contains(high_id));
    assert_eq!((mask & ComponentMask::from_id(ComponentId(3))).count(), 1);

    // Register custom runtime plugin store on World
    let mut w = World::default();
    let pid = w.register_store(PluginPulseStore::new());
    assert_eq!(w.register_store(PluginPulseStore::new()), pid); // idempotent
    assert_eq!(w.component_id::<PluginPulseStore>(), Some(pid));

    let e = w.spawn();
    w.insert_transform(e, Transform::default());
    assert!(w.insert_component::<PluginPulseStore>(e, |s| {
        s.insert(
            e,
            PluginPulse {
                rate: 2.0,
                enabled: true,
                ticks: 0,
            },
        );
    }));
    assert!(w.entity_mask(e).contains(pid));
    assert_eq!(w.store::<PluginPulseStore>().get(e).unwrap().rate, 2.0);

    // Generic Inspector discovers and reflects the plugin store with zero changes to inspector/
    let comps = inspect_entity(&w, e);
    let pulse_comp = comps
        .iter()
        .find(|c| c.component == pid)
        .expect("plugin component inspected");
    assert_eq!(pulse_comp.name, "PluginPulse");
    assert_eq!(pulse_comp.fields.len(), 3);
    assert_eq!(pulse_comp.fields[0].name, "rate");
    assert_eq!(pulse_comp.fields[0].value, FieldValue::Float(2.0));
    assert!(!pulse_comp.fields[2].editable);

    // Edit via generic FieldId
    assert!(apply_field_edit(
        &mut w,
        FieldId {
            entity: e,
            component: pid,
            field_idx: 0
        },
        FieldValue::Float(12.5)
    ));
    assert_eq!(
        read_field_value(
            &w,
            FieldId {
                entity: e,
                component: pid,
                field_idx: 0
            }
        ),
        Some(FieldValue::Float(12.5))
    );
    // Read-only field returns EcsError::ReadOnlyField
    assert!(matches!(
        try_apply_field_edit(
            &mut w,
            FieldId {
                entity: e,
                component: pid,
                field_idx: 2
            },
            FieldValue::Int(99)
        ),
        Err(crate::error::EcsError::ReadOnlyField {
            component: "PluginPulse",
            field: "ticks"
        })
    ));

    // Schedule a custom plugin system keyed by pid's ComponentMask
    let pmask = ComponentMask::from_id(pid);
    let sched = Scheduler::build(vec![
        (
            SystemId::Custom(42),
            "plugin_pulse",
            SystemAccess::new(ComponentMask::TRANSFORM, pmask),
        ),
        (
            SystemId::TransformMatrix,
            "transform_matrix",
            SystemAccess::new(
                ComponentMask::TRANSFORM | ComponentMask::PARENTING,
                ComponentMask::TRANSFORM,
            ),
        ),
    ])
    .expect("plugin DAG valid");
    let pool = BatchPool::new();
    let mut ctx = TickContext::new(pool.num_workers());
    sched.run_tick_with(&mut w, &pool, &mut ctx, &mut |sys_id, world, _, _| {
        if sys_id == 42 {
            let s = world.store_by_id_as_mut::<PluginPulseStore>(pid);
            for t in &mut s.ticks {
                *t += 1;
            }
        }
    });
    assert_eq!(
        read_field_value(
            &w,
            FieldId {
                entity: e,
                component: pid,
                field_idx: 2
            }
        ),
        Some(FieldValue::Int(1))
    );

    // Targeted bitset despawn cleans up the plugin store automatically
    assert!(w.despawn(e));
    assert!(w.store::<PluginPulseStore>().is_empty());
    assert!(w.entity_mask(e).is_empty());
}
