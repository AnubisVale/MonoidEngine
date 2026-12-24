//! Generic component reflection bridge over `World`'s `ErasedStore` registry.
//!
//! Knows nothing about specific component types: queries `world.components_on(entity)`,
//! reads `store.type_name()`, `store.field_schema()`, and `store.read_field(...)`, and applies
//! edits through `store.write_field(...)`. Runtime plugin components appear automatically.

use crate::ecs::{ComponentId, Entity, FieldKind, FieldMeta, FieldValue, World};
use crate::error::EcsError;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct FieldId {
    pub entity: Entity,
    pub component: ComponentId,
    pub field_idx: u8,
}

#[derive(Clone, Copy, Debug)]
pub struct FieldDescriptor {
    pub id: FieldId,
    pub name: &'static str,
    pub kind: FieldKind,
    pub value: FieldValue,
    pub editable: bool,
}

#[derive(Clone, Debug)]
pub struct ComponentInspect {
    pub component: ComponentId,
    pub name: &'static str,
    pub fields: Vec<FieldDescriptor>,
}

/// Look up static field metadata for `(component, field_idx)` from the registered store.
pub fn field_meta(world: &World, component: ComponentId, field_idx: u8) -> Option<FieldMeta> {
    let store = world.store_by_id(component)?;
    store.field_schema().get(field_idx as usize).copied()
}

/// Read a single reflected field value from `world`.
pub fn read_field_value(world: &World, id: FieldId) -> Option<FieldValue> {
    if !world.entities.is_alive(id.entity) {
        return None;
    }
    world
        .store_by_id(id.component)?
        .read_field(id.entity, id.field_idx)
}

/// Inspect all inspectable components and live fields on an entity via its presence bitset.
pub fn inspect_entity(world: &World, entity: Entity) -> Vec<ComponentInspect> {
    if !world.entities.is_alive(entity) {
        return Vec::new();
    }
    let mut out = Vec::new();
    for comp_id in world.components_on(entity) {
        let Some(store) = world.store_by_id(comp_id) else {
            continue;
        };
        if !store.inspectable() {
            continue;
        }
        let schema = store.field_schema();
        let mut fields = Vec::with_capacity(schema.len());
        for (i, meta) in schema.iter().enumerate() {
            let field_idx = i as u8;
            if let Some(value) = store.read_field(entity, field_idx) {
                fields.push(FieldDescriptor {
                    id: FieldId {
                        entity,
                        component: comp_id,
                        field_idx,
                    },
                    name: meta.name,
                    kind: meta.kind,
                    value,
                    editable: meta.editable,
                });
            }
        }
        out.push(ComponentInspect {
            component: comp_id,
            name: store.type_name(),
            fields,
        });
    }
    out
}

/// Typed fallible field edit routed generically through `ErasedStore::write_field`.
pub fn try_apply_field_edit(
    world: &mut World,
    id: FieldId,
    val: FieldValue,
) -> Result<(), EcsError> {
    if !world.entities.is_alive(id.entity) {
        return Err(EcsError::DeadEntity(id.entity));
    }
    if !val.is_finite() {
        return Err(EcsError::InvalidValue {
            field: "field_value",
            reason: "value must be finite".into(),
        });
    }
    let Some(store) = world.store_by_id_mut(id.component) else {
        return Err(EcsError::InvalidField {
            component: "<unknown>",
            field_idx: id.field_idx,
        });
    };
    store.write_field(id.entity, id.field_idx, val)?;
    if id.component == world.builtins.transform {
        world.parenting_mut().dirty = true;
    }
    Ok(())
}

/// Apply a numeric field edit generically to the entity's registered component store.
pub fn apply_field_edit(world: &mut World, id: FieldId, val: FieldValue) -> bool {
    try_apply_field_edit(world, id, val).is_ok()
}
