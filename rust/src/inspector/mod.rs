//! In-world PBR Inspector: generic reflection over `World`'s `ErasedStore` registry,
//! lock-free keyboard edit bridge, and two-pane hierarchy/property UI canvas.

pub mod bridge;
pub mod name_store;
pub mod reflect;
pub mod ui_builder;

pub use bridge::{
    field_edit_queue, FieldEdit, FieldEditConsumer, FieldEditProducer, KeyboardEditRequest,
    KeyboardRequestMailbox,
};
pub use crate::ecs::{ComponentId, FieldKind, FieldMeta, FieldValue};
pub use crate::scene::{GI_FIELDS, LIGHT_FIELDS, MAT_FIELDS, SKY_FIELDS};
pub use name_store::NameStore;
pub use reflect::{
    apply_field_edit, field_meta, inspect_entity, read_field_value, try_apply_field_edit,
    ComponentInspect, FieldDescriptor, FieldId,
};
pub use ui_builder::{
    build_visible_hierarchy, focus_breadcrumb_chain, inspector_tick_system, rebuild_inspector_ui,
    request_field_keyboard_edit, spawn_inspector_canvas, InspectorState,
};
