//! Sparse-set, Structure-of-Arrays (SoA) ECS with dynamic `ComponentId`-indexed
//! `ErasedStore` registry, 128-bit per-entity presence bitsets, and declarative reflection.

pub mod entity;
pub mod hierarchy;
pub mod macros;
pub mod reflect;
pub mod registry;
pub mod stores;
pub mod world;

pub use entity::{
    sparse_lookup, sparse_set, Entity, EntityPool, SparseSet, CHUNK, NONE, PARALLEL_THRESHOLD,
};
pub use hierarchy::{AncestorsIter, ChildrenIter, HierarchyError, ParentingStore};
pub use reflect::{FieldKind, FieldMeta, FieldValue};
pub use registry::{
    ComponentId, ComponentMask, ComponentMaskIter, ComponentRegistry, ErasedStore, MAX_COMPONENTS,
};
pub use stores::{
    button_morph_system, button_raycast_system, character_controller_system,
    character_controller_system_ex, input_ingest_system, smoothstep01, spinner_system,
    transform_matrix_system, Button, ButtonStore, CharacterController, CharacterControllerStore,
    MeshRenderer, MeshRendererStore, RenderableStore, SendPtr, Spinner, SpinnerStore, Transform,
    TransformStore, UserInputStore, MAX_PITCH, MIN_PITCH, PITCH_LIMIT,
};
pub use world::{BuiltinIds, World};
