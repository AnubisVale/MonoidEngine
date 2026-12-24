//! Physics & Collision Subsystem (SoA colliders, broadphase AABB, analytical fast-paths,
//! 3D GJK + EPA narrowphase, and collide-and-slide).

pub mod colliders;
pub mod gjk_epa;
pub mod world;

pub use colliders::{
    validate_box_collider, validate_capsule_collider, validate_sphere_collider, BoxCollider,
    BoxColliderStore, CapsuleCollider, CapsuleColliderStore, SphereCollider, SphereColliderStore,
    DEFAULT_LAYER_MASK,
};
pub use gjk_epa::{
    collide_shapes, gjk_epa, gjk_epa_with_scratch, Aabb, ContactManifold, ConvexShape, EpaScratch,
};
pub use world::{
    collect_world_colliders, entity_mover_shape, move_and_slide, overlap_query, PhysicsScratch,
    SlideResult, WorldColliderEntry,
};
