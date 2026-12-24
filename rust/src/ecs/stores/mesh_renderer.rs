//! MeshRenderer SoA component store.

use super::super::reflect::{FieldKind, FieldValue};
use crate::mesh;

// ---------------------------------------------------------------- MeshRenderer (SoA)

/// Renders an entity using a generational `MeshHandle` stored in `World::meshes`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MeshRenderer {
    pub mesh: mesh::MeshHandle,
    pub visible: bool,
    pub cast_shadows: bool,
}

impl Default for MeshRenderer {
    fn default() -> Self {
        Self {
            mesh: mesh::MeshHandle::new(0, 1),
            visible: true,
            cast_shadows: true,
        }
    }
}

impl MeshRenderer {
    #[inline]
    pub const fn new(mesh: mesh::MeshHandle) -> Self {
        Self {
            mesh,
            visible: true,
            cast_shadows: true,
        }
    }
}

crate::define_soa_store!(MeshRendererStore, MeshRenderer, {
    mesh: mesh::MeshHandle,
    visible: bool,
    cast_shadows: bool,
}, reflect("MeshRenderer") {
    "mesh_index": FieldKind::Int { min: 0, max: 1024 } =>
        get(|s, d| FieldValue::Int(s.mesh[d].index as i32)),
        set(|s, d, v| {
            let idx = v.as_i32().max(0) as u32;
            let generation = s.mesh[d].generation.max(1);
            s.mesh[d] = mesh::MeshHandle::new(idx, generation);
        }),
    "visible": FieldKind::Bool =>
        get(|s, d| FieldValue::Int(i32::from(s.visible[d]))),
        set(|s, d, v| { s.visible[d] = v.as_i32() != 0; }),
    "cast_shadows": FieldKind::Bool =>
        get(|s, d| FieldValue::Int(i32::from(s.cast_shadows[d]))),
        set(|s, d, v| { s.cast_shadows[d] = v.as_i32() != 0; }),
});

/// Compatibility alias for legacy code referencing `RenderableStore`.
pub type RenderableStore = MeshRendererStore;
