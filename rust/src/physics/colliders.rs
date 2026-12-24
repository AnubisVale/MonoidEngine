//! Sparse-set SoA collider components with declarative reflection and validation.

use crate::define_soa_store;
use crate::ecs::{FieldKind, FieldValue};

pub const DEFAULT_LAYER_MASK: u32 = 0xFFFF_FFFF;

// ------------------------------------------------------------------ Collider Components (SoA)

#[derive(Clone, Copy, Debug)]
pub struct BoxCollider {
    pub center: [f32; 3],
    pub half_extents: [f32; 3],
    pub is_trigger: bool,
    pub enabled: bool,
    pub layer_mask: u32,
}

impl Default for BoxCollider {
    fn default() -> Self {
        Self {
            center: [0.0; 3],
            half_extents: [0.5; 3],
            is_trigger: false,
            enabled: true,
            layer_mask: DEFAULT_LAYER_MASK,
        }
    }
}

impl BoxCollider {
    /// Box collider whose local half-extents match `crate::mesh::morph_mesh()` (`CUBE_HALF = 0.72`).
    /// Scaling an entity by `Transform.scale` scales both the rendered chamfered cube and this
    /// collider identically so visual and physical bounds match to floating-point precision.
    pub fn for_cube_mesh() -> Self {
        Self {
            half_extents: [crate::mesh::CUBE_HALF; 3],
            ..Default::default()
        }
    }
}

define_soa_store!(BoxColliderStore, BoxCollider, {
    center: [f32; 3],
    half_extents: [f32; 3],
    is_trigger: bool,
    enabled: bool,
    layer_mask: u32,
}, reflect("BoxCollider") {
    "cen_x": FieldKind::Float { min: -1000.0, max: 1000.0 } => get(|s, d| FieldValue::Float(s.center[d][0])), set(|s, d, v| { s.center[d][0] = v.as_f32().clamp(-1000.0, 1000.0); }),
    "cen_y": FieldKind::Float { min: -1000.0, max: 1000.0 } => get(|s, d| FieldValue::Float(s.center[d][1])), set(|s, d, v| { s.center[d][1] = v.as_f32().clamp(-1000.0, 1000.0); }),
    "cen_z": FieldKind::Float { min: -1000.0, max: 1000.0 } => get(|s, d| FieldValue::Float(s.center[d][2])), set(|s, d, v| { s.center[d][2] = v.as_f32().clamp(-1000.0, 1000.0); }),
    "ext_x": FieldKind::Float { min: 0.001, max: 1000.0 } => get(|s, d| FieldValue::Float(s.half_extents[d][0])), set(|s, d, v| { s.half_extents[d][0] = v.as_f32().clamp(0.001, 1000.0); }),
    "ext_y": FieldKind::Float { min: 0.001, max: 1000.0 } => get(|s, d| FieldValue::Float(s.half_extents[d][1])), set(|s, d, v| { s.half_extents[d][1] = v.as_f32().clamp(0.001, 1000.0); }),
    "ext_z": FieldKind::Float { min: 0.001, max: 1000.0 } => get(|s, d| FieldValue::Float(s.half_extents[d][2])), set(|s, d, v| { s.half_extents[d][2] = v.as_f32().clamp(0.001, 1000.0); }),
    "trigger": FieldKind::Bool => get(|s, d| FieldValue::Int(i32::from(s.is_trigger[d]))), set(|s, d, v| { s.is_trigger[d] = v.as_i32() != 0; }),
    "enabled": FieldKind::Bool => get(|s, d| FieldValue::Int(i32::from(s.enabled[d]))), set(|s, d, v| { s.enabled[d] = v.as_i32() != 0; }),
    "layer": FieldKind::Int { min: 0, max: i32::MAX } => get(|s, d| FieldValue::Int(s.layer_mask[d] as i32)), set(|s, d, v| { s.layer_mask[d] = v.as_i32() as u32; }),
});

#[derive(Clone, Copy, Debug)]
pub struct SphereCollider {
    pub center: [f32; 3],
    pub radius: f32,
    pub is_trigger: bool,
    pub enabled: bool,
    pub layer_mask: u32,
}

impl Default for SphereCollider {
    fn default() -> Self {
        Self {
            center: [0.0; 3],
            radius: 0.5,
            is_trigger: false,
            enabled: true,
            layer_mask: DEFAULT_LAYER_MASK,
        }
    }
}

define_soa_store!(SphereColliderStore, SphereCollider, {
    center: [f32; 3],
    radius: f32,
    is_trigger: bool,
    enabled: bool,
    layer_mask: u32,
}, reflect("SphereCollider") {
    "cen_x": FieldKind::Float { min: -1000.0, max: 1000.0 } => get(|s, d| FieldValue::Float(s.center[d][0])), set(|s, d, v| { s.center[d][0] = v.as_f32().clamp(-1000.0, 1000.0); }),
    "cen_y": FieldKind::Float { min: -1000.0, max: 1000.0 } => get(|s, d| FieldValue::Float(s.center[d][1])), set(|s, d, v| { s.center[d][1] = v.as_f32().clamp(-1000.0, 1000.0); }),
    "cen_z": FieldKind::Float { min: -1000.0, max: 1000.0 } => get(|s, d| FieldValue::Float(s.center[d][2])), set(|s, d, v| { s.center[d][2] = v.as_f32().clamp(-1000.0, 1000.0); }),
    "radius": FieldKind::Float { min: 0.001, max: 1000.0 } => get(|s, d| FieldValue::Float(s.radius[d])), set(|s, d, v| { s.radius[d] = v.as_f32().clamp(0.001, 1000.0); }),
    "trigger": FieldKind::Bool => get(|s, d| FieldValue::Int(i32::from(s.is_trigger[d]))), set(|s, d, v| { s.is_trigger[d] = v.as_i32() != 0; }),
    "enabled": FieldKind::Bool => get(|s, d| FieldValue::Int(i32::from(s.enabled[d]))), set(|s, d, v| { s.enabled[d] = v.as_i32() != 0; }),
    "layer": FieldKind::Int { min: 0, max: i32::MAX } => get(|s, d| FieldValue::Int(s.layer_mask[d] as i32)), set(|s, d, v| { s.layer_mask[d] = v.as_i32() as u32; }),
});

/// Capsule aligned along local +Y: inner segment spans `[-half_height, +half_height]`,
/// total height = `2 * (half_height + radius)`.
#[derive(Clone, Copy, Debug)]
pub struct CapsuleCollider {
    pub center: [f32; 3],
    pub radius: f32,
    pub half_height: f32,
    pub is_trigger: bool,
    pub enabled: bool,
    pub layer_mask: u32,
}

impl Default for CapsuleCollider {
    fn default() -> Self {
        Self {
            center: [0.0; 3],
            radius: 0.30,
            half_height: 0.45,
            is_trigger: false,
            enabled: true,
            layer_mask: DEFAULT_LAYER_MASK,
        }
    }
}

define_soa_store!(CapsuleColliderStore, CapsuleCollider, {
    center: [f32; 3],
    radius: f32,
    half_height: f32,
    is_trigger: bool,
    enabled: bool,
    layer_mask: u32,
}, reflect("CapsuleCollider") {
    "cen_x": FieldKind::Float { min: -1000.0, max: 1000.0 } => get(|s, d| FieldValue::Float(s.center[d][0])), set(|s, d, v| { s.center[d][0] = v.as_f32().clamp(-1000.0, 1000.0); }),
    "cen_y": FieldKind::Float { min: -1000.0, max: 1000.0 } => get(|s, d| FieldValue::Float(s.center[d][1])), set(|s, d, v| { s.center[d][1] = v.as_f32().clamp(-1000.0, 1000.0); }),
    "cen_z": FieldKind::Float { min: -1000.0, max: 1000.0 } => get(|s, d| FieldValue::Float(s.center[d][2])), set(|s, d, v| { s.center[d][2] = v.as_f32().clamp(-1000.0, 1000.0); }),
    "radius": FieldKind::Float { min: 0.001, max: 1000.0 } => get(|s, d| FieldValue::Float(s.radius[d])), set(|s, d, v| { s.radius[d] = v.as_f32().clamp(0.001, 1000.0); }),
    "half_h": FieldKind::Float { min: 0.0, max: 1000.0 } => get(|s, d| FieldValue::Float(s.half_height[d])), set(|s, d, v| { s.half_height[d] = v.as_f32().clamp(0.0, 1000.0); }),
    "trigger": FieldKind::Bool => get(|s, d| FieldValue::Int(i32::from(s.is_trigger[d]))), set(|s, d, v| { s.is_trigger[d] = v.as_i32() != 0; }),
    "enabled": FieldKind::Bool => get(|s, d| FieldValue::Int(i32::from(s.enabled[d]))), set(|s, d, v| { s.enabled[d] = v.as_i32() != 0; }),
    "layer": FieldKind::Int { min: 0, max: i32::MAX } => get(|s, d| FieldValue::Int(s.layer_mask[d] as i32)), set(|s, d, v| { s.layer_mask[d] = v.as_i32() as u32; }),
});

/// Validate a BoxCollider returning PhysicsError on non-finite or non-positive extents.
pub fn validate_box_collider(c: &BoxCollider) -> Result<(), crate::error::PhysicsError> {
    if c.half_extents.iter().any(|&v| !v.is_finite() || v <= 0.0) {
        return Err(crate::error::PhysicsError::InvalidShape {
            shape: "Box",
            detail: format!("half_extents {:?} must be finite and > 0", c.half_extents),
        });
    }
    if c.layer_mask == 0 {
        return Err(crate::error::PhysicsError::InvalidLayerMask);
    }
    Ok(())
}

/// Validate a SphereCollider returning PhysicsError on invalid radius.
pub fn validate_sphere_collider(c: &SphereCollider) -> Result<(), crate::error::PhysicsError> {
    if !c.radius.is_finite() || c.radius <= 0.0 {
        return Err(crate::error::PhysicsError::InvalidShape {
            shape: "Sphere",
            detail: format!("radius {} must be finite and > 0", c.radius),
        });
    }
    if c.layer_mask == 0 {
        return Err(crate::error::PhysicsError::InvalidLayerMask);
    }
    Ok(())
}

/// Validate a CapsuleCollider returning PhysicsError on invalid dimensions.
pub fn validate_capsule_collider(c: &CapsuleCollider) -> Result<(), crate::error::PhysicsError> {
    if !c.radius.is_finite() || c.radius <= 0.0 || !c.half_height.is_finite() || c.half_height < 0.0
    {
        return Err(crate::error::PhysicsError::InvalidShape {
            shape: "Capsule",
            detail: format!("radius={} half_height={} invalid", c.radius, c.half_height),
        });
    }
    if c.layer_mask == 0 {
        return Err(crate::error::PhysicsError::InvalidLayerMask);
    }
    Ok(())
}
