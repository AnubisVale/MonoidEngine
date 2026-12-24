//! GlobalIllumination ECS component and reflection store.

use crate::ecs::{FieldKind, FieldValue};

// ------------------------------------------------------------------ GlobalIllumination (v11 / v27)

/// 4-part scale-aware hybrid GI component:
///   - SSGI (visibility-bitmask near-field screen-space diffuse GI + GTAO)
///   - SSR  (linear-Z Hi-Z screen-space specular reflections)
///   - VXGI (single-bounce 5-cone 4-level POT toroidal clipmap diffuse GI, 16..128 m)
///   - VXR  (single-bounce 1-cone 4-level POT toroidal clipmap specular reflections)
///   - Hybrid VX shadows (L0..L3) + 8-step scale-aware Screen-Space Contact Shadows (SSCS)
///
/// Every tunable GI parameter lives here in the ECS — zero hidden hardcoded GI switches.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GlobalIllumination {
    pub enabled: bool,
    pub voxel_diffuse_intensity: f32,
    pub voxel_specular_intensity: f32,
    pub voxel_bounce_strength: f32,
    /// L0 base clipmap world extent in meters (default 16.0 m -> L0..L3 = 16 / 32 / 64 / 128 m).
    pub voxel_world_extent: f32,
    pub gtao_intensity: f32,
    pub gtao_radius: f32,
    pub bent_normal_strength: f32,
    pub ssr_intensity: f32,
    pub ssr_max_roughness: f32,
    pub ssr_thickness: f32,
    pub ssr_border_fade: f32,
    pub specular_occlusion_strength: f32,
    pub gtgi_intensity: f32,
    pub gtgi_thickness: f32,
    /// Automatically scale SSGI, SSR, VXGI, VXR, GTAO, and camera near/far with player scale.
    pub scale_aware: bool,
    /// Manual GI scale multiplier (0.001..1000.0); multiplied with player scale when scale_aware is true.
    pub gi_scale: f32,
    /// Screen-Space Contact/Detail Shadow (SSCS) blend strength (0.0 disables SSCS, 1.0 full contact grounding).
    pub contact_shadow_strength: f32,
    /// Base world-space SSCS ray march distance in meters (scaled dynamically by effective gi_scale).
    pub contact_shadow_length: f32,
    /// Base world-space SSCS depth slab thickness in meters (scaled dynamically by effective gi_scale).
    pub contact_shadow_thickness: f32,
    /// Round-robin outer clipmap updates (L0 every frame + 1 of L1/L2/L3 per frame) for 60 FPS mobile Vulkan.
    pub clipmap_round_robin: bool,
}
impl Default for GlobalIllumination {
    fn default() -> Self {
        // Default L0 base extent 16.0 m over 32^3 (0.5 m/voxel) -> 4-level POT clipmaps:
        // L0 = 16 m (0.5 m), L1 = 32 m (1.0 m), L2 = 64 m (2.0 m), L3 = 128 m (4.0 m + coarse mips).
        // All meter quantities are scaled dynamically by effective gi_scale when scale_aware is enabled.
        GlobalIllumination {
            enabled: true,
            voxel_diffuse_intensity: 2.5,
            voxel_specular_intensity: 2.5,
            voxel_bounce_strength: 2.0,
            voxel_world_extent: 16.0,
            gtao_intensity: 1.0,
            gtao_radius: 0.34,
            bent_normal_strength: 0.75,
            ssr_intensity: 1.0,
            ssr_max_roughness: 0.45,
            ssr_thickness: 0.15,
            ssr_border_fade: 0.10,
            specular_occlusion_strength: 1.0,
            gtgi_intensity: 1.5,
            gtgi_thickness: 0.25,
            scale_aware: true,
            gi_scale: 1.0,
            contact_shadow_strength: 1.0,
            contact_shadow_length: 0.75,
            contact_shadow_thickness: 0.08,
            clipmap_round_robin: true,
        }
    }
}

pub const GI_FIELDS: [&str; 21] = [
    "enabled",
    "vox_diff",
    "vox_spec",
    "vox_bounce",
    "vox_extent",
    "gtao_int",
    "gtao_rad",
    "bent_nrm",
    "ssr_int",
    "ssr_max_r",
    "ssr_thick",
    "ssr_fade",
    "spec_occ",
    "gtgi_int",
    "gtgi_thick",
    "scale_aware",
    "gi_scale",
    "contact_str",
    "contact_len",
    "contact_thick",
    "clip_rr",
];

crate::define_packed_store!(GlobalIlluminationStore, GlobalIllumination, reflect("GlobalIllumination") {
    "enabled": FieldKind::Bool => get(|s, d| FieldValue::Int(i32::from(s.data[d].enabled))), set(|s, d, v| { s.data[d].enabled = v.as_i32() != 0; }),
    "vox_diff": FieldKind::Float { min: 0.0, max: 8.0 } => get(|s, d| FieldValue::Float(s.data[d].voxel_diffuse_intensity)), set(|s, d, v| { s.data[d].voxel_diffuse_intensity = v.as_f32().clamp(0.0, 8.0); }),
    "vox_spec": FieldKind::Float { min: 0.0, max: 8.0 } => get(|s, d| FieldValue::Float(s.data[d].voxel_specular_intensity)), set(|s, d, v| { s.data[d].voxel_specular_intensity = v.as_f32().clamp(0.0, 8.0); }),
    "vox_bounce": FieldKind::Float { min: 0.0, max: 8.0 } => get(|s, d| FieldValue::Float(s.data[d].voxel_bounce_strength)), set(|s, d, v| { s.data[d].voxel_bounce_strength = v.as_f32().clamp(0.0, 8.0); }),
    "vox_extent": FieldKind::Float { min: 2.0, max: 128.0 } => get(|s, d| FieldValue::Float(s.data[d].voxel_world_extent)), set(|s, d, v| { s.data[d].voxel_world_extent = v.as_f32().clamp(2.0, 128.0); }),
    "gtao_int": FieldKind::Float { min: 0.0, max: 2.0 } => get(|s, d| FieldValue::Float(s.data[d].gtao_intensity)), set(|s, d, v| { s.data[d].gtao_intensity = v.as_f32().clamp(0.0, 2.0); }),
    "gtao_rad": FieldKind::Float { min: 0.05, max: 4.0 } => get(|s, d| FieldValue::Float(s.data[d].gtao_radius)), set(|s, d, v| { s.data[d].gtao_radius = v.as_f32().clamp(0.05, 4.0); }),
    "bent_nrm": FieldKind::Float { min: 0.0, max: 1.0 } => get(|s, d| FieldValue::Float(s.data[d].bent_normal_strength)), set(|s, d, v| { s.data[d].bent_normal_strength = v.as_f32().clamp(0.0, 1.0); }),
    "ssr_int": FieldKind::Float { min: 0.0, max: 4.0 } => get(|s, d| FieldValue::Float(s.data[d].ssr_intensity)), set(|s, d, v| { s.data[d].ssr_intensity = v.as_f32().clamp(0.0, 4.0); }),
    "ssr_max_r": FieldKind::Float { min: 0.05, max: 1.0 } => get(|s, d| FieldValue::Float(s.data[d].ssr_max_roughness)), set(|s, d, v| { s.data[d].ssr_max_roughness = v.as_f32().clamp(0.05, 1.0); }),
    "ssr_thick": FieldKind::Float { min: 0.01, max: 2.0 } => get(|s, d| FieldValue::Float(s.data[d].ssr_thickness)), set(|s, d, v| { s.data[d].ssr_thickness = v.as_f32().clamp(0.01, 2.0); }),
    "ssr_fade": FieldKind::Float { min: 0.01, max: 0.45 } => get(|s, d| FieldValue::Float(s.data[d].ssr_border_fade)), set(|s, d, v| { s.data[d].ssr_border_fade = v.as_f32().clamp(0.01, 0.45); }),
    "spec_occ": FieldKind::Float { min: 0.0, max: 2.0 } => get(|s, d| FieldValue::Float(s.data[d].specular_occlusion_strength)), set(|s, d, v| { s.data[d].specular_occlusion_strength = v.as_f32().clamp(0.0, 2.0); }),
    "gtgi_int": FieldKind::Float { min: 0.0, max: 8.0 } => get(|s, d| FieldValue::Float(s.data[d].gtgi_intensity)), set(|s, d, v| { s.data[d].gtgi_intensity = v.as_f32().clamp(0.0, 8.0); }),
    "gtgi_thick": FieldKind::Float { min: 0.02, max: 2.0 } => get(|s, d| FieldValue::Float(s.data[d].gtgi_thickness)), set(|s, d, v| { s.data[d].gtgi_thickness = v.as_f32().clamp(0.02, 2.0); }),
    "scale_aware": FieldKind::Bool => get(|s, d| FieldValue::Int(i32::from(s.data[d].scale_aware))), set(|s, d, v| { s.data[d].scale_aware = v.as_i32() != 0; }),
    "gi_scale": FieldKind::Float { min: 0.001, max: 1000.0 } => get(|s, d| FieldValue::Float(s.data[d].gi_scale)), set(|s, d, v| { s.data[d].gi_scale = v.as_f32().clamp(1e-3, 1e3); }),
    "contact_str": FieldKind::Float { min: 0.0, max: 1.0 } => get(|s, d| FieldValue::Float(s.data[d].contact_shadow_strength)), set(|s, d, v| { s.data[d].contact_shadow_strength = v.as_f32().clamp(0.0, 1.0); }),
    "contact_len": FieldKind::Float { min: 0.05, max: 4.0 } => get(|s, d| FieldValue::Float(s.data[d].contact_shadow_length)), set(|s, d, v| { s.data[d].contact_shadow_length = v.as_f32().clamp(0.05, 4.0); }),
    "contact_thick": FieldKind::Float { min: 0.01, max: 1.0 } => get(|s, d| FieldValue::Float(s.data[d].contact_shadow_thickness)), set(|s, d, v| { s.data[d].contact_shadow_thickness = v.as_f32().clamp(0.01, 1.0); }),
    "clip_rr": FieldKind::Bool => get(|s, d| FieldValue::Int(i32::from(s.data[d].clipmap_round_robin))), set(|s, d, v| { s.data[d].clipmap_round_robin = v.as_i32() != 0; }),
});
