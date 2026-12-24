//! wgpu PBR + Hybrid Global Illumination Renderer.

pub mod core;
pub mod uniforms;

pub use core::{Core, Renderer, SurfaceState};
pub use uniforms::{build_uniforms, compute_effective_gi_scale, compute_snapped_voxel_center, Uniforms, UniformsData};
