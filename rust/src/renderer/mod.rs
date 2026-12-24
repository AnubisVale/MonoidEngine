//! wgpu PBR + Hybrid Global Illumination Renderer.

pub mod core;
pub mod uniforms;

pub use core::{Core, Renderer, SurfaceState};
pub use uniforms::{
    build_uniforms, compute_effective_gi_scale, compute_snapped_voxel_center,
    compute_voxel_origin_cell, toroidal_texel_to_world_cell, world_cell_to_toroidal_mip_texel,
    Uniforms, UniformsData,
};
