//! wgpu PBR renderer: 4-level POT toroidal VX clipmaps, 2.5D Tiled Forward+,
//! hybrid MRT PBR + deferred GI resolve & ACES tonemap.

mod clipmap;
mod core;
mod forward_plus;
mod uniforms;

pub use clipmap::{
    clipmap_level_extent, clipmap_level_voxel_size, compute_snapped_voxel_center,
    compute_voxel_origin_cell, select_clipmap_level, toroidal_texel_to_world_cell,
    world_cell_to_toroidal_mip_texel, ClipmapScheduler, CLIPMAP_L3_MIPS, CLIPMAP_LEVELS, VOXEL_DIM,
};
pub use core::Renderer;
pub use forward_plus::{
    compute_tile_dims, cull_lights_25d_tile, depth_range_bitmask, depth_slice_bit,
    tile_mask_buffer_len, TileCullInput,
};
pub use uniforms::{build_uniforms, compute_effective_gi_scale, Uniforms, UniformsData};
