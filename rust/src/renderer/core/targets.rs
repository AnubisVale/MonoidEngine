//! Size-dependent GI render targets (G-buffer, Hi-Z, half-res GI, HDR history) and voxel-injection bind groups.

use super::super::clipmap::CLIPMAP_LEVELS;
use super::super::forward_plus::tile_mask_buffer_len;
use super::super::uniforms::*;
use super::device::Core;

pub(super) struct GiTargets {
    pub(super) hiz_mips: u32,
    pub(super) half_w: u32,
    pub(super) half_h: u32,
    pub(super) _depth_tex: wgpu::Texture,
    pub(super) depth_view: wgpu::TextureView,
    pub(super) _direct_hdr_tex: wgpu::Texture,
    pub(super) direct_hdr_view: wgpu::TextureView,
    pub(super) _g_normal_rough_tex: wgpu::Texture,
    pub(super) g_normal_rough_view: wgpu::TextureView,
    pub(super) _g_albedo_metal_tex: wgpu::Texture,
    pub(super) g_albedo_metal_view: wgpu::TextureView,
    pub(super) _g_coat_ior_tex: wgpu::Texture,
    pub(super) g_coat_ior_view: wgpu::TextureView,
    pub(super) _hiz_tex: wgpu::Texture,
    pub(super) _hiz_full_view: wgpu::TextureView,
    pub(super) _gi_diffuse_tex: wgpu::Texture,
    pub(super) _gi_specular_tex: wgpu::Texture,
    pub(super) lit_hdr_tex: wgpu::Texture,
    pub(super) lit_hdr_view: wgpu::TextureView,
    pub(super) prev_hdr_tex: wgpu::Texture,
    pub(super) hiz_copy_bind: wgpu::BindGroup,
    pub(super) hiz_down_binds: Vec<wgpu::BindGroup>,
    pub(super) tile_masks_buf: wgpu::Buffer,
    pub(super) light_cull_bind: wgpu::BindGroup,
    pub(super) fwd_bind: wgpu::BindGroup,
    pub(super) gi_resolve_bind: wgpu::BindGroup,
    pub(super) composite_bind: wgpu::BindGroup,
    pub(super) tonemap_bind: wgpu::BindGroup,
}

pub(super) fn build_gi_targets(core: &Core, w: u32, h: u32) -> GiTargets {
    let w = w.max(1);
    let h = h.max(1);
    let half_w = w.div_ceil(2).max(1);
    let half_h = h.div_ceil(2).max(1);
    let max_dim = w.max(h) as f32;
    let hiz_mips = (max_dim.log2().floor() as u32 + 1).clamp(1, MAX_HIZ_MIPS);

    let (_depth_tex, depth_view) = make_2d_tex(
        &core.device,
        "depth",
        w,
        h,
        1,
        DEPTH,
        wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
    );
    let (_direct_hdr_tex, direct_hdr_view) = make_2d_tex(
        &core.device,
        "direct_hdr",
        w,
        h,
        1,
        HDR,
        wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
    );
    let (_g_normal_rough_tex, g_normal_rough_view) = make_2d_tex(
        &core.device,
        "g_normal_rough",
        w,
        h,
        1,
        HDR,
        wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
    );
    let (_g_albedo_metal_tex, g_albedo_metal_view) = make_2d_tex(
        &core.device,
        "g_albedo_metal",
        w,
        h,
        1,
        HDR,
        wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
    );
    let (_g_coat_ior_tex, g_coat_ior_view) = make_2d_tex(
        &core.device,
        "g_coat_ior",
        w,
        h,
        1,
        COAT_FMT,
        wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
    );
    let (_hiz_tex, _hiz_full_view) = make_2d_tex(
        &core.device,
        "hiz",
        w,
        h,
        hiz_mips,
        HIZ_FMT,
        wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING,
    );
    let hiz_mip_views: Vec<wgpu::TextureView> = (0..hiz_mips)
        .map(|m| {
            _hiz_tex.create_view(&wgpu::TextureViewDescriptor {
                base_mip_level: m,
                mip_level_count: Some(1),
                ..Default::default()
            })
        })
        .collect();

    let (_gi_diffuse_tex, gi_diffuse_view) = make_2d_tex(
        &core.device,
        "gi_diffuse",
        half_w,
        half_h,
        1,
        HDR,
        wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING,
    );
    let (_gi_specular_tex, gi_specular_view) = make_2d_tex(
        &core.device,
        "gi_specular",
        half_w,
        half_h,
        1,
        HDR,
        wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING,
    );
    let (lit_hdr_tex, lit_hdr_view) = make_2d_tex(
        &core.device,
        "lit_hdr",
        w,
        h,
        1,
        HDR,
        wgpu::TextureUsages::RENDER_ATTACHMENT
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_SRC,
    );
    let (prev_hdr_tex, prev_hdr_view) = make_2d_tex(
        &core.device,
        "prev_hdr",
        w,
        h,
        1,
        HDR,
        wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
    );

    let hiz_copy_bind = core.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("hiz_copy_bg"),
        layout: &core.hiz_copy_layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&depth_view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(&hiz_mip_views[0]),
            },
        ],
    });
    let hiz_down_binds: Vec<wgpu::BindGroup> = (1..hiz_mips as usize)
        .map(|m| {
            core.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("hiz_down_bg"),
                layout: &core.hiz_down_layout,
                entries: &[
                    wgpu::BindGroupEntry {
                        binding: 0,
                        resource: wgpu::BindingResource::TextureView(&hiz_mip_views[m - 1]),
                    },
                    wgpu::BindGroupEntry {
                        binding: 1,
                        resource: wgpu::BindingResource::TextureView(&hiz_mip_views[m]),
                    },
                ],
            })
        })
        .collect();

    let tile_words = tile_mask_buffer_len(w, h).max(4);
    let tile_masks_buf = core.device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("tile_light_masks"),
        size: (tile_words * std::mem::size_of::<u32>()) as u64,
        usage: wgpu::BufferUsages::STORAGE,
        mapped_at_creation: false,
    });
    let light_cull_bind = core.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("light_cull_bg"),
        layout: &core.light_cull_layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: core.ubuf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(&_hiz_full_view),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: core.local_lights_buf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: tile_masks_buf.as_entire_binding(),
            },
        ],
    });
    let fwd_bind = make_fwd_bind(&FwdBindInputs {
        device: &core.device,
        layout: &core.fwd_layout,
        ubuf: &core.ubuf,
        font_view: &core.font_view,
        font_sampler: &core.font_sampler,
        instances: &core.instances,
        local_lights: &core.local_lights_buf,
        tile_masks: &tile_masks_buf,
    });

    let gi_resolve_bind = core.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("gi_resolve_bg"),
        layout: &core.gi_resolve_layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: core.ubuf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(&_hiz_full_view),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::TextureView(&g_normal_rough_view),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::TextureView(&g_albedo_metal_view),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: wgpu::BindingResource::TextureView(&g_coat_ior_view),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: wgpu::BindingResource::TextureView(&prev_hdr_view),
            },
            wgpu::BindGroupEntry {
                binding: 6,
                resource: wgpu::BindingResource::TextureView(&core.clipmap_views[0]),
            },
            wgpu::BindGroupEntry {
                binding: 7,
                resource: wgpu::BindingResource::Sampler(&core.linear_sampler),
            },
            wgpu::BindGroupEntry {
                binding: 8,
                resource: wgpu::BindingResource::TextureView(&gi_diffuse_view),
            },
            wgpu::BindGroupEntry {
                binding: 9,
                resource: wgpu::BindingResource::TextureView(&gi_specular_view),
            },
            wgpu::BindGroupEntry {
                binding: 10,
                resource: wgpu::BindingResource::Sampler(&core.voxel_sampler),
            },
            wgpu::BindGroupEntry {
                binding: 11,
                resource: wgpu::BindingResource::TextureView(&core.clipmap_views[1]),
            },
            wgpu::BindGroupEntry {
                binding: 12,
                resource: wgpu::BindingResource::TextureView(&core.clipmap_views[2]),
            },
            wgpu::BindGroupEntry {
                binding: 13,
                resource: wgpu::BindingResource::TextureView(&core.clipmap_views[3]),
            },
        ],
    });

    let composite_bind = core.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("composite_bg"),
        layout: &core.composite_layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: core.ubuf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(&direct_hdr_view),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::TextureView(&g_normal_rough_view),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::TextureView(&g_albedo_metal_view),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: wgpu::BindingResource::TextureView(&g_coat_ior_view),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: wgpu::BindingResource::TextureView(&_hiz_full_view),
            },
            wgpu::BindGroupEntry {
                binding: 6,
                resource: wgpu::BindingResource::TextureView(&gi_diffuse_view),
            },
            wgpu::BindGroupEntry {
                binding: 7,
                resource: wgpu::BindingResource::TextureView(&gi_specular_view),
            },
        ],
    });

    let tonemap_bind = core.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("tonemap_bg"),
        layout: &core.tonemap_layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: core.ubuf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(&lit_hdr_view),
            },
        ],
    });

    GiTargets {
        hiz_mips,
        half_w,
        half_h,
        _depth_tex,
        depth_view,
        _direct_hdr_tex,
        direct_hdr_view,
        _g_normal_rough_tex,
        g_normal_rough_view,
        _g_albedo_metal_tex,
        g_albedo_metal_view,
        _g_coat_ior_tex,
        g_coat_ior_view,
        _hiz_tex,
        _hiz_full_view,
        _gi_diffuse_tex,
        _gi_specular_tex,
        lit_hdr_tex,
        lit_hdr_view,
        prev_hdr_tex,
        hiz_copy_bind,
        hiz_down_binds,
        tile_masks_buf,
        light_cull_bind,
        fwd_bind,
        gi_resolve_bind,
        composite_bind,
        tonemap_bind,
    }
}

/// GPU resources bound by the voxel-injection compute pass (borrowed).
pub(super) struct FwdBindInputs<'a> {
    pub(super) device: &'a wgpu::Device,
    pub(super) layout: &'a wgpu::BindGroupLayout,
    pub(super) ubuf: &'a wgpu::Buffer,
    pub(super) font_view: &'a wgpu::TextureView,
    pub(super) font_sampler: &'a wgpu::Sampler,
    pub(super) instances: &'a wgpu::Buffer,
    pub(super) local_lights: &'a wgpu::Buffer,
    pub(super) tile_masks: &'a wgpu::Buffer,
}

pub(super) fn make_fwd_bind(inputs: &FwdBindInputs<'_>) -> wgpu::BindGroup {
    let &FwdBindInputs {
        device,
        layout,
        ubuf,
        font_view,
        font_sampler,
        instances,
        local_lights,
        tile_masks,
    } = inputs;
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("fwd_bg"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: ubuf.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(font_view),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::Sampler(font_sampler),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: instances.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: local_lights.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 5,
                resource: tile_masks.as_entire_binding(),
            },
        ],
    })
}

pub(super) struct VoxelInjectBindInputs<'a> {
    pub(super) device: &'a wgpu::Device,
    pub(super) layout: &'a wgpu::BindGroupLayout,
    pub(super) ubuf: &'a wgpu::Buffer,
    pub(super) counts: &'a [wgpu::Buffer; CLIPMAP_LEVELS],
    pub(super) meshes: &'a wgpu::Buffer,
    pub(super) quads: &'a wgpu::Buffer,
    pub(super) clipmap_views: &'a [wgpu::TextureView; CLIPMAP_LEVELS],
    pub(super) staging_view: &'a wgpu::TextureView,
    pub(super) voxel_sampler: &'a wgpu::Sampler,
}

pub(super) fn make_voxel_inject_binds(
    inputs: &VoxelInjectBindInputs<'_>,
) -> [wgpu::BindGroup; CLIPMAP_LEVELS] {
    let &VoxelInjectBindInputs {
        device,
        layout,
        ubuf,
        counts,
        meshes,
        quads,
        clipmap_views,
        staging_view,
        voxel_sampler,
    } = inputs;
    std::array::from_fn(|lvl| {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("voxel_inject_bg"),
            layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: ubuf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: counts[lvl].as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: meshes.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: quads.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(&clipmap_views[lvl]),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::Sampler(voxel_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::TextureView(staging_view),
                },
            ],
        })
    })
}
