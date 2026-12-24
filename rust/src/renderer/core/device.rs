//! wgpu Core: adapter/device request, samplers, buffers, and all render/compute pipelines.

use super::super::uniforms::*;
use super::mesh_cache::GpuMeshEntry;
use super::targets::{make_voxel_inject_binds, VoxelInjectBindInputs};
use super::Renderer;
use crate::engine::InstanceData;
use crate::font_sdf::generate_sdf_atlas;
use crate::mesh::MorphVertex as Vertex;
use crate::render_graph::{build_engine_frame_graph, CompiledGraph, FramePassKey};
use crate::ui::UiInstance;
use glam::Mat4;

pub struct Core {
    pub adapter: wgpu::Adapter,
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub(super) ubuf: wgpu::Buffer,
    pub(super) linear_sampler: wgpu::Sampler,
    pub(super) voxel_sampler: wgpu::Sampler,
    // MRT forward pass (fixed offscreen formats)
    pub(super) fwd_layout: wgpu::BindGroupLayout,
    pub(super) fwd_bind: wgpu::BindGroup,
    pub(super) font_view: wgpu::TextureView,
    pub(super) font_sampler: wgpu::Sampler,
    pub(super) pbr_pipe: wgpu::RenderPipeline,
    pub(super) sky_pipe: wgpu::RenderPipeline,
    pub(super) ui_pipe: wgpu::RenderPipeline,
    // Hi-Z pyramid
    pub(super) hiz_copy_layout: wgpu::BindGroupLayout,
    pub(super) hiz_copy_pipe: wgpu::ComputePipeline,
    pub(super) hiz_down_layout: wgpu::BindGroupLayout,
    pub(super) hiz_down_pipe: wgpu::ComputePipeline,
    // 64^3 3D radiance voxel volume (ping-pong for multi-bounce feedback)
    pub(super) _voxel_tex: [wgpu::Texture; 2],
    pub(super) voxel_full_views: [wgpu::TextureView; 2],
    pub(super) voxel_mip_views: [[wgpu::TextureView; VOXEL_MIPS as usize]; 2],
    pub(super) voxel_counts_buf: wgpu::Buffer,
    pub(super) voxel_meshes_buf: wgpu::Buffer,
    pub(super) voxel_meshes_cap: usize,
    pub(super) voxel_quads_buf: wgpu::Buffer,
    pub(super) voxel_quads_cap: usize,
    pub(super) voxel_inject_layout: wgpu::BindGroupLayout,
    pub(super) voxel_inject_pipe: wgpu::ComputePipeline,
    pub(super) voxel_inject_binds: [wgpu::BindGroup; 2],
    pub(super) voxel_mip_pipe: wgpu::ComputePipeline,
    pub(super) voxel_mip_binds: [[wgpu::BindGroup; (VOXEL_MIPS - 1) as usize]; 2],
    pub(super) voxel_ping: usize,
    // Half-res 4-part GI resolve
    pub(super) gi_resolve_layout: wgpu::BindGroupLayout,
    pub(super) gi_resolve_pipe: wgpu::ComputePipeline,
    // Bilateral composite (fixed Rgba16Float target) + Tone-map (swapchain format)
    pub(super) composite_layout: wgpu::BindGroupLayout,
    pub(super) composite_pipe: wgpu::RenderPipeline,
    pub(super) composite_shader: wgpu::ShaderModule,
    pub(super) tonemap_layout: wgpu::BindGroupLayout,
    pub(super) tonemap_pipe: Option<wgpu::RenderPipeline>,
    pub(super) pipe_format: Option<wgpu::TextureFormat>,
    // Dynamic GPU mesh table keyed by MeshHandle slot + (generation, revision)
    pub(super) gpu_meshes: Vec<Option<GpuMeshEntry>>,
    pub(super) last_mesh_table_rev: u64,
    pub(super) instances: wgpu::Buffer,
    pub(super) instance_capacity: usize,
    pub(super) ui_instances: wgpu::Buffer,
    pub(super) ui_instance_capacity: usize,
    pub(super) _font_tex: wgpu::Texture,
    // Scratch CPU vecs for voxelization (zero per-frame alloc)
    pub(super) scratch_meshes: Vec<VoxelMesh>,
    pub(super) scratch_quads: Vec<VoxelQuad>,
    // Compiled declarative render graph (zero per-frame heap alloc; recompiled only on mode/size change)
    pub(super) frame_graph: CompiledGraph<FramePassKey>,
    pub(super) frame_graph_gi: bool,
    pub(super) frame_graph_dims: (u32, u32),
    pub(super) frame_idx: u32,
    pub backend_info: String,
}

impl Renderer {
    pub(super) fn ensure_core(
        &mut self,
        surface: &wgpu::Surface<'static>,
    ) -> Result<(), crate::error::RendererError> {
        if self.core.is_some() {
            return Ok(());
        }
        let adapter =
            pollster::block_on(self.instance.request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: Some(surface),
                force_fallback_adapter: false,
            }))
            .map_err(|e| crate::error::RendererError::NoAdapter(e.to_string()))?;
        let info = adapter.get_info();
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("pbrviz"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::downlevel_defaults().using_resolution(adapter.limits()),
            memory_hints: wgpu::MemoryHints::Performance,
            trace: wgpu::Trace::Off,
        }))
        .map_err(|e| crate::error::RendererError::DeviceRequest(e.to_string()))?;
        device.on_uncaptured_error(Box::new(|e| log::error!("wgpu uncaptured error: {e}")));

        use wgpu::util::DeviceExt;
        let ubuf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("uniforms"),
            contents: bytemuck::bytes_of(&Uniforms {
                view_proj: Mat4::IDENTITY.to_cols_array_2d(),
                ..bytemuck::Zeroable::zeroed()
            }),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let linear_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("linear_sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Linear,
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            ..Default::default()
        });
        let voxel_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("voxel_toroidal_sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Linear,
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            address_mode_w: wgpu::AddressMode::Repeat,
            ..Default::default()
        });

        let atlas = generate_sdf_atlas();
        let font_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("sdf font atlas"),
            size: wgpu::Extent3d {
                width: atlas.width,
                height: atlas.height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &font_tex,
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &atlas.data,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(atlas.width),
                rows_per_image: Some(atlas.height),
            },
            wgpu::Extent3d {
                width: atlas.width,
                height: atlas.height,
                depth_or_array_layers: 1,
            },
        );
        let font_view = font_tex.create_view(&Default::default());
        let font_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("sdf font sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            ..Default::default()
        });

        // ---- 1. Forward MRT pipelines ----
        let instance_capacity = 64usize;
        let instances = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("instance storage buffer"),
            size: (instance_capacity * std::mem::size_of::<InstanceData>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let fwd_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("fwd_bgl"),
            entries: &[
                bgl_uniform(0, wgpu::ShaderStages::VERTEX_FRAGMENT),
                bgl_tex2d(1, wgpu::ShaderStages::FRAGMENT, true),
                bgl_sampler(2, wgpu::ShaderStages::FRAGMENT),
                bgl_storage_ro(3, wgpu::ShaderStages::VERTEX_FRAGMENT),
            ],
        });
        let fwd_bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("fwd_bg"),
            layout: &fwd_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: ubuf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&font_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&font_sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: instances.as_entire_binding(),
                },
            ],
        });
        let pbr_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("pbr.wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../../../shaders/pbr.wgsl").into()),
        });
        let fwd_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("fwd_pl"),
            bind_group_layouts: &[&fwd_layout],
            push_constant_ranges: &[],
        });
        let mrt_opaque = [
            Some(wgpu::ColorTargetState {
                format: HDR,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            }),
            Some(wgpu::ColorTargetState {
                format: HDR,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            }),
            Some(wgpu::ColorTargetState {
                format: HDR,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            }),
            Some(wgpu::ColorTargetState {
                format: COAT_FMT,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            }),
        ];
        let mrt_ui = [
            Some(wgpu::ColorTargetState {
                format: HDR,
                blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                write_mask: wgpu::ColorWrites::ALL,
            }),
            Some(wgpu::ColorTargetState {
                format: HDR,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            }),
            Some(wgpu::ColorTargetState {
                format: HDR,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            }),
            Some(wgpu::ColorTargetState {
                format: COAT_FMT,
                blend: None,
                write_mask: wgpu::ColorWrites::ALL,
            }),
        ];
        let vattrs = wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3, 2 => Float32x4, 3 => Float32x3, 4 => Float32x3, 5 => Float32x4, 6 => Float32x2];
        let vbl = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<Vertex>() as u64,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &vattrs,
        };
        let pbr_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("pbr_mrt"),
            layout: Some(&fwd_pl),
            vertex: wgpu::VertexState {
                module: &pbr_shader,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[vbl],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: Some(wgpu::Face::Back),
                front_face: wgpu::FrontFace::Ccw,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH,
                depth_write_enabled: true,
                depth_compare: wgpu::CompareFunction::Less,
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState {
                module: &pbr_shader,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &mrt_opaque,
            }),
            multiview: None,
            cache: None,
        });
        let sky_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("sky_mrt"),
            layout: Some(&fwd_pl),
            vertex: wgpu::VertexState {
                module: &pbr_shader,
                entry_point: Some("vs_sky"),
                compilation_options: Default::default(),
                buffers: &[],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH,
                depth_write_enabled: false,
                depth_compare: wgpu::CompareFunction::Always,
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState {
                module: &pbr_shader,
                entry_point: Some("fs_sky"),
                compilation_options: Default::default(),
                targets: &mrt_opaque,
            }),
            multiview: None,
            cache: None,
        });
        let ui_attrs = wgpu::vertex_attr_array![
            0 => Float32x4, 1 => Float32x4, 2 => Float32x4, 3 => Float32x4,
            4 => Float32x4, 5 => Float32x4, 6 => Float32x4, 7 => Float32x4,
            8 => Float32x4, 9 => Float32x4, 10 => Float32x4
        ];
        let ui_ibl = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<UiInstance>() as u64,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &ui_attrs,
        };
        let ui_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("ui_mrt"),
            layout: Some(&fwd_pl),
            vertex: wgpu::VertexState {
                module: &pbr_shader,
                entry_point: Some("vs_ui"),
                compilation_options: Default::default(),
                buffers: &[ui_ibl],
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH,
                depth_write_enabled: true,
                depth_compare: wgpu::CompareFunction::LessEqual,
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState {
                module: &pbr_shader,
                entry_point: Some("fs_ui"),
                compilation_options: Default::default(),
                targets: &mrt_ui,
            }),
            multiview: None,
            cache: None,
        });

        // ---- 2. Hi-Z compute pipelines ----
        let hiz_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("gi_hiz.wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../../../shaders/gi_hiz.wgsl").into()),
        });
        let (hiz_copy_layout, hiz_copy_pipe) = create_compute_pass(
            &device,
            "hiz_copy_bgl",
            &hiz_shader,
            "cs_hiz_copy",
            &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                bgl_storage_tex(1, wgpu::TextureViewDimension::D2, HIZ_FMT),
            ],
        );
        let (hiz_down_layout, hiz_down_pipe) = create_compute_pass(
            &device,
            "hiz_down_bgl",
            &hiz_shader,
            "cs_hiz_downsample",
            &[
                bgl_tex2d(0, wgpu::ShaderStages::COMPUTE, false),
                bgl_storage_tex(1, wgpu::TextureViewDimension::D2, HIZ_FMT),
            ],
        );

        // ---- 3. 3D Radiance Voxel Volume (64^3 Rgba16Float ping-pong) ----
        let (vt0, vf0, vm0) = make_voxel_tex(&device, "voxel_a");
        let (vt1, vf1, vm1) = make_voxel_tex(&device, "voxel_b");
        let voxel_tex = [vt0, vt1];
        let voxel_full_views = [vf0, vf1];
        let voxel_mip_views = [vm0, vm1];

        let voxel_counts_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("voxel_counts"),
            contents: bytemuck::bytes_of(&VoxelCounts {
                mesh_count: 0,
                quad_count: 0,
                pad0: 0,
                pad1: 0,
            }),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let voxel_meshes_cap = 64usize;
        let voxel_meshes_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("voxel_meshes"),
            size: (voxel_meshes_cap * std::mem::size_of::<VoxelMesh>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let voxel_quads_cap = 256usize;
        let voxel_quads_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("voxel_quads"),
            size: (voxel_quads_cap * std::mem::size_of::<VoxelQuad>()) as u64,
            usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let voxel_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("gi_voxel.wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../../../shaders/gi_voxel.wgsl").into()),
        });
        let (voxel_inject_layout, voxel_inject_pipe) = create_compute_pass(
            &device,
            "voxel_inject_bgl",
            &voxel_shader,
            "cs_voxel_inject",
            &[
                bgl_uniform(0, wgpu::ShaderStages::COMPUTE),
                bgl_uniform(1, wgpu::ShaderStages::COMPUTE),
                bgl_storage_ro(2, wgpu::ShaderStages::COMPUTE),
                bgl_storage_ro(3, wgpu::ShaderStages::COMPUTE),
                bgl_tex3d(4, wgpu::ShaderStages::COMPUTE, true),
                bgl_sampler(5, wgpu::ShaderStages::COMPUTE),
                bgl_storage_tex(6, wgpu::TextureViewDimension::D3, HDR),
            ],
        );
        let voxel_inject_binds = make_voxel_inject_binds(&VoxelInjectBindInputs {
            device: &device,
            layout: &voxel_inject_layout,
            ubuf: &ubuf,
            counts: &voxel_counts_buf,
            meshes: &voxel_meshes_buf,
            quads: &voxel_quads_buf,
            voxel_full_views: &voxel_full_views,
            voxel_mip_views: &voxel_mip_views,
            linear_sampler: &voxel_sampler,
        });
        let (voxel_mip_layout, voxel_mip_pipe) = create_compute_pass(
            &device,
            "voxel_mip_bgl",
            &voxel_shader,
            "cs_voxel_mip",
            &[
                bgl_tex3d(0, wgpu::ShaderStages::COMPUTE, false),
                bgl_storage_tex(1, wgpu::TextureViewDimension::D3, HDR),
            ],
        );
        let voxel_mip_binds = std::array::from_fn(|ping| {
            std::array::from_fn(|m| {
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: Some("voxel_mip_bg"),
                    layout: &voxel_mip_layout,
                    entries: &[
                        wgpu::BindGroupEntry {
                            binding: 0,
                            resource: wgpu::BindingResource::TextureView(&voxel_mip_views[ping][m]),
                        },
                        wgpu::BindGroupEntry {
                            binding: 1,
                            resource: wgpu::BindingResource::TextureView(
                                &voxel_mip_views[ping][m + 1],
                            ),
                        },
                    ],
                })
            })
        });

        // ---- 4. Half-Res 4-Part GI Resolve pipeline ----
        let gi_resolve_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("gi_resolve.wgsl"),
            source: wgpu::ShaderSource::Wgsl(
                include_str!("../../../shaders/gi_resolve.wgsl").into(),
            ),
        });
        let (gi_resolve_layout, gi_resolve_pipe) = create_compute_pass(
            &device,
            "gi_resolve_bgl",
            &gi_resolve_shader,
            "cs_gi_resolve",
            &[
                bgl_uniform(0, wgpu::ShaderStages::COMPUTE),
                bgl_tex2d(1, wgpu::ShaderStages::COMPUTE, false), // R32Float Hi-Z (textureLoad only)
                bgl_tex2d(2, wgpu::ShaderStages::COMPUTE, false),
                bgl_tex2d(3, wgpu::ShaderStages::COMPUTE, false),
                bgl_tex2d(4, wgpu::ShaderStages::COMPUTE, false),
                bgl_tex2d(5, wgpu::ShaderStages::COMPUTE, true), // prev_hdr (linear sampled)
                bgl_tex3d(6, wgpu::ShaderStages::COMPUTE, true), // 64^3 voxel volume
                bgl_sampler(7, wgpu::ShaderStages::COMPUTE),
                bgl_storage_tex(8, wgpu::TextureViewDimension::D2, HDR),
                bgl_storage_tex(9, wgpu::TextureViewDimension::D2, HDR),
                bgl_sampler(10, wgpu::ShaderStages::COMPUTE),
            ],
        );

        // ---- 5. Bilateral Composite + ACES Tone-Map ----
        let composite_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("gi_composite.wgsl"),
            source: wgpu::ShaderSource::Wgsl(
                include_str!("../../../shaders/gi_composite.wgsl").into(),
            ),
        });
        let (composite_layout, composite_pipe) = create_fullscreen_pass(
            &device,
            "gi_composite",
            &composite_shader,
            "vs_fsq",
            "fs_composite",
            HDR,
            &[
                bgl_uniform(0, wgpu::ShaderStages::FRAGMENT),
                bgl_tex2d(1, wgpu::ShaderStages::FRAGMENT, false),
                bgl_tex2d(2, wgpu::ShaderStages::FRAGMENT, false),
                bgl_tex2d(3, wgpu::ShaderStages::FRAGMENT, false),
                bgl_tex2d(4, wgpu::ShaderStages::FRAGMENT, false),
                bgl_tex2d(5, wgpu::ShaderStages::FRAGMENT, false),
                bgl_tex2d(6, wgpu::ShaderStages::FRAGMENT, false),
                bgl_tex2d(7, wgpu::ShaderStages::FRAGMENT, false),
            ],
        );
        let tonemap_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tonemap_bgl"),
            entries: &[
                bgl_uniform(0, wgpu::ShaderStages::FRAGMENT),
                bgl_tex2d(1, wgpu::ShaderStages::FRAGMENT, false),
            ],
        });

        // ---- 6. Geometry & Instance Buffers ----
        let gpu_meshes: Vec<Option<GpuMeshEntry>> = Vec::with_capacity(16);
        let frame_graph =
            build_engine_frame_graph(1, 1, true).expect("default frame graph compiles");
        let ui_instance_capacity = 256usize;
        let ui_instances = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("ui pbr instances"),
            size: (ui_instance_capacity * std::mem::size_of::<UiInstance>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let backend = match info.backend {
            wgpu::Backend::Vulkan => "Vulkan",
            wgpu::Backend::Gl => "OpenGL ES",
            _ => "GPU",
        };
        let backend_info = format!("{} · {}", info.name, backend);
        log::info!(
            "pbrviz v16 adapter: {} {:?} {:?}",
            info.name,
            info.backend,
            info.driver
        );
        self.core = Some(Core {
            adapter,
            device,
            queue,
            ubuf,
            linear_sampler,
            voxel_sampler,
            fwd_layout,
            fwd_bind,
            font_view,
            font_sampler,
            pbr_pipe,
            sky_pipe,
            ui_pipe,
            hiz_copy_layout,
            hiz_copy_pipe,
            hiz_down_layout,
            hiz_down_pipe,
            _voxel_tex: voxel_tex,
            voxel_full_views,
            voxel_mip_views,
            voxel_counts_buf,
            voxel_meshes_buf,
            voxel_meshes_cap,
            voxel_quads_buf,
            voxel_quads_cap,
            voxel_inject_layout,
            voxel_inject_pipe,
            voxel_inject_binds,
            voxel_mip_pipe,
            voxel_mip_binds,
            voxel_ping: 0,
            gi_resolve_layout,
            gi_resolve_pipe,
            composite_layout,
            composite_pipe,
            composite_shader,
            tonemap_layout,
            tonemap_pipe: None,
            pipe_format: None,
            gpu_meshes,
            last_mesh_table_rev: 0,
            instances,
            instance_capacity,
            ui_instances,
            ui_instance_capacity,
            _font_tex: font_tex,
            scratch_meshes: Vec::with_capacity(64),
            scratch_quads: Vec::with_capacity(256),
            frame_graph,
            frame_graph_gi: true,
            frame_graph_dims: (1, 1),
            frame_idx: 0,
            backend_info,
        });
        Ok(())
    }
}
