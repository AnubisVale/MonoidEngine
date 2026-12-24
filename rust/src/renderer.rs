use crate::engine::{InstanceData, RenderSnapshot};
use crate::render_graph::{build_engine_frame_graph, CompiledGraph, FramePassKey};
use crate::font_sdf::generate_sdf_atlas;
use crate::mesh::{self, MorphVertex as Vertex};
use crate::scene::MAX_LIGHTS;
use crate::tap_queue::Ray;
use crate::ui::UiInstance;
use glam::{Mat4, Vec3};
use std::time::Instant;

const DEPTH: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
const HDR: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
const COAT_FMT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
const HIZ_FMT: wgpu::TextureFormat = wgpu::TextureFormat::R32Float;
const VOXEL_DIM: u32 = 64;
const VOXEL_MIPS: u32 = 6; // 64 -> 32 -> 16 -> 8 -> 4 -> 2
const MAX_HIZ_MIPS: u32 = 7;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Uniforms {
    pub view_proj: [[f32; 4]; 4],
    pub inv_view_proj: [[f32; 4]; 4],
    pub view_mat: [[f32; 4]; 4],
    pub proj_mat: [[f32; 4]; 4],
    pub cam_pos: [f32; 4],
    pub cam_fwd: [f32; 4],
    pub cam_params: [f32; 4],
    pub screen_params: [f32; 4],
    pub light_count: [f32; 4],
    pub lights_dir: [[f32; 4]; MAX_LIGHTS],
    pub lights_col: [[f32; 4]; MAX_LIGHTS],
    pub sky_zenith: [f32; 4],
    pub sky_horizon: [f32; 4],
    pub sky_ground: [f32; 4],
    pub sky_nadir: [f32; 4],
    pub sky_horizon_band: [f32; 4],
    pub sky_top: [f32; 4],
    pub sky_key: [f32; 4],
    pub sky_rim: [f32; 4],
    pub sky_strip: [f32; 4],
    pub sky_floor: [f32; 4],
    pub sky_params: [f32; 4],
    pub gi_params0: [f32; 4],
    pub gi_params1: [f32; 4],
    pub gi_params2: [f32; 4],
    pub gi_params3: [f32; 4],
    pub gi_params4: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct VoxelMesh {
    inv_model: [[f32; 4]; 4],
    model_rot: [[f32; 4]; 4], // upper 3x3 = world normal rot, col3.x = world scale, col3.y = morph
    base_color: [f32; 4],     // rgb linear albedo, w = metallic
    emissive: [f32; 4],       // rgb HDR emission, w = roughness
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct VoxelQuad {
    inv_model: [[f32; 4]; 4],
    radiance: [f32; 4], // rgb direct+emissive radiance, w = opacity
    bounds: [f32; 4],   // xyz world center, w = bounding radius
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct VoxelCounts {
    mesh_count: u32,
    quad_count: u32,
    pad0: u32,
    pad1: u32,
}

#[inline]
fn c4(c: [f32; 3], w: f32) -> [f32; 4] { [c[0], c[1], c[2], w] }

pub struct UniformsData {
    pub uniforms: Uniforms,
    pub view_proj: Mat4,
    pub eye: Vec3,
}

/// Build the GPU uniform block from the ECS snapshot (Camera, DirectionalLights, Skybox, GlobalIllumination).
pub fn build_uniforms(
    snap: &RenderSnapshot,
    full_w: u32,
    full_h: u32,
    hiz_mips: u32,
    time: f32,
    frame_idx: u32,
    output_is_srgb: bool,
) -> UniformsData {
    let aspect = full_w as f32 / full_h.max(1) as f32;
    let half_w = full_w.div_ceil(2).max(1) as f32;
    let half_h = full_h.div_ceil(2).max(1) as f32;
    let cam = snap.camera.camera;
    let eye = snap.camera.pos;
    let rot = snap.camera.rot;
    let fwd = (rot * Vec3::NEG_Z).normalize_or_zero();
    let up = rot * Vec3::Y;
    let view_m = Mat4::look_to_rh(eye, fwd, up);
    let fov = cam.fov_y_deg.clamp(20.0, 120.0);
    let near = cam.near.max(1e-3);
    let far = cam.far.max(near * 2.0);
    let proj = Mat4::perspective_rh(fov.to_radians(), aspect, near, far);
    let vp = proj * view_m;
    let inv_vp = vp.inverse();

    let k = &snap.skybox;
    let g = &snap.gi;
    let mut lights_dir = [[0.0f32; 4]; MAX_LIGHTS];
    let mut lights_col = [[0.0f32; 4]; MAX_LIGHTS];
    let n = (snap.light_count as usize).min(MAX_LIGHTS);
    for i in 0..n {
        let l = &snap.lights[i];
        lights_dir[i] = [l.dir_to_light[0], l.dir_to_light[1], l.dir_to_light[2], l.intensity.max(0.0)];
        lights_col[i] = c4(l.color, 0.0);
    }

    let u = Uniforms {
        view_proj: vp.to_cols_array_2d(),
        inv_view_proj: inv_vp.to_cols_array_2d(),
        view_mat: view_m.to_cols_array_2d(),
        proj_mat: proj.to_cols_array_2d(),
        cam_pos: [eye.x, eye.y, eye.z, time],
        cam_fwd: [fwd.x, fwd.y, fwd.z, aspect],
        cam_params: [
            cam.exposure.max(0.0),
            (fov.to_radians() * 0.5).tan(),
            near,
            if output_is_srgb { 1.0 } else { 0.0 },
        ],
        screen_params: [full_w as f32, full_h as f32, half_w, half_h],
        light_count: [n as f32, hiz_mips as f32, far, (frame_idx & 63) as f32],
        lights_dir,
        lights_col,
        sky_zenith: c4(k.zenith, if k.enabled { 1.0 } else { 0.0 }),
        sky_horizon: c4(k.horizon, 0.0),
        sky_ground: c4(k.ground, 0.0),
        sky_nadir: c4(k.nadir, 0.0),
        sky_horizon_band: c4(k.horizon_band, 0.0),
        sky_top: c4(k.top_softbox, k.top_intensity),
        sky_key: c4(k.key_softbox, k.key_intensity),
        sky_rim: c4(k.rim_softbox, k.rim_intensity),
        sky_strip: c4(k.strip, k.strip_intensity),
        sky_floor: c4(k.floor_bounce, k.floor_bounce_intensity),
        sky_params: [k.intensity.max(0.0), k.ibl_intensity.max(0.0), k.floor_darkening, k.key_sharpness],
        gi_params0: [
            if g.enabled { 1.0 } else { 0.0 },
            g.voxel_diffuse_intensity.max(0.0),
            g.voxel_specular_intensity.max(0.0),
            g.voxel_bounce_strength.clamp(0.0, 0.85),
        ],
        gi_params1: [
            g.voxel_world_extent.clamp(2.0, 64.0),
            g.gtao_intensity.max(0.0),
            g.gtao_radius.clamp(0.05, 4.0),
            g.bent_normal_strength.clamp(0.0, 1.0),
        ],
        gi_params2: [
            g.ssr_intensity.max(0.0),
            g.ssr_max_roughness.clamp(0.05, 1.0),
            g.ssr_thickness.clamp(0.01, 2.0),
            g.ssr_border_fade.clamp(0.01, 0.45),
        ],
        gi_params3: [g.specular_occlusion_strength.max(0.0), 0.0, 0.0, 0.0],
        gi_params4: [g.gtgi_intensity.clamp(0.0, 4.0), g.gtgi_thickness.clamp(0.02, 2.0), 0.0, 0.0],
    };
    UniformsData { uniforms: u, view_proj: vp, eye }
}

struct GpuMesh {
    vb: wgpu::Buffer,
    ib: wgpu::Buffer,
    count: u32,
}

fn upload(device: &wgpu::Device, m: &mesh::Mesh) -> GpuMesh {
    use wgpu::util::DeviceExt;
    let vb = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("vb"),
        contents: bytemuck::cast_slice(&m.verts),
        usage: wgpu::BufferUsages::VERTEX,
    });
    let ib = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("ib"),
        contents: bytemuck::cast_slice(&m.idx),
        usage: wgpu::BufferUsages::INDEX,
    });
    GpuMesh { vb, ib, count: m.idx.len() as u32 }
}

fn make_2d_tex(
    device: &wgpu::Device,
    label: &str,
    w: u32,
    h: u32,
    mips: u32,
    format: wgpu::TextureFormat,
    usage: wgpu::TextureUsages,
) -> (wgpu::Texture, wgpu::TextureView) {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d { width: w.max(1), height: h.max(1), depth_or_array_layers: 1 },
        mip_level_count: mips,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage,
        view_formats: &[],
    });
    let view = tex.create_view(&Default::default());
    (tex, view)
}

fn make_voxel_tex(device: &wgpu::Device, label: &str) -> (wgpu::Texture, wgpu::TextureView, [wgpu::TextureView; VOXEL_MIPS as usize]) {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d { width: VOXEL_DIM, height: VOXEL_DIM, depth_or_array_layers: VOXEL_DIM },
        mip_level_count: VOXEL_MIPS,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D3,
        format: HDR,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING,
        view_formats: &[],
    });
    let full = tex.create_view(&Default::default());
    let mips = std::array::from_fn(|m| {
        tex.create_view(&wgpu::TextureViewDescriptor {
            base_mip_level: m as u32,
            mip_level_count: Some(1),
            ..Default::default()
        })
    });
    (tex, full, mips)
}

fn bgl_uniform(binding: u32, visibility: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
        count: None,
    }
}
fn bgl_storage_ro(binding: u32, visibility: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None },
        count: None,
    }
}
fn bgl_tex2d(binding: u32, visibility: wgpu::ShaderStages, filterable: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}
fn bgl_tex3d(binding: u32, visibility: wgpu::ShaderStages, filterable: bool) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable },
            view_dimension: wgpu::TextureViewDimension::D3,
            multisampled: false,
        },
        count: None,
    }
}
fn bgl_storage_tex(binding: u32, dim: wgpu::TextureViewDimension, format: wgpu::TextureFormat) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::StorageTexture {
            access: wgpu::StorageTextureAccess::WriteOnly,
            format,
            view_dimension: dim,
        },
        count: None,
    }
}

fn create_compute_pass(
    device: &wgpu::Device,
    label: &str,
    module: &wgpu::ShaderModule,
    entry_point: &str,
    entries: &[wgpu::BindGroupLayoutEntry],
) -> (wgpu::BindGroupLayout, wgpu::ComputePipeline) {
    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some(label),
        entries,
    });
    let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: &[&layout],
        push_constant_ranges: &[],
    });
    let pipe = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some(entry_point),
        layout: Some(&pl),
        module,
        entry_point: Some(entry_point),
        compilation_options: Default::default(),
        cache: None,
    });
    (layout, pipe)
}

fn create_fullscreen_pass(
    device: &wgpu::Device,
    label: &str,
    module: &wgpu::ShaderModule,
    vs_entry: &str,
    fs_entry: &str,
    target_format: wgpu::TextureFormat,
    entries: &[wgpu::BindGroupLayoutEntry],
) -> (wgpu::BindGroupLayout, wgpu::RenderPipeline) {
    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some(label),
        entries,
    });
    let pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: &[&layout],
        push_constant_ranges: &[],
    });
    let targets = [Some(wgpu::ColorTargetState {
        format: target_format,
        blend: None,
        write_mask: wgpu::ColorWrites::ALL,
    })];
    let pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(&pl),
        vertex: wgpu::VertexState {
            module,
            entry_point: Some(vs_entry),
            compilation_options: Default::default(),
            buffers: &[],
        },
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            cull_mode: None,
            ..Default::default()
        },
        depth_stencil: None,
        multisample: Default::default(),
        fragment: Some(wgpu::FragmentState {
            module,
            entry_point: Some(fs_entry),
            compilation_options: Default::default(),
            targets: &targets,
        }),
        multiview: None,
        cache: None,
    });
    (layout, pipe)
}
fn bgl_sampler(binding: u32, visibility: wgpu::ShaderStages) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
        count: None,
    }
}

/// Device-level resources, created once and kept across surface loss.
pub struct Core {
    pub adapter: wgpu::Adapter,
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    ubuf: wgpu::Buffer,
    linear_sampler: wgpu::Sampler,
    // MRT forward pass (fixed offscreen formats)
    fwd_layout: wgpu::BindGroupLayout,
    fwd_bind: wgpu::BindGroup,
    font_view: wgpu::TextureView,
    font_sampler: wgpu::Sampler,
    pbr_pipe: wgpu::RenderPipeline,
    sky_pipe: wgpu::RenderPipeline,
    ui_pipe: wgpu::RenderPipeline,
    // Hi-Z pyramid
    hiz_copy_layout: wgpu::BindGroupLayout,
    hiz_copy_pipe: wgpu::ComputePipeline,
    hiz_down_layout: wgpu::BindGroupLayout,
    hiz_down_pipe: wgpu::ComputePipeline,
    // 64^3 3D radiance voxel volume (ping-pong for multi-bounce feedback)
    _voxel_tex: [wgpu::Texture; 2],
    voxel_full_views: [wgpu::TextureView; 2],
    voxel_mip_views: [[wgpu::TextureView; VOXEL_MIPS as usize]; 2],
    voxel_counts_buf: wgpu::Buffer,
    voxel_meshes_buf: wgpu::Buffer,
    voxel_meshes_cap: usize,
    voxel_quads_buf: wgpu::Buffer,
    voxel_quads_cap: usize,
    voxel_inject_layout: wgpu::BindGroupLayout,
    voxel_inject_pipe: wgpu::ComputePipeline,
    voxel_inject_binds: [wgpu::BindGroup; 2],
    voxel_mip_pipe: wgpu::ComputePipeline,
    voxel_mip_binds: [[wgpu::BindGroup; (VOXEL_MIPS - 1) as usize]; 2],
    voxel_ping: usize,
    // Half-res 4-part GI resolve
    gi_resolve_layout: wgpu::BindGroupLayout,
    gi_resolve_pipe: wgpu::ComputePipeline,
    // Bilateral composite (fixed Rgba16Float target) + Tone-map (swapchain format)
    composite_layout: wgpu::BindGroupLayout,
    composite_pipe: wgpu::RenderPipeline,
    composite_shader: wgpu::ShaderModule,
    tonemap_layout: wgpu::BindGroupLayout,
    tonemap_pipe: Option<wgpu::RenderPipeline>,
    pipe_format: Option<wgpu::TextureFormat>,
    // Scene geometry & instance buffers
    cube: GpuMesh,
    instances: wgpu::Buffer,
    instance_capacity: usize,
    ui_instances: wgpu::Buffer,
    ui_instance_capacity: usize,
    _font_tex: wgpu::Texture,
    // Scratch CPU vecs for voxelization (zero per-frame alloc)
    scratch_meshes: Vec<VoxelMesh>,
    scratch_quads: Vec<VoxelQuad>,
    // Compiled declarative render graph (zero per-frame heap alloc; recompiled only on mode/size change)
    frame_graph: CompiledGraph<FramePassKey>,
    frame_graph_gi: bool,
    frame_graph_dims: (u32, u32),
    frame_idx: u32,
    pub backend_info: String,
}

struct GiTargets {
    hiz_mips: u32,
    half_w: u32,
    half_h: u32,
    _depth_tex: wgpu::Texture,
    depth_view: wgpu::TextureView,
    _direct_hdr_tex: wgpu::Texture,
    direct_hdr_view: wgpu::TextureView,
    _g_normal_rough_tex: wgpu::Texture,
    g_normal_rough_view: wgpu::TextureView,
    _g_albedo_metal_tex: wgpu::Texture,
    g_albedo_metal_view: wgpu::TextureView,
    _g_coat_ior_tex: wgpu::Texture,
    g_coat_ior_view: wgpu::TextureView,
    _hiz_tex: wgpu::Texture,
    _hiz_full_view: wgpu::TextureView,
    _gi_diffuse_tex: wgpu::Texture,
    _gi_specular_tex: wgpu::Texture,
    lit_hdr_tex: wgpu::Texture,
    lit_hdr_view: wgpu::TextureView,
    prev_hdr_tex: wgpu::Texture,
    hiz_copy_bind: wgpu::BindGroup,
    hiz_down_binds: Vec<wgpu::BindGroup>,
    gi_resolve_binds: [wgpu::BindGroup; 2],
    composite_bind: wgpu::BindGroup,
    tonemap_bind: wgpu::BindGroup,
}

fn build_gi_targets(core: &Core, w: u32, h: u32) -> GiTargets {
    let w = w.max(1);
    let h = h.max(1);
    let half_w = w.div_ceil(2).max(1);
    let half_h = h.div_ceil(2).max(1);
    let max_dim = w.max(h) as f32;
    let hiz_mips = (max_dim.log2().floor() as u32 + 1).clamp(1, MAX_HIZ_MIPS);

    let (_depth_tex, depth_view) = make_2d_tex(
        &core.device, "depth", w, h, 1, DEPTH,
        wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
    );
    let (_direct_hdr_tex, direct_hdr_view) = make_2d_tex(
        &core.device, "direct_hdr", w, h, 1, HDR,
        wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
    );
    let (_g_normal_rough_tex, g_normal_rough_view) = make_2d_tex(
        &core.device, "g_normal_rough", w, h, 1, HDR,
        wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
    );
    let (_g_albedo_metal_tex, g_albedo_metal_view) = make_2d_tex(
        &core.device, "g_albedo_metal", w, h, 1, HDR,
        wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
    );
    let (_g_coat_ior_tex, g_coat_ior_view) = make_2d_tex(
        &core.device, "g_coat_ior", w, h, 1, COAT_FMT,
        wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
    );
    let (_hiz_tex, _hiz_full_view) = make_2d_tex(
        &core.device, "hiz", w, h, hiz_mips, HIZ_FMT,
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
        &core.device, "gi_diffuse", half_w, half_h, 1, HDR,
        wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING,
    );
    let (_gi_specular_tex, gi_specular_view) = make_2d_tex(
        &core.device, "gi_specular", half_w, half_h, 1, HDR,
        wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::STORAGE_BINDING,
    );
    let (lit_hdr_tex, lit_hdr_view) = make_2d_tex(
        &core.device, "lit_hdr", w, h, 1, HDR,
        wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_SRC,
    );
    let (prev_hdr_tex, prev_hdr_view) = make_2d_tex(
        &core.device, "prev_hdr", w, h, 1, HDR,
        wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
    );

    let hiz_copy_bind = core.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("hiz_copy_bg"),
        layout: &core.hiz_copy_layout,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&depth_view) },
            wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&hiz_mip_views[0]) },
        ],
    });
    let hiz_down_binds: Vec<wgpu::BindGroup> = (1..hiz_mips as usize)
        .map(|m| {
            core.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("hiz_down_bg"),
                layout: &core.hiz_down_layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&hiz_mip_views[m - 1]) },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&hiz_mip_views[m]) },
                ],
            })
        })
        .collect();

    let gi_resolve_binds = std::array::from_fn(|ping| {
        core.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("gi_resolve_bg"),
            layout: &core.gi_resolve_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: core.ubuf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&_hiz_full_view) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&g_normal_rough_view) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&g_albedo_metal_view) },
                wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(&g_coat_ior_view) },
                wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::TextureView(&prev_hdr_view) },
                wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::TextureView(&core.voxel_full_views[ping]) },
                wgpu::BindGroupEntry { binding: 7, resource: wgpu::BindingResource::Sampler(&core.linear_sampler) },
                wgpu::BindGroupEntry { binding: 8, resource: wgpu::BindingResource::TextureView(&gi_diffuse_view) },
                wgpu::BindGroupEntry { binding: 9, resource: wgpu::BindingResource::TextureView(&gi_specular_view) },
            ],
        })
    });

    let composite_bind = core.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("composite_bg"),
        layout: &core.composite_layout,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: core.ubuf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&direct_hdr_view) },
            wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&g_normal_rough_view) },
            wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&g_albedo_metal_view) },
            wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(&g_coat_ior_view) },
            wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::TextureView(&_hiz_full_view) },
            wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::TextureView(&gi_diffuse_view) },
            wgpu::BindGroupEntry { binding: 7, resource: wgpu::BindingResource::TextureView(&gi_specular_view) },
        ],
    });

    let tonemap_bind = core.device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("tonemap_bg"),
        layout: &core.tonemap_layout,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: core.ubuf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&lit_hdr_view) },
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
        gi_resolve_binds,
        composite_bind,
        tonemap_bind,
    }
}

/// GPU resources bound by the voxel-injection compute pass (borrowed).
struct VoxelInjectBindInputs<'a> {
    device: &'a wgpu::Device,
    layout: &'a wgpu::BindGroupLayout,
    ubuf: &'a wgpu::Buffer,
    counts: &'a wgpu::Buffer,
    meshes: &'a wgpu::Buffer,
    quads: &'a wgpu::Buffer,
    voxel_full_views: &'a [wgpu::TextureView; 2],
    voxel_mip_views: &'a [[wgpu::TextureView; VOXEL_MIPS as usize]; 2],
    linear_sampler: &'a wgpu::Sampler,
}

fn make_voxel_inject_binds(inputs: &VoxelInjectBindInputs<'_>) -> [wgpu::BindGroup; 2] {
    let &VoxelInjectBindInputs {
        device, layout, ubuf, counts, meshes, quads, voxel_full_views, voxel_mip_views, linear_sampler,
    } = inputs;
    std::array::from_fn(|ping| {
        let prev = 1 - ping;
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("voxel_inject_bg"),
            layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: ubuf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: counts.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: meshes.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 3, resource: quads.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::TextureView(&voxel_full_views[prev]) },
                wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::Sampler(linear_sampler) },
                wgpu::BindGroupEntry { binding: 6, resource: wgpu::BindingResource::TextureView(&voxel_mip_views[ping][0]) },
            ],
        })
    })
}

pub struct SurfaceState {
    pub surface: wgpu::Surface<'static>,
    pub config: wgpu::SurfaceConfiguration,
    targets: GiTargets,
    pub srgb: bool,
    pub native_window: *mut std::ffi::c_void,
}

pub struct Renderer {
    pub instance: wgpu::Instance,
    pub core: Option<Core>,
    pub surf: Option<SurfaceState>,
    start: Instant,
    last_frame: Instant,
    fps: f32,
    pub last_error: String,
    inv_view_proj: Mat4,
    eye: Vec3,
    view_size: (f32, f32),
}

impl Default for Renderer {
    fn default() -> Self { Self::new() }
}

impl Renderer {
    pub fn new() -> Self {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: wgpu::Backends::VULKAN | wgpu::Backends::GL,
            ..Default::default()
        });
        Renderer {
            instance,
            core: None,
            surf: None,
            start: Instant::now(),
            last_frame: Instant::now(),
            fps: 0.0,
            last_error: String::new(),
            inv_view_proj: Mat4::IDENTITY,
            eye: Vec3::Z * 4.4,
            view_size: (1.0, 1.0),
        }
    }

    pub fn info(&self) -> String {
        let b = self.core.as_ref().map(|c| c.backend_info.clone()).unwrap_or_else(|| {
            if self.last_error.is_empty() { "starting…".into() } else { format!("GPU error: {}", self.last_error) }
        });
        format!("{} · {:.0} FPS", b, self.fps)
    }

    fn ensure_core(&mut self, surface: &wgpu::Surface<'static>) -> Result<(), crate::error::RendererError> {
        if self.core.is_some() { return Ok(()); }
        let adapter = pollster::block_on(self.instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: Some(surface),
            force_fallback_adapter: false,
        })).map_err(|e| crate::error::RendererError::NoAdapter(e.to_string()))?;
        let info = adapter.get_info();
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("pbrviz"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::downlevel_defaults().using_resolution(adapter.limits()),
            memory_hints: wgpu::MemoryHints::Performance,
            trace: wgpu::Trace::Off,
        })).map_err(|e| crate::error::RendererError::DeviceRequest(e.to_string()))?;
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

        let atlas = generate_sdf_atlas();
        let font_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("sdf font atlas"),
            size: wgpu::Extent3d { width: atlas.width, height: atlas.height, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        queue.write_texture(
            wgpu::TexelCopyTextureInfo { texture: &font_tex, mip_level: 0, origin: wgpu::Origin3d::ZERO, aspect: wgpu::TextureAspect::All },
            &atlas.data,
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(atlas.width), rows_per_image: Some(atlas.height) },
            wgpu::Extent3d { width: atlas.width, height: atlas.height, depth_or_array_layers: 1 },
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
                wgpu::BindGroupEntry { binding: 0, resource: ubuf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&font_view) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&font_sampler) },
                wgpu::BindGroupEntry { binding: 3, resource: instances.as_entire_binding() },
            ],
        });
        let pbr_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("pbr.wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("pbr.wgsl").into()),
        });
        let fwd_pl = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("fwd_pl"),
            bind_group_layouts: &[&fwd_layout],
            push_constant_ranges: &[],
        });
        let mrt_opaque = [
            Some(wgpu::ColorTargetState { format: HDR, blend: None, write_mask: wgpu::ColorWrites::ALL }),
            Some(wgpu::ColorTargetState { format: HDR, blend: None, write_mask: wgpu::ColorWrites::ALL }),
            Some(wgpu::ColorTargetState { format: HDR, blend: None, write_mask: wgpu::ColorWrites::ALL }),
            Some(wgpu::ColorTargetState { format: COAT_FMT, blend: None, write_mask: wgpu::ColorWrites::ALL }),
        ];
        let mrt_ui = [
            Some(wgpu::ColorTargetState { format: HDR, blend: Some(wgpu::BlendState::ALPHA_BLENDING), write_mask: wgpu::ColorWrites::ALL }),
            Some(wgpu::ColorTargetState { format: HDR, blend: None, write_mask: wgpu::ColorWrites::ALL }),
            Some(wgpu::ColorTargetState { format: HDR, blend: None, write_mask: wgpu::ColorWrites::ALL }),
            Some(wgpu::ColorTargetState { format: COAT_FMT, blend: None, write_mask: wgpu::ColorWrites::ALL }),
        ];
        let vattrs = wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3, 2 => Float32x4, 3 => Float32x3, 4 => Float32x3, 5 => Float32x4, 6 => Float32x2];
        let vbl = wgpu::VertexBufferLayout { array_stride: std::mem::size_of::<Vertex>() as u64, step_mode: wgpu::VertexStepMode::Vertex, attributes: &vattrs };
        let pbr_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("pbr_mrt"),
            layout: Some(&fwd_pl),
            vertex: wgpu::VertexState { module: &pbr_shader, entry_point: Some("vs_main"), compilation_options: Default::default(), buffers: &[vbl] },
            primitive: wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::TriangleList, cull_mode: Some(wgpu::Face::Back), front_face: wgpu::FrontFace::Ccw, ..Default::default() },
            depth_stencil: Some(wgpu::DepthStencilState { format: DEPTH, depth_write_enabled: true, depth_compare: wgpu::CompareFunction::Less, stencil: Default::default(), bias: Default::default() }),
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState { module: &pbr_shader, entry_point: Some("fs_main"), compilation_options: Default::default(), targets: &mrt_opaque }),
            multiview: None,
            cache: None,
        });
        let sky_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("sky_mrt"),
            layout: Some(&fwd_pl),
            vertex: wgpu::VertexState { module: &pbr_shader, entry_point: Some("vs_sky"), compilation_options: Default::default(), buffers: &[] },
            primitive: wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::TriangleList, cull_mode: None, ..Default::default() },
            depth_stencil: Some(wgpu::DepthStencilState { format: DEPTH, depth_write_enabled: false, depth_compare: wgpu::CompareFunction::Always, stencil: Default::default(), bias: Default::default() }),
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState { module: &pbr_shader, entry_point: Some("fs_sky"), compilation_options: Default::default(), targets: &mrt_opaque }),
            multiview: None,
            cache: None,
        });
        let ui_attrs = wgpu::vertex_attr_array![
            0 => Float32x4, 1 => Float32x4, 2 => Float32x4, 3 => Float32x4,
            4 => Float32x4, 5 => Float32x4, 6 => Float32x4, 7 => Float32x4,
            8 => Float32x4, 9 => Float32x4, 10 => Float32x4
        ];
        let ui_ibl = wgpu::VertexBufferLayout { array_stride: std::mem::size_of::<UiInstance>() as u64, step_mode: wgpu::VertexStepMode::Instance, attributes: &ui_attrs };
        let ui_pipe = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("ui_mrt"),
            layout: Some(&fwd_pl),
            vertex: wgpu::VertexState { module: &pbr_shader, entry_point: Some("vs_ui"), compilation_options: Default::default(), buffers: &[ui_ibl] },
            primitive: wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::TriangleList, cull_mode: None, ..Default::default() },
            depth_stencil: Some(wgpu::DepthStencilState { format: DEPTH, depth_write_enabled: true, depth_compare: wgpu::CompareFunction::LessEqual, stencil: Default::default(), bias: Default::default() }),
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState { module: &pbr_shader, entry_point: Some("fs_ui"), compilation_options: Default::default(), targets: &mrt_ui }),
            multiview: None,
            cache: None,
        });

        // ---- 2. Hi-Z compute pipelines ----
        let hiz_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("gi_hiz.wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("gi_hiz.wgsl").into()),
        });
        let (hiz_copy_layout, hiz_copy_pipe) = create_compute_pass(
            &device, "hiz_copy_bgl", &hiz_shader, "cs_hiz_copy",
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
            &device, "hiz_down_bgl", &hiz_shader, "cs_hiz_downsample",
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
            contents: bytemuck::bytes_of(&VoxelCounts { mesh_count: 0, quad_count: 0, pad0: 0, pad1: 0 }),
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
            source: wgpu::ShaderSource::Wgsl(include_str!("gi_voxel.wgsl").into()),
        });
        let (voxel_inject_layout, voxel_inject_pipe) = create_compute_pass(
            &device, "voxel_inject_bgl", &voxel_shader, "cs_voxel_inject",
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
            device: &device, layout: &voxel_inject_layout, ubuf: &ubuf, counts: &voxel_counts_buf,
            meshes: &voxel_meshes_buf, quads: &voxel_quads_buf, voxel_full_views: &voxel_full_views,
            voxel_mip_views: &voxel_mip_views, linear_sampler: &linear_sampler,
        });
        let (voxel_mip_layout, voxel_mip_pipe) = create_compute_pass(
            &device, "voxel_mip_bgl", &voxel_shader, "cs_voxel_mip",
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
                        wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&voxel_mip_views[ping][m]) },
                        wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&voxel_mip_views[ping][m + 1]) },
                    ],
                })
            })
        });

        // ---- 4. Half-Res 4-Part GI Resolve pipeline ----
        let gi_resolve_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("gi_resolve.wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("gi_resolve.wgsl").into()),
        });
        let (gi_resolve_layout, gi_resolve_pipe) = create_compute_pass(
            &device, "gi_resolve_bgl", &gi_resolve_shader, "cs_gi_resolve",
            &[
                bgl_uniform(0, wgpu::ShaderStages::COMPUTE),
                bgl_tex2d(1, wgpu::ShaderStages::COMPUTE, false), // R32Float Hi-Z (textureLoad only)
                bgl_tex2d(2, wgpu::ShaderStages::COMPUTE, false),
                bgl_tex2d(3, wgpu::ShaderStages::COMPUTE, false),
                bgl_tex2d(4, wgpu::ShaderStages::COMPUTE, false),
                bgl_tex2d(5, wgpu::ShaderStages::COMPUTE, true),  // prev_hdr (linear sampled)
                bgl_tex3d(6, wgpu::ShaderStages::COMPUTE, true),  // 64^3 voxel volume
                bgl_sampler(7, wgpu::ShaderStages::COMPUTE),
                bgl_storage_tex(8, wgpu::TextureViewDimension::D2, HDR),
                bgl_storage_tex(9, wgpu::TextureViewDimension::D2, HDR),
            ],
        );

        // ---- 5. Bilateral Composite + ACES Tone-Map ----
        let composite_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("gi_composite.wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("gi_composite.wgsl").into()),
        });
        let (composite_layout, composite_pipe) = create_fullscreen_pass(
            &device, "gi_composite", &composite_shader, "vs_fsq", "fs_composite", HDR,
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
        let cube = upload(&device, &mesh::morph_mesh());
        let frame_graph = build_engine_frame_graph(1, 1, true).expect("default frame graph compiles");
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
        log::info!("pbrviz v16 adapter: {} {:?} {:?}", info.name, info.backend, info.driver);
        self.core = Some(Core {
            adapter,
            device,
            queue,
            ubuf,
            linear_sampler,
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
            cube,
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

    pub fn attach(&mut self, native_window: *mut std::ffi::c_void, w: u32, h: u32) -> Result<(), crate::error::RendererError> {
        self.detach();
        let nn = std::ptr::NonNull::new(native_window).ok_or(crate::error::RendererError::NullNativeWindow)?;
        let raw_window_handle = raw_window_handle::RawWindowHandle::AndroidNdk(raw_window_handle::AndroidNdkWindowHandle::new(nn));
        let raw_display_handle = raw_window_handle::RawDisplayHandle::Android(raw_window_handle::AndroidDisplayHandle::new());
        let surface = unsafe {
            self.instance.create_surface_unsafe(wgpu::SurfaceTargetUnsafe::RawHandle {
                raw_display_handle,
                raw_window_handle,
            })
        }.map_err(|e| crate::error::RendererError::SurfaceCreation(e.to_string()))?;
        if let Err(e) = self.ensure_core(&surface) {
            drop(surface);
            return Err(e);
        }
        let core = self.core.as_ref().unwrap();
        let caps = surface.get_capabilities(&core.adapter);
        if caps.formats.is_empty() {
            return Err(crate::error::RendererError::NoSurfaceFormats);
        }
        let format = caps.formats.iter().copied().find(|f| !f.is_srgb()).unwrap_or(caps.formats[0]);
        let srgb = format.is_srgb();
        let alpha_mode = if caps.alpha_modes.contains(&wgpu::CompositeAlphaMode::Opaque) {
            wgpu::CompositeAlphaMode::Opaque
        } else {
            caps.alpha_modes[0]
        };
        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format,
            width: w.max(1),
            height: h.max(1),
            present_mode: wgpu::PresentMode::Fifo,
            desired_maximum_frame_latency: 2,
            alpha_mode,
            view_formats: vec![],
        };
        surface.configure(&core.device, &config);
        let targets = build_gi_targets(core, config.width, config.height);
        log::info!("pbrviz v11 surface attached {}x{} format {:?} srgb={}", w, h, format, srgb);
        self.surf = Some(SurfaceState { surface, config, targets, srgb, native_window });
        self.ensure_tonemap_pipeline(format);
        Ok(())
    }

    pub fn detach(&mut self) {
        if let Some(s) = self.surf.take() {
            let nw = s.native_window;
            drop(s);
            #[cfg(target_os = "android")]
            unsafe {
                if !nw.is_null() {
                    ndk_sys::ANativeWindow_release(nw as *mut ndk_sys::ANativeWindow);
                }
            }
            let _ = nw;
            log::info!("pbrviz surface detached");
        }
    }

    pub fn resize(&mut self, w: u32, h: u32) {
        if w == 0 || h == 0 { return; }
        if let (Some(core), Some(s)) = (self.core.as_ref(), self.surf.as_mut()) {
            if s.config.width != w || s.config.height != h {
                s.config.width = w;
                s.config.height = h;
                s.surface.configure(&core.device, &s.config);
                s.targets = build_gi_targets(core, w, h);
            }
        }
    }

    fn ensure_tonemap_pipeline(&mut self, format: wgpu::TextureFormat) {
        let core = match self.core.as_mut() { Some(c) => c, None => return };
        if core.pipe_format == Some(format) { return; }
        let pl = core.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("tonemap_pl"),
            bind_group_layouts: &[&core.tonemap_layout],
            push_constant_ranges: &[],
        });
        let targets = [Some(wgpu::ColorTargetState { format, blend: None, write_mask: wgpu::ColorWrites::ALL })];
        let pipe = core.device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("tonemap"),
            layout: Some(&pl),
            vertex: wgpu::VertexState { module: &core.composite_shader, entry_point: Some("vs_fsq"), compilation_options: Default::default(), buffers: &[] },
            primitive: wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::TriangleList, cull_mode: None, ..Default::default() },
            depth_stencil: None,
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState { module: &core.composite_shader, entry_point: Some("fs_tonemap"), compilation_options: Default::default(), targets: &targets }),
            multiview: None,
            cache: None,
        });
        core.tonemap_pipe = Some(pipe);
        core.pipe_format = Some(format);
    }

    pub fn screen_ray(&self, x: f32, y: f32) -> Ray {
        let (w, h) = self.view_size;
        let ndc_x = 2.0 * x / w.max(1.0) - 1.0;
        let ndc_y = 1.0 - 2.0 * y / h.max(1.0);
        let p_far = self.inv_view_proj * glam::Vec4::new(ndc_x, ndc_y, 1.0, 1.0);
        let target = p_far.truncate() / p_far.w;
        (self.eye, (target - self.eye).normalize_or_zero())
    }

    pub fn render(&mut self, snap: &RenderSnapshot) {
        let now = Instant::now();
        let dt = now.duration_since(self.last_frame).as_secs_f32();
        self.last_frame = now;
        if dt > 0.0 && dt < 1.0 {
            let inst = 1.0 / dt;
            self.fps = if self.fps == 0.0 { inst } else { self.fps * 0.9 + inst * 0.1 };
        }
        let t = now.duration_since(self.start).as_secs_f32();
        let (core, s) = match (self.core.as_mut(), self.surf.as_mut()) { (Some(c), Some(s)) => (c, s), _ => return };
        let frame = match s.surface.get_current_texture() {
            Ok(f) => f,
            Err(wgpu::SurfaceError::Lost) | Err(wgpu::SurfaceError::Outdated) => {
                s.surface.configure(&core.device, &s.config);
                s.targets = build_gi_targets(core, s.config.width, s.config.height);
                return;
            }
            Err(e) => { log::warn!("acquire failed: {e}"); return; }
        };
        let swap_view = frame.texture.create_view(&Default::default());
        let fw = s.config.width;
        let fh = s.config.height;

        core.frame_idx = core.frame_idx.wrapping_add(1);
        let ud = build_uniforms(snap, fw, fh, s.targets.hiz_mips, t, core.frame_idx, s.srgb);
        self.inv_view_proj = ud.view_proj.inverse();
        self.eye = ud.eye;
        self.view_size = (fw as f32, fh as f32);
        core.queue.write_buffer(&core.ubuf, 0, bytemuck::bytes_of(&ud.uniforms));

        // ---- Upload mesh & UI instance buffers ----
        let count = snap.instances.len();
        if count > core.instance_capacity {
            core.instance_capacity = count.next_power_of_two();
            core.instances = core.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("instance storage buffer"),
                size: (core.instance_capacity * std::mem::size_of::<InstanceData>()) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            core.fwd_bind = core.device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("fwd_bg"),
                layout: &core.fwd_layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: core.ubuf.as_entire_binding() },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&core.font_view) },
                    wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&core.font_sampler) },
                    wgpu::BindGroupEntry { binding: 3, resource: core.instances.as_entire_binding() },
                ],
            });
        }
        if count > 0 {
            core.queue.write_buffer(&core.instances, 0, bytemuck::cast_slice(&snap.instances));
        }

        let ui_count = snap.ui_instances.len();
        if ui_count > core.ui_instance_capacity {
            core.ui_instance_capacity = ui_count.next_power_of_two();
            core.ui_instances = core.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("ui pbr instances"),
                size: (core.ui_instance_capacity * std::mem::size_of::<UiInstance>()) as u64,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
        }
        if ui_count > 0 {
            core.queue.write_buffer(&core.ui_instances, 0, bytemuck::cast_slice(&snap.ui_instances));
        }

        // ---- Pack scene meshes + glowing UI quads for 3D compute voxelization ----
        let gi_enabled = snap.gi.enabled;
        let ping = core.voxel_ping;
        if gi_enabled {
            core.scratch_meshes.clear();
            for inst in &snap.instances {
                let m = Mat4::from_cols_array_2d(&inst.model);
                let sx = m.x_axis.truncate().length().max(0.02);
                let sy = m.y_axis.truncate().length().max(0.02);
                let sz = m.z_axis.truncate().length().max(0.02);
                let scales = [sx, sy, sz];
                let mut rot_cols = m.to_cols_array_2d();
                for c in 0..3 {
                    let v = Vec3::new(rot_cols[c][0], rot_cols[c][1], rot_cols[c][2]).normalize_or_zero();
                    rot_cols[c] = [v.x, v.y, v.z, scales[c]];
                }
                rot_cols[3] = [sx, inst.morph, 0.0, 1.0];
                core.scratch_meshes.push(VoxelMesh {
                    inv_model: m.inverse().to_cols_array_2d(),
                    model_rot: rot_cols,
                    base_color: inst.material.base_color,
                    emissive: [inst.material.emissive[0], inst.material.emissive[1], inst.material.emissive[2], inst.material.params[0]],
                });
            }

            core.scratch_quads.clear();
            for ui in &snap.ui_instances {
                // Inject non-glyph panels, tracks, knobs, buttons & emissive elements into the voxel volume
                if ui.emissive[3] >= 0.5 || ui.color[3] < 0.15 { continue; }
                let m = Mat4::from_cols_array_2d(&ui.model);
                let sx = m.x_axis.truncate().length();
                let sy = m.y_axis.truncate().length();
                let radius = 0.5 * (sx * sx + sy * sy).sqrt();
                if radius < 0.02 { continue; }
                let center = m.w_axis.truncate();
                // Emissive + subtle ambient albedo contribution for the UI quad
                let rad = [
                    ui.emissive[0] + ui.color[0] * 0.25,
                    ui.emissive[1] + ui.color[1] * 0.25,
                    ui.emissive[2] + ui.color[2] * 0.25,
                    ui.color[3].clamp(0.0, 1.0),
                ];
                core.scratch_quads.push(VoxelQuad {
                    inv_model: m.inverse().to_cols_array_2d(),
                    radiance: rad,
                    bounds: [center.x, center.y, center.z, radius],
                });
            }

            let mut rebuild_voxel_bg = false;
            if core.scratch_meshes.len() > core.voxel_meshes_cap {
                core.voxel_meshes_cap = core.scratch_meshes.len().next_power_of_two();
                core.voxel_meshes_buf = core.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("voxel_meshes"),
                    size: (core.voxel_meshes_cap * std::mem::size_of::<VoxelMesh>()) as u64,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                rebuild_voxel_bg = true;
            }
            if core.scratch_quads.len() > core.voxel_quads_cap {
                core.voxel_quads_cap = core.scratch_quads.len().next_power_of_two();
                core.voxel_quads_buf = core.device.create_buffer(&wgpu::BufferDescriptor {
                    label: Some("voxel_quads"),
                    size: (core.voxel_quads_cap * std::mem::size_of::<VoxelQuad>()) as u64,
                    usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                    mapped_at_creation: false,
                });
                rebuild_voxel_bg = true;
            }
            if rebuild_voxel_bg {
                core.voxel_inject_binds = make_voxel_inject_binds(&VoxelInjectBindInputs {
                    device: &core.device, layout: &core.voxel_inject_layout, ubuf: &core.ubuf,
                    counts: &core.voxel_counts_buf, meshes: &core.voxel_meshes_buf, quads: &core.voxel_quads_buf,
                    voxel_full_views: &core.voxel_full_views, voxel_mip_views: &core.voxel_mip_views,
                    linear_sampler: &core.linear_sampler,
                });
            }
            if !core.scratch_meshes.is_empty() {
                core.queue.write_buffer(&core.voxel_meshes_buf, 0, bytemuck::cast_slice(&core.scratch_meshes));
            }
            if !core.scratch_quads.is_empty() {
                core.queue.write_buffer(&core.voxel_quads_buf, 0, bytemuck::cast_slice(&core.scratch_quads));
            }
            let vc = VoxelCounts {
                mesh_count: core.scratch_meshes.len() as u32,
                quad_count: core.scratch_quads.len() as u32,
                pad0: 0,
                pad1: 0,
            };
            core.queue.write_buffer(&core.voxel_counts_buf, 0, bytemuck::bytes_of(&vc));
        }

        // Recompile the declarative Render Graph ONLY when GI mode or resolution changes (zero hot-path alloc).
        if core.frame_graph_gi != gi_enabled || core.frame_graph_dims != (fw, fh) {
            core.frame_graph = build_engine_frame_graph(fw, fh, gi_enabled).expect("engine frame graph valid");
            core.frame_graph_gi = gi_enabled;
            core.frame_graph_dims = (fw, fh);
        }

        let mut enc = core.device.create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("pbrviz v14 frame") });
        struct PassCtx<'a> {
            enc: &'a mut wgpu::CommandEncoder,
            swap_view: &'a wgpu::TextureView,
            targets: &'a GiTargets,
            fw: u32,
            fh: u32,
            count: usize,
            ui_count: usize,
            ping: usize,
        }
        let mut ctx = PassCtx {
            enc: &mut enc,
            swap_view: &swap_view,
            targets: &s.targets,
            fw,
            fh,
            count,
            ui_count,
            ping,
        };

        core.frame_graph.execute(&mut ctx, |pass, ctx| match pass {
            FramePassKey::ForwardMrt => {
                let clear0 = wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT), store: wgpu::StoreOp::Store };
                let mut rp = ctx.enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("ForwardMrtPass"),
                    color_attachments: &[
                        Some(wgpu::RenderPassColorAttachment { view: &ctx.targets.direct_hdr_view, resolve_target: None, ops: clear0, depth_slice: None }),
                        Some(wgpu::RenderPassColorAttachment { view: &ctx.targets.g_normal_rough_view, resolve_target: None, ops: clear0, depth_slice: None }),
                        Some(wgpu::RenderPassColorAttachment { view: &ctx.targets.g_albedo_metal_view, resolve_target: None, ops: clear0, depth_slice: None }),
                        Some(wgpu::RenderPassColorAttachment { view: &ctx.targets.g_coat_ior_view, resolve_target: None, ops: clear0, depth_slice: None }),
                    ],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &ctx.targets.depth_view,
                        depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Store }),
                        stencil_ops: None,
                    }),
                    timestamp_writes: None,
                    occlusion_query_set: None,
                });
                rp.set_bind_group(0, &core.fwd_bind, &[]);
                rp.set_pipeline(&core.sky_pipe);
                rp.draw(0..3, 0..1);
                if ctx.count > 0 {
                    rp.set_pipeline(&core.pbr_pipe);
                    rp.set_vertex_buffer(0, core.cube.vb.slice(..));
                    rp.set_index_buffer(core.cube.ib.slice(..), wgpu::IndexFormat::Uint32);
                    rp.draw_indexed(0..core.cube.count, 0, 0..ctx.count as u32);
                }
                if ctx.ui_count > 0 {
                    rp.set_pipeline(&core.ui_pipe);
                    rp.set_vertex_buffer(0, core.ui_instances.slice(..));
                    rp.draw(0..6, 0..ctx.ui_count as u32);
                }
            }
            FramePassKey::HiZPyramid => {
                let mut cp = ctx.enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("HiZPyramidPass"), timestamp_writes: None });
                cp.set_pipeline(&core.hiz_copy_pipe);
                cp.set_bind_group(0, &ctx.targets.hiz_copy_bind, &[]);
                cp.dispatch_workgroups(ctx.fw.div_ceil(8), ctx.fh.div_ceil(8), 1);

                cp.set_pipeline(&core.hiz_down_pipe);
                let mut mw = ctx.fw;
                let mut mh = ctx.fh;
                for bg in &ctx.targets.hiz_down_binds {
                    mw = (mw / 2).max(1);
                    mh = (mh / 2).max(1);
                    cp.set_bind_group(0, bg, &[]);
                    cp.dispatch_workgroups(mw.div_ceil(8), mh.div_ceil(8), 1);
                }
            }
            FramePassKey::VoxelInject => {
                let mut cp = ctx.enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("VoxelInjectPass"), timestamp_writes: None });
                cp.set_pipeline(&core.voxel_inject_pipe);
                cp.set_bind_group(0, &core.voxel_inject_binds[ctx.ping], &[]);
                cp.dispatch_workgroups(VOXEL_DIM / 4, VOXEL_DIM / 4, VOXEL_DIM / 4);
            }
            FramePassKey::VoxelMipmap => {
                let mut cp = ctx.enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("VoxelMipmapPass"), timestamp_writes: None });
                cp.set_pipeline(&core.voxel_mip_pipe);
                let mut dim = VOXEL_DIM;
                for bg in &core.voxel_mip_binds[ctx.ping] {
                    dim = (dim / 2).max(1);
                    let g = dim.div_ceil(4);
                    cp.set_bind_group(0, bg, &[]);
                    cp.dispatch_workgroups(g, g, g);
                }
            }
            FramePassKey::GiResolve => {
                let mut cp = ctx.enc.begin_compute_pass(&wgpu::ComputePassDescriptor { label: Some("GiResolvePass"), timestamp_writes: None });
                cp.set_pipeline(&core.gi_resolve_pipe);
                cp.set_bind_group(0, &ctx.targets.gi_resolve_binds[ctx.ping], &[]);
                cp.dispatch_workgroups(ctx.targets.half_w.div_ceil(8), ctx.targets.half_h.div_ceil(8), 1);
            }
            FramePassKey::Composite => {
                let mut rp = ctx.enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("CompositePass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &ctx.targets.lit_hdr_view,
                        resolve_target: None,
                        ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
                        depth_slice: None,
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                });
                rp.set_pipeline(&core.composite_pipe);
                rp.set_bind_group(0, &ctx.targets.composite_bind, &[]);
                rp.draw(0..3, 0..1);
            }
            FramePassKey::HistoryCopy => {
                ctx.enc.copy_texture_to_texture(
                    ctx.targets.lit_hdr_tex.as_image_copy(),
                    ctx.targets.prev_hdr_tex.as_image_copy(),
                    wgpu::Extent3d { width: ctx.fw, height: ctx.fh, depth_or_array_layers: 1 },
                );
            }
            FramePassKey::ToneMap => {
                if let Some(tm_pipe) = &core.tonemap_pipe {
                    let mut rp = ctx.enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("ToneMapPass"),
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: ctx.swap_view,
                            resolve_target: None,
                            ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store },
                            depth_slice: None,
                        })],
                        depth_stencil_attachment: None,
                        timestamp_writes: None,
                        occlusion_query_set: None,
                    });
                    rp.set_pipeline(tm_pipe);
                    rp.set_bind_group(0, &ctx.targets.tonemap_bind, &[]);
                    rp.draw(0..3, 0..1);
                }
            }
        });

        core.queue.submit(Some(enc.finish()));
        frame.present();

        if gi_enabled {
            core.voxel_ping = 1 - ping;
        }
    }
}

impl Drop for Renderer {
    fn drop(&mut self) { self.detach(); }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::{fill_snapshot, spawn_scene, RenderSnapshot};
    use crate::ecs::World;
    use crate::error::RendererError;
    use crate::scheduler::{BatchPool, Scheduler, TickContext};

    #[test]
    fn cpu_uniforms_packing_and_renderer_lifecycle() {
        assert_eq!(c4([1.0, 2.0, 3.0], 4.0), [1.0, 2.0, 3.0, 4.0]);

        let mut w = World::default();
        let _scene = spawn_scene(&mut w);
        let mut pool = BatchPool::new();
        let sched = Scheduler::engine_default();
        let mut ctx = TickContext::new(pool.num_workers());
        w.tick(1.0 / 60.0, &pool, &sched, &mut ctx);

        let mut snap = RenderSnapshot::default();
        fill_snapshot(&mut snap, &w, 60.0, 1, 0);

        let ud = build_uniforms(&snap, 1280, 720, 6, 1.0, 1, false);
        assert!(ud.uniforms.cam_pos[3] > 0.0);
        assert!(ud.view_proj.determinant().is_finite());
        assert!(ud.eye.is_finite());

        let mut r = Renderer::new();
        assert!(r.info().contains("starting"));
        assert_eq!(r.attach(std::ptr::null_mut(), 800, 600), Err(RendererError::NullNativeWindow));
        r.resize(0, 0);
        let (ro, rd) = r.screen_ray(400.0, 300.0);
        assert!(ro.is_finite() && (rd.length() - 1.0).abs() < 1e-4);
        r.detach();
        pool.shutdown();
    }
}
