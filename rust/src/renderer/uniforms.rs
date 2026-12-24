//! GPU uniform buffer layout, uniform builder, and bind-group layout helpers.

use super::clipmap::{
    clipmap_level_extent, compute_snapped_voxel_center, CLIPMAP_LEVELS, VOXEL_DIM,
};
use super::forward_plus::compute_tile_dims;
use crate::engine::RenderSnapshot;
use crate::mesh;
use crate::scene::{GlobalIllumination, FORWARD_PLUS_TILE_SIZE, MAX_LIGHTS, MAX_LOCAL_LIGHTS};
use glam::{Mat4, Vec3};

pub(super) const DEPTH: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
pub(super) const HDR: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
pub(super) const COAT_FMT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
pub(super) const HIZ_FMT: wgpu::TextureFormat = wgpu::TextureFormat::R32Float;
pub(super) const MAX_HIZ_MIPS: u32 = 7;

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
    pub gi_params5: [f32; 4],
    pub clipmap_centers: [[f32; 4]; CLIPMAP_LEVELS],
    pub tile_params: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct VoxelMesh {
    pub(super) inv_model: [[f32; 4]; 4],
    pub(super) model_rot: [[f32; 4]; 4], // upper 3x3 = world normal rot, col3.x = world scale, col3.y = morph
    pub(super) base_color: [f32; 4],     // rgb linear albedo, w = metallic
    pub(super) emissive: [f32; 4],       // rgb HDR emission, w = roughness
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct VoxelQuad {
    pub(super) inv_model: [[f32; 4]; 4],
    pub(super) radiance: [f32; 4], // rgb direct+emissive radiance, w = opacity
    pub(super) bounds: [f32; 4],   // xyz world center, w = bounding radius
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct VoxelCounts {
    pub(super) mesh_count: u32,
    pub(super) quad_count: u32,
    pub(super) level: u32,
    pub(super) pad1: u32,
}

#[inline]
pub(super) fn c4(c: [f32; 3], w: f32) -> [f32; 4] {
    [c[0], c[1], c[2], w]
}

pub struct UniformsData {
    pub uniforms: Uniforms,
    pub view_proj: Mat4,
    pub eye: Vec3,
}

/// Compute the effective characteristic GI scale from the player's Transform scale and GlobalIllumination settings.
/// Clamped to [1e-3, 1e3] so extreme micro/giant player proportions stay numerically stable.
#[inline]
pub fn compute_effective_gi_scale(player_scale: f32, gi: &GlobalIllumination) -> f32 {
    let manual = if gi.gi_scale.is_finite() && gi.gi_scale > 0.0 {
        gi.gi_scale
    } else {
        1.0
    };
    let base = if gi.scale_aware {
        let ps = if player_scale.is_finite() && player_scale > 0.0 {
            player_scale
        } else {
            1.0
        };
        ps * manual
    } else {
        manual
    };
    base.clamp(1e-3, 1e3)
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
    let k = &snap.skybox;
    let g = &snap.gi;
    let gi_scale = compute_effective_gi_scale(snap.camera.player_scale, g);

    let fov = cam.fov_y_deg.clamp(20.0, 120.0);
    // Scale near/far with gi_scale so far/near depth precision stays constant across extreme player scales.
    let near = (cam.near.max(1e-3) * gi_scale).clamp(1e-5, 1000.0);
    let far = (cam.far.max(cam.near * 2.0) * gi_scale).max(near * 2.0);
    let proj = Mat4::perspective_rh(fov.to_radians(), aspect, near, far);
    let vp = proj * view_m;
    let inv_vp = vp.inverse();
    let mut lights_dir = [[0.0f32; 4]; MAX_LIGHTS];
    let mut lights_col = [[0.0f32; 4]; MAX_LIGHTS];
    let n = (snap.light_count as usize).min(MAX_LIGHTS);
    for i in 0..n {
        let l = &snap.lights[i];
        lights_dir[i] = [
            l.dir_to_light[0],
            l.dir_to_light[1],
            l.dir_to_light[2],
            l.intensity.max(0.0),
        ];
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
        sky_params: [
            k.intensity.max(0.0),
            k.ibl_intensity.max(0.0),
            k.floor_darkening,
            k.key_sharpness,
        ],
        gi_params0: [
            if g.enabled { 1.0 } else { 0.0 },
            g.voxel_diffuse_intensity.max(0.0),
            g.voxel_specular_intensity.max(0.0),
            g.voxel_bounce_strength.clamp(0.0, 8.0),
        ],
        gi_params1: [
            (g.voxel_world_extent.clamp(2.0, 128.0) * gi_scale).clamp(2e-3, 128_000.0),
            g.gtao_intensity.max(0.0),
            (g.gtao_radius.clamp(0.05, 4.0) * gi_scale).clamp(5e-5, 4000.0),
            g.bent_normal_strength.clamp(0.0, 1.0),
        ],
        gi_params2: [
            g.ssr_intensity.max(0.0),
            g.ssr_max_roughness.clamp(0.05, 1.0),
            (g.ssr_thickness.clamp(0.01, 2.0) * gi_scale).clamp(1e-5, 2000.0),
            g.ssr_border_fade.clamp(0.01, 0.45),
        ],
        gi_params3: {
            let eff_extent =
                (g.voxel_world_extent.clamp(2.0, 128.0) * gi_scale).clamp(2e-3, 128_000.0);
            let vc = compute_snapped_voxel_center(eye, fwd, eff_extent);
            [g.specular_occlusion_strength.max(0.0), vc.x, vc.y, vc.z]
        },
        gi_params4: [
            g.gtgi_intensity.clamp(0.0, 8.0),
            (g.gtgi_thickness.clamp(0.02, 2.0) * gi_scale).clamp(2e-5, 2000.0),
            gi_scale,
            0.0,
        ],
        gi_params5: [
            g.contact_shadow_strength.clamp(0.0, 1.0),
            (g.contact_shadow_length.clamp(0.05, 4.0) * gi_scale).clamp(5e-5, 4000.0),
            (g.contact_shadow_thickness.clamp(0.01, 1.0) * gi_scale).clamp(1e-5, 1000.0),
            0.0,
        ],
        clipmap_centers: {
            let eff_l0 = (g.voxel_world_extent.clamp(2.0, 128.0) * gi_scale).clamp(2e-3, 128_000.0);
            std::array::from_fn(|lvl| {
                let ext = clipmap_level_extent(eff_l0, lvl);
                let vc = compute_snapped_voxel_center(eye, fwd, ext);
                [vc.x, vc.y, vc.z, ext]
            })
        },
        tile_params: {
            let (tx, ty) = compute_tile_dims(full_w, full_h);
            [
                tx as f32,
                ty as f32,
                snap.local_lights.len().min(MAX_LOCAL_LIGHTS) as f32,
                FORWARD_PLUS_TILE_SIZE as f32,
            ]
        },
    };
    UniformsData {
        uniforms: u,
        view_proj: vp,
        eye,
    }
}

pub(super) struct GpuMesh {
    pub(super) vb: wgpu::Buffer,
    pub(super) ib: wgpu::Buffer,
    pub(super) count: u32,
}

pub(super) fn upload(device: &wgpu::Device, m: &mesh::Mesh) -> GpuMesh {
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
    GpuMesh {
        vb,
        ib,
        count: m.idx.len() as u32,
    }
}

pub(super) fn make_2d_tex(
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
        size: wgpu::Extent3d {
            width: w.max(1),
            height: h.max(1),
            depth_or_array_layers: 1,
        },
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

pub(super) fn make_clipmap_tex(
    device: &wgpu::Device,
    label: &str,
    mips: u32,
) -> (wgpu::Texture, wgpu::TextureView, Vec<wgpu::TextureView>) {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: VOXEL_DIM,
            height: VOXEL_DIM,
            depth_or_array_layers: VOXEL_DIM,
        },
        mip_level_count: mips,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D3,
        format: HDR,
        usage: wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::STORAGE_BINDING
            | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    let full = tex.create_view(&Default::default());
    let mip_views = (0..mips)
        .map(|m| {
            tex.create_view(&wgpu::TextureViewDescriptor {
                base_mip_level: m,
                mip_level_count: Some(1),
                ..Default::default()
            })
        })
        .collect();
    (tex, full, mip_views)
}

pub(super) fn make_voxel_staging_tex(
    device: &wgpu::Device,
    label: &str,
) -> (wgpu::Texture, wgpu::TextureView) {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: VOXEL_DIM,
            height: VOXEL_DIM,
            depth_or_array_layers: VOXEL_DIM,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D3,
        format: HDR,
        usage: wgpu::TextureUsages::STORAGE_BINDING | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = tex.create_view(&Default::default());
    (tex, view)
}

pub(super) fn bgl_storage_rw(
    binding: u32,
    visibility: wgpu::ShaderStages,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: false },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

pub(super) fn bgl_uniform(
    binding: u32,
    visibility: wgpu::ShaderStages,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}
pub(super) fn bgl_storage_ro(
    binding: u32,
    visibility: wgpu::ShaderStages,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only: true },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}
pub(super) fn bgl_tex2d(
    binding: u32,
    visibility: wgpu::ShaderStages,
    filterable: bool,
) -> wgpu::BindGroupLayoutEntry {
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
pub(super) fn bgl_tex3d(
    binding: u32,
    visibility: wgpu::ShaderStages,
    filterable: bool,
) -> wgpu::BindGroupLayoutEntry {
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
pub(super) fn bgl_storage_tex(
    binding: u32,
    dim: wgpu::TextureViewDimension,
    format: wgpu::TextureFormat,
) -> wgpu::BindGroupLayoutEntry {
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

pub(super) fn create_compute_pass(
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

pub(super) fn create_fullscreen_pass(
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
pub(super) fn bgl_sampler(
    binding: u32,
    visibility: wgpu::ShaderStages,
) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility,
        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
        count: None,
    }
}
