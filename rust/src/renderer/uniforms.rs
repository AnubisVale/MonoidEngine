//! GPU uniform buffer layout, uniform builder, and bind-group layout helpers.

use crate::engine::RenderSnapshot;
use crate::mesh;
use crate::scene::{GlobalIllumination, MAX_LIGHTS};
use glam::{Mat4, Vec3};

pub(super) const DEPTH: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
pub(super) const HDR: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
pub(super) const COAT_FMT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
pub(super) const HIZ_FMT: wgpu::TextureFormat = wgpu::TextureFormat::R32Float;
pub(super) const VOXEL_DIM: u32 = 64;
pub(super) const VOXEL_MIPS: u32 = 6; // 64 -> 32 -> 16 -> 8 -> 4 -> 2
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
    pub(super) pad0: u32,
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

/// Compute the integer world-space minimum voxel cell `origin_cell` for the active 64^3 toroidal window
/// `[origin_cell, origin_cell + 64)`. Moves smoothly in 1-voxel increments while every interior voxel
/// and every mip level (0..5) stays 100% locked to world coordinates (zero mip-phase popping).
#[inline]
pub fn compute_voxel_origin_cell(eye: Vec3, fwd: Vec3, eff_extent: f32) -> [i32; 3] {
    let voxel_size = (eff_extent / VOXEL_DIM as f32).max(1e-5);
    let target = eye + fwd.normalize_or_zero() * (eff_extent * 0.22);
    let desired_min = target - Vec3::splat(eff_extent * 0.5);
    [
        (desired_min.x / voxel_size).floor() as i32,
        (desired_min.y / voxel_size).floor() as i32,
        (desired_min.z / voxel_size).floor() as i32,
    ]
}

/// Center of the active world-locked toroidal voxel window `[origin_cell, origin_cell + 64)`.
/// Exact integer cell alignment: `world_min = voxel_center - 0.5 * eff_extent = origin_cell * voxel_size`.
#[inline]
pub fn compute_snapped_voxel_center(eye: Vec3, fwd: Vec3, eff_extent: f32) -> Vec3 {
    let voxel_size = (eff_extent / VOXEL_DIM as f32).max(1e-5);
    let origin = compute_voxel_origin_cell(eye, fwd, eff_extent);
    let half_dim = (VOXEL_DIM / 2) as f32;
    Vec3::new(
        (origin[0] as f32 + half_dim) * voxel_size,
        (origin[1] as f32 + half_dim) * voxel_size,
        (origin[2] as f32 + half_dim) * voxel_size,
    )
}

/// Bijection mapping a toroidal mip-0 storage texel `tid in [0, 64)^3` to its unique world-space
/// integer cell `wc in [origin_cell, origin_cell + 64)` such that `(wc as u32) & 63 == tid`.
#[inline]
pub fn toroidal_texel_to_world_cell(tid: [u32; 3], origin_cell: [i32; 3]) -> [i32; 3] {
    let mask = VOXEL_DIM - 1;
    let map = |t: u32, o: i32| -> i32 {
        let off = t.wrapping_sub(o as u32) & mask;
        o.wrapping_add(off as i32)
    };
    [
        map(tid[0], origin_cell[0]),
        map(tid[1], origin_cell[1]),
        map(tid[2], origin_cell[2]),
    ]
}

/// World-locked toroidal texel index for world cell `wc` at mip level `mip` (`0..VOXEL_MIPS`).
/// Invariant to `origin_cell`: child `(wc >> (m-1)) & (2*dim - 1)` always maps to `2 * tid + {0, 1}`.
#[inline]
pub fn world_cell_to_toroidal_mip_texel(wc: [i32; 3], mip: u32) -> [u32; 3] {
    let dim = VOXEL_DIM >> mip;
    let mask = dim - 1;
    [
        ((wc[0] >> mip) as u32) & mask,
        ((wc[1] >> mip) as u32) & mask,
        ((wc[2] >> mip) as u32) & mask,
    ]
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

pub(super) fn make_voxel_tex(
    device: &wgpu::Device,
    label: &str,
) -> (
    wgpu::Texture,
    wgpu::TextureView,
    [wgpu::TextureView; VOXEL_MIPS as usize],
) {
    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: VOXEL_DIM,
            height: VOXEL_DIM,
            depth_or_array_layers: VOXEL_DIM,
        },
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
