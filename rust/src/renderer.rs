use crate::engine::{InstanceData, RenderSnapshot};
use crate::scene::MAX_LIGHTS;
use crate::font_sdf::generate_sdf_atlas;
use crate::ui::UiInstance;
use crate::tap_queue::Ray;
use crate::mesh::{self, MorphVertex as Vertex};
use glam::{Mat4, Vec3};
use std::time::Instant;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Uniforms {
    view_proj: [[f32; 4]; 4],
    cam_pos: [f32; 4],
    cam_fwd: [f32; 4],
    cam_params: [f32; 4],
    light_count: [f32; 4],
    lights_dir: [[f32; 4]; MAX_LIGHTS],
    lights_col: [[f32; 4]; MAX_LIGHTS],
    sky_zenith: [f32; 4],
    sky_horizon: [f32; 4],
    sky_ground: [f32; 4],
    sky_nadir: [f32; 4],
    sky_horizon_band: [f32; 4],
    sky_top: [f32; 4],
    sky_key: [f32; 4],
    sky_rim: [f32; 4],
    sky_strip: [f32; 4],
    sky_floor: [f32; 4],
    sky_params: [f32; 4],
}

fn c4(c: [f32; 3], w: f32) -> [f32; 4] { [c[0], c[1], c[2], w] }

/// Build the GPU uniform block from the ECS snapshot (Camera, DirectionalLights, Skybox).
pub fn build_uniforms(snap: &RenderSnapshot, aspect: f32, time: f32, output_is_srgb: bool) -> UniformsData {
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
    let k = &snap.skybox;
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
        cam_pos: [eye.x, eye.y, eye.z, time],
        cam_fwd: [fwd.x, fwd.y, fwd.z, aspect],
        cam_params: [cam.exposure.max(0.0), (fov.to_radians() * 0.5).tan(), 0.0, if output_is_srgb { 1.0 } else { 0.0 }],
        light_count: [n as f32, 0.0, 0.0, 0.0],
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
    };
    UniformsData { uniforms: u, view_proj: vp, eye }
}

pub struct UniformsData { uniforms: Uniforms, pub view_proj: Mat4, pub eye: Vec3 }

struct GpuMesh {
    vb: wgpu::Buffer,
    ib: wgpu::Buffer,
    count: u32,
}

fn upload(device: &wgpu::Device, m: &mesh::Mesh) -> GpuMesh {
    use wgpu::util::DeviceExt;
    let vb = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("vb"), contents: bytemuck::cast_slice(&m.verts), usage: wgpu::BufferUsages::VERTEX,
    });
    let ib = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("ib"), contents: bytemuck::cast_slice(&m.idx), usage: wgpu::BufferUsages::INDEX,
    });
    GpuMesh { vb, ib, count: m.idx.len() as u32 }
}

const DEPTH: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;

/// Device-level resources, created once and kept across surface loss.
pub struct Core {
    pub adapter: wgpu::Adapter,
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    bind_layout: wgpu::BindGroupLayout,
    ubuf: wgpu::Buffer,
    bind: wgpu::BindGroup,
    shader: wgpu::ShaderModule,
    pbr_pipe: Option<wgpu::RenderPipeline>,
    sky_pipe: Option<wgpu::RenderPipeline>,
    ui_pipe: Option<wgpu::RenderPipeline>,
    pipe_format: Option<wgpu::TextureFormat>,
    cube: GpuMesh,
    instances: wgpu::Buffer,
    instance_capacity: usize,
    ui_instances: wgpu::Buffer,
    ui_instance_capacity: usize,
    _font_tex: wgpu::Texture,
    pub backend_info: String,
}

pub struct SurfaceState {
    pub surface: wgpu::Surface<'static>,
    pub config: wgpu::SurfaceConfiguration,
    depth: wgpu::TextureView,
    pub srgb: bool,
    /// raw ANativeWindow kept alive while the surface exists; released on detach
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
    /// inverse view-projection + eye of the most recent frame (for tap unprojection)
    inv_view_proj: Mat4,
    eye: Vec3,
    view_size: (f32, f32),
}

fn depth_view(device: &wgpu::Device, w: u32, h: u32) -> wgpu::TextureView {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some("depth"),
        size: wgpu::Extent3d { width: w.max(1), height: h.max(1), depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: DEPTH,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    }).create_view(&Default::default())
}

impl Renderer {
    pub fn new() -> Self {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: wgpu::Backends::VULKAN | wgpu::Backends::GL,
            ..Default::default()
        });
        Renderer {
            instance, core: None, surf: None,
            start: Instant::now(), last_frame: Instant::now(), fps: 0.0, 
            last_error: String::new(),
            inv_view_proj: Mat4::IDENTITY, eye: Vec3::Z * 4.2, view_size: (1.0, 1.0),
        }
    }

    pub fn info(&self) -> String {
        let b = self.core.as_ref().map(|c| c.backend_info.clone()).unwrap_or_else(|| {
            if self.last_error.is_empty() { "starting…".into() } else { format!("GPU error: {}", self.last_error) }
        });
        format!("{} · {:.0} FPS", b, self.fps)
    }

    fn ensure_core(&mut self, surface: &wgpu::Surface<'static>) -> Result<(), String> {
        if self.core.is_some() { return Ok(()); }
        let adapter = pollster::block_on(self.instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: Some(surface),
            force_fallback_adapter: false,
        })).map_err(|e| format!("no adapter: {e}"))?;
        let info = adapter.get_info();
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("pbrviz"),
            required_features: wgpu::Features::empty(),
            required_limits: wgpu::Limits::downlevel_defaults().using_resolution(adapter.limits()),
            memory_hints: wgpu::MemoryHints::Performance,
            trace: wgpu::Trace::Off,
        })).map_err(|e| format!("device: {e}"))?;
        device.on_uncaptured_error(Box::new(|e| log::error!("wgpu uncaptured error: {e}")));

        use wgpu::util::DeviceExt;
        let ubuf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("uniforms"),
            contents: bytemuck::bytes_of(&Uniforms {
                view_proj: Mat4::IDENTITY.to_cols_array_2d(), ..bytemuck::Zeroable::zeroed()
            }),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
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

        let bind_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: None,
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let bind = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None, layout: &bind_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: ubuf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&font_view) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&font_sampler) },
            ],
        });
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("pbr.wgsl"),
            source: wgpu::ShaderSource::Wgsl(include_str!("pbr.wgsl").into()),
        });
        let cube = upload(&device, &mesh::morph_mesh());
        let instance_capacity = 64usize;
        let instances = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("instance model matrices"),
            size: (instance_capacity * std::mem::size_of::<InstanceData>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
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
        log::info!("pbrviz adapter: {} {:?} {:?}", info.name, info.backend, info.driver);
        self.core = Some(Core {
            adapter, device, queue, bind_layout, ubuf, bind, shader,
            pbr_pipe: None, sky_pipe: None, ui_pipe: None, pipe_format: None,
            cube, instances, instance_capacity, ui_instances, ui_instance_capacity, _font_tex: font_tex, backend_info,
        });
        Ok(())
    }

    /// Attach a new native window. `native_window` must already be acquired by the caller;
    /// ownership passes here and it is released in `detach`.
    pub fn attach(&mut self, native_window: *mut std::ffi::c_void, w: u32, h: u32) -> Result<(), String> {
        self.detach();
        let nn = std::ptr::NonNull::new(native_window).ok_or("null native window")?;
        let raw_window_handle = raw_window_handle::RawWindowHandle::AndroidNdk(raw_window_handle::AndroidNdkWindowHandle::new(nn));
        let raw_display_handle = raw_window_handle::RawDisplayHandle::Android(raw_window_handle::AndroidDisplayHandle::new());
        let surface = unsafe {
            self.instance.create_surface_unsafe(wgpu::SurfaceTargetUnsafe::RawHandle {
                raw_display_handle, raw_window_handle,
            })
        }.map_err(|e| format!("surface: {e}"))?;
        if let Err(e) = self.ensure_core(&surface) {
            drop(surface);
            return Err(e);
        }
        let core = self.core.as_ref().unwrap();
        let caps = surface.get_capabilities(&core.adapter);
        if caps.formats.is_empty() {
            return Err("surface has no formats".into());
        }
        // Prefer a non-sRGB format and encode in the shader; otherwise use sRGB and let the HW encode.
        let format = caps.formats.iter().copied().find(|f| !f.is_srgb())
            .unwrap_or(caps.formats[0]);
        let srgb = format.is_srgb();
        let alpha_mode = if caps.alpha_modes.contains(&wgpu::CompositeAlphaMode::Opaque) {
            wgpu::CompositeAlphaMode::Opaque
        } else { caps.alpha_modes[0] };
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
        let depth = depth_view(&core.device, config.width, config.height);
        log::info!("pbrviz surface attached {}x{} format {:?} srgb={}", w, h, format, srgb);
        self.surf = Some(SurfaceState { surface, config, depth, srgb, native_window });
        self.ensure_pipelines(format);
        Ok(())
    }

    pub fn detach(&mut self) {
        if let Some(s) = self.surf.take() {
            let nw = s.native_window;
            drop(s); // drop wgpu surface first so it no longer references the window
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
                s.depth = depth_view(&core.device, w, h);
            }
        }
    }

    fn ensure_pipelines(&mut self, format: wgpu::TextureFormat) {
        let core = match self.core.as_mut() { Some(c) => c, None => return };
        if core.pipe_format == Some(format) { return; }
        let layout = core.device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: None, bind_group_layouts: &[&core.bind_layout], push_constant_ranges: &[],
        });
        let vattrs = wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3, 2 => Float32x4, 3 => Float32x3, 4 => Float32x3, 5 => Float32x4, 6 => Float32x2];
        let iattrs = wgpu::vertex_attr_array![7 => Float32x4, 8 => Float32x4, 9 => Float32x4, 10 => Float32x4, 11 => Float32, 12 => Float32x3, 13 => Float32x4, 14 => Float32x4, 15 => Float32x4];
        let vbl = wgpu::VertexBufferLayout { array_stride: std::mem::size_of::<Vertex>() as u64, step_mode: wgpu::VertexStepMode::Vertex, attributes: &vattrs };
        let ibl = wgpu::VertexBufferLayout { array_stride: std::mem::size_of::<InstanceData>() as u64, step_mode: wgpu::VertexStepMode::Instance, attributes: &iattrs };
        let targets = [Some(wgpu::ColorTargetState { format, blend: None, write_mask: wgpu::ColorWrites::ALL })];
        let pbr = core.device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("pbr"),
            layout: Some(&layout),
            vertex: wgpu::VertexState { module: &core.shader, entry_point: Some("vs_main"), compilation_options: Default::default(), buffers: &[vbl, ibl] },
            primitive: wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::TriangleList, cull_mode: Some(wgpu::Face::Back), front_face: wgpu::FrontFace::Ccw, ..Default::default() },
            depth_stencil: Some(wgpu::DepthStencilState { format: DEPTH, depth_write_enabled: true, depth_compare: wgpu::CompareFunction::Less, stencil: Default::default(), bias: Default::default() }),
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState { module: &core.shader, entry_point: Some("fs_main"), compilation_options: Default::default(), targets: &targets }),
            multiview: None,
            cache: None,
        });
        let sky = core.device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("sky"),
            layout: Some(&layout),
            vertex: wgpu::VertexState { module: &core.shader, entry_point: Some("vs_sky"), compilation_options: Default::default(), buffers: &[] },
            primitive: wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::TriangleList, cull_mode: None, ..Default::default() },
            depth_stencil: Some(wgpu::DepthStencilState { format: DEPTH, depth_write_enabled: false, depth_compare: wgpu::CompareFunction::Always, stencil: Default::default(), bias: Default::default() }),
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState { module: &core.shader, entry_point: Some("fs_sky"), compilation_options: Default::default(), targets: &targets }),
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
        let ui_targets = [Some(wgpu::ColorTargetState {
            format,
            blend: Some(wgpu::BlendState::ALPHA_BLENDING),
            write_mask: wgpu::ColorWrites::ALL,
        })];
        let ui = core.device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("ui_pbr"),
            layout: Some(&layout),
            vertex: wgpu::VertexState { module: &core.shader, entry_point: Some("vs_ui"), compilation_options: Default::default(), buffers: &[ui_ibl] },
            primitive: wgpu::PrimitiveState { topology: wgpu::PrimitiveTopology::TriangleList, cull_mode: None, ..Default::default() },
            depth_stencil: Some(wgpu::DepthStencilState { format: DEPTH, depth_write_enabled: false, depth_compare: wgpu::CompareFunction::LessEqual, stencil: Default::default(), bias: Default::default() }),
            multisample: Default::default(),
            fragment: Some(wgpu::FragmentState { module: &core.shader, entry_point: Some("fs_ui"), compilation_options: Default::default(), targets: &ui_targets }),
            multiview: None,
            cache: None,
        });
        core.pbr_pipe = Some(pbr);
        core.sky_pipe = Some(sky);
        core.ui_pipe = Some(ui);
        core.pipe_format = Some(format);
    }


    /// Draw one frame using the latest snapshot published by the ECS engine thread.
    /// Unproject a surface pixel (x right, y down) into a world-space ray using the last frame's camera.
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
                s.depth = depth_view(&core.device, s.config.width, s.config.height);
                return;
            }
            Err(e) => { log::warn!("acquire failed: {e}"); return; }
        };
        let view = frame.texture.create_view(&Default::default());

        let aspect = s.config.width as f32 / s.config.height.max(1) as f32;
        // Camera, lights and sky all come from explicit ECS components via the snapshot.
        let ud = build_uniforms(snap, aspect, t, s.srgb);
        let u = ud.uniforms;
        self.inv_view_proj = ud.view_proj.inverse();
        self.eye = ud.eye;
        self.view_size = (s.config.width as f32, s.config.height as f32);
        core.queue.write_buffer(&core.ubuf, 0, bytemuck::bytes_of(&u));

        // Upload the engine's instance model matrices (buffer grows only if the snapshot outgrows it).
        let count = snap.instances.len();
        if count > core.instance_capacity {
            core.instance_capacity = count.next_power_of_two();
            core.instances = core.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("instance model matrices"),
                size: (core.instance_capacity * std::mem::size_of::<InstanceData>()) as u64,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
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

        let mut enc = core.device.create_command_encoder(&Default::default());
        {
            let mut rp = enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("main"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view, resolve_target: None, ops: wgpu::Operations { load: wgpu::LoadOp::Clear(wgpu::Color::BLACK), store: wgpu::StoreOp::Store }, depth_slice: None,
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &s.depth,
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Clear(1.0), store: wgpu::StoreOp::Store }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            rp.set_bind_group(0, &core.bind, &[]);
            if let Some(p) = &core.sky_pipe {
                rp.set_pipeline(p);
                rp.draw(0..3, 0..1);
            }
            let count = snap.instances.len() as u32;
            if let (Some(p), true) = (&core.pbr_pipe, count > 0) {
                rp.set_pipeline(p);
                rp.set_vertex_buffer(0, core.cube.vb.slice(..));
                rp.set_index_buffer(core.cube.ib.slice(..), wgpu::IndexFormat::Uint32);
                rp.set_vertex_buffer(1, core.instances.slice(..));
                rp.draw_indexed(0..core.cube.count, 0, 0..count);
            }
            let ui_n = snap.ui_instances.len() as u32;
            if let (Some(p), true) = (&core.ui_pipe, ui_n > 0) {
                rp.set_pipeline(p);
                rp.set_vertex_buffer(0, core.ui_instances.slice(..));
                rp.draw(0..6, 0..ui_n);
            }
        }
        core.queue.submit(Some(enc.finish()));
        frame.present();
    }
}

impl Drop for Renderer {
    fn drop(&mut self) { self.detach(); }
}
