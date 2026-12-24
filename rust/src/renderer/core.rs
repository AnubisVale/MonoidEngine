//! wgpu device core, swapchain surface state, and multi-pass PBR + GI renderer.

mod device;
mod mesh_cache;
mod targets;

pub use device::Core;

use super::clipmap::{CLIPMAP_LEVELS, VOXEL_DIM};
use super::forward_plus::compute_tile_dims;
use super::uniforms::*;
use crate::engine::{InstanceData, MeshDrawBatch, RenderSnapshot};
use crate::render_graph::{build_engine_frame_graph, FramePassKey};
use crate::scene::MAX_LOCAL_LIGHTS;
use crate::tap_queue::Ray;
use crate::ui::UiInstance;
use glam::{Mat4, Vec3};
use mesh_cache::sync_gpu_meshes;
use std::time::Instant;
use targets::{
    build_gi_targets, make_fwd_bind, make_voxel_inject_binds, FwdBindInputs, GiTargets,
    VoxelInjectBindInputs,
};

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
    fn default() -> Self {
        Self::new()
    }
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
        let b = self
            .core
            .as_ref()
            .map(|c| c.backend_info.clone())
            .unwrap_or_else(|| {
                if self.last_error.is_empty() {
                    "starting…".into()
                } else {
                    format!("GPU error: {}", self.last_error)
                }
            });
        format!("{} · {:.0} FPS", b, self.fps)
    }

    pub fn attach(
        &mut self,
        native_window: *mut std::ffi::c_void,
        w: u32,
        h: u32,
    ) -> Result<(), crate::error::RendererError> {
        self.detach();
        let nn = std::ptr::NonNull::new(native_window)
            .ok_or(crate::error::RendererError::NullNativeWindow)?;
        let raw_window_handle = raw_window_handle::RawWindowHandle::AndroidNdk(
            raw_window_handle::AndroidNdkWindowHandle::new(nn),
        );
        let raw_display_handle = raw_window_handle::RawDisplayHandle::Android(
            raw_window_handle::AndroidDisplayHandle::new(),
        );
        let surface = unsafe {
            self.instance
                .create_surface_unsafe(wgpu::SurfaceTargetUnsafe::RawHandle {
                    raw_display_handle,
                    raw_window_handle,
                })
        }
        .map_err(|e| crate::error::RendererError::SurfaceCreation(e.to_string()))?;
        if let Err(e) = self.ensure_core(&surface) {
            drop(surface);
            return Err(e);
        }
        let core = self.core.as_ref().unwrap();
        let caps = surface.get_capabilities(&core.adapter);
        if caps.formats.is_empty() {
            return Err(crate::error::RendererError::NoSurfaceFormats);
        }
        let format = caps
            .formats
            .iter()
            .copied()
            .find(|f| !f.is_srgb())
            .unwrap_or(caps.formats[0]);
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
        log::info!(
            "pbrviz v11 surface attached {}x{} format {:?} srgb={}",
            w,
            h,
            format,
            srgb
        );
        self.surf = Some(SurfaceState {
            surface,
            config,
            targets,
            srgb,
            native_window,
        });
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
        if w == 0 || h == 0 {
            return;
        }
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
        let core = match self.core.as_mut() {
            Some(c) => c,
            None => return,
        };
        if core.pipe_format == Some(format) {
            return;
        }
        let pl = core
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("tonemap_pl"),
                bind_group_layouts: &[&core.tonemap_layout],
                push_constant_ranges: &[],
            });
        let targets = [Some(wgpu::ColorTargetState {
            format,
            blend: None,
            write_mask: wgpu::ColorWrites::ALL,
        })];
        let pipe = core
            .device
            .create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("tonemap"),
                layout: Some(&pl),
                vertex: wgpu::VertexState {
                    module: &core.composite_shader,
                    entry_point: Some("vs_fsq"),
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
                    module: &core.composite_shader,
                    entry_point: Some("fs_tonemap"),
                    compilation_options: Default::default(),
                    targets: &targets,
                }),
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
            self.fps = if self.fps == 0.0 {
                inst
            } else {
                self.fps * 0.9 + inst * 0.1
            };
        }
        let t = now.duration_since(self.start).as_secs_f32();
        let (core, s) = match (self.core.as_mut(), self.surf.as_mut()) {
            (Some(c), Some(s)) => (c, s),
            _ => return,
        };
        let frame = match s.surface.get_current_texture() {
            Ok(f) => f,
            Err(wgpu::SurfaceError::Lost) | Err(wgpu::SurfaceError::Outdated) => {
                s.surface.configure(&core.device, &s.config);
                s.targets = build_gi_targets(core, s.config.width, s.config.height);
                return;
            }
            Err(e) => {
                log::warn!("acquire failed: {e}");
                return;
            }
        };
        let swap_view = frame.texture.create_view(&Default::default());
        let fw = s.config.width;
        let fh = s.config.height;

        core.frame_idx = core.frame_idx.wrapping_add(1);
        let mut ud = build_uniforms(snap, fw, fh, s.targets.hiz_mips, t, core.frame_idx, s.srgb);
        let fwd_vec = Vec3::new(
            ud.uniforms.cam_fwd[0],
            ud.uniforms.cam_fwd[1],
            ud.uniforms.cam_fwd[2],
        );
        let clipmap_updates = if snap.gi.enabled {
            let upd = core.clipmap_sched.plan_frame(
                ud.eye,
                fwd_vec,
                ud.uniforms.gi_params1[0],
                ud.uniforms.gi_params4[2],
                snap.gi.clipmap_round_robin,
                false,
            );
            let packed = core.clipmap_sched.packed_centers();
            ud.uniforms.clipmap_centers = packed;
            ud.uniforms.gi_params3[1] = packed[0][0];
            ud.uniforms.gi_params3[2] = packed[0][1];
            ud.uniforms.gi_params3[3] = packed[0][2];
            upd
        } else {
            [false; CLIPMAP_LEVELS]
        };
        self.inv_view_proj = ud.view_proj.inverse();
        self.eye = ud.eye;
        self.view_size = (fw as f32, fh as f32);
        core.queue
            .write_buffer(&core.ubuf, 0, bytemuck::bytes_of(&ud.uniforms));

        if !snap.local_lights.is_empty() {
            let n_ll = snap.local_lights.len().min(MAX_LOCAL_LIGHTS);
            core.queue.write_buffer(
                &core.local_lights_buf,
                0,
                bytemuck::cast_slice(&snap.local_lights[..n_ll]),
            );
        }

        // ---- Upload mesh & UI instance buffers ----
        if snap.mesh_table.revision != core.last_mesh_table_rev {
            sync_gpu_meshes(&core.device, &snap.mesh_table, &mut core.gpu_meshes);
            core.last_mesh_table_rev = snap.mesh_table.revision;
        }
        let count = snap.instances.len();
        if count > core.instance_capacity {
            core.instance_capacity = count.next_power_of_two();
            core.instances = core.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("instance storage buffer"),
                size: (core.instance_capacity * std::mem::size_of::<InstanceData>()) as u64,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            s.targets.fwd_bind = make_fwd_bind(&FwdBindInputs {
                device: &core.device,
                layout: &core.fwd_layout,
                ubuf: &core.ubuf,
                font_view: &core.font_view,
                font_sampler: &core.font_sampler,
                instances: &core.instances,
                local_lights: &core.local_lights_buf,
                tile_masks: &s.targets.tile_masks_buf,
            });
        }
        if count > 0 {
            core.queue
                .write_buffer(&core.instances, 0, bytemuck::cast_slice(&snap.instances));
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
            core.queue.write_buffer(
                &core.ui_instances,
                0,
                bytemuck::cast_slice(&snap.ui_instances),
            );
        }

        // ---- Pack scene meshes + glowing UI quads for 3D compute voxelization ----
        let gi_enabled = snap.gi.enabled;
        if gi_enabled {
            core.scratch_meshes.clear();
            for (idx, inst) in snap.instances.iter().enumerate() {
                let m = Mat4::from_cols_array_2d(&inst.model);
                let sx = m.x_axis.truncate().length().max(1e-4);
                let sy = m.y_axis.truncate().length().max(1e-4);
                let sz = m.z_axis.truncate().length().max(1e-4);
                let scales = [sx, sy, sz];
                let mut rot_cols = m.to_cols_array_2d();
                for c in 0..3 {
                    let v = Vec3::new(rot_cols[c][0], rot_cols[c][1], rot_cols[c][2])
                        .normalize_or_zero();
                    rot_cols[c] = [v.x, v.y, v.z, scales[c]];
                }
                let is_chamfer = snap
                    .instance_meshes
                    .get(idx)
                    .and_then(|h| snap.mesh_table.slots.get(h.slot()))
                    .and_then(|s| s.as_ref())
                    .map(|s| s.is_chamfer)
                    .unwrap_or(false);
                let voxel_morph = if is_chamfer { inst.morph } else { -1.0 };
                rot_cols[3] = [sx, voxel_morph, 0.0, 1.0];
                core.scratch_meshes.push(VoxelMesh {
                    inv_model: m.inverse().to_cols_array_2d(),
                    model_rot: rot_cols,
                    base_color: inst.material.base_color,
                    emissive: [
                        inst.material.emissive[0],
                        inst.material.emissive[1],
                        inst.material.emissive[2],
                        inst.material.params[0],
                    ],
                });
            }

            core.scratch_quads.clear();
            for ui in &snap.ui_instances {
                // Inject non-glyph panels, tracks, knobs, buttons & emissive elements into the voxel volume
                if ui.emissive[3] >= 0.5 || ui.color[3] < 0.15 {
                    continue;
                }
                let m = Mat4::from_cols_array_2d(&ui.model);
                let sx = m.x_axis.truncate().length();
                let sy = m.y_axis.truncate().length();
                let radius = 0.5 * (sx * sx + sy * sy).sqrt();
                if radius < 0.02 {
                    continue;
                }
                let center = m.w_axis.truncate();
                // Emissive + subtle ambient albedo contribution for the UI quad.
                // Positive bounds.w marks truly emissive UI quads as single-bounce area emitters;
                // negative bounds.w voxelizes opaque UI panels without casting expensive shadow rays.
                let is_emissive_quad =
                    ui.emissive[0].max(ui.emissive[1]).max(ui.emissive[2]) > 0.05;
                let rad = [
                    ui.emissive[0] + ui.color[0] * 0.25,
                    ui.emissive[1] + ui.color[1] * 0.25,
                    ui.emissive[2] + ui.color[2] * 0.25,
                    ui.color[3].clamp(0.0, 1.0),
                ];
                core.scratch_quads.push(VoxelQuad {
                    inv_model: m.inverse().to_cols_array_2d(),
                    radiance: rad,
                    bounds: [
                        center.x,
                        center.y,
                        center.z,
                        if is_emissive_quad { radius } else { -radius },
                    ],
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
                    device: &core.device,
                    layout: &core.voxel_inject_layout,
                    ubuf: &core.ubuf,
                    counts: &core.voxel_counts_bufs,
                    meshes: &core.voxel_meshes_buf,
                    quads: &core.voxel_quads_buf,
                    clipmap_views: &core.clipmap_views,
                    staging_view: &core.voxel_staging_view,
                    voxel_sampler: &core.voxel_sampler,
                });
            }
            if !core.scratch_meshes.is_empty() {
                core.queue.write_buffer(
                    &core.voxel_meshes_buf,
                    0,
                    bytemuck::cast_slice(&core.scratch_meshes),
                );
            }
            if !core.scratch_quads.is_empty() {
                core.queue.write_buffer(
                    &core.voxel_quads_buf,
                    0,
                    bytemuck::cast_slice(&core.scratch_quads),
                );
            }
            for (lvl, &should_upd) in clipmap_updates.iter().enumerate() {
                if should_upd {
                    let vc = VoxelCounts {
                        mesh_count: core.scratch_meshes.len() as u32,
                        quad_count: core.scratch_quads.len() as u32,
                        level: lvl as u32,
                        pad1: 0,
                    };
                    core.queue.write_buffer(
                        &core.voxel_counts_bufs[lvl],
                        0,
                        bytemuck::bytes_of(&vc),
                    );
                }
            }
        }

        // Recompile the declarative Render Graph ONLY when GI mode or resolution changes (zero hot-path alloc).
        if core.frame_graph_gi != gi_enabled || core.frame_graph_dims != (fw, fh) {
            core.frame_graph =
                build_engine_frame_graph(fw, fh, gi_enabled).expect("engine frame graph valid");
            core.frame_graph_gi = gi_enabled;
            core.frame_graph_dims = (fw, fh);
        }

        let mut enc = core
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("pbrviz v14 frame"),
            });
        struct PassCtx<'a> {
            enc: &'a mut wgpu::CommandEncoder,
            swap_view: &'a wgpu::TextureView,
            targets: &'a GiTargets,
            fw: u32,
            fh: u32,
            count: usize,
            draw_batches: &'a [MeshDrawBatch],
            ui_count: usize,
            clipmap_updates: [bool; CLIPMAP_LEVELS],
        }
        let mut ctx = PassCtx {
            enc: &mut enc,
            swap_view: &swap_view,
            targets: &s.targets,
            fw,
            fh,
            count,
            draw_batches: &snap.draw_batches,
            ui_count,
            clipmap_updates,
        };

        core.frame_graph.execute(&mut ctx, |pass, ctx| match pass {
            FramePassKey::DepthPrepass => {
                let mut rp = ctx.enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("DepthPrepass"),
                    color_attachments: &[],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &ctx.targets.depth_view,
                        depth_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Clear(1.0),
                            store: wgpu::StoreOp::Store,
                        }),
                        stencil_ops: None,
                    }),
                    timestamp_writes: None,
                    occlusion_query_set: None,
                });
                if ctx.count > 0 && !ctx.draw_batches.is_empty() {
                    rp.set_bind_group(0, &ctx.targets.fwd_bind, &[]);
                    rp.set_pipeline(&core.depth_pipe);
                    for batch in ctx.draw_batches {
                        if let Some(Some(entry)) = core.gpu_meshes.get(batch.mesh.slot()) {
                            if entry.generation == batch.mesh.generation && entry.gpu.count > 0 {
                                rp.set_vertex_buffer(0, entry.gpu.vb.slice(..));
                                rp.set_index_buffer(
                                    entry.gpu.ib.slice(..),
                                    wgpu::IndexFormat::Uint16,
                                );
                                rp.draw_indexed(
                                    0..entry.gpu.count,
                                    0,
                                    batch.first_instance
                                        ..(batch.first_instance + batch.instance_count),
                                );
                            }
                        }
                    }
                }
            }
            FramePassKey::LightCull => {
                let (tiles_x, tiles_y) = compute_tile_dims(ctx.fw, ctx.fh);
                let mut cp = ctx.enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("LightCullPass"),
                    timestamp_writes: None,
                });
                cp.set_pipeline(&core.light_cull_pipe);
                cp.set_bind_group(0, &ctx.targets.light_cull_bind, &[]);
                cp.dispatch_workgroups(tiles_x, tiles_y, 1);
            }
            FramePassKey::ForwardMrt => {
                let clear0 = wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                    store: wgpu::StoreOp::Store,
                };
                let mut rp = ctx.enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("ForwardMrtPass"),
                    color_attachments: &[
                        Some(wgpu::RenderPassColorAttachment {
                            view: &ctx.targets.direct_hdr_view,
                            resolve_target: None,
                            ops: clear0,
                            depth_slice: None,
                        }),
                        Some(wgpu::RenderPassColorAttachment {
                            view: &ctx.targets.g_normal_rough_view,
                            resolve_target: None,
                            ops: clear0,
                            depth_slice: None,
                        }),
                        Some(wgpu::RenderPassColorAttachment {
                            view: &ctx.targets.g_albedo_metal_view,
                            resolve_target: None,
                            ops: clear0,
                            depth_slice: None,
                        }),
                        Some(wgpu::RenderPassColorAttachment {
                            view: &ctx.targets.g_coat_ior_view,
                            resolve_target: None,
                            ops: clear0,
                            depth_slice: None,
                        }),
                    ],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &ctx.targets.depth_view,
                        depth_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Load,
                            store: wgpu::StoreOp::Store,
                        }),
                        stencil_ops: None,
                    }),
                    timestamp_writes: None,
                    occlusion_query_set: None,
                });
                rp.set_bind_group(0, &ctx.targets.fwd_bind, &[]);
                rp.set_pipeline(&core.sky_pipe);
                rp.draw(0..3, 0..1);
                if ctx.count > 0 && !ctx.draw_batches.is_empty() {
                    rp.set_pipeline(&core.pbr_pipe);
                    for batch in ctx.draw_batches {
                        if let Some(Some(entry)) = core.gpu_meshes.get(batch.mesh.slot()) {
                            if entry.generation == batch.mesh.generation && entry.gpu.count > 0 {
                                rp.set_vertex_buffer(0, entry.gpu.vb.slice(..));
                                rp.set_index_buffer(
                                    entry.gpu.ib.slice(..),
                                    wgpu::IndexFormat::Uint32,
                                );
                                rp.draw_indexed(
                                    0..entry.gpu.count,
                                    0,
                                    batch.first_instance
                                        ..(batch.first_instance + batch.instance_count),
                                );
                            }
                        }
                    }
                }
                if ctx.ui_count > 0 {
                    rp.set_pipeline(&core.ui_pipe);
                    rp.set_vertex_buffer(0, core.ui_instances.slice(..));
                    rp.draw(0..6, 0..ctx.ui_count as u32);
                }
            }
            FramePassKey::HiZPyramid => {
                let mut cp = ctx.enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("HiZPyramidPass"),
                    timestamp_writes: None,
                });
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
                let copy_extent = wgpu::Extent3d {
                    width: VOXEL_DIM,
                    height: VOXEL_DIM,
                    depth_or_array_layers: VOXEL_DIM,
                };
                for (lvl, &should_upd) in ctx.clipmap_updates.iter().enumerate() {
                    if !should_upd {
                        continue;
                    }
                    {
                        let mut cp = ctx.enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                            label: Some("VoxelInjectPass"),
                            timestamp_writes: None,
                        });
                        cp.set_pipeline(&core.voxel_inject_pipe);
                        cp.set_bind_group(0, &core.voxel_inject_binds[lvl], &[]);
                        cp.dispatch_workgroups(VOXEL_DIM / 4, VOXEL_DIM / 4, VOXEL_DIM / 4);
                    }
                    ctx.enc.copy_texture_to_texture(
                        wgpu::TexelCopyTextureInfo {
                            texture: &core.voxel_staging_tex,
                            mip_level: 0,
                            origin: wgpu::Origin3d::ZERO,
                            aspect: wgpu::TextureAspect::All,
                        },
                        wgpu::TexelCopyTextureInfo {
                            texture: &core.clipmap_tex[lvl],
                            mip_level: 0,
                            origin: wgpu::Origin3d::ZERO,
                            aspect: wgpu::TextureAspect::All,
                        },
                        copy_extent,
                    );
                }
            }
            FramePassKey::VoxelMipmap => {
                if ctx.clipmap_updates[CLIPMAP_LEVELS - 1] {
                    let mut cp = ctx.enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                        label: Some("VoxelMipmapPass"),
                        timestamp_writes: None,
                    });
                    cp.set_pipeline(&core.voxel_mip_pipe);
                    let mut dim = VOXEL_DIM;
                    for bg in &core.voxel_mip_binds {
                        dim = (dim / 2).max(1);
                        let g = dim.div_ceil(4);
                        cp.set_bind_group(0, bg, &[]);
                        cp.dispatch_workgroups(g, g, g);
                    }
                }
            }
            FramePassKey::GiResolve => {
                let mut cp = ctx.enc.begin_compute_pass(&wgpu::ComputePassDescriptor {
                    label: Some("GiResolvePass"),
                    timestamp_writes: None,
                });
                cp.set_pipeline(&core.gi_resolve_pipe);
                cp.set_bind_group(0, &ctx.targets.gi_resolve_bind, &[]);
                cp.dispatch_workgroups(
                    ctx.targets.half_w.div_ceil(8),
                    ctx.targets.half_h.div_ceil(8),
                    1,
                );
            }
            FramePassKey::Composite => {
                let mut rp = ctx.enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("CompositePass"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &ctx.targets.lit_hdr_view,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                            store: wgpu::StoreOp::Store,
                        },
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
                    wgpu::Extent3d {
                        width: ctx.fw,
                        height: ctx.fh,
                        depth_or_array_layers: 1,
                    },
                );
            }
            FramePassKey::ToneMap => {
                if let Some(tm_pipe) = &core.tonemap_pipe {
                    let mut rp = ctx.enc.begin_render_pass(&wgpu::RenderPassDescriptor {
                        label: Some("ToneMapPass"),
                        color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                            view: ctx.swap_view,
                            resolve_target: None,
                            ops: wgpu::Operations {
                                load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                                store: wgpu::StoreOp::Store,
                            },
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
    }
}

impl Drop for Renderer {
    fn drop(&mut self) {
        self.detach();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ecs::World;
    use crate::engine::{fill_snapshot, spawn_scene, RenderSnapshot};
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
        assert_eq!(
            r.attach(std::ptr::null_mut(), 800, 600),
            Err(RendererError::NullNativeWindow)
        );
        r.resize(0, 0);
        let (ro, rd) = r.screen_ray(400.0, 300.0);
        assert!(ro.is_finite() && (rd.length() - 1.0).abs() < 1e-4);
        r.detach();
        pool.shutdown();
    }
}
