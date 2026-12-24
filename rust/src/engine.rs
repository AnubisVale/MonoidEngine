//! Secondary non-main game-engine thread: fixed 120 Hz sparse-set ECS simulation publishing
//! RenderSnapshots to the renderer through a lock-free triple buffer.
use crate::ecs::{Entity, MeshRenderer, World};
use crate::input_state::InputBridge;
use crate::inspector::{
    apply_field_edit, field_edit_queue, spawn_inspector_canvas, FieldEdit, FieldEditConsumer,
    FieldEditProducer, KeyboardEditRequest, KeyboardRequestMailbox,
};
use crate::mesh::{MeshHandle, MeshTableSnapshot};
use crate::scene::{
    Camera, CameraSnapshot, DirectionalLight, GlobalIllumination, LightSnapshot, LocalLight,
    LocalLightGpu, MaterialGpu, PbrMaterial, Skybox, MAX_LIGHTS, MAX_LOCAL_LIGHTS,
};
use crate::scheduler::{BatchPool, Scheduler, TickContext};
use crate::tap_queue::{tap_queue, Ray, TapConsumer, TapProducer};
use crate::triple_buffer::{Consumer, Producer, TripleBuffer};
use crate::ui::{
    collect_ui_instances, pointer_queue, srgb_to_linear, PointerConsumer, PointerEvent,
    PointerProducer, UiHitTarget, UiInstance,
};
#[cfg(test)]
use glam::Mat4;
use glam::{Quat, Vec3, Vec3A};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

mod scene;
mod thread;

pub use scene::{spawn_scene, SceneEntities};
pub use thread::fill_snapshot;
use thread::{engine_main, EngineThreadInputs};

pub const PLAYER_START: glam::Vec3 = glam::Vec3::new(0.0, 0.0, 4.4);
pub const TICK_HZ: f64 = 120.0;
/// Exact physical & visual Floor dimensions in meters (1 world unit = 1 meter).
pub const FLOOR_SIZE_M: f32 = 100.0;
pub const FLOOR_HALF_EXTENT_M: f32 = FLOOR_SIZE_M * 0.5;
pub const FLOOR_THICKNESS_M: f32 = 0.20;
pub const FLOOR_TOP_Y: f32 = -1.54;
pub const PROP_SCALE: f32 = 0.64;
/// Center Y for a pure unit-box `PROP_SCALE` cube resting flush on `FLOOR_TOP_Y`.
pub const PROP_CENTER_Y: f32 = FLOOR_TOP_Y + PROP_SCALE * 0.5;

/// Per-instance GPU data: model matrix + morph factor (0 = static/cube, 1 = 8-face diamond).
#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct InstanceData {
    pub model: [[f32; 4]; 4],
    pub morph: f32,
    pub pad: [f32; 3],
    /// Per-entity PbrMaterial.
    pub material: MaterialGpu,
}
impl Default for InstanceData {
    fn default() -> Self {
        InstanceData {
            model: glam::Mat4::IDENTITY.to_cols_array_2d(),
            morph: 0.0,
            pad: [0.0; 3],
            material: MaterialGpu::default(),
        }
    }
}

/// Contiguous range of instances in `RenderSnapshot::instances` sharing a single `MeshHandle`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MeshDrawBatch {
    pub mesh: MeshHandle,
    pub first_instance: u32,
    pub instance_count: u32,
}

#[derive(Clone, Debug)]
pub struct RenderSnapshot {
    pub instances: Vec<InstanceData>,
    pub instance_meshes: Vec<MeshHandle>,
    pub draw_batches: Vec<MeshDrawBatch>,
    pub mesh_table: Arc<MeshTableSnapshot>,
    pub tick_hz: f32,
    pub tick_count: u64,
    pub entity_count: u32,
    pub engine_tid: u64,
    pub camera: CameraSnapshot,
    pub skybox: Skybox,
    pub gi: GlobalIllumination,
    pub lights: [LightSnapshot; MAX_LIGHTS],
    pub light_count: u32,
    pub local_lights: Vec<LocalLightGpu>,
    pub ui_instances: Vec<UiInstance>,
    pub ui_hit_targets: Vec<UiHitTarget>,
    pub locomotion_mode: u8,
}
impl Default for RenderSnapshot {
    fn default() -> Self {
        RenderSnapshot {
            instances: Vec::with_capacity(64),
            instance_meshes: Vec::with_capacity(64),
            draw_batches: Vec::with_capacity(16),
            mesh_table: Arc::new(MeshTableSnapshot::default()),
            tick_hz: 0.0,
            tick_count: 0,
            entity_count: 0,
            engine_tid: 0,
            camera: CameraSnapshot {
                pos: PLAYER_START,
                rot: Quat::IDENTITY,
                camera: Camera::default(),
                player_scale: 1.0,
            },
            skybox: Skybox::default(),
            gi: GlobalIllumination::default(),
            lights: [LightSnapshot::default(); MAX_LIGHTS],
            light_count: 0,
            local_lights: Vec::new(),
            ui_instances: Vec::with_capacity(256),
            ui_hit_targets: Vec::with_capacity(16),
            locomotion_mode: 0,
        }
    }
}

pub struct EngineHandle {
    join: Option<JoinHandle<()>>,
    running: Arc<AtomicBool>,
    paused: Arc<AtomicBool>,
    pub consumer: Consumer<RenderSnapshot>,
    taps: TapProducer,
    pointer: PointerProducer,
    field_edits: FieldEditProducer,
    kbd_mailbox: Arc<KeyboardRequestMailbox>,
    pub input: Arc<InputBridge>,
}

impl EngineHandle {
    /// Queue a world-space tap ray for the engine thread (lock-free).
    pub fn push_tap(&self, ray: Ray) -> bool {
        self.taps.push(ray)
    }
    /// Queue a world-space UI pointer event (Down / Drag / Up) (lock-free).
    pub fn push_pointer(&self, ev: PointerEvent) -> bool {
        self.pointer.push(ev)
    }
    /// Queue a parsed float/int edit from the Android keyboard (lock-free).
    pub fn push_field_edit(&self, edit: FieldEdit) -> bool {
        self.field_edits.push(edit)
    }
    /// Poll for a pending keyboard edit request (single atomic load when idle).
    pub fn poll_keyboard_request(&self) -> Option<KeyboardEditRequest> {
        self.kbd_mailbox.take_pending()
    }
}

impl EngineHandle {
    pub fn start() -> Self {
        let (producer, consumer) = TripleBuffer::<RenderSnapshot>::new_with(
            || RenderSnapshot {
                instances: Vec::with_capacity(1024),
                ..Default::default()
            },
            || RenderSnapshot {
                instances: Vec::with_capacity(1024),
                ..Default::default()
            },
            || RenderSnapshot {
                instances: Vec::with_capacity(1024),
                ..Default::default()
            },
        );
        let running = Arc::new(AtomicBool::new(true));
        let paused = Arc::new(AtomicBool::new(false));
        let (r, p) = (running.clone(), paused.clone());
        let (tap_tx, tap_rx) = tap_queue();
        let (ptr_tx, ptr_rx) = pointer_queue();
        let (edit_tx, edit_rx) = field_edit_queue();
        let kbd_mailbox = Arc::new(KeyboardRequestMailbox::new());
        let kbd_c = kbd_mailbox.clone();
        let input = Arc::new(InputBridge::new());
        let input2 = input.clone();
        let join = std::thread::Builder::new()
            .name("ecs-engine".into())
            .spawn(move || {
                if let Err(err) = crate::logging::guard_boundary(
                    "ecs_engine_thread",
                    std::panic::AssertUnwindSafe(move || {
                        engine_main(EngineThreadInputs {
                            producer,
                            taps: tap_rx,
                            ptr_rx,
                            edit_rx,
                            kbd_mailbox: kbd_c,
                            input: input2,
                            running: r,
                            paused: p,
                        });
                    }),
                ) {
                    log::error!("ecs-engine thread terminated with error: {err}");
                }
            })
            .expect("spawn ecs-engine thread");
        EngineHandle {
            join: Some(join),
            running,
            paused,
            consumer,
            taps: tap_tx,
            pointer: ptr_tx,
            field_edits: edit_tx,
            kbd_mailbox,
            input,
        }
    }
    pub fn set_paused(&self, paused: bool) {
        self.paused.store(paused, Ordering::Release);
    }
    pub fn shutdown(&mut self) {
        self.running.store(false, Ordering::Release);
        if let Some(j) = self.join.take() {
            let _ = j.join();
        }
    }
}
impl Drop for EngineHandle {
    fn drop(&mut self) {
        self.shutdown();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn engine_thread_runs_pauses_and_joins() {
        let mut e = EngineHandle::start();
        std::thread::sleep(Duration::from_millis(300));
        e.consumer.update();
        let s = e.consumer.read().clone();
        assert!(
            s.entity_count > 30,
            "scene + parkour + showcase + player + inspector UI"
        );
        // 2 chamfer cubes + Floor + 8 test props + 20 parkour blocks + 4 showcase meshes + 8 Cornell Box parts = 43
        assert_eq!(s.instances.len(), 43);
        assert_eq!(s.instance_meshes.len(), s.instances.len());
        assert!(
            s.draw_batches.len() >= 5,
            "expected multi-mesh draw batches: {}",
            s.draw_batches.len()
        );
        assert!(
            !s.ui_instances.is_empty(),
            "in-world UI instances published"
        );
        assert!(
            !s.ui_hit_targets.is_empty(),
            "inspector interactive targets"
        );
        assert!(s.tick_count > 5, "ticks {}", s.tick_count);
        assert!(s.engine_tid != 0);
        assert_ne!(
            s.instances[0].model,
            Mat4::IDENTITY.to_cols_array_2d(),
            "cube should have rotated"
        );
        assert_eq!(s.instances[0].morph, 0.0);
        e.set_paused(true);
        std::thread::sleep(Duration::from_millis(100));
        e.consumer.update();
        let a = e.consumer.read().tick_count;
        std::thread::sleep(Duration::from_millis(150));
        e.consumer.update();
        let b = e.consumer.read().tick_count;
        assert_eq!(a, b, "paused engine must not tick");
        e.set_paused(false);
        std::thread::sleep(Duration::from_millis(100));
        e.consumer.update();
        assert!(e.consumer.read().tick_count > b);
        let hz = e.consumer.read().tick_hz;
        println!("engine tick_hz ~ {hz:.1}, tid {}", s.engine_tid);
        e.shutdown();
    }
}
