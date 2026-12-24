//! GPU UI instance layout, ray-to-canvas hit testing, and lock-free SPSC pointer queue.

use crate::tap_queue::Ray;
use glam::{Mat4, Vec2};
use std::cell::UnsafeCell;
use std::mem::MaybeUninit;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

// ------------------------------------------------------------------ GPU instance & hit target

/// Per-quad instance uploaded to the PBR + emission UI pipeline (11 x Float32x4 = 176 bytes).
#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct UiInstance {
    pub model: [[f32; 4]; 4],   // world matrix scaled to quad meters
    pub color: [f32; 4],        // linear albedo RGB + alpha
    pub emissive: [f32; 4], // physical HDR emissive RGB + mode (0 = rounded rect SDF, 1 = SDF text)
    pub pbr_params: [f32; 4], // [metallic, roughness, corner_radius_px, border_width_px]
    pub rect_size_uv: [f32; 4], // [width_px, height_px, uv_min_x, uv_min_y]
    pub uv_max_pos: [f32; 4], // [uv_max_x, uv_max_y, canvas_center_x_px, canvas_center_y_px]
    pub clip_rect: [f32; 4], // [min_x, min_y, max_x, max_y] in Canvas local 2D px
    pub border_color: [f32; 4], // linear border albedo RGB + alpha
}

/// Compact world-space hit region published in RenderSnapshot so MainActivity can synchronously
/// decide on ACTION_DOWN whether a finger hit a world-space UISlider or UIButton.
#[derive(Clone, Copy, Debug)]
pub struct UiHitTarget {
    pub canvas_inv_world: Mat4,
    pub canvas_size_px: [f32; 2],
    pub pixels_per_unit: f32,
    pub rect_px: [f32; 4], // [min_x, min_y, max_x, max_y] clipped
}

/// Ray vs Canvas plane intersection -> Canvas local 2D pixel coords (origin bottom-left) + ray t > 0.
pub fn ray_to_canvas_px(
    ray: Ray,
    canvas_inv_world: Mat4,
    canvas_size_px: [f32; 2],
    ppu: f32,
) -> Option<(Vec2, f32)> {
    let lo = canvas_inv_world.transform_point3(ray.0);
    let ld = canvas_inv_world.transform_vector3(ray.1);
    if ld.z.abs() < 1e-6 {
        return None;
    }
    let t = -lo.z / ld.z;
    if t <= 0.0 {
        return None;
    }
    let hit = lo + ld * t;
    let px = Vec2::new(
        hit.x * ppu + canvas_size_px[0] * 0.5,
        hit.y * ppu + canvas_size_px[1] * 0.5,
    );
    Some((px, t))
}

#[inline]
pub fn rect_contains(r: [f32; 4], p: Vec2) -> bool {
    p.x >= r[0] && p.x <= r[2] && p.y >= r[1] && p.y <= r[3]
}

#[inline]
pub fn rect_intersect(a: [f32; 4], b: [f32; 4]) -> [f32; 4] {
    [
        a[0].max(b[0]),
        a[1].max(b[1]),
        a[2].min(b[2]),
        a[3].min(b[3]),
    ]
}

pub fn hit_test_targets(ray: Ray, targets: &[UiHitTarget]) -> bool {
    for t in targets {
        if let Some((px, _)) =
            ray_to_canvas_px(ray, t.canvas_inv_world, t.canvas_size_px, t.pixels_per_unit)
        {
            if rect_contains(t.rect_px, px) {
                return true;
            }
        }
    }
    false
}

// ------------------------------------------------------------------ Lock-free PointerQueue (SPSC)

#[derive(Clone, Copy, Debug)]
pub enum PointerEvent {
    Down(Ray),
    Drag(Ray),
    Up,
}

const PTR_CAP: usize = 64;

struct PtrRing {
    slots: [UnsafeCell<MaybeUninit<PointerEvent>>; PTR_CAP],
    head: AtomicUsize,
    tail: AtomicUsize,
}
unsafe impl Send for PtrRing {}
unsafe impl Sync for PtrRing {}

pub struct PointerProducer(Arc<PtrRing>);
pub struct PointerConsumer(Arc<PtrRing>);
unsafe impl Send for PointerProducer {}
unsafe impl Send for PointerConsumer {}

pub fn pointer_queue() -> (PointerProducer, PointerConsumer) {
    let r = Arc::new(PtrRing {
        slots: std::array::from_fn(|_| UnsafeCell::new(MaybeUninit::uninit())),
        head: AtomicUsize::new(0),
        tail: AtomicUsize::new(0),
    });
    (PointerProducer(r.clone()), PointerConsumer(r))
}

impl PointerProducer {
    pub fn push(&self, ev: PointerEvent) -> bool {
        let r = &*self.0;
        let tail = r.tail.load(Ordering::Relaxed);
        let head = r.head.load(Ordering::Acquire);
        if tail.wrapping_sub(head) >= PTR_CAP {
            return false;
        }
        unsafe {
            (*r.slots[tail & (PTR_CAP - 1)].get()).write(ev);
        }
        r.tail.store(tail.wrapping_add(1), Ordering::Release);
        true
    }
}

impl PointerConsumer {
    pub fn drain(&self, out: &mut Vec<PointerEvent>) {
        out.clear();
        let r = &*self.0;
        let mut head = r.head.load(Ordering::Relaxed);
        let tail = r.tail.load(Ordering::Acquire);
        while head != tail {
            out.push(unsafe { (*r.slots[head & (PTR_CAP - 1)].get()).assume_init() });
            head = head.wrapping_add(1);
        }
        r.head.store(head, Ordering::Release);
    }
}
