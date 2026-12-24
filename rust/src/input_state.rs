//! Lock-free platform -> engine input bridge (no mutexes, no lost look motion).
//! * Joystick axes: two f32 bit patterns in AtomicU32 (latest value wins).
//! * Look deltas: atomic CAS float accumulators; the engine swaps them to 0 when draining.
//! * Reset request: AtomicBool flag.
use glam::Vec2;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

#[derive(Default)]
pub struct InputBridge {
    move_x: AtomicU32,
    move_y: AtomicU32,
    look_dx: AtomicU32,
    look_dy: AtomicU32,
    reset: AtomicBool,
}

fn atomic_add_f32(a: &AtomicU32, v: f32) {
    if v == 0.0 || !v.is_finite() { return; }
    let mut cur = a.load(Ordering::Relaxed);
    loop {
        let new = (f32::from_bits(cur) + v).to_bits();
        match a.compare_exchange_weak(cur, new, Ordering::AcqRel, Ordering::Relaxed) {
            Ok(_) => return,
            Err(c) => cur = c,
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct InputFrame {
    pub move_axes: Vec2,
    pub look_delta: Vec2,
    pub reset: bool,
}

impl InputBridge {
    pub fn new() -> Self { Self::default() }
    pub fn set_move_axes(&self, x: f32, y: f32) {
        let c = |v: f32| if v.is_finite() { v.clamp(-1.0, 1.0) } else { 0.0 };
        self.move_x.store(c(x).to_bits(), Ordering::Release);
        self.move_y.store(c(y).to_bits(), Ordering::Release);
    }
    pub fn add_look_delta(&self, yaw: f32, pitch: f32) {
        atomic_add_f32(&self.look_dx, yaw);
        atomic_add_f32(&self.look_dy, pitch);
    }
    pub fn request_reset(&self) { self.reset.store(true, Ordering::Release); }
    /// Engine side: read axes, take (and zero) accumulated look deltas and the reset flag.
    pub fn drain(&self) -> InputFrame {
        InputFrame {
            move_axes: Vec2::new(f32::from_bits(self.move_x.load(Ordering::Acquire)), f32::from_bits(self.move_y.load(Ordering::Acquire))),
            look_delta: Vec2::new(
                f32::from_bits(self.look_dx.swap(0f32.to_bits(), Ordering::AcqRel)),
                f32::from_bits(self.look_dy.swap(0f32.to_bits(), Ordering::AcqRel)),
            ),
            reset: self.reset.swap(false, Ordering::AcqRel),
        }
    }
    /// Drop pending look/reset and stop movement (e.g. when paused).
    pub fn clear(&self) {
        self.move_x.store(0, Ordering::Release);
        self.move_y.store(0, Ordering::Release);
        self.look_dx.store(0, Ordering::Release);
        self.look_dy.store(0, Ordering::Release);
        self.reset.store(false, Ordering::Release);
    }
}
