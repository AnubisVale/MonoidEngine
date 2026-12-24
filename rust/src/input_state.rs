//! Lock-free platform -> engine input bridge (no mutexes, no lost look motion).
//! * Joystick axes & vertical axis: f32 bit patterns in AtomicU32 (latest value wins).
//! * Look deltas: atomic CAS float accumulators; the engine swaps them to 0 when draining.
//! * Reset / Jump / CycleMode: AtomicBool edge flags; Sprint: AtomicBool held flag.
use glam::Vec2;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

#[derive(Default)]
pub struct InputBridge {
    move_x: AtomicU32,
    move_y: AtomicU32,
    look_dx: AtomicU32,
    look_dy: AtomicU32,
    vertical: AtomicU32,
    reset: AtomicBool,
    jump: AtomicBool,
    sprint: AtomicBool,
    cycle_mode: AtomicBool,
}

fn atomic_add_f32(a: &AtomicU32, v: f32) {
    if v == 0.0 || !v.is_finite() {
        return;
    }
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
    pub jump: bool,
    pub sprint: bool,
    pub vertical: f32,
    pub cycle_mode: bool,
}

impl InputBridge {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn set_move_axes(&self, x: f32, y: f32) {
        let c = |v: f32| {
            if v.is_finite() {
                v.clamp(-1.0, 1.0)
            } else {
                0.0
            }
        };
        self.move_x.store(c(x).to_bits(), Ordering::Release);
        self.move_y.store(c(y).to_bits(), Ordering::Release);
    }
    pub fn add_look_delta(&self, yaw: f32, pitch: f32) {
        atomic_add_f32(&self.look_dx, yaw);
        atomic_add_f32(&self.look_dy, pitch);
    }
    pub fn set_vertical(&self, v: f32) {
        let c = if v.is_finite() {
            v.clamp(-1.0, 1.0)
        } else {
            0.0
        };
        self.vertical.store(c.to_bits(), Ordering::Release);
    }
    pub fn set_sprint(&self, held: bool) {
        self.sprint.store(held, Ordering::Release);
    }
    pub fn request_jump(&self) {
        self.jump.store(true, Ordering::Release);
    }
    pub fn request_cycle_mode(&self) {
        self.cycle_mode.store(true, Ordering::Release);
    }
    pub fn request_reset(&self) {
        self.reset.store(true, Ordering::Release);
    }
    /// Engine side: read axes, take (and zero) accumulated look deltas and edge flags.
    pub fn drain(&self) -> InputFrame {
        InputFrame {
            move_axes: Vec2::new(
                f32::from_bits(self.move_x.load(Ordering::Acquire)),
                f32::from_bits(self.move_y.load(Ordering::Acquire)),
            ),
            look_delta: Vec2::new(
                f32::from_bits(self.look_dx.swap(0f32.to_bits(), Ordering::AcqRel)),
                f32::from_bits(self.look_dy.swap(0f32.to_bits(), Ordering::AcqRel)),
            ),
            reset: self.reset.swap(false, Ordering::AcqRel),
            jump: self.jump.swap(false, Ordering::AcqRel),
            sprint: self.sprint.load(Ordering::Acquire),
            vertical: f32::from_bits(self.vertical.load(Ordering::Acquire)),
            cycle_mode: self.cycle_mode.swap(false, Ordering::AcqRel),
        }
    }
    /// Drop pending look/reset/jump and stop movement (e.g. when paused).
    pub fn clear(&self) {
        self.move_x.store(0, Ordering::Release);
        self.move_y.store(0, Ordering::Release);
        self.look_dx.store(0, Ordering::Release);
        self.look_dy.store(0, Ordering::Release);
        self.vertical.store(0, Ordering::Release);
        self.reset.store(false, Ordering::Release);
        self.jump.store(false, Ordering::Release);
        self.sprint.store(false, Ordering::Release);
        self.cycle_mode.store(false, Ordering::Release);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn move_look_vertical_sprint_and_edge_flags() {
        let bridge = InputBridge::new();
        bridge.set_move_axes(2.5, -3.0);
        bridge.set_vertical(f32::NAN);
        bridge.add_look_delta(0.25, -0.1);
        bridge.add_look_delta(0.15, 0.05);
        bridge.add_look_delta(f32::INFINITY, 0.0);
        bridge.set_sprint(true);
        bridge.request_jump();
        bridge.request_cycle_mode();
        bridge.request_reset();

        let f1 = bridge.drain();
        assert_eq!(f1.move_axes, Vec2::new(1.0, -1.0));
        assert_eq!(f1.vertical, 0.0);
        assert!((f1.look_delta.x - 0.40).abs() < 1e-5);
        assert!((f1.look_delta.y + 0.05).abs() < 1e-5);
        assert!(f1.sprint);
        assert!(f1.jump);
        assert!(f1.cycle_mode);
        assert!(f1.reset);

        // Edge flags and look deltas are consumed; move axes and sprint persist.
        let f2 = bridge.drain();
        assert_eq!(f2.look_delta, Vec2::ZERO);
        assert!(!f2.jump && !f2.cycle_mode && !f2.reset);
        assert!(f2.sprint);

        bridge.set_vertical(-0.5);
        assert!((bridge.drain().vertical + 0.5).abs() < 1e-6);

        bridge.clear();
        let f3 = bridge.drain();
        assert_eq!(f3.move_axes, Vec2::ZERO);
        assert_eq!(f3.vertical, 0.0);
        assert!(!f3.sprint);
    }
}
