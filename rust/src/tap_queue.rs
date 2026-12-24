//! Lock-free single-producer (render thread) / single-consumer (ecs-engine thread) ring buffer of tap rays.
use glam::Vec3;
use std::cell::UnsafeCell;
use std::mem::MaybeUninit;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

const CAP: usize = 64; // power of two

pub type Ray = (Vec3, Vec3);

struct Ring {
    slots: [UnsafeCell<MaybeUninit<Ray>>; CAP],
    head: AtomicUsize, // next to read (consumer)
    tail: AtomicUsize, // next to write (producer)
}
unsafe impl Send for Ring {}
unsafe impl Sync for Ring {}

pub struct TapProducer(Arc<Ring>);
pub struct TapConsumer(Arc<Ring>);
unsafe impl Send for TapProducer {}
unsafe impl Send for TapConsumer {}

pub fn tap_queue() -> (TapProducer, TapConsumer) {
    let r = Arc::new(Ring {
        slots: std::array::from_fn(|_| UnsafeCell::new(MaybeUninit::uninit())),
        head: AtomicUsize::new(0),
        tail: AtomicUsize::new(0),
    });
    (TapProducer(r.clone()), TapConsumer(r))
}

impl TapProducer {
    /// Returns false if the queue is full (tap dropped).
    pub fn push(&self, ray: Ray) -> bool {
        let r = &*self.0;
        let tail = r.tail.load(Ordering::Relaxed);
        let head = r.head.load(Ordering::Acquire);
        if tail.wrapping_sub(head) >= CAP { return false; }
        unsafe { (*r.slots[tail & (CAP - 1)].get()).write(ray); }
        r.tail.store(tail.wrapping_add(1), Ordering::Release);
        true
    }
}

impl TapConsumer {
    /// Drain all queued rays into `out` (cleared first; keeps capacity).
    pub fn drain(&self, out: &mut Vec<Ray>) {
        out.clear();
        let r = &*self.0;
        let mut head = r.head.load(Ordering::Relaxed);
        let tail = r.tail.load(Ordering::Acquire);
        while head != tail {
            out.push(unsafe { (*r.slots[head & (CAP - 1)].get()).assume_init() });
            head = head.wrapping_add(1);
        }
        r.head.store(head, Ordering::Release);
    }
}
