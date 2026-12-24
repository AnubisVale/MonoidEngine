//! Lock-free single-producer / single-consumer triple buffer.
//! 3 pre-allocated slots + one AtomicU8 state: bits 0..1 = index of the latest published slot,
//! bit 2 = "dirty" (a new value is waiting). Zero mutexes, zero allocations on the hot path.
use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicU8, Ordering};

const INDEX_MASK: u8 = 0b11;
const DIRTY: u8 = 0b100;

pub struct TripleBuffer<T> {
    slots: [UnsafeCell<T>; 3],
    state: AtomicU8,
}
// SAFETY: producer only touches its own slot, consumer only its own slot; ownership of slots is
// exchanged through the atomic state with acquire/release ordering.
unsafe impl<T: Send> Send for TripleBuffer<T> {}
unsafe impl<T: Send> Sync for TripleBuffer<T> {}

/// Producer half (owned by the engine thread).
pub struct Producer<T> {
    buf: std::sync::Arc<TripleBuffer<T>>,
    back: u8,
}
/// Consumer half (owned by the render thread).
pub struct Consumer<T> {
    buf: std::sync::Arc<TripleBuffer<T>>,
    front: u8,
}
unsafe impl<T: Send> Send for Producer<T> {}
unsafe impl<T: Send> Send for Consumer<T> {}

impl<T: Default> TripleBuffer<T> {
    pub fn channel() -> (Producer<T>, Consumer<T>) {
        Self::new_with(T::default, T::default, T::default)
    }
}

impl<T> TripleBuffer<T> {
    pub fn new_with(
        a: impl FnOnce() -> T,
        b: impl FnOnce() -> T,
        c: impl FnOnce() -> T,
    ) -> (Producer<T>, Consumer<T>) {
        let buf = std::sync::Arc::new(TripleBuffer {
            slots: [
                UnsafeCell::new(a()),
                UnsafeCell::new(b()),
                UnsafeCell::new(c()),
            ],
            state: AtomicU8::new(2), // slot 2 is "middle" (published, clean); producer owns 0, consumer owns 1
        });
        (
            Producer {
                buf: buf.clone(),
                back: 0,
            },
            Consumer { buf, front: 1 },
        )
    }
}

impl<T> Producer<T> {
    /// The slot the producer may freely write (never visible to the consumer until publish).
    pub fn write_slot(&mut self) -> &mut T {
        // SAFETY: producer exclusively owns `back`.
        unsafe { &mut *self.buf.slots[self.back as usize].get() }
    }
    /// Publish the back slot; returns nothing. The previous middle becomes the producer's new back.
    pub fn publish(&mut self) {
        let prev = self.buf.state.swap(self.back | DIRTY, Ordering::AcqRel);
        self.back = prev & INDEX_MASK;
    }
}

impl<T> Consumer<T> {
    /// If a newer snapshot was published, swap it in. Returns true if the snapshot changed.
    pub fn update(&mut self) -> bool {
        if self.buf.state.load(Ordering::Acquire) & DIRTY == 0 {
            return false;
        }
        let prev = self.buf.state.swap(self.front, Ordering::AcqRel); // clears dirty
        self.front = prev & INDEX_MASK;
        true
    }
    pub fn read(&self) -> &T {
        // SAFETY: consumer exclusively owns `front`.
        unsafe { &*self.buf.slots[self.front as usize].get() }
    }
}

#[cfg(test)]
mod tests {
    use super::TripleBuffer;

    #[test]
    fn triple_buffer_publishes_latest_and_handles_multiple_writes() {
        let (mut prod, mut cons) = TripleBuffer::<u64>::channel();
        assert_eq!(*cons.read(), 0);
        assert!(!cons.update());

        *prod.write_slot() = 42;
        prod.publish();
        assert!(cons.update());
        assert_eq!(*cons.read(), 42);
        assert!(!cons.update());

        *prod.write_slot() = 100;
        prod.publish();
        *prod.write_slot() = 200;
        prod.publish();
        assert!(cons.update());
        assert_eq!(*cons.read(), 200);
    }
}
