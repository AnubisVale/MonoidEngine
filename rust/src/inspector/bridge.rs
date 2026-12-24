//! Lock-free keyboard edit request mailbox and SPSC `FieldEdit` queue.

use std::cell::UnsafeCell;
use std::mem::MaybeUninit;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use super::reflect::FieldId;
use crate::ecs::FieldValue;

// ------------------------------------------------------------------ Lock-free Keyboard Edit Bridge

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KeyboardEditRequest {
    pub seq: u64,
    pub entity_idx: u32,
    pub entity_gen: u32,
    pub component: u16,
    pub field_idx: u8,
    pub is_int: bool,
    pub label: String,
    pub current_text: String,
}

/// Thread-safe mailbox: engine writes on field-pill click; UI thread polls with a single atomic load when idle.
pub struct KeyboardRequestMailbox {
    seq: AtomicU64,
    taken_seq: AtomicU64,
    req: Mutex<Option<KeyboardEditRequest>>,
}

impl Default for KeyboardRequestMailbox {
    fn default() -> Self {
        KeyboardRequestMailbox {
            seq: AtomicU64::new(0),
            taken_seq: AtomicU64::new(0),
            req: Mutex::new(None),
        }
    }
}

impl KeyboardRequestMailbox {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn publish(&self, r: KeyboardEditRequest) {
        let s = r.seq;
        *self.req.lock().unwrap_or_else(|p| p.into_inner()) = Some(r);
        self.seq.store(s, Ordering::Release);
    }
    /// Fast path: 1 atomic load when nothing new is pending.
    pub fn take_pending(&self) -> Option<KeyboardEditRequest> {
        let s = self.seq.load(Ordering::Acquire);
        if s == self.taken_seq.load(Ordering::Relaxed) {
            return None;
        }
        self.taken_seq.store(s, Ordering::Relaxed);
        self.req.lock().unwrap_or_else(|p| p.into_inner()).take()
    }
}

#[derive(Clone, Copy, Debug)]
pub struct FieldEdit {
    pub id: FieldId,
    pub value: FieldValue,
}

const EDIT_CAP: usize = 32;

struct EditRing {
    slots: [UnsafeCell<MaybeUninit<FieldEdit>>; EDIT_CAP],
    head: AtomicUsize,
    tail: AtomicUsize,
}
unsafe impl Send for EditRing {}
unsafe impl Sync for EditRing {}

pub struct FieldEditProducer(Arc<EditRing>);
pub struct FieldEditConsumer(Arc<EditRing>);
unsafe impl Send for FieldEditProducer {}
unsafe impl Send for FieldEditConsumer {}

pub fn field_edit_queue() -> (FieldEditProducer, FieldEditConsumer) {
    let r = Arc::new(EditRing {
        slots: std::array::from_fn(|_| UnsafeCell::new(MaybeUninit::uninit())),
        head: AtomicUsize::new(0),
        tail: AtomicUsize::new(0),
    });
    (FieldEditProducer(r.clone()), FieldEditConsumer(r))
}

impl FieldEditProducer {
    pub fn push(&self, ev: FieldEdit) -> bool {
        let r = &*self.0;
        let tail = r.tail.load(Ordering::Relaxed);
        let head = r.head.load(Ordering::Acquire);
        if tail.wrapping_sub(head) >= EDIT_CAP {
            return false;
        }
        unsafe {
            (*r.slots[tail & (EDIT_CAP - 1)].get()).write(ev);
        }
        r.tail.store(tail.wrapping_add(1), Ordering::Release);
        true
    }
}

impl FieldEditConsumer {
    pub fn drain(&self, out: &mut Vec<FieldEdit>) {
        out.clear();
        let r = &*self.0;
        let mut head = r.head.load(Ordering::Relaxed);
        let tail = r.tail.load(Ordering::Acquire);
        while head != tail {
            out.push(unsafe { (*r.slots[head & (EDIT_CAP - 1)].get()).assume_init() });
            head = head.wrapping_add(1);
        }
        r.head.store(head, Ordering::Release);
    }
}
