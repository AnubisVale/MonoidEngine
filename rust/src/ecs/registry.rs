//! Dynamic `ComponentId`-indexed `ErasedStore` registry and multi-word `ComponentMask`.

use std::any::{Any, TypeId};
use std::collections::HashMap;
use std::ops::{BitAnd, BitOr, BitOrAssign};

use super::entity::Entity;
use super::reflect::{FieldMeta, FieldValue};
use crate::error::EcsError;

/// Maximum number of distinct component stores tracked by a single `ComponentMask`.
pub const MAX_COMPONENTS: usize = 128;

/// Compact runtime identifier for a registered component store inside `World`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ComponentId(pub u16);

impl ComponentId {
    #[inline]
    pub const fn new(raw: u16) -> Self {
        Self(raw)
    }
    #[inline]
    pub const fn index(self) -> usize {
        self.0 as usize
    }
    #[inline]
    pub const fn raw(self) -> u16 {
        self.0
    }
}

/// 128-bit component presence / scheduler access bitset keyed by `ComponentId`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct ComponentMask(pub [u64; 2]);

impl ComponentMask {
    pub const EMPTY: Self = Self([0, 0]);
    /// Reserved high bit for structural world operations (despawn, hierarchy mutations, command flush).
    pub const STRUCTURAL: Self = Self([0, 1u64 << 63]);

    #[inline]
    pub const fn from_id(id: ComponentId) -> Self {
        let idx = id.0 as usize;
        if idx < 64 {
            Self([1u64 << idx, 0])
        } else if idx < MAX_COMPONENTS {
            Self([0, 1u64 << (idx - 64)])
        } else {
            Self::EMPTY
        }
    }

    pub fn from_ids(ids: &[ComponentId]) -> Self {
        let mut m = Self::EMPTY;
        for &id in ids {
            m.insert(id);
        }
        m
    }

    #[inline]
    pub fn insert(&mut self, id: ComponentId) {
        let idx = id.0 as usize;
        if idx < 64 {
            self.0[0] |= 1u64 << idx;
        } else if idx < MAX_COMPONENTS {
            self.0[1] |= 1u64 << (idx - 64);
        }
    }

    #[inline]
    pub fn remove(&mut self, id: ComponentId) {
        let idx = id.0 as usize;
        if idx < 64 {
            self.0[0] &= !(1u64 << idx);
        } else if idx < MAX_COMPONENTS {
            self.0[1] &= !(1u64 << (idx - 64));
        }
    }

    #[inline]
    pub const fn contains(self, id: ComponentId) -> bool {
        let idx = id.0 as usize;
        if idx < 64 {
            (self.0[0] & (1u64 << idx)) != 0
        } else if idx < MAX_COMPONENTS {
            (self.0[1] & (1u64 << (idx - 64))) != 0
        } else {
            false
        }
    }

    #[inline]
    pub const fn is_empty(self) -> bool {
        self.0[0] == 0 && self.0[1] == 0
    }

    #[inline]
    pub const fn count(self) -> u32 {
        self.0[0].count_ones() + self.0[1].count_ones()
    }

    #[inline]
    pub const fn union(self, other: Self) -> Self {
        Self([self.0[0] | other.0[0], self.0[1] | other.0[1]])
    }

    #[inline]
    pub const fn intersects(self, other: Self) -> bool {
        ((self.0[0] & other.0[0]) | (self.0[1] & other.0[1])) != 0
    }

    #[inline]
    pub fn iter(self) -> ComponentMaskIter {
        ComponentMaskIter {
            words: self.0,
            word_idx: 0,
        }
    }
}

impl BitOr for ComponentMask {
    type Output = Self;
    #[inline]
    fn bitor(self, rhs: Self) -> Self {
        self.union(rhs)
    }
}

impl BitOrAssign for ComponentMask {
    #[inline]
    fn bitor_assign(&mut self, rhs: Self) {
        self.0[0] |= rhs.0[0];
        self.0[1] |= rhs.0[1];
    }
}

impl BitAnd for ComponentMask {
    type Output = Self;
    #[inline]
    fn bitand(self, rhs: Self) -> Self {
        Self([self.0[0] & rhs.0[0], self.0[1] & rhs.0[1]])
    }
}

/// Iterator over set `ComponentId` bits in ascending order.
pub struct ComponentMaskIter {
    words: [u64; 2],
    word_idx: usize,
}

impl Iterator for ComponentMaskIter {
    type Item = ComponentId;
    #[inline]
    fn next(&mut self) -> Option<ComponentId> {
        while self.word_idx < 2 {
            let w = self.words[self.word_idx];
            if w != 0 {
                let tz = w.trailing_zeros();
                self.words[self.word_idx] = w & (w - 1);
                return Some(ComponentId((self.word_idx * 64 + tz as usize) as u16));
            }
            self.word_idx += 1;
        }
        None
    }
}

/// Type-erased interface implemented by every built-in and runtime-plugin component store.
///
/// Inner loops downcast once per system/frame via `World::store::<S>()` or O(1) cached
/// `ComponentId` indexing to operate directly on contiguous typed SoA slices.
pub trait ErasedStore: Any + Send + Sync + std::fmt::Debug {
    fn as_any(&self) -> &dyn Any;
    fn as_any_mut(&mut self) -> &mut dyn Any;

    fn len(&self) -> usize;
    fn is_empty(&self) -> bool {
        self.len() == 0
    }
    fn contains_entity(&self, e: Entity) -> bool;
    fn remove_entity(&mut self, e: Entity) -> bool;

    /// Human-readable display name shown in the Inspector and error messages.
    fn type_name(&self) -> &'static str;

    /// Whether this component should appear in the in-world Inspector when attached to an entity.
    /// Defaults to true when `field_schema()` is non-empty; marker components can override to true.
    fn inspectable(&self) -> bool {
        !self.field_schema().is_empty()
    }

    /// Static reflected field descriptors (empty for non-inspectable or marker components).
    fn field_schema(&self) -> &'static [FieldMeta] {
        &[]
    }

    /// Read a reflected field value on `entity` at `field_idx`.
    fn read_field(&self, _entity: Entity, _field_idx: u8) -> Option<FieldValue> {
        None
    }

    /// Write a reflected field value on `entity` at `field_idx`.
    fn write_field(
        &mut self,
        _entity: Entity,
        field_idx: u8,
        _value: FieldValue,
    ) -> Result<(), EcsError> {
        let schema = self.field_schema();
        if let Some(meta) = schema.get(field_idx as usize) {
            Err(EcsError::ReadOnlyField {
                component: self.type_name(),
                field: meta.name,
            })
        } else {
            Err(EcsError::InvalidField {
                component: self.type_name(),
                field_idx,
            })
        }
    }
}

/// Dynamic `ComponentId`-indexed registry owning all component stores in a `World`.
#[derive(Default, Debug)]
pub struct ComponentRegistry {
    stores: Vec<Box<dyn ErasedStore>>,
    by_type: HashMap<TypeId, ComponentId>,
}

impl ComponentRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    /// Register a store, returning its stable `ComponentId`.
    /// If the same concrete store type was already registered, returns its existing ID.
    pub fn register<S: ErasedStore + 'static>(&mut self, store: S) -> ComponentId {
        let tid = TypeId::of::<S>();
        if let Some(&id) = self.by_type.get(&tid) {
            return id;
        }
        assert!(
            self.stores.len() < MAX_COMPONENTS - 1,
            "ComponentRegistry exceeded MAX_COMPONENTS (127 user/built-in stores)"
        );
        let id = ComponentId(self.stores.len() as u16);
        self.stores.push(Box::new(store));
        self.by_type.insert(tid, id);
        id
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.stores.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.stores.is_empty()
    }

    #[inline]
    pub fn id_of<S: ErasedStore + 'static>(&self) -> Option<ComponentId> {
        self.by_type.get(&TypeId::of::<S>()).copied()
    }

    #[inline]
    pub fn get(&self, id: ComponentId) -> Option<&dyn ErasedStore> {
        self.stores.get(id.index()).map(|b| b.as_ref())
    }

    #[inline]
    pub fn get_mut(&mut self, id: ComponentId) -> Option<&mut dyn ErasedStore> {
        self.stores.get_mut(id.index()).map(|b| b.as_mut())
    }

    #[inline]
    pub fn get_as<S: ErasedStore + 'static>(&self, id: ComponentId) -> &S {
        self.stores[id.index()]
            .as_any()
            .downcast_ref::<S>()
            .expect("ComponentId did not match requested store type")
    }

    #[inline]
    pub fn get_as_mut<S: ErasedStore + 'static>(&mut self, id: ComponentId) -> &mut S {
        self.stores[id.index()]
            .as_any_mut()
            .downcast_mut::<S>()
            .expect("ComponentId did not match requested store type")
    }

    #[inline]
    pub fn try_store<S: ErasedStore + 'static>(&self) -> Option<&S> {
        let id = self.id_of::<S>()?;
        Some(self.get_as::<S>(id))
    }

    #[inline]
    pub fn try_store_mut<S: ErasedStore + 'static>(&mut self) -> Option<&mut S> {
        let id = self.id_of::<S>()?;
        Some(self.get_as_mut::<S>(id))
    }

    /// Borrow two distinct stores mutably in O(1) with zero `unsafe`.
    pub fn split_2_mut<A: ErasedStore + 'static, B: ErasedStore + 'static>(
        &mut self,
        a: ComponentId,
        b: ComponentId,
    ) -> (&mut A, &mut B) {
        let ia = a.index();
        let ib = b.index();
        assert!(
            ia != ib,
            "split_2_mut called with identical ComponentId {a:?}"
        );
        if ia < ib {
            let (left, right) = self.stores.split_at_mut(ib);
            let sa = left[ia]
                .as_any_mut()
                .downcast_mut::<A>()
                .expect("store A type mismatch");
            let sb = right[0]
                .as_any_mut()
                .downcast_mut::<B>()
                .expect("store B type mismatch");
            (sa, sb)
        } else {
            let (left, right) = self.stores.split_at_mut(ia);
            let sb = left[ib]
                .as_any_mut()
                .downcast_mut::<B>()
                .expect("store B type mismatch");
            let sa = right[0]
                .as_any_mut()
                .downcast_mut::<A>()
                .expect("store A type mismatch");
            (sa, sb)
        }
    }

    /// Borrow three distinct stores mutably in O(1) with zero `unsafe`.
    pub fn split_3_mut<
        A: ErasedStore + 'static,
        B: ErasedStore + 'static,
        C: ErasedStore + 'static,
    >(
        &mut self,
        a: ComponentId,
        b: ComponentId,
        c: ComponentId,
    ) -> (&mut A, &mut B, &mut C) {
        let mut idxs = [(a.index(), 0u8), (b.index(), 1u8), (c.index(), 2u8)];
        idxs.sort_unstable_by_key(|x| x.0);
        assert!(
            idxs[0].0 < idxs[1].0 && idxs[1].0 < idxs[2].0,
            "split_3_mut called with duplicate ComponentIds"
        );
        let (s0, rest) = self.stores.split_at_mut(idxs[1].0);
        let (s1, s2) = rest.split_at_mut(idxs[2].0 - idxs[1].0);
        let mut slots: [Option<&mut dyn ErasedStore>; 3] = [None, None, None];
        slots[idxs[0].1 as usize] = Some(s0[idxs[0].0].as_mut());
        slots[idxs[1].1 as usize] = Some(s1[0].as_mut());
        slots[idxs[2].1 as usize] = Some(s2[0].as_mut());
        let [oa, ob, oc] = slots;
        (
            oa.unwrap()
                .as_any_mut()
                .downcast_mut::<A>()
                .expect("store A type mismatch"),
            ob.unwrap()
                .as_any_mut()
                .downcast_mut::<B>()
                .expect("store B type mismatch"),
            oc.unwrap()
                .as_any_mut()
                .downcast_mut::<C>()
                .expect("store C type mismatch"),
        )
    }

    /// Borrow four distinct stores mutably in O(1) with zero `unsafe`.
    pub fn split_4_mut<
        A: ErasedStore + 'static,
        B: ErasedStore + 'static,
        C: ErasedStore + 'static,
        D: ErasedStore + 'static,
    >(
        &mut self,
        a: ComponentId,
        b: ComponentId,
        c: ComponentId,
        d: ComponentId,
    ) -> (&mut A, &mut B, &mut C, &mut D) {
        let mut idxs = [
            (a.index(), 0u8),
            (b.index(), 1u8),
            (c.index(), 2u8),
            (d.index(), 3u8),
        ];
        idxs.sort_unstable_by_key(|x| x.0);
        for w in idxs.windows(2) {
            assert!(
                w[0].0 < w[1].0,
                "split_4_mut called with duplicate ComponentIds"
            );
        }
        let (s0, r1) = self.stores.split_at_mut(idxs[1].0);
        let (s1, r2) = r1.split_at_mut(idxs[2].0 - idxs[1].0);
        let (s2, s3) = r2.split_at_mut(idxs[3].0 - idxs[2].0);
        let mut slots: [Option<&mut dyn ErasedStore>; 4] = [None, None, None, None];
        slots[idxs[0].1 as usize] = Some(s0[idxs[0].0].as_mut());
        slots[idxs[1].1 as usize] = Some(s1[0].as_mut());
        slots[idxs[2].1 as usize] = Some(s2[0].as_mut());
        slots[idxs[3].1 as usize] = Some(s3[0].as_mut());
        let [oa, ob, oc, od] = slots;
        (
            oa.unwrap()
                .as_any_mut()
                .downcast_mut::<A>()
                .expect("store A type mismatch"),
            ob.unwrap()
                .as_any_mut()
                .downcast_mut::<B>()
                .expect("store B type mismatch"),
            oc.unwrap()
                .as_any_mut()
                .downcast_mut::<C>()
                .expect("store C type mismatch"),
            od.unwrap()
                .as_any_mut()
                .downcast_mut::<D>()
                .expect("store D type mismatch"),
        )
    }

    /// Borrow five distinct stores mutably in O(1) with zero `unsafe`.
    pub fn split_5_mut<
        A: ErasedStore + 'static,
        B: ErasedStore + 'static,
        C: ErasedStore + 'static,
        D: ErasedStore + 'static,
        E: ErasedStore + 'static,
    >(
        &mut self,
        a: ComponentId,
        b: ComponentId,
        c: ComponentId,
        d: ComponentId,
        e: ComponentId,
    ) -> (&mut A, &mut B, &mut C, &mut D, &mut E) {
        let mut idxs = [
            (a.index(), 0u8),
            (b.index(), 1u8),
            (c.index(), 2u8),
            (d.index(), 3u8),
            (e.index(), 4u8),
        ];
        idxs.sort_unstable_by_key(|x| x.0);
        for w in idxs.windows(2) {
            assert!(
                w[0].0 < w[1].0,
                "split_5_mut called with duplicate ComponentIds"
            );
        }
        let (s0, r1) = self.stores.split_at_mut(idxs[1].0);
        let (s1, r2) = r1.split_at_mut(idxs[2].0 - idxs[1].0);
        let (s2, r3) = r2.split_at_mut(idxs[3].0 - idxs[2].0);
        let (s3, s4) = r3.split_at_mut(idxs[4].0 - idxs[3].0);
        let mut slots: [Option<&mut dyn ErasedStore>; 5] = [None, None, None, None, None];
        slots[idxs[0].1 as usize] = Some(s0[idxs[0].0].as_mut());
        slots[idxs[1].1 as usize] = Some(s1[0].as_mut());
        slots[idxs[2].1 as usize] = Some(s2[0].as_mut());
        slots[idxs[3].1 as usize] = Some(s3[0].as_mut());
        slots[idxs[4].1 as usize] = Some(s4[0].as_mut());
        let [oa, ob, oc, od, oe] = slots;
        (
            oa.unwrap()
                .as_any_mut()
                .downcast_mut::<A>()
                .expect("store A type mismatch"),
            ob.unwrap()
                .as_any_mut()
                .downcast_mut::<B>()
                .expect("store B type mismatch"),
            oc.unwrap()
                .as_any_mut()
                .downcast_mut::<C>()
                .expect("store C type mismatch"),
            od.unwrap()
                .as_any_mut()
                .downcast_mut::<D>()
                .expect("store D type mismatch"),
            oe.unwrap()
                .as_any_mut()
                .downcast_mut::<E>()
                .expect("store E type mismatch"),
        )
    }
}
