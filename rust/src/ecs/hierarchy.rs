//! Bidirectional intrusive SoA entity hierarchy tree.

use super::entity::{sparse_lookup, sparse_set, Entity, EntityPool, NONE};
use super::reflect::{FieldKind, FieldMeta, FieldValue};
use super::registry::ErasedStore;
use super::stores::TransformStore;

// ---------------------------------------------------------------- Parenting (bidirectional intrusive SoA tree)

impl Entity {
    /// "No entity" sentinel used by hierarchy links.
    pub const NULL: Entity = Entity::INVALID;
    #[inline]
    pub fn is_null(self) -> bool {
        self.index == NONE
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, thiserror::Error)]
pub enum HierarchyError {
    #[error("entity is dead or invalid")]
    DeadEntity,
    #[error("entity cannot be parented to itself")]
    SelfParent,
    #[error("parenting would create a hierarchy cycle")]
    Cycle,
}

/// Bidirectional tree: each Parenting row knows its parent and its children through an intrusive
/// doubly-linked sibling list. Links are full generational Entity handles (stale links never match a
/// re-spawned slot). Zero per-entity heap allocation; links are keyed by entity index, so swap-remove
/// never invalidates them.
#[derive(Debug)]
pub struct ParentingStore {
    pub sparse: Vec<u32>,
    pub dense_entities: Vec<u32>,
    pub entity: Vec<Entity>,
    pub parent: Vec<Entity>,
    pub first_child: Vec<Entity>,
    pub prev_sibling: Vec<Entity>,
    pub next_sibling: Vec<Entity>,
    pub child_count: Vec<u32>,
    pub depth: Vec<u16>,
    /// Set whenever the hierarchy or the transform set changes structurally; cleared by rebuild.
    pub dirty: bool,
    pub revision: u64,
    // Depth-bucketed propagation order (rebuilt only when dirty).
    pub level_ranges: Vec<std::ops::Range<usize>>,
    pub ordered_transform_dense: Vec<u32>,
    pub ordered_parent_transform_dense: Vec<u32>,
    pub max_depth: usize,
    cached_transform_revision: u64,
    scratch_bucket: Vec<u32>,
    scratch_parent: Vec<u32>,
    scratch_stack: Vec<(Entity, u16)>,
}
impl Default for ParentingStore {
    fn default() -> Self {
        ParentingStore {
            sparse: Vec::new(),
            dense_entities: Vec::new(),
            entity: Vec::new(),
            parent: Vec::new(),
            first_child: Vec::new(),
            prev_sibling: Vec::new(),
            next_sibling: Vec::new(),
            child_count: Vec::new(),
            depth: Vec::new(),
            dirty: true,
            revision: 0,
            level_ranges: Vec::new(),
            ordered_transform_dense: Vec::new(),
            ordered_parent_transform_dense: Vec::new(),
            max_depth: 0,
            cached_transform_revision: u64::MAX,
            scratch_bucket: Vec::new(),
            scratch_parent: Vec::new(),
            scratch_stack: Vec::new(),
        }
    }
}

impl ParentingStore {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn len(&self) -> usize {
        self.dense_entities.len()
    }
    pub fn is_empty(&self) -> bool {
        self.dense_entities.is_empty()
    }
    #[inline]
    pub fn dense_of(&self, e: Entity) -> Option<usize> {
        sparse_lookup(&self.sparse, e.index).filter(|&d| self.entity[d] == e)
    }
    fn mark_dirty(&mut self) {
        self.dirty = true;
        self.revision = self.revision.wrapping_add(1);
    }
    /// Ensure e has a Parenting row (as an unattached root).
    pub fn ensure(&mut self, e: Entity) -> usize {
        if let Some(d) = self.dense_of(e) {
            return d;
        }
        if let Some(d) = sparse_lookup(&self.sparse, e.index) {
            self.remove_row(d);
        }
        let d = self.dense_entities.len();
        sparse_set(&mut self.sparse, e.index, d as u32);
        self.dense_entities.push(e.index);
        self.entity.push(e);
        self.parent.push(Entity::NULL);
        self.first_child.push(Entity::NULL);
        self.prev_sibling.push(Entity::NULL);
        self.next_sibling.push(Entity::NULL);
        self.child_count.push(0);
        self.depth.push(0);
        d
    }
    fn remove_row(&mut self, d: usize) {
        let e = self.dense_entities[d];
        self.sparse[e as usize] = NONE;
        let last = self.dense_entities.len() - 1;
        self.dense_entities.swap_remove(d);
        self.entity.swap_remove(d);
        self.parent.swap_remove(d);
        self.first_child.swap_remove(d);
        self.prev_sibling.swap_remove(d);
        self.next_sibling.swap_remove(d);
        self.child_count.swap_remove(d);
        self.depth.swap_remove(d);
        if d != last {
            self.sparse[self.dense_entities[d] as usize] = d as u32;
        }
    }

    pub fn parent_of(&self, e: Entity) -> Option<Entity> {
        self.dense_of(e)
            .map(|d| self.parent[d])
            .filter(|p| !p.is_null())
    }
    pub fn child_count_of(&self, e: Entity) -> u32 {
        self.dense_of(e).map(|d| self.child_count[d]).unwrap_or(0)
    }
    pub fn depth_of(&self, e: Entity) -> u16 {
        self.dense_of(e).map(|d| self.depth[d]).unwrap_or(0)
    }
    pub fn children_of(&self, e: Entity) -> ChildrenIter<'_> {
        let cur = self
            .dense_of(e)
            .map(|d| self.first_child[d])
            .unwrap_or(Entity::NULL);
        ChildrenIter {
            store: self,
            cur,
            remaining: self.child_count_of(e),
        }
    }
    /// Ancestors from the direct parent up to the root.
    pub fn ancestors_of(&self, e: Entity) -> AncestorsIter<'_> {
        AncestorsIter {
            store: self,
            cur: self.parent_of(e).unwrap_or(Entity::NULL),
        }
    }
    /// All descendants (excluding e), depth-first pre-order.
    pub fn descendants_of(&self, e: Entity) -> Vec<Entity> {
        let mut out = Vec::new();
        let mut stack: Vec<Entity> = self.children_of(e).collect();
        stack.reverse();
        while let Some(x) = stack.pop() {
            out.push(x);
            let n = stack.len();
            stack.extend(self.children_of(x));
            stack[n..].reverse();
        }
        out
    }
    pub fn is_ancestor_of(&self, a: Entity, e: Entity) -> bool {
        self.ancestors_of(e).any(|x| x == a)
    }

    /// O(1) unlink c from its parent's sibling list. Returns old parent (or NULL).
    fn unlink(&mut self, cd: usize) -> Entity {
        let p = self.parent[cd];
        if p.is_null() {
            return Entity::NULL;
        }
        let prev = self.prev_sibling[cd];
        let next = self.next_sibling[cd];
        if !prev.is_null() {
            if let Some(pd) = self.dense_of(prev) {
                self.next_sibling[pd] = next;
            }
        } else if let Some(pd) = self.dense_of(p) {
            self.first_child[pd] = next;
        }
        if !next.is_null() {
            if let Some(nd) = self.dense_of(next) {
                self.prev_sibling[nd] = prev;
            }
        }
        if let Some(pd) = self.dense_of(p) {
            self.child_count[pd] -= 1;
        }
        self.parent[cd] = Entity::NULL;
        self.prev_sibling[cd] = Entity::NULL;
        self.next_sibling[cd] = Entity::NULL;
        p
    }
    /// O(1) push c to the front of p's child list.
    fn link(&mut self, cd: usize, c: Entity, pd: usize, p: Entity) {
        let old_first = self.first_child[pd];
        self.parent[cd] = p;
        self.prev_sibling[cd] = Entity::NULL;
        self.next_sibling[cd] = old_first;
        if !old_first.is_null() {
            if let Some(fd) = self.dense_of(old_first) {
                self.prev_sibling[fd] = c;
            }
        }
        self.first_child[pd] = c;
        self.child_count[pd] += 1;
    }
    /// Set depth of root to new_depth and shift its whole subtree accordingly.
    fn rebase_subtree(&mut self, root: Entity, new_depth: u16) {
        let mut stack = std::mem::take(&mut self.scratch_stack);
        stack.clear();
        stack.push((root, new_depth));
        while let Some((e, d)) = stack.pop() {
            if let Some(ed) = self.dense_of(e) {
                self.depth[ed] = d;
                let mut c = self.first_child[ed];
                while !c.is_null() {
                    stack.push((c, d.saturating_add(1)));
                    c = self
                        .dense_of(c)
                        .map(|x| self.next_sibling[x])
                        .unwrap_or(Entity::NULL);
                }
            }
        }
        self.scratch_stack = stack;
    }

    pub fn set_parent(
        &mut self,
        child: Entity,
        parent: Entity,
        entities: &EntityPool,
    ) -> Result<(), HierarchyError> {
        if !entities.is_alive(child) || !entities.is_alive(parent) {
            return Err(HierarchyError::DeadEntity);
        }
        if child == parent {
            return Err(HierarchyError::SelfParent);
        }
        // cycle check: child must not be an ancestor of parent
        if self.is_ancestor_of(child, parent) {
            return Err(HierarchyError::Cycle);
        }
        if self.parent_of(child) == Some(parent) {
            return Ok(());
        }
        let cd = self.ensure(child);
        let pd = self.ensure(parent);
        self.unlink(cd);
        self.link(cd, child, pd, parent);
        let new_depth = self.depth[pd].saturating_add(1);
        self.rebase_subtree(child, new_depth);
        self.mark_dirty();
        Ok(())
    }
    pub fn detach_parent(&mut self, child: Entity) -> bool {
        let cd = match self.dense_of(child) {
            Some(d) => d,
            None => return false,
        };
        if self.parent[cd].is_null() {
            return false;
        }
        self.unlink(cd);
        self.rebase_subtree(child, 0);
        self.mark_dirty();
        true
    }
    /// Remove e from the hierarchy: detach it from its parent, detach all its children (they become
    /// roots), then drop its row.
    pub fn remove_entity(&mut self, e: Entity) {
        let d = match self.dense_of(e) {
            Some(d) => d,
            None => return,
        };
        self.unlink(d);
        let mut c = self.first_child[d];
        while !c.is_null() {
            let next = self
                .dense_of(c)
                .map(|x| self.next_sibling[x])
                .unwrap_or(Entity::NULL);
            if let Some(cd) = self.dense_of(c) {
                self.parent[cd] = Entity::NULL;
                self.prev_sibling[cd] = Entity::NULL;
                self.next_sibling[cd] = Entity::NULL;
                self.rebase_subtree(c, 0);
            }
            c = next;
        }
        let d = self.dense_of(e).unwrap();
        self.remove_row(d);
        self.mark_dirty();
    }

    /// Rebuild the depth-bucketed propagation order if the hierarchy or transform set changed.
    pub fn ensure_order(&mut self, transforms: &TransformStore) {
        if !self.dirty && self.cached_transform_revision == transforms.revision {
            return;
        }
        let n = transforms.len();
        let mut bucket = std::mem::take(&mut self.scratch_bucket);
        let mut pbuf = std::mem::take(&mut self.scratch_parent);
        bucket.clear();
        pbuf.clear();
        bucket.resize(n, 0);
        pbuf.resize(n, NONE);
        let mut max_depth = 0usize;
        let mut counts: Vec<usize> = vec![0; 1];
        for t in 0..n {
            let idx = transforms.dense_entities[t];
            let pd = sparse_lookup(&self.sparse, idx).filter(|&d| self.entity[d].index == idx);
            let depth = pd.map(|d| self.depth[d] as usize).unwrap_or(0);
            bucket[t] = depth as u32;
            max_depth = max_depth.max(depth);
            if counts.len() <= depth {
                counts.resize(depth + 1, 0);
            }
            counts[depth] += 1;
            // nearest ancestor that owns a Transform
            if let Some(d) = pd {
                let mut p = self.parent[d];
                while !p.is_null() {
                    if let Some(pt) = transforms.dense_of(p) {
                        pbuf[t] = pt as u32;
                        break;
                    }
                    p = self.parent_of(p).unwrap_or(Entity::NULL);
                }
            }
        }
        let mut ranges = std::mem::take(&mut self.level_ranges);
        ranges.clear();
        let mut start = 0;
        for &c in &counts {
            ranges.push(start..start + c);
            start += c;
        }
        // counting sort into depth order (stable within a level)
        let mut cursor: Vec<usize> = ranges.iter().map(|r| r.start).collect();
        self.ordered_transform_dense.clear();
        self.ordered_transform_dense.resize(n, 0);
        self.ordered_parent_transform_dense.clear();
        self.ordered_parent_transform_dense.resize(n, NONE);
        for t in 0..n {
            let b = bucket[t] as usize;
            let dst = cursor[b];
            cursor[b] += 1;
            self.ordered_transform_dense[dst] = t as u32;
            self.ordered_parent_transform_dense[dst] = pbuf[t];
        }
        self.level_ranges = ranges;
        self.scratch_bucket = bucket;
        self.scratch_parent = pbuf;
        self.max_depth = max_depth;
        self.cached_transform_revision = transforms.revision;
        self.dirty = false;
    }

    /// Invariant check of the bidirectional links and depths.
    pub fn check_invariants(&self) -> Result<(), String> {
        for d in 0..self.len() {
            let e = self.entity[d];
            let kids: Vec<Entity> = self.children_of(e).collect();
            if kids.len() != self.child_count[d] as usize {
                return Err(format!("child_count mismatch for {:?}", e));
            }
            let mut prev = Entity::NULL;
            for &k in &kids {
                let kd = self.dense_of(k).ok_or("dead child link")?;
                if self.parent[kd] != e {
                    return Err("child parent mismatch".into());
                }
                if self.prev_sibling[kd] != prev {
                    return Err("prev_sibling mismatch".into());
                }
                if self.depth[kd] != self.depth[d] + 1 {
                    return Err("depth mismatch".into());
                }
                prev = k;
            }
            if let Some(&last) = kids.last() {
                if !self.next_sibling[self.dense_of(last).unwrap()].is_null() {
                    return Err("last next not null".into());
                }
            }
            if self.parent[d].is_null() && self.depth[d] != 0 {
                return Err("root depth nonzero".into());
            }
        }
        Ok(())
    }
}

pub struct ChildrenIter<'a> {
    store: &'a ParentingStore,
    cur: Entity,
    remaining: u32,
}
impl Iterator for ChildrenIter<'_> {
    type Item = Entity;
    fn next(&mut self) -> Option<Entity> {
        if self.cur.is_null() || self.remaining == 0 {
            return None;
        }
        let e = self.cur;
        self.remaining -= 1;
        self.cur = self
            .store
            .dense_of(e)
            .map(|d| self.store.next_sibling[d])
            .unwrap_or(Entity::NULL);
        Some(e)
    }
}
pub struct AncestorsIter<'a> {
    store: &'a ParentingStore,
    cur: Entity,
}
impl Iterator for AncestorsIter<'_> {
    type Item = Entity;
    fn next(&mut self) -> Option<Entity> {
        if self.cur.is_null() {
            return None;
        }
        let e = self.cur;
        self.cur = self.store.parent_of(e).unwrap_or(Entity::NULL);
        Some(e)
    }
}

impl ErasedStore for ParentingStore {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }
    fn len(&self) -> usize {
        ParentingStore::len(self)
    }
    fn contains_entity(&self, e: Entity) -> bool {
        self.dense_of(e).is_some()
    }
    fn remove_entity(&mut self, e: Entity) -> bool {
        let had = self.dense_of(e).is_some();
        self.remove_entity(e);
        had
    }
    fn type_name(&self) -> &'static str {
        "Parenting"
    }
    fn field_schema(&self) -> &'static [FieldMeta] {
        const SCHEMA: &[FieldMeta] = &[
            FieldMeta::read_only(
                "depth",
                FieldKind::Int {
                    min: 0,
                    max: u16::MAX as i32,
                },
            ),
            FieldMeta::read_only(
                "children",
                FieldKind::Int {
                    min: 0,
                    max: i32::MAX,
                },
            ),
        ];
        SCHEMA
    }
    fn read_field(&self, entity: Entity, field_idx: u8) -> Option<FieldValue> {
        self.dense_of(entity)?;
        match field_idx {
            0 => Some(FieldValue::Int(self.depth_of(entity) as i32)),
            1 => Some(FieldValue::Int(self.child_count_of(entity) as i32)),
            _ => None,
        }
    }
}
