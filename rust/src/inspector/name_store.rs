//! Sparse-set SoA entity display name store.

use crate::ecs::{sparse_lookup, sparse_set, Entity, NONE};

// ------------------------------------------------------------------ NameStore (sparse-set SoA)

#[derive(Default, Debug)]
pub struct NameStore {
    pub sparse: Vec<u32>,
    pub dense_entities: Vec<u32>,
    pub entity: Vec<Entity>,
    pub name: Vec<String>,
}

impl NameStore {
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
    pub fn insert(&mut self, e: Entity, label: impl Into<String>) {
        if let Some(d) = self.dense_of(e) {
            self.name[d] = label.into();
            return;
        }
        if let Some(d) = sparse_lookup(&self.sparse, e.index) {
            self.remove_row(d);
        }
        sparse_set(&mut self.sparse, e.index, self.dense_entities.len() as u32);
        self.dense_entities.push(e.index);
        self.entity.push(e);
        self.name.push(label.into());
    }
    pub fn get(&self, e: Entity) -> Option<&str> {
        self.dense_of(e).map(|d| self.name[d].as_str())
    }
    pub fn display_name(&self, e: Entity) -> String {
        self.get(e)
            .map(|s| s.to_string())
            .unwrap_or_else(|| format!("Entity #{}", e.index))
    }
    fn remove_row(&mut self, d: usize) {
        let idx = self.dense_entities[d];
        self.sparse[idx as usize] = NONE;
        let last = self.dense_entities.len() - 1;
        self.dense_entities.swap_remove(d);
        self.entity.swap_remove(d);
        self.name.swap_remove(d);
        if d != last {
            self.sparse[self.dense_entities[d] as usize] = d as u32;
        }
    }
    pub fn remove(&mut self, e: Entity) -> bool {
        let d = match self.dense_of(e) {
            Some(d) => d,
            None => return false,
        };
        self.remove_row(d);
        true
    }
}

crate::impl_erased_store!(NameStore, "Name");
