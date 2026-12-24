//! Entity pool, generational IDs, and sparse-set helpers.

pub const NONE: u32 = u32::MAX;
/// Parallel fan-out threshold. Below this entity count, systems run serially on worker 0.
pub const PARALLEL_THRESHOLD: usize = 256;
/// Entities per parallel batch (multiple of 16 = cache-line aligned for f32 / Vec3A).
pub const CHUNK: usize = 256;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Entity {
    pub index: u32,
    pub generation: u32,
}

impl Entity {
    pub const INVALID: Entity = Entity {
        index: NONE,
        generation: 0,
    };

    #[inline]
    pub fn is_valid(self) -> bool {
        self.index != NONE
    }
}

#[derive(Default, Debug)]
pub struct EntityPool {
    pub generations: Vec<u32>,
    pub free_list: Vec<u32>,
    pub alive_count: u32,
}

impl EntityPool {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn with_capacity(n: usize) -> Self {
        EntityPool {
            generations: Vec::with_capacity(n),
            free_list: Vec::new(),
            alive_count: 0,
        }
    }
    /// Generation 0 == dead slot. Live slots hold an odd generation; despawn increments by 1 (to even),
    /// so a stale handle can never match again until the slot is re-spawned (which bumps it to odd).
    pub fn spawn(&mut self) -> Entity {
        let index = if let Some(i) = self.free_list.pop() {
            let g = &mut self.generations[i as usize];
            *g = g.wrapping_add(1);
            if *g == 0 {
                *g = 1;
            }
            i
        } else {
            self.generations.push(1);
            (self.generations.len() - 1) as u32
        };
        self.alive_count += 1;
        Entity {
            index,
            generation: self.generations[index as usize],
        }
    }
    #[inline]
    pub fn is_alive(&self, e: Entity) -> bool {
        (e.index as usize) < self.generations.len()
            && e.generation != 0
            && self.generations[e.index as usize] == e.generation
    }
    pub fn despawn(&mut self, e: Entity) -> bool {
        if !self.is_alive(e) {
            return false;
        }
        let g = &mut self.generations[e.index as usize];
        *g = g.wrapping_add(1);
        if *g == 0 {
            *g = 2;
        }
        self.free_list.push(e.index);
        self.alive_count -= 1;
        true
    }
    pub fn capacity(&self) -> usize {
        self.generations.len()
    }
}

/// Generic sparse set for arbitrary components.
#[derive(Debug)]
pub struct SparseSet<T> {
    pub sparse: Vec<u32>,
    pub dense_entities: Vec<u32>,
    pub dense: Vec<T>,
}

impl<T> Default for SparseSet<T> {
    fn default() -> Self {
        SparseSet {
            sparse: Vec::new(),
            dense_entities: Vec::new(),
            dense: Vec::new(),
        }
    }
}

#[inline]
pub fn sparse_lookup(sparse: &[u32], e: u32) -> Option<usize> {
    let i = e as usize;
    if i >= sparse.len() {
        return None;
    }
    let d = sparse[i];
    if d == NONE {
        None
    } else {
        Some(d as usize)
    }
}

#[inline]
pub fn sparse_set(sparse: &mut Vec<u32>, e: u32, d: u32) {
    let i = e as usize;
    if i >= sparse.len() {
        sparse.resize(i + 1, NONE);
    }
    sparse[i] = d;
}

impl<T> SparseSet<T> {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn len(&self) -> usize {
        self.dense.len()
    }
    pub fn is_empty(&self) -> bool {
        self.dense.is_empty()
    }
    pub fn contains(&self, e: Entity) -> bool {
        sparse_lookup(&self.sparse, e.index).is_some()
    }
    pub fn get(&self, e: Entity) -> Option<&T> {
        sparse_lookup(&self.sparse, e.index).map(|d| &self.dense[d])
    }
    pub fn get_mut(&mut self, e: Entity) -> Option<&mut T> {
        sparse_lookup(&self.sparse, e.index).map(|d| &mut self.dense[d])
    }
    pub fn insert(&mut self, e: Entity, v: T) {
        if let Some(d) = sparse_lookup(&self.sparse, e.index) {
            self.dense[d] = v;
            return;
        }
        sparse_set(&mut self.sparse, e.index, self.dense.len() as u32);
        self.dense_entities.push(e.index);
        self.dense.push(v);
    }
    pub fn remove(&mut self, e: Entity) -> Option<T> {
        let d = sparse_lookup(&self.sparse, e.index)?;
        self.sparse[e.index as usize] = NONE;
        let last = self.dense.len() - 1;
        let v = self.dense.swap_remove(d);
        self.dense_entities.swap_remove(d);
        if d != last {
            self.sparse[self.dense_entities[d] as usize] = d as u32;
        }
        Some(v)
    }
}
