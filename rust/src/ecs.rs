//! Maximally data-oriented sparse-set / SoA ECS (explicitly NO archetypes).
//!
//! * `EntityPool`: packed generational handles, O(1) spawn / despawn / is_alive.
//! * Component storages: sparse index -> dense slot, dense SoA columns kept packed with swap-remove.
//! * Systems: tight sequential loops for small sets, persistent `BatchPool` batch-parallel above a threshold.
use glam::{EulerRot, Mat4, Quat, Vec2, Vec3, Vec3A};
use crate::input_state::InputFrame;
use crate::scheduler::{BatchPool, BATCH_SIZE};
use crate::mesh;
use crate::inspector::{InspectorState, NameStore};
use crate::ui::{Canvas, CanvasStore, RectTransform, RectTransformStore, UIButton, UIButtonStore, UIDraggable, UIDraggableStore, UIScrollView, UIScrollViewStore, UIImage, UIImageStore, UISlider, UISliderStore, UIText, UITextStore, UiPointerState};

pub const NONE: u32 = u32::MAX;
/// Below this many elements systems run sequentially (no thread-spawn overhead).
pub const PARALLEL_THRESHOLD: usize = 256;
/// Chunk granularity for parallel execution (multiple of 16 = one 64-byte cache line of f32 / Vec3A-ish).
pub const CHUNK: usize = 256;

// ---------------------------------------------------------------- Entity pool

#[derive(Copy, Clone, Eq, PartialEq, Hash, Debug)]
pub struct Entity {
    pub index: u32,
    pub generation: u32,
}

impl Entity {
    pub const INVALID: Entity = Entity { index: NONE, generation: 0 };
}

#[derive(Default, Debug)]
pub struct EntityPool {
    pub generations: Vec<u32>,
    pub free_list: Vec<u32>,
    pub alive_count: u32,
}

impl EntityPool {
    pub fn new() -> Self { Self::default() }
    pub fn with_capacity(n: usize) -> Self {
        EntityPool { generations: Vec::with_capacity(n), free_list: Vec::new(), alive_count: 0 }
    }
    /// Generation 0 == dead slot. Live slots hold an odd generation; despawn increments by 1 (to even),
    /// so a stale handle can never match again until the slot is re-spawned (which bumps it to odd).
    pub fn spawn(&mut self) -> Entity {
        let index = if let Some(i) = self.free_list.pop() {
            let g = &mut self.generations[i as usize];
            *g = g.wrapping_add(1);
            if *g == 0 { *g = 1; } // wrapped: skip the dead marker
            i
        } else {
            self.generations.push(1);
            (self.generations.len() - 1) as u32
        };
        self.alive_count += 1;
        Entity { index, generation: self.generations[index as usize] }
    }
    pub fn is_alive(&self, e: Entity) -> bool {
        (e.index as usize) < self.generations.len()
            && e.generation != 0
            && self.generations[e.index as usize] == e.generation
    }
    pub fn despawn(&mut self, e: Entity) -> bool {
        if !self.is_alive(e) { return false; }
        let g = &mut self.generations[e.index as usize];
        *g = g.wrapping_add(1); // now even => dead
        if *g == 0 { *g = 2; }
        self.free_list.push(e.index);
        self.alive_count -= 1;
        true
    }
    pub fn capacity(&self) -> usize { self.generations.len() }
}

// ---------------------------------------------------------------- Generic sparse set

/// Generic sparse-set index for arbitrary AoS components: adding a component type to arbitrary
/// entities costs one sparse array, never an archetype move.
#[derive(Debug)]
pub struct SparseSet<T> {
    pub sparse: Vec<u32>,
    pub dense_entities: Vec<u32>,
    pub dense: Vec<T>,
}
impl<T> Default for SparseSet<T> {
    fn default() -> Self { SparseSet { sparse: Vec::new(), dense_entities: Vec::new(), dense: Vec::new() } }
}

#[inline]
pub fn sparse_lookup(sparse: &[u32], e: u32) -> Option<usize> {
    match sparse.get(e as usize) {
        Some(&d) if d != NONE => Some(d as usize),
        _ => None,
    }
}
#[inline]
pub fn sparse_set(sparse: &mut Vec<u32>, e: u32, d: u32) {
    if sparse.len() <= e as usize { sparse.resize(e as usize + 1, NONE); }
    sparse[e as usize] = d;
}

/// Declarative sparse-set Structure-of-Arrays (SoA) component store generator.
/// Eliminates error-prone copy-paste of sparse/dense indexing and swap-remove across stores.
#[macro_export]
macro_rules! define_soa_store {
    ($store:ident, $item:ident, { $( $field:ident : $ty:ty ),+ $(,)? }) => {
        #[derive(Default, Debug)]
        pub struct $store {
            pub sparse: Vec<u32>,
            pub dense_entities: Vec<u32>,
            $( pub $field: Vec<$ty>, )+
        }
        impl $store {
            pub fn new() -> Self { Self::default() }
            pub fn len(&self) -> usize { self.dense_entities.len() }
            pub fn is_empty(&self) -> bool { self.dense_entities.is_empty() }
            #[inline]
            pub fn dense_of(&self, e: $crate::ecs::Entity) -> Option<usize> {
                $crate::ecs::sparse_lookup(&self.sparse, e.index)
            }
            pub fn get(&self, e: $crate::ecs::Entity) -> Option<$item> {
                self.dense_of(e).map(|d| $item {
                    $( $field: self.$field[d], )+
                })
            }
            pub fn insert(&mut self, e: $crate::ecs::Entity, v: $item) {
                if let Some(d) = self.dense_of(e) {
                    $( self.$field[d] = v.$field; )+
                    return;
                }
                $crate::ecs::sparse_set(&mut self.sparse, e.index, self.dense_entities.len() as u32);
                self.dense_entities.push(e.index);
                $( self.$field.push(v.$field); )+
            }
            pub fn remove(&mut self, e: $crate::ecs::Entity) -> bool {
                let d = match self.dense_of(e) { Some(d) => d, None => return false };
                self.sparse[e.index as usize] = $crate::ecs::NONE;
                let last = self.dense_entities.len() - 1;
                self.dense_entities.swap_remove(d);
                $( self.$field.swap_remove(d); )+
                if d != last {
                    self.sparse[self.dense_entities[d] as usize] = d as u32;
                }
                true
            }
        }
    };
}

/// Declarative sparse-set packed component store generator for single-struct AoS payloads.
#[macro_export]
macro_rules! define_packed_store {
    ($store:ident, $item:ident) => {
        #[derive(Default, Debug)]
        pub struct $store {
            pub sparse: Vec<u32>,
            pub dense_entities: Vec<u32>,
            pub data: Vec<$item>,
        }
        impl $store {
            pub fn new() -> Self { Self::default() }
            pub fn len(&self) -> usize { self.dense_entities.len() }
            pub fn is_empty(&self) -> bool { self.dense_entities.is_empty() }
            #[inline]
            pub fn dense_of(&self, e: $crate::ecs::Entity) -> Option<usize> {
                $crate::ecs::sparse_lookup(&self.sparse, e.index)
            }
            pub fn get(&self, e: $crate::ecs::Entity) -> Option<$item> {
                self.dense_of(e).map(|d| self.data[d])
            }
            pub fn insert(&mut self, e: $crate::ecs::Entity, v: $item) {
                if let Some(d) = self.dense_of(e) {
                    self.data[d] = v;
                    return;
                }
                $crate::ecs::sparse_set(&mut self.sparse, e.index, self.dense_entities.len() as u32);
                self.dense_entities.push(e.index);
                self.data.push(v);
            }
            pub fn remove(&mut self, e: $crate::ecs::Entity) -> bool {
                let d = match self.dense_of(e) { Some(d) => d, None => return false };
                self.sparse[e.index as usize] = $crate::ecs::NONE;
                let last = self.dense_entities.len() - 1;
                self.dense_entities.swap_remove(d);
                self.data.swap_remove(d);
                if d != last {
                    self.sparse[self.dense_entities[d] as usize] = d as u32;
                }
                true
            }
        }
    };
}

impl<T> SparseSet<T> {
    pub fn new() -> Self { Self::default() }
    pub fn len(&self) -> usize { self.dense.len() }
    pub fn is_empty(&self) -> bool { self.dense.is_empty() }
    pub fn contains(&self, e: Entity) -> bool { sparse_lookup(&self.sparse, e.index).is_some() }
    pub fn get(&self, e: Entity) -> Option<&T> { sparse_lookup(&self.sparse, e.index).map(|d| &self.dense[d]) }
    pub fn get_mut(&mut self, e: Entity) -> Option<&mut T> { sparse_lookup(&self.sparse, e.index).map(|d| &mut self.dense[d]) }
    pub fn insert(&mut self, e: Entity, v: T) {
        if let Some(d) = sparse_lookup(&self.sparse, e.index) { self.dense[d] = v; return; }
        sparse_set(&mut self.sparse, e.index, self.dense.len() as u32);
        self.dense_entities.push(e.index);
        self.dense.push(v);
    }
    pub fn remove(&mut self, e: Entity) -> Option<T> {
        let d = sparse_lookup(&self.sparse, e.index)?;
        self.sparse[e.index as usize] = NONE;
        let last = self.dense.len() - 1;
        self.dense_entities.swap_remove(d);
        let v = self.dense.swap_remove(d);
        if d != last { self.sparse[self.dense_entities[d] as usize] = d as u32; }
        Some(v)
    }
}

// ---------------------------------------------------------------- Transform (SoA)

#[derive(Clone, Copy, Debug)]
pub struct Transform {
    pub pos: Vec3A,
    pub rot: Quat,
    pub scale: Vec3A,
}
impl Default for Transform {
    fn default() -> Self { Transform { pos: Vec3A::ZERO, rot: Quat::IDENTITY, scale: Vec3A::ONE } }
}

#[derive(Default, Debug)]
pub struct TransformStore {
    pub sparse: Vec<u32>,
    pub dense_entities: Vec<u32>,
    pub pos: Vec<Vec3A>,
    pub rot: Vec<Quat>,
    pub scale: Vec<Vec3A>,
    pub world_mat: Vec<Mat4>,
    /// Bumped on structural insert/remove so the hierarchy propagation order can be cached.
    pub revision: u64,
}

impl TransformStore {
    pub fn new() -> Self { Self::default() }
    pub fn len(&self) -> usize { self.dense_entities.len() }
    pub fn is_empty(&self) -> bool { self.dense_entities.is_empty() }
    pub fn dense_of(&self, e: Entity) -> Option<usize> { sparse_lookup(&self.sparse, e.index) }
    pub fn insert(&mut self, e: Entity, t: Transform) {
        if let Some(d) = self.dense_of(e) {
            self.pos[d] = t.pos; self.rot[d] = t.rot; self.scale[d] = t.scale; return;
        }
        self.revision = self.revision.wrapping_add(1);
        sparse_set(&mut self.sparse, e.index, self.dense_entities.len() as u32);
        self.dense_entities.push(e.index);
        self.pos.push(t.pos);
        self.rot.push(t.rot);
        self.scale.push(t.scale);
        self.world_mat.push(Mat4::from_scale_rotation_translation(t.scale.into(), t.rot, t.pos.into()));
    }
    pub fn remove(&mut self, e: Entity) -> bool {
        let d = match self.dense_of(e) { Some(d) => d, None => return false };
        self.revision = self.revision.wrapping_add(1);
        self.sparse[e.index as usize] = NONE;
        let last = self.dense_entities.len() - 1;
        self.dense_entities.swap_remove(d);
        self.pos.swap_remove(d);
        self.rot.swap_remove(d);
        self.scale.swap_remove(d);
        self.world_mat.swap_remove(d);
        if d != last { self.sparse[self.dense_entities[d] as usize] = d as u32; }
        true
    }
    pub fn get(&self, e: Entity) -> Option<Transform> {
        self.dense_of(e).map(|d| Transform { pos: self.pos[d], rot: self.rot[d], scale: self.scale[d] })
    }
    pub fn world(&self, e: Entity) -> Option<Mat4> { self.dense_of(e).map(|d| self.world_mat[d]) }
}

// ---------------------------------------------------------------- Spinner (SoA)

#[derive(Clone, Copy, Debug)]
pub struct Spinner {
    pub axis: Vec3A,
    pub speed: f32, // rad/s
}

#[derive(Default, Debug)]
pub struct SpinnerStore {
    pub sparse: Vec<u32>,
    pub dense_entities: Vec<u32>,
    pub axis: Vec<Vec3A>,
    pub speed: Vec<f32>,
    /// dense index into TransformStore for the same entity (NONE if the entity has no Transform),
    /// maintained so the hot loop is a direct dense->dense gather with no sparse indirection.
    pub transform_dense: Vec<u32>,
}

impl SpinnerStore {
    pub fn new() -> Self { Self::default() }
    pub fn len(&self) -> usize { self.dense_entities.len() }
    pub fn is_empty(&self) -> bool { self.dense_entities.is_empty() }
    pub fn dense_of(&self, e: Entity) -> Option<usize> { sparse_lookup(&self.sparse, e.index) }
    pub fn insert(&mut self, e: Entity, s: Spinner, transforms: &TransformStore) {
        let axis = s.axis.try_normalize().unwrap_or(Vec3A::Y);
        let td = transforms.dense_of(e).map(|d| d as u32).unwrap_or(NONE);
        if let Some(d) = self.dense_of(e) {
            self.axis[d] = axis; self.speed[d] = s.speed; self.transform_dense[d] = td; return;
        }
        sparse_set(&mut self.sparse, e.index, self.dense_entities.len() as u32);
        self.dense_entities.push(e.index);
        self.axis.push(axis);
        self.speed.push(s.speed);
        self.transform_dense.push(td);
    }
    pub fn remove(&mut self, e: Entity) -> bool {
        let d = match self.dense_of(e) { Some(d) => d, None => return false };
        self.sparse[e.index as usize] = NONE;
        let last = self.dense_entities.len() - 1;
        self.dense_entities.swap_remove(d);
        self.axis.swap_remove(d);
        self.speed.swap_remove(d);
        self.transform_dense.swap_remove(d);
        if d != last { self.sparse[self.dense_entities[d] as usize] = d as u32; }
        true
    }
    /// Call after Transform removals (swap-remove moves dense slots) to refresh cached links.
    pub fn relink(&mut self, transforms: &TransformStore) {
        for i in 0..self.dense_entities.len() {
            self.transform_dense[i] = sparse_lookup(&transforms.sparse, self.dense_entities[i]).map(|d| d as u32).unwrap_or(NONE);
        }
    }
}

// ---------------------------------------------------------------- Parallel helpers

/// Raw pointer wrapper allowing disjoint chunk writes from scoped threads.
#[derive(Copy, Clone)]
pub(crate) struct SendPtr<T>(pub(crate) *mut T);
unsafe impl<T> Send for SendPtr<T> {}
unsafe impl<T> Sync for SendPtr<T> {}
impl<T> SendPtr<T> {
    /// Returns the raw pointer (a method call captures the whole wrapper, keeping it alive in closures).
    pub(crate) fn get(&self) -> *mut T { self.0 }
}

// ---------------------------------------------------------------- Systems

/// Rotate every spinner's Transform by Quat::from_axis_angle(axis, speed*dt), then normalize.
/// Each spinner writes exactly one transform rotation, and an entity has at most one spinner, so the
/// writes are disjoint: parallel chunks never alias.
pub fn spinner_system(dt: f32, pool: &BatchPool, spinners: &SpinnerStore, transforms: &mut TransformStore) {
    let n = spinners.len();
    let rot_len = transforms.rot.len();
    let ptr = SendPtr(transforms.rot.as_mut_ptr());
    pool.parallel_for_batches(n, BATCH_SIZE, &|_worker, range| {
        for i in range {
            let td = spinners.transform_dense[i];
            if td == NONE || td as usize >= rot_len { continue; }
            let q = Quat::from_axis_angle(spinners.axis[i].into(), spinners.speed[i] * dt);
            // SAFETY: each spinner writes exactly one transform rotation and an entity has at most one
            // spinner, so batches write disjoint slots.
            unsafe {
                let r = &mut *ptr.get().add(td as usize);
                *r = (q * *r).normalize();
            }
        }
    });
}

/// Pure linear SoA pass: world = T * R * S, written densely into world_mat.
/// Local -> world transform propagation.
/// * No parented entities (max depth 0): one tight parallel pass over TransformStore, as before.
/// * Otherwise: depth-bucketed order (rebuilt only when the hierarchy / transform set changes).
///   Depth 0 roots compute their local matrix in parallel; then each depth d = 1..=max is fully
///   parallel, reading the already-finalized world matrix of its parent (depth d-1) and writing only
///   its own slot, so there are no locks and no races.
pub fn transform_matrix_system(pool: &BatchPool, transforms: &mut TransformStore, parenting: &mut ParentingStore) {
    parenting.ensure_order(transforms);
    let n = transforms.len();
    if n == 0 { return; }
    let TransformStore { pos, rot, scale, world_mat, .. } = transforms;
    let out = SendPtr(world_mat.as_mut_ptr());
    if parenting.max_depth == 0 || parenting.level_ranges.len() <= 1 {
        pool.parallel_for_batches(n, BATCH_SIZE, &|_worker, range| {
            for i in range {
                // SAFETY: disjoint batch ranges of the dense arrays.
                unsafe {
                    *out.get().add(i) = Mat4::from_scale_rotation_translation(scale[i].into(), rot[i], pos[i].into());
                }
            }
        });
        return;
    }
    let order = &parenting.ordered_transform_dense;
    let porder = &parenting.ordered_parent_transform_dense;
    for (level, lr) in parenting.level_ranges.iter().enumerate() {
        let len = lr.len();
        if len == 0 { continue; }
        let base = lr.start;
        pool.parallel_for_batches(len, BATCH_SIZE, &|_worker, range| {
            for k in range {
                let o = base + k;
                let t = order[o] as usize;
                let local = Mat4::from_scale_rotation_translation(scale[t].into(), rot[t], pos[t].into());
                // SAFETY: entries of this level write disjoint transform slots (each transform appears once);
                // parents live at a strictly shallower level that has already finished.
                unsafe {
                    let pt = porder[o];
                    let m = if level == 0 || pt == NONE { local } else { *out.get().add(pt as usize) * local };
                    *out.get().add(t) = m;
                }
            }
        });
    }
}

/// World: owns the pool and every component storage.
pub struct World {
    pub entities: EntityPool,
    pub transforms: TransformStore,
    pub spinners: SpinnerStore,
    pub buttons: ButtonStore,
    pub inputs: UserInputStore,
    pub controllers: CharacterControllerStore,
    pub renderables: RenderableStore,
    pub parenting: ParentingStore,
    pub canvases: CanvasStore,
    pub rects: RectTransformStore,
    pub ui_images: UIImageStore,
    pub ui_texts: UITextStore,
    pub ui_sliders: UISliderStore,
    pub ui_buttons: UIButtonStore,
    pub ui_draggables: crate::ui::UIDraggableStore,
    pub ui_scroll_views: crate::ui::UIScrollViewStore,
    // v10 explicit scene components (sparse-set SoA)
    pub materials: crate::scene::PbrMaterialStore,
    pub lights: crate::scene::DirectionalLightStore,
    pub skyboxes: crate::scene::SkyboxStore,
    pub cameras: crate::scene::CameraStore,
    pub gi: crate::scene::GlobalIlluminationStore,
    // v17 explicit physics & locomotion components (sparse-set SoA)
    pub box_colliders: crate::physics::BoxColliderStore,
    pub sphere_colliders: crate::physics::SphereColliderStore,
    pub capsule_colliders: crate::physics::CapsuleColliderStore,
    pub locomotions: crate::locomotion::LocomotionControllerStore,
    pub physics_scratch: crate::physics::PhysicsScratch,
    pub main_cube: Entity,
    pub key_light: Entity,
    pub skybox: Entity,
    pub gi_entity: Entity,
    pub ui_pointer: UiPointerState,
    pub names: NameStore,
    pub inspector: InspectorState,
    pub player: Entity,
}

impl World {
    pub fn spawn(&mut self) -> Entity { self.entities.spawn() }
    pub fn despawn(&mut self, e: Entity) -> bool {
        if !self.entities.despawn(e) { return false; }
        // hierarchy: unlink from parent, children become roots (depths rebased)
        self.parenting.remove_entity(e);
        let had_t = self.transforms.remove(e);
        self.spinners.remove(e);
        self.buttons.remove(e);
        self.renderables.remove(e);
        let had_i = self.inputs.remove(e);
        self.controllers.remove(e);
        self.canvases.remove(e);
        self.rects.remove(e);
        self.ui_images.remove(e);
        self.ui_texts.remove(e);
        self.ui_sliders.remove(e);
        self.ui_buttons.remove(e);
        self.ui_draggables.remove(e);
        self.ui_scroll_views.remove(e);
        self.names.remove(e);
        self.materials.remove(e);
        self.lights.remove(e);
        self.skyboxes.remove(e);
        self.cameras.remove(e);
        self.gi.remove(e);
        self.box_colliders.remove(e);
        self.sphere_colliders.remove(e);
        self.capsule_colliders.remove(e);
        self.locomotions.remove(e);
        if had_t { self.spinners.relink(&self.transforms); self.buttons.relink(&self.transforms); self.renderables.relink(&self.transforms); }
        if had_t || had_i { self.controllers.relink(&self.transforms, &self.inputs); }
        true
    }
    pub fn insert_transform(&mut self, e: Entity, t: Transform) {
        if !self.entities.is_alive(e) { return; }
        self.transforms.insert(e, t);
        if let Some(d) = self.spinners.dense_of(e) {
            self.spinners.transform_dense[d] = self.transforms.dense_of(e).unwrap() as u32;
        }
        if let Some(d) = self.buttons.dense_of(e) {
            self.buttons.transform_dense[d] = self.transforms.dense_of(e).unwrap() as u32;
        }
        self.controllers.relink(&self.transforms, &self.inputs);
        self.renderables.relink(&self.transforms);
        self.parenting.dirty = true;
    }
    pub fn insert_user_input(&mut self, e: Entity) {
        if !self.entities.is_alive(e) { return; }
        self.inputs.insert(e);
        self.controllers.relink(&self.transforms, &self.inputs);
    }
    pub fn insert_controller(&mut self, e: Entity, c: CharacterController) {
        if !self.entities.is_alive(e) { return; }
        self.controllers.insert(e, c, &self.transforms, &self.inputs);
    }
    pub fn insert_renderable(&mut self, e: Entity, mesh_id: u32) {
        if !self.entities.is_alive(e) { return; }
        self.renderables.insert(e, mesh_id, &self.transforms);
    }
    pub fn remove_user_input(&mut self, e: Entity) {
        if self.inputs.remove(e) { self.controllers.relink(&self.transforms, &self.inputs); }
    }
    // ---- hierarchy API
    pub fn set_parent(&mut self, child: Entity, parent: Entity) -> Result<(), HierarchyError> {
        self.parenting.set_parent(child, parent, &self.entities)
    }
    pub fn detach_parent(&mut self, child: Entity) -> bool { self.parenting.detach_parent(child) }
    pub fn parent_of(&self, e: Entity) -> Option<Entity> { self.parenting.parent_of(e) }
    pub fn children_of(&self, e: Entity) -> ChildrenIter<'_> { self.parenting.children_of(e) }
    pub fn child_count_of(&self, e: Entity) -> u32 { self.parenting.child_count_of(e) }
    pub fn ancestors_of(&self, e: Entity) -> AncestorsIter<'_> { self.parenting.ancestors_of(e) }
    pub fn descendants_of(&self, e: Entity) -> Vec<Entity> { self.parenting.descendants_of(e) }
    /// Despawn an entity and its whole subtree. Returns the number of entities despawned.
    pub fn despawn_recursive(&mut self, e: Entity) -> usize {
        if !self.entities.is_alive(e) { return 0; }
        let mut all = self.parenting.descendants_of(e);
        all.push(e);
        let mut n = 0;
        for x in all.into_iter().rev() { if self.despawn(x) { n += 1; } }
        n
    }
    /// Remove only the Transform component (marks the propagation order dirty).
    pub fn remove_transform(&mut self, e: Entity) -> bool {
        let r = self.transforms.remove(e);
        if r {
            self.spinners.relink(&self.transforms); self.buttons.relink(&self.transforms); self.renderables.relink(&self.transforms);
            self.controllers.relink(&self.transforms, &self.inputs);
            self.parenting.dirty = true;
        }
        r
    }

    pub fn insert_name(&mut self, e: Entity, label: impl Into<String>) {
        if !self.entities.is_alive(e) { return; }
        self.names.insert(e, label);
    }
    pub fn insert_canvas(&mut self, e: Entity, c: Canvas) {
        if !self.entities.is_alive(e) { return; }
        self.canvases.insert(e, c);
        if self.rects.dense_of(e).is_none() {
            self.rects.insert(e, RectTransform {
                anchor_min: Vec2::ZERO, anchor_max: Vec2::ONE, pivot: Vec2::splat(0.5),
                anchored_pos: Vec2::ZERO, size_delta: Vec2::new(c.width_px, c.height_px),
                z_layer: 0.0, clips_children: true,
            });
        }
    }
    pub fn insert_rect(&mut self, e: Entity, r: RectTransform) {
        if !self.entities.is_alive(e) { return; }
        self.rects.insert(e, r);
    }
    pub fn insert_ui_image(&mut self, e: Entity, img: UIImage) {
        if !self.entities.is_alive(e) { return; }
        self.ui_images.insert(e, img);
    }
    pub fn insert_ui_text(&mut self, e: Entity, t: UIText) {
        if !self.entities.is_alive(e) { return; }
        self.ui_texts.insert(e, t);
    }
    pub fn insert_ui_slider(&mut self, e: Entity, s: UISlider) {
        if !self.entities.is_alive(e) { return; }
        self.ui_sliders.insert(e, s);
    }
    pub fn insert_ui_button(&mut self, e: Entity, b: UIButton) {
        if !self.entities.is_alive(e) { return; }
        self.ui_buttons.insert(e, b);
    }
    pub fn insert_ui_draggable(&mut self, e: Entity, d: UIDraggable) {
        if !self.entities.is_alive(e) { return; }
        self.ui_draggables.insert(e, d);
    }
    pub fn insert_ui_scroll_view(&mut self, e: Entity, sv: UIScrollView) {
        if !self.entities.is_alive(e) { return; }
        self.ui_scroll_views.insert(e, sv);
    }
    pub fn insert_button(&mut self, e: Entity, b: Button) {
        if !self.entities.is_alive(e) { return; }
        self.buttons.insert(e, b, &self.transforms);
    }
    pub fn insert_spinner(&mut self, e: Entity, s: Spinner) {
        if !self.entities.is_alive(e) { return; }
        self.spinners.insert(e, s, &self.transforms);
    }
    /// Run one simulation tick through the scheduler on the given persistent pool.
    pub fn tick(&mut self, dt: f32, pool: &BatchPool, sched: &crate::scheduler::Scheduler, ctx: &mut crate::scheduler::TickContext) {
        ctx.dt = dt;
        sched.run_tick(self, pool, ctx);
    }
}

// ---------------------------------------------------------------- Button (SoA)

#[derive(Clone, Copy, Debug)]
pub struct Button {
    pub hit_radius: f32,
    pub transition_speed: f32,
}
impl Default for Button {
    fn default() -> Self { Button { hit_radius: 1.3, transition_speed: 2.2 } }
}

#[derive(Default, Debug)]
pub struct ButtonStore {
    pub sparse: Vec<u32>,
    pub dense_entities: Vec<u32>,
    pub transform_dense: Vec<u32>,
    pub hit_radius: Vec<f32>,
    pub toggled: Vec<u8>,
    pub linear_t: Vec<f32>,
    pub morph: Vec<f32>,
    pub transition_speed: Vec<f32>,
}

#[inline]
pub fn smoothstep01(t: f32) -> f32 { let t = t.clamp(0.0, 1.0); t * t * (3.0 - 2.0 * t) }

impl ButtonStore {
    pub fn new() -> Self { Self::default() }
    pub fn len(&self) -> usize { self.dense_entities.len() }
    pub fn is_empty(&self) -> bool { self.dense_entities.is_empty() }
    pub fn dense_of(&self, e: Entity) -> Option<usize> { sparse_lookup(&self.sparse, e.index) }
    pub fn insert(&mut self, e: Entity, b: Button, transforms: &TransformStore) {
        let td = transforms.dense_of(e).map(|d| d as u32).unwrap_or(NONE);
        if let Some(d) = self.dense_of(e) {
            self.hit_radius[d] = b.hit_radius; self.transition_speed[d] = b.transition_speed; self.transform_dense[d] = td; return;
        }
        sparse_set(&mut self.sparse, e.index, self.dense_entities.len() as u32);
        self.dense_entities.push(e.index);
        self.transform_dense.push(td);
        self.hit_radius.push(b.hit_radius);
        self.toggled.push(0);
        self.linear_t.push(0.0);
        self.morph.push(0.0);
        self.transition_speed.push(b.transition_speed);
    }
    pub fn remove(&mut self, e: Entity) -> bool {
        let d = match self.dense_of(e) { Some(d) => d, None => return false };
        self.sparse[e.index as usize] = NONE;
        let last = self.dense_entities.len() - 1;
        self.dense_entities.swap_remove(d);
        self.transform_dense.swap_remove(d);
        self.hit_radius.swap_remove(d);
        self.toggled.swap_remove(d);
        self.linear_t.swap_remove(d);
        self.morph.swap_remove(d);
        self.transition_speed.swap_remove(d);
        if d != last { self.sparse[self.dense_entities[d] as usize] = d as u32; }
        true
    }
    pub fn relink(&mut self, transforms: &TransformStore) {
        for i in 0..self.dense_entities.len() {
            self.transform_dense[i] = sparse_lookup(&transforms.sparse, self.dense_entities[i]).map(|d| d as u32).unwrap_or(NONE);
        }
    }
    /// Morph value for a transform dense slot (0 if that transform has no Button).
    pub fn morph_for_transform_entity(&self, entity_index: u32) -> f32 {
        sparse_lookup(&self.sparse, entity_index).map(|d| self.morph[d]).unwrap_or(0.0)
    }
}

// Shape SDFs in local space (match mesh.rs geometry exactly)
fn sd_octahedron(p: Vec3, r: f32) -> f32 {
    (p.abs().element_sum() - r) * 0.57735026
}
fn sd_morphed(p: Vec3, morph: f32) -> f32 {
    let a = mesh::sd_chamfered_cube(p, mesh::CUBE_HALF, mesh::CUBE_CHAMFER);
    if morph <= 0.0 { return a; }
    let b = sd_octahedron(p, mesh::DIAMOND_RADIUS);
    a + (b - a) * morph
}

/// Ray vs local bounding sphere: returns Some((t_enter, t_exit)) if it intersects.
fn ray_sphere(o: Vec3, d: Vec3, r: f32) -> Option<(f32, f32)> {
    let b = o.dot(d);
    let c = o.dot(o) - r * r;
    let disc = b * b - c;
    if disc < 0.0 { return None; }
    let s = disc.sqrt();
    Some((-b - s, -b + s))
}

/// Sphere-trace the blended SDF along a local ray within [t0, t1]. Returns hit t.
fn trace_local(o: Vec3, d: Vec3, morph: f32, t0: f32, t1: f32) -> Option<f32> {
    let mut t = t0.max(0.0);
    if sd_morphed(o + d * t, morph) <= 0.0 { return Some(t); } // starts inside
    for _ in 0..64 {
        let dist = sd_morphed(o + d * t, morph);
        if dist < 1e-4 { return Some(t); }
        // blended SDFs are not exact distance fields; step conservatively
        t += (dist * 0.9).max(1e-4);
        if t > t1 { return None; }
    }
    None
}

/// For each world-space tap ray (origin, dir), find the closest Button hit (in its current morphed
/// shape, accounting for the entity rotation/scale) and flip its toggle. Returns number of hits.
pub fn button_raycast_system(rays: &[(Vec3, Vec3)], buttons: &mut ButtonStore, transforms: &TransformStore) -> u32 {
    let mut hits = 0;
    for &(ro, rd) in rays {
        let rd = rd.normalize_or_zero();
        let mut best: Option<(f32, usize)> = None;
        for i in 0..buttons.len() {
            let td = buttons.transform_dense[i];
            if td == NONE || td as usize >= transforms.len() { continue; }
            let td = td as usize;
            let inv = transforms.world_mat[td].inverse();
            let lo = inv.transform_point3(ro);
            let ld_v = inv.transform_vector3(rd);
            let ld_len = ld_v.length();
            if ld_len < 1e-12 { continue; }
            let ld = ld_v / ld_len;
            let (t_in, t_out) = match ray_sphere(lo, ld, buttons.hit_radius[i]) { Some(x) => x, None => continue };
            if t_out < 0.0 { continue; }
            if let Some(tl) = trace_local(lo, ld, buttons.morph[i], t_in, t_out) {
                // convert local param back to world distance along rd
                let tw = tl / ld_len;
                if best.map(|(bt, _)| tw < bt).unwrap_or(true) { best = Some((tw, i)); }
            }
        }
        if let Some((_, i)) = best {
            buttons.toggled[i] ^= 1;
            hits += 1;
        }
    }
    hits
}

/// Advance linear_t toward toggled and compute Hermite smoothstep morph. Parallel above threshold.
pub fn button_morph_system(dt: f32, pool: &BatchPool, b: &mut ButtonStore) {
    let n = b.len();
    #[inline]
    fn step(t: &mut f32, m: &mut f32, target: u8, speed: f32, dt: f32) {
        let target = target as f32;
        let d = speed * dt;
        if *t < target { *t = (*t + d).min(target); } else if *t > target { *t = (*t - d).max(target); }
        *m = smoothstep01(*t);
    }
    let toggled = &b.toggled[..];
    let speed = &b.transition_speed[..];
    let lt = SendPtr(b.linear_t.as_mut_ptr());
    let mp = SendPtr(b.morph.as_mut_ptr());
    pool.parallel_for_batches(n, BATCH_SIZE, &|_worker, range| {
        for i in range {
            // SAFETY: disjoint batch ranges.
            unsafe { step(&mut *lt.get().add(i), &mut *mp.get().add(i), toggled[i], speed[i], dt); }
        }
    });
}

impl Default for World {
    fn default() -> Self {
        World {
            entities: EntityPool::default(), transforms: TransformStore::default(), spinners: SpinnerStore::default(),
            buttons: ButtonStore::default(), inputs: UserInputStore::default(), controllers: CharacterControllerStore::default(),
            renderables: RenderableStore::default(), parenting: ParentingStore::default(),
            canvases: CanvasStore::default(), rects: RectTransformStore::default(),
            ui_images: UIImageStore::default(), ui_texts: UITextStore::default(),
            ui_sliders: UISliderStore::default(), ui_buttons: UIButtonStore::default(),
            ui_draggables: UIDraggableStore::default(), ui_scroll_views: UIScrollViewStore::default(),
            materials: Default::default(), lights: Default::default(), skyboxes: Default::default(), cameras: Default::default(), gi: Default::default(),
            box_colliders: Default::default(), sphere_colliders: Default::default(), capsule_colliders: Default::default(),
            locomotions: Default::default(), physics_scratch: crate::physics::PhysicsScratch::new(),
            main_cube: Entity::INVALID, key_light: Entity::INVALID, skybox: Entity::INVALID, gi_entity: Entity::INVALID,
            ui_pointer: UiPointerState::default(),
            names: NameStore::default(), inspector: InspectorState::default(),
            player: Entity::INVALID,
        }
    }
}

// ---------------------------------------------------------------- UserInput (SoA)

#[derive(Default, Debug)]
pub struct UserInputStore {
    pub sparse: Vec<u32>,
    pub dense_entities: Vec<u32>,
    pub move_axes: Vec<Vec2>,
    pub look_delta: Vec<Vec2>,
    pub jump: Vec<bool>,
    pub sprint: Vec<bool>,
    pub vertical: Vec<f32>,
    pub cycle_mode: Vec<bool>,
}

impl UserInputStore {
    pub fn new() -> Self { Self::default() }
    pub fn len(&self) -> usize { self.dense_entities.len() }
    pub fn is_empty(&self) -> bool { self.dense_entities.is_empty() }
    pub fn dense_of(&self, e: Entity) -> Option<usize> { sparse_lookup(&self.sparse, e.index) }
    pub fn insert(&mut self, e: Entity) {
        if self.dense_of(e).is_some() { return; }
        sparse_set(&mut self.sparse, e.index, self.dense_entities.len() as u32);
        self.dense_entities.push(e.index);
        self.move_axes.push(Vec2::ZERO);
        self.look_delta.push(Vec2::ZERO);
        self.jump.push(false);
        self.sprint.push(false);
        self.vertical.push(0.0);
        self.cycle_mode.push(false);
    }
    pub fn remove(&mut self, e: Entity) -> bool {
        let d = match self.dense_of(e) { Some(d) => d, None => return false };
        self.sparse[e.index as usize] = NONE;
        let last = self.dense_entities.len() - 1;
        self.dense_entities.swap_remove(d);
        self.move_axes.swap_remove(d);
        self.look_delta.swap_remove(d);
        self.jump.swap_remove(d);
        self.sprint.swap_remove(d);
        self.vertical.swap_remove(d);
        self.cycle_mode.swap_remove(d);
        if d != last { self.sparse[self.dense_entities[d] as usize] = d as u32; }
        true
    }
}

/// Copy the platform input frame into every entity with a UserInput component.
/// Look deltas accumulate until the controller consumes them; edge buttons latch until consumed.
pub fn input_ingest_system(frame: &InputFrame, inputs: &mut UserInputStore) {
    for i in 0..inputs.len() {
        inputs.move_axes[i] = frame.move_axes;
        inputs.look_delta[i] += frame.look_delta;
        inputs.jump[i] |= frame.jump;
        inputs.sprint[i] = frame.sprint;
        inputs.vertical[i] = frame.vertical;
        inputs.cycle_mode[i] |= frame.cycle_mode;
    }
}

// ---------------------------------------------------------------- CharacterController (SoA)

pub const MIN_PITCH: f32 = -1.483_529_8; // -85 degrees
pub const MAX_PITCH: f32 = 1.483_529_8; // +85 degrees
pub const PITCH_LIMIT: f32 = MAX_PITCH;

#[derive(Clone, Copy, Debug)]
pub struct CharacterController {
    pub yaw: f32,
    pub pitch: f32,
    pub move_speed: f32,
    pub look_sensitivity: f32,
}
impl Default for CharacterController {
    fn default() -> Self { CharacterController { yaw: 0.0, pitch: 0.0, move_speed: 4.0, look_sensitivity: 1.0 } }
}

#[derive(Default, Debug)]
pub struct CharacterControllerStore {
    pub sparse: Vec<u32>,
    pub dense_entities: Vec<u32>,
    pub transform_dense: Vec<u32>,
    pub input_dense: Vec<u32>,
    pub yaw: Vec<f32>,
    pub pitch: Vec<f32>,
    pub move_speed: Vec<f32>,
    pub look_sensitivity: Vec<f32>,
    pub velocity: Vec<Vec3A>,
}

impl CharacterControllerStore {
    pub fn new() -> Self { Self::default() }
    pub fn len(&self) -> usize { self.dense_entities.len() }
    pub fn is_empty(&self) -> bool { self.dense_entities.is_empty() }
    pub fn dense_of(&self, e: Entity) -> Option<usize> { sparse_lookup(&self.sparse, e.index) }
    pub fn insert(&mut self, e: Entity, c: CharacterController, transforms: &TransformStore, inputs: &UserInputStore) {
        let td = transforms.dense_of(e).map(|d| d as u32).unwrap_or(NONE);
        let id = inputs.dense_of(e).map(|d| d as u32).unwrap_or(NONE);
        if let Some(d) = self.dense_of(e) {
            self.yaw[d] = c.yaw; self.pitch[d] = if c.pitch.is_nan() { 0.0 } else { c.pitch.clamp(MIN_PITCH, MAX_PITCH) }; self.move_speed[d] = c.move_speed; self.look_sensitivity[d] = c.look_sensitivity;
            self.transform_dense[d] = td; self.input_dense[d] = id; return;
        }
        sparse_set(&mut self.sparse, e.index, self.dense_entities.len() as u32);
        self.dense_entities.push(e.index);
        self.transform_dense.push(td);
        self.input_dense.push(id);
        self.yaw.push(c.yaw);
        self.pitch.push(if c.pitch.is_nan() { 0.0 } else { c.pitch.clamp(MIN_PITCH, MAX_PITCH) });
        self.move_speed.push(c.move_speed);
        self.look_sensitivity.push(c.look_sensitivity);
        self.velocity.push(Vec3A::ZERO);
    }
    pub fn remove(&mut self, e: Entity) -> bool {
        let d = match self.dense_of(e) { Some(d) => d, None => return false };
        self.sparse[e.index as usize] = NONE;
        let last = self.dense_entities.len() - 1;
        self.dense_entities.swap_remove(d);
        self.transform_dense.swap_remove(d);
        self.input_dense.swap_remove(d);
        self.yaw.swap_remove(d);
        self.pitch.swap_remove(d);
        self.move_speed.swap_remove(d);
        self.look_sensitivity.swap_remove(d);
        self.velocity.swap_remove(d);
        if d != last { self.sparse[self.dense_entities[d] as usize] = d as u32; }
        true
    }
    pub fn relink(&mut self, transforms: &TransformStore, inputs: &UserInputStore) {
        for i in 0..self.dense_entities.len() {
            let e = self.dense_entities[i];
            self.transform_dense[i] = sparse_lookup(&transforms.sparse, e).map(|d| d as u32).unwrap_or(NONE);
            self.input_dense[i] = sparse_lookup(&inputs.sparse, e).map(|d| d as u32).unwrap_or(NONE);
        }
    }
}

/// Free-fly character controller (no gravity): look -> orientation, move along the view direction.
/// Kept with its original signature for standalone / backward-compatible callers without LocomotionController.
pub fn character_controller_system(
    dt: f32,
    pool: &BatchPool,
    c: &mut CharacterControllerStore,
    inputs: &mut UserInputStore,
    transforms: &mut TransformStore,
) {
    character_controller_system_ex(dt, pool, c, inputs, transforms, None);
}

/// Character controller system that cooperates with `LocomotionControllerStore`:
/// entities that also have a `LocomotionController` update look orientation (`yaw`/`pitch`/`rot`) here
/// while delegating movement, gravity, jumping, and collision to `locomotion_system`.
pub fn character_controller_system_ex(
    dt: f32,
    pool: &BatchPool,
    c: &mut CharacterControllerStore,
    inputs: &mut UserInputStore,
    transforms: &mut TransformStore,
    locomotions: Option<&crate::locomotion::LocomotionControllerStore>,
) {
    let n = c.len();
    if n == 0 { return; }
    let tlen = transforms.pos.len();
    let ilen = inputs.len();
    let pos_ptr = SendPtr(transforms.pos.as_mut_ptr());
    let rot_ptr = SendPtr(transforms.rot.as_mut_ptr());
    let look_ptr = SendPtr(inputs.look_delta.as_mut_ptr());
    let axes: &[Vec2] = &inputs.move_axes;
    let CharacterControllerStore { dense_entities, transform_dense, input_dense, yaw, pitch, move_speed, look_sensitivity, velocity, .. } = c;
    let yaw_p = SendPtr(yaw.as_mut_ptr());
    let pitch_p = SendPtr(pitch.as_mut_ptr());
    let vel_p = SendPtr(velocity.as_mut_ptr());
    let de: &[u32] = dense_entities;
    let td: &[u32] = transform_dense;
    let id: &[u32] = input_dense;
    let sp: &[f32] = move_speed;
    let ls: &[f32] = look_sensitivity;
    let loco_sparse: &[u32] = locomotions.map(|l| l.sparse.as_slice()).unwrap_or(&[]);

    pool.parallel_for_batches(n, BATCH_SIZE, &|_worker, range| {
        for i in range {
            let idi = id[i];
            let (mut axes_v, look) = if idi != NONE && (idi as usize) < ilen {
                let idi = idi as usize;
                // SAFETY: each input slot is owned by exactly one controller.
                let look = unsafe {
                    let p = look_ptr.get().add(idi);
                    let l = *p;
                    *p = Vec2::ZERO;
                    l
                };
                (axes[idi], look)
            } else { (Vec2::ZERO, Vec2::ZERO) };
            let has_loco = sparse_lookup(loco_sparse, de[i]).is_some();
            // SAFETY: disjoint batch ranges over controller columns.
            unsafe {
                let y = &mut *yaw_p.get().add(i);
                let p = &mut *pitch_p.get().add(i);
                *y = (*y + look.x * ls[i]).rem_euclid(std::f32::consts::TAU);
                // hard pitch lock: never beyond +/-85 deg, no wraparound, no upside-down flip
                let np = *p + look.y * ls[i];
                *p = if np.is_nan() { *p } else { np.clamp(MIN_PITCH, MAX_PITCH) };
                let rot = Quat::from_euler(EulerRot::YXZ, *y, *p, 0.0);
                let t = td[i];
                if has_loco {
                    if t != NONE && (t as usize) < tlen {
                        *rot_ptr.get().add(t as usize) = rot;
                    }
                } else {
                    let forward = rot * Vec3::NEG_Z;
                    let right = rot * Vec3::X;
                    if axes_v.length_squared() > 1.0 { axes_v = axes_v.normalize(); }
                    let wish = forward * axes_v.y + right * axes_v.x;
                    let v = Vec3A::from(wish * sp[i]);
                    *vel_p.get().add(i) = v;
                    if t != NONE && (t as usize) < tlen {
                        // SAFETY: each transform slot is owned by exactly one controller.
                        *rot_ptr.get().add(t as usize) = rot;
                        *pos_ptr.get().add(t as usize) += v * dt;
                    }
                }
            }
        }
    });
}

// ---------------------------------------------------------------- Renderable (SoA marker)

#[derive(Default, Debug)]
pub struct RenderableStore {
    pub sparse: Vec<u32>,
    pub dense_entities: Vec<u32>,
    pub transform_dense: Vec<u32>,
    pub mesh_id: Vec<u32>,
}

impl RenderableStore {
    pub fn new() -> Self { Self::default() }
    pub fn len(&self) -> usize { self.dense_entities.len() }
    pub fn is_empty(&self) -> bool { self.dense_entities.is_empty() }
    pub fn dense_of(&self, e: Entity) -> Option<usize> { sparse_lookup(&self.sparse, e.index) }
    pub fn insert(&mut self, e: Entity, mesh_id: u32, transforms: &TransformStore) {
        let td = transforms.dense_of(e).map(|d| d as u32).unwrap_or(NONE);
        if let Some(d) = self.dense_of(e) { self.mesh_id[d] = mesh_id; self.transform_dense[d] = td; return; }
        sparse_set(&mut self.sparse, e.index, self.dense_entities.len() as u32);
        self.dense_entities.push(e.index);
        self.transform_dense.push(td);
        self.mesh_id.push(mesh_id);
    }
    pub fn remove(&mut self, e: Entity) -> bool {
        let d = match self.dense_of(e) { Some(d) => d, None => return false };
        self.sparse[e.index as usize] = NONE;
        let last = self.dense_entities.len() - 1;
        self.dense_entities.swap_remove(d);
        self.transform_dense.swap_remove(d);
        self.mesh_id.swap_remove(d);
        if d != last { self.sparse[self.dense_entities[d] as usize] = d as u32; }
        true
    }
    pub fn relink(&mut self, transforms: &TransformStore) {
        for i in 0..self.dense_entities.len() {
            self.transform_dense[i] = sparse_lookup(&transforms.sparse, self.dense_entities[i]).map(|d| d as u32).unwrap_or(NONE);
        }
    }
}

// ---------------------------------------------------------------- Parenting (bidirectional intrusive SoA tree)

impl Entity {
    /// "No entity" sentinel used by hierarchy links.
    pub const NULL: Entity = Entity::INVALID;
    #[inline] pub fn is_null(self) -> bool { self.index == NONE }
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
            sparse: Vec::new(), dense_entities: Vec::new(), entity: Vec::new(), parent: Vec::new(), first_child: Vec::new(),
            prev_sibling: Vec::new(), next_sibling: Vec::new(), child_count: Vec::new(), depth: Vec::new(),
            dirty: true, revision: 0, level_ranges: Vec::new(), ordered_transform_dense: Vec::new(),
            ordered_parent_transform_dense: Vec::new(), max_depth: 0, cached_transform_revision: u64::MAX,
            scratch_bucket: Vec::new(), scratch_parent: Vec::new(), scratch_stack: Vec::new(),
        }
    }
}

impl ParentingStore {
    pub fn new() -> Self { Self::default() }
    pub fn len(&self) -> usize { self.dense_entities.len() }
    pub fn is_empty(&self) -> bool { self.dense_entities.is_empty() }
    #[inline] pub fn dense_of(&self, e: Entity) -> Option<usize> {
        sparse_lookup(&self.sparse, e.index).filter(|&d| self.entity[d] == e)
    }
    fn mark_dirty(&mut self) { self.dirty = true; self.revision = self.revision.wrapping_add(1); }
    /// Ensure e has a Parenting row (as an unattached root).
    pub fn ensure(&mut self, e: Entity) -> usize {
        if let Some(d) = self.dense_of(e) { return d; }
        if let Some(d) = sparse_lookup(&self.sparse, e.index) { self.remove_row(d); }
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
        if d != last { self.sparse[self.dense_entities[d] as usize] = d as u32; }
    }

    pub fn parent_of(&self, e: Entity) -> Option<Entity> {
        self.dense_of(e).map(|d| self.parent[d]).filter(|p| !p.is_null())
    }
    pub fn child_count_of(&self, e: Entity) -> u32 { self.dense_of(e).map(|d| self.child_count[d]).unwrap_or(0) }
    pub fn depth_of(&self, e: Entity) -> u16 { self.dense_of(e).map(|d| self.depth[d]).unwrap_or(0) }
    pub fn children_of(&self, e: Entity) -> ChildrenIter<'_> {
        let cur = self.dense_of(e).map(|d| self.first_child[d]).unwrap_or(Entity::NULL);
        ChildrenIter { store: self, cur, remaining: self.child_count_of(e) }
    }
    /// Ancestors from the direct parent up to the root.
    pub fn ancestors_of(&self, e: Entity) -> AncestorsIter<'_> {
        AncestorsIter { store: self, cur: self.parent_of(e).unwrap_or(Entity::NULL) }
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
    pub fn is_ancestor_of(&self, a: Entity, e: Entity) -> bool { self.ancestors_of(e).any(|x| x == a) }

    /// O(1) unlink c from its parent's sibling list. Returns old parent (or NULL).
    fn unlink(&mut self, cd: usize) -> Entity {
        let p = self.parent[cd];
        if p.is_null() { return Entity::NULL; }
        let prev = self.prev_sibling[cd];
        let next = self.next_sibling[cd];
        if !prev.is_null() {
            if let Some(pd) = self.dense_of(prev) { self.next_sibling[pd] = next; }
        } else if let Some(pd) = self.dense_of(p) {
            self.first_child[pd] = next;
        }
        if !next.is_null() {
            if let Some(nd) = self.dense_of(next) { self.prev_sibling[nd] = prev; }
        }
        if let Some(pd) = self.dense_of(p) { self.child_count[pd] -= 1; }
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
            if let Some(fd) = self.dense_of(old_first) { self.prev_sibling[fd] = c; }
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
                    c = self.dense_of(c).map(|x| self.next_sibling[x]).unwrap_or(Entity::NULL);
                }
            }
        }
        self.scratch_stack = stack;
    }

    pub fn set_parent(&mut self, child: Entity, parent: Entity, entities: &EntityPool) -> Result<(), HierarchyError> {
        if !entities.is_alive(child) || !entities.is_alive(parent) { return Err(HierarchyError::DeadEntity); }
        if child == parent { return Err(HierarchyError::SelfParent); }
        // cycle check: child must not be an ancestor of parent
        if self.is_ancestor_of(child, parent) { return Err(HierarchyError::Cycle); }
        if self.parent_of(child) == Some(parent) { return Ok(()); }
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
        let cd = match self.dense_of(child) { Some(d) => d, None => return false };
        if self.parent[cd].is_null() { return false; }
        self.unlink(cd);
        self.rebase_subtree(child, 0);
        self.mark_dirty();
        true
    }
    /// Remove e from the hierarchy: detach it from its parent, detach all its children (they become
    /// roots), then drop its row.
    pub fn remove_entity(&mut self, e: Entity) {
        let d = match self.dense_of(e) { Some(d) => d, None => return };
        self.unlink(d);
        let mut c = self.first_child[d];
        while !c.is_null() {
            let next = self.dense_of(c).map(|x| self.next_sibling[x]).unwrap_or(Entity::NULL);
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
        if !self.dirty && self.cached_transform_revision == transforms.revision { return; }
        let n = transforms.len();
        let mut bucket = std::mem::take(&mut self.scratch_bucket);
        let mut pbuf = std::mem::take(&mut self.scratch_parent);
        bucket.clear(); pbuf.clear();
        bucket.resize(n, 0); pbuf.resize(n, NONE);
        let mut max_depth = 0usize;
        let mut counts: Vec<usize> = vec![0; 1];
        for t in 0..n {
            let idx = transforms.dense_entities[t];
            let pd = sparse_lookup(&self.sparse, idx).filter(|&d| self.entity[d].index == idx);
            let depth = pd.map(|d| self.depth[d] as usize).unwrap_or(0);
            bucket[t] = depth as u32;
            max_depth = max_depth.max(depth);
            if counts.len() <= depth { counts.resize(depth + 1, 0); }
            counts[depth] += 1;
            // nearest ancestor that owns a Transform
            if let Some(d) = pd {
                let mut p = self.parent[d];
                while !p.is_null() {
                    if let Some(pt) = transforms.dense_of(p) { pbuf[t] = pt as u32; break; }
                    p = self.parent_of(p).unwrap_or(Entity::NULL);
                }
            }
        }
        let mut ranges = std::mem::take(&mut self.level_ranges);
        ranges.clear();
        let mut start = 0;
        for &c in &counts { ranges.push(start..start + c); start += c; }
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
            if kids.len() != self.child_count[d] as usize { return Err(format!("child_count mismatch for {:?}", e)); }
            let mut prev = Entity::NULL;
            for &k in &kids {
                let kd = self.dense_of(k).ok_or("dead child link")?;
                if self.parent[kd] != e { return Err("child parent mismatch".into()); }
                if self.prev_sibling[kd] != prev { return Err("prev_sibling mismatch".into()); }
                if self.depth[kd] != self.depth[d] + 1 { return Err("depth mismatch".into()); }
                prev = k;
            }
            if let Some(&last) = kids.last() { if !self.next_sibling[self.dense_of(last).unwrap()].is_null() { return Err("last next not null".into()); } }
            if self.parent[d].is_null() && self.depth[d] != 0 { return Err("root depth nonzero".into()); }
        }
        Ok(())
    }
}

pub struct ChildrenIter<'a> { store: &'a ParentingStore, cur: Entity, remaining: u32 }
impl Iterator for ChildrenIter<'_> {
    type Item = Entity;
    fn next(&mut self) -> Option<Entity> {
        if self.cur.is_null() || self.remaining == 0 { return None; }
        let e = self.cur;
        self.remaining -= 1;
        self.cur = self.store.dense_of(e).map(|d| self.store.next_sibling[d]).unwrap_or(Entity::NULL);
        Some(e)
    }
}
pub struct AncestorsIter<'a> { store: &'a ParentingStore, cur: Entity }
impl Iterator for AncestorsIter<'_> {
    type Item = Entity;
    fn next(&mut self) -> Option<Entity> {
        if self.cur.is_null() { return None; }
        let e = self.cur;
        self.cur = self.store.parent_of(e).unwrap_or(Entity::NULL);
        Some(e)
    }
}

impl World {
    /// Typed fallible wrapper around set_parent returning EcsError.
    pub fn try_set_parent(&mut self, child: Entity, parent: Entity) -> Result<(), crate::error::EcsError> {
        if !self.entities.is_alive(child) {
            return Err(crate::error::EcsError::DeadEntity(child));
        }
        if !parent.is_null() && !self.entities.is_alive(parent) {
            return Err(crate::error::EcsError::DeadEntity(parent));
        }
        if child == parent {
            return Err(crate::error::EcsError::SelfParent(child));
        }
        self.set_parent(child, parent).map_err(|he| match he {
            HierarchyError::DeadEntity => crate::error::EcsError::DeadEntity(child),
            HierarchyError::SelfParent => crate::error::EcsError::SelfParent(child),
            HierarchyError::Cycle => crate::error::EcsError::ParentCycle { child, parent },
        })?;
        Ok(())
    }

    /// Typed fallible transform lookup returning EcsError.
    pub fn try_get_transform(&self, e: Entity) -> Result<Transform, crate::error::EcsError> {
        if !self.entities.is_alive(e) {
            return Err(crate::error::EcsError::DeadEntity(e));
        }
        self.transforms.get(e).ok_or(crate::error::EcsError::MissingComponent {
            entity: e,
            component: "Transform",
        })
    }

    /// Typed fallible despawn returning EcsError::DeadEntity if already dead.
    pub fn try_despawn(&mut self, e: Entity) -> Result<(), crate::error::EcsError> {
        if !self.entities.is_alive(e) {
            return Err(crate::error::EcsError::DeadEntity(e));
        }
        self.despawn(e);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::EcsError;
    use crate::scheduler::{BatchPool, Scheduler, TickContext};

    #[test]
    fn entity_lifecycle_generation_recycling_and_typed_errors() {
        let mut w = World::default();
        let e1 = w.spawn();
        let e2 = w.spawn();
        assert!(w.entities.is_alive(e1));
        assert_eq!(w.try_get_transform(e1).unwrap_err(), EcsError::MissingComponent { entity: e1, component: "Transform" });

        w.insert_transform(e1, Transform { pos: Vec3A::new(1.0, 2.0, 3.0), ..Default::default() });
        w.insert_transform(e2, Transform { pos: Vec3A::new(4.0, 0.0, 0.0), ..Default::default() });
        assert_eq!(w.try_get_transform(e1).unwrap().pos, Vec3A::new(1.0, 2.0, 3.0));

        assert_eq!(w.try_set_parent(e1, e1), Err(EcsError::SelfParent(e1)));
        w.try_set_parent(e2, e1).expect("e2 under e1");
        assert_eq!(w.try_set_parent(e1, e2), Err(EcsError::ParentCycle { child: e1, parent: e2 }));
        w.parenting.check_invariants().expect("valid tree");

        let kids: Vec<Entity> = w.parenting.children_of(e1).collect();
        assert_eq!(kids, vec![e2]);
        let ancs: Vec<Entity> = w.parenting.ancestors_of(e2).collect();
        assert!(ancs.contains(&e1));

        w.try_despawn(e1).expect("despawn e1");
        assert!(!w.entities.is_alive(e1));
        assert!(w.entities.is_alive(e2));
        w.try_despawn(e2).expect("despawn e2");
        assert!(!w.entities.is_alive(e2));
        assert_eq!(w.try_despawn(e1), Err(EcsError::DeadEntity(e1)));
        assert_eq!(w.try_get_transform(e1).unwrap_err(), EcsError::DeadEntity(e1));

        let e3 = w.spawn();
        assert_ne!(e3, e1);
        assert!(w.entities.is_alive(e3));
    }

    #[test]
    fn spinner_button_controller_and_world_tick() {
        let mut w = World::default();
        let root = w.spawn();
        w.insert_transform(root, Transform::default());
        w.insert_spinner(root, Spinner { axis: Vec3A::Y, speed: 1.5 });
        w.insert_button(root, Button::default());
        w.insert_renderable(root, 0);

        let child = w.spawn();
        w.insert_transform(child, Transform { pos: Vec3A::new(1.0, 0.0, 0.0), ..Default::default() });
        w.insert_renderable(child, 0);
        w.try_set_parent(child, root).unwrap();

        let player = w.spawn();
        w.insert_transform(player, Transform { pos: Vec3A::new(0.0, 1.0, 4.0), ..Default::default() });
        w.insert_user_input(player);
        w.insert_controller(player, CharacterController::default());
        w.player = player;

        let mut pool = BatchPool::new();
        let sched = Scheduler::engine_default();
        let mut ctx = TickContext::new(pool.num_workers());

        if let Some(bd) = w.buttons.dense_of(root) { w.buttons.toggled[bd] = 1; }
        let d = w.inputs.dense_of(player).unwrap();
        w.inputs.look_delta[d] = glam::Vec2::new(0.2, 0.1);
        w.inputs.move_axes[d] = glam::Vec2::new(0.5, 0.5);
        for _ in 0..20 {
            w.tick(1.0 / 60.0, &pool, &sched, &mut ctx);
        }
        assert!(w.buttons.morph_for_transform_entity(root.index) > 0.0);
        assert!(w.transforms.get(root).unwrap().rot != Quat::IDENTITY);

        assert!(w.remove_transform(child));
        assert!(!w.remove_transform(child));
        pool.shutdown();
    }

    #[test]
    fn reparent_despawn_recursive_and_store_removals() {
        let mut w = World::default();
        let a = w.spawn();
        let b = w.spawn();
        let c = w.spawn();
        w.insert_transform(a, Transform { pos: Vec3A::new(2.0, 0.0, 0.0), ..Default::default() });
        w.insert_transform(b, Transform { pos: Vec3A::new(3.0, 1.0, 0.0), ..Default::default() });
        w.insert_transform(c, Transform { pos: Vec3A::new(1.0, 0.0, 0.0), ..Default::default() });
        w.insert_spinner(b, Spinner { axis: Vec3A::Y, speed: 1.0 });
        w.insert_button(b, Button::default());
        w.insert_renderable(b, 0);
        w.insert_user_input(b);
        w.insert_controller(b, CharacterController::default());

        w.try_set_parent(b, a).expect("parent b under a");
        w.try_set_parent(c, b).expect("parent c under b");

        let mut pool = BatchPool::new();
        let sched = Scheduler::engine_default();
        let mut ctx = TickContext::new(pool.num_workers());
        w.tick(1.0 / 60.0, &pool, &sched, &mut ctx);
        let bd = w.transforms.dense_of(b).unwrap();
        let world_b = w.transforms.world_mat[bd].w_axis.truncate();
        assert!((world_b - Vec3::new(5.0, 1.0, 0.0)).length() < 1e-2);

        // Remove individual components from stores
        assert!(w.spinners.remove(b));
        assert!(w.buttons.remove(b));
        assert!(w.renderables.remove(b));
        assert!(w.controllers.remove(b));
        assert!(w.inputs.remove(b));

        // Despawn recursive cascades to entire subtree a -> b -> c
        assert_eq!(w.despawn_recursive(a), 3);
        assert!(!w.entities.is_alive(a));
        assert!(!w.entities.is_alive(b));
        assert!(!w.entities.is_alive(c));
        pool.shutdown();
    }
}
