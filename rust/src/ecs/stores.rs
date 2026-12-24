//! Built-in core ECS SoA component stores and parallel systems.

use glam::{EulerRot, Mat4, Quat, Vec2, Vec3, Vec3A};

use super::entity::{sparse_lookup, sparse_set, Entity, NONE};
use super::hierarchy::ParentingStore;
use super::reflect::{FieldKind, FieldValue};
use crate::input_state::InputFrame;
use crate::mesh;
use crate::scheduler::{BatchPool, BATCH_SIZE};

// ---------------------------------------------------------------- Transform (SoA)

#[derive(Clone, Copy, Debug)]
pub struct Transform {
    pub pos: Vec3A,
    pub rot: Quat,
    pub scale: Vec3A,
}
impl Default for Transform {
    fn default() -> Self {
        Transform {
            pos: Vec3A::ZERO,
            rot: Quat::IDENTITY,
            scale: Vec3A::ONE,
        }
    }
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
    pub fn new() -> Self {
        Self::default()
    }
    pub fn len(&self) -> usize {
        self.dense_entities.len()
    }
    pub fn is_empty(&self) -> bool {
        self.dense_entities.is_empty()
    }
    pub fn dense_of(&self, e: Entity) -> Option<usize> {
        sparse_lookup(&self.sparse, e.index)
    }
    pub fn insert(&mut self, e: Entity, t: Transform) {
        if let Some(d) = self.dense_of(e) {
            self.pos[d] = t.pos;
            self.rot[d] = t.rot;
            self.scale[d] = t.scale;
            return;
        }
        self.revision = self.revision.wrapping_add(1);
        sparse_set(&mut self.sparse, e.index, self.dense_entities.len() as u32);
        self.dense_entities.push(e.index);
        self.pos.push(t.pos);
        self.rot.push(t.rot);
        self.scale.push(t.scale);
        self.world_mat.push(Mat4::from_scale_rotation_translation(
            t.scale.into(),
            t.rot,
            t.pos.into(),
        ));
    }
    pub fn remove(&mut self, e: Entity) -> bool {
        let d = match self.dense_of(e) {
            Some(d) => d,
            None => return false,
        };
        self.revision = self.revision.wrapping_add(1);
        self.sparse[e.index as usize] = NONE;
        let last = self.dense_entities.len() - 1;
        self.dense_entities.swap_remove(d);
        self.pos.swap_remove(d);
        self.rot.swap_remove(d);
        self.scale.swap_remove(d);
        self.world_mat.swap_remove(d);
        if d != last {
            self.sparse[self.dense_entities[d] as usize] = d as u32;
        }
        true
    }
    pub fn get(&self, e: Entity) -> Option<Transform> {
        self.dense_of(e).map(|d| Transform {
            pos: self.pos[d],
            rot: self.rot[d],
            scale: self.scale[d],
        })
    }
    pub fn world(&self, e: Entity) -> Option<Mat4> {
        self.dense_of(e).map(|d| self.world_mat[d])
    }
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
    pub fn new() -> Self {
        Self::default()
    }
    pub fn len(&self) -> usize {
        self.dense_entities.len()
    }
    pub fn is_empty(&self) -> bool {
        self.dense_entities.is_empty()
    }
    pub fn dense_of(&self, e: Entity) -> Option<usize> {
        sparse_lookup(&self.sparse, e.index)
    }
    pub fn insert(&mut self, e: Entity, s: Spinner, transforms: &TransformStore) {
        let axis = s.axis.try_normalize().unwrap_or(Vec3A::Y);
        let td = transforms.dense_of(e).map(|d| d as u32).unwrap_or(NONE);
        if let Some(d) = self.dense_of(e) {
            self.axis[d] = axis;
            self.speed[d] = s.speed;
            self.transform_dense[d] = td;
            return;
        }
        sparse_set(&mut self.sparse, e.index, self.dense_entities.len() as u32);
        self.dense_entities.push(e.index);
        self.axis.push(axis);
        self.speed.push(s.speed);
        self.transform_dense.push(td);
    }
    pub fn remove(&mut self, e: Entity) -> bool {
        let d = match self.dense_of(e) {
            Some(d) => d,
            None => return false,
        };
        self.sparse[e.index as usize] = NONE;
        let last = self.dense_entities.len() - 1;
        self.dense_entities.swap_remove(d);
        self.axis.swap_remove(d);
        self.speed.swap_remove(d);
        self.transform_dense.swap_remove(d);
        if d != last {
            self.sparse[self.dense_entities[d] as usize] = d as u32;
        }
        true
    }
    /// Call after Transform removals (swap-remove moves dense slots) to refresh cached links.
    pub fn relink(&mut self, transforms: &TransformStore) {
        for i in 0..self.dense_entities.len() {
            self.transform_dense[i] = sparse_lookup(&transforms.sparse, self.dense_entities[i])
                .map(|d| d as u32)
                .unwrap_or(NONE);
        }
    }
}

// ---------------------------------------------------------------- Parallel helpers

/// Raw pointer wrapper allowing disjoint chunk writes from scoped threads.
#[derive(Copy, Clone)]
pub struct SendPtr<T>(pub *mut T);
unsafe impl<T> Send for SendPtr<T> {}
unsafe impl<T> Sync for SendPtr<T> {}
impl<T> SendPtr<T> {
    /// Returns the raw pointer (a method call captures the whole wrapper, keeping it alive in closures).
    pub(crate) fn get(&self) -> *mut T {
        self.0
    }
}

// ---------------------------------------------------------------- Systems

/// Rotate every spinner's Transform by Quat::from_axis_angle(axis, speed*dt), then normalize.
/// Each spinner writes exactly one transform rotation, and an entity has at most one spinner, so the
/// writes are disjoint: parallel chunks never alias.
pub fn spinner_system(
    dt: f32,
    pool: &BatchPool,
    spinners: &SpinnerStore,
    transforms: &mut TransformStore,
) {
    let n = spinners.len();
    let rot_len = transforms.rot.len();
    let ptr = SendPtr(transforms.rot.as_mut_ptr());
    pool.parallel_for_batches(n, BATCH_SIZE, &|_worker, range| {
        for i in range {
            let td = spinners.transform_dense[i];
            if td == NONE || td as usize >= rot_len {
                continue;
            }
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
pub fn transform_matrix_system(
    pool: &BatchPool,
    transforms: &mut TransformStore,
    parenting: &mut ParentingStore,
) {
    parenting.ensure_order(transforms);
    let n = transforms.len();
    if n == 0 {
        return;
    }
    let TransformStore {
        pos,
        rot,
        scale,
        world_mat,
        ..
    } = transforms;
    let out = SendPtr(world_mat.as_mut_ptr());
    if parenting.max_depth == 0 || parenting.level_ranges.len() <= 1 {
        pool.parallel_for_batches(n, BATCH_SIZE, &|_worker, range| {
            for i in range {
                // SAFETY: disjoint batch ranges of the dense arrays.
                unsafe {
                    *out.get().add(i) = Mat4::from_scale_rotation_translation(
                        scale[i].into(),
                        rot[i],
                        pos[i].into(),
                    );
                }
            }
        });
        return;
    }
    let order = &parenting.ordered_transform_dense;
    let porder = &parenting.ordered_parent_transform_dense;
    for (level, lr) in parenting.level_ranges.iter().enumerate() {
        let len = lr.len();
        if len == 0 {
            continue;
        }
        let base = lr.start;
        pool.parallel_for_batches(len, BATCH_SIZE, &|_worker, range| {
            for k in range {
                let o = base + k;
                let t = order[o] as usize;
                let local =
                    Mat4::from_scale_rotation_translation(scale[t].into(), rot[t], pos[t].into());
                // SAFETY: entries of this level write disjoint transform slots (each transform appears once);
                // parents live at a strictly shallower level that has already finished.
                unsafe {
                    let pt = porder[o];
                    let m = if level == 0 || pt == NONE {
                        local
                    } else {
                        *out.get().add(pt as usize) * local
                    };
                    *out.get().add(t) = m;
                }
            }
        });
    }
}

/// World: owns the pool and every component storage.

// ---------------------------------------------------------------- Button (SoA)

#[derive(Clone, Copy, Debug)]
pub struct Button {
    pub hit_radius: f32,
    pub transition_speed: f32,
}
impl Default for Button {
    fn default() -> Self {
        Button {
            hit_radius: 1.3,
            transition_speed: 2.2,
        }
    }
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
pub fn smoothstep01(t: f32) -> f32 {
    let t = t.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

impl ButtonStore {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn len(&self) -> usize {
        self.dense_entities.len()
    }
    pub fn is_empty(&self) -> bool {
        self.dense_entities.is_empty()
    }
    pub fn dense_of(&self, e: Entity) -> Option<usize> {
        sparse_lookup(&self.sparse, e.index)
    }
    pub fn insert(&mut self, e: Entity, b: Button, transforms: &TransformStore) {
        let td = transforms.dense_of(e).map(|d| d as u32).unwrap_or(NONE);
        if let Some(d) = self.dense_of(e) {
            self.hit_radius[d] = b.hit_radius;
            self.transition_speed[d] = b.transition_speed;
            self.transform_dense[d] = td;
            return;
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
        let d = match self.dense_of(e) {
            Some(d) => d,
            None => return false,
        };
        self.sparse[e.index as usize] = NONE;
        let last = self.dense_entities.len() - 1;
        self.dense_entities.swap_remove(d);
        self.transform_dense.swap_remove(d);
        self.hit_radius.swap_remove(d);
        self.toggled.swap_remove(d);
        self.linear_t.swap_remove(d);
        self.morph.swap_remove(d);
        self.transition_speed.swap_remove(d);
        if d != last {
            self.sparse[self.dense_entities[d] as usize] = d as u32;
        }
        true
    }
    pub fn relink(&mut self, transforms: &TransformStore) {
        for i in 0..self.dense_entities.len() {
            self.transform_dense[i] = sparse_lookup(&transforms.sparse, self.dense_entities[i])
                .map(|d| d as u32)
                .unwrap_or(NONE);
        }
    }
    /// Morph value for a transform dense slot (0 if that transform has no Button).
    pub fn morph_for_transform_entity(&self, entity_index: u32) -> f32 {
        sparse_lookup(&self.sparse, entity_index)
            .map(|d| self.morph[d])
            .unwrap_or(0.0)
    }
}

// Shape SDFs in local space (match mesh.rs geometry exactly)
fn sd_octahedron(p: Vec3, r: f32) -> f32 {
    (p.abs().element_sum() - r) * 0.57735026
}
fn sd_morphed(p: Vec3, morph: f32) -> f32 {
    let a = mesh::sd_chamfered_cube(p, mesh::CUBE_HALF, mesh::CUBE_CHAMFER);
    if morph <= 0.0 {
        return a;
    }
    let b = sd_octahedron(p, mesh::DIAMOND_RADIUS);
    a + (b - a) * morph
}

/// Ray vs local bounding sphere: returns Some((t_enter, t_exit)) if it intersects.
fn ray_sphere(o: Vec3, d: Vec3, r: f32) -> Option<(f32, f32)> {
    let b = o.dot(d);
    let c = o.dot(o) - r * r;
    let disc = b * b - c;
    if disc < 0.0 {
        return None;
    }
    let s = disc.sqrt();
    Some((-b - s, -b + s))
}

/// Sphere-trace the blended SDF along a local ray within [t0, t1]. Returns hit t.
fn trace_local(o: Vec3, d: Vec3, morph: f32, t0: f32, t1: f32) -> Option<f32> {
    let mut t = t0.max(0.0);
    if sd_morphed(o + d * t, morph) <= 0.0 {
        return Some(t);
    } // starts inside
    for _ in 0..64 {
        let dist = sd_morphed(o + d * t, morph);
        if dist < 1e-4 {
            return Some(t);
        }
        // blended SDFs are not exact distance fields; step conservatively
        t += (dist * 0.9).max(1e-4);
        if t > t1 {
            return None;
        }
    }
    None
}

/// For each world-space tap ray (origin, dir), find the closest Button hit (in its current morphed
/// shape, accounting for the entity rotation/scale) and flip its toggle. Returns number of hits.
pub fn button_raycast_system(
    rays: &[(Vec3, Vec3)],
    buttons: &mut ButtonStore,
    transforms: &TransformStore,
) -> u32 {
    let mut hits = 0;
    for &(ro, rd) in rays {
        let rd = rd.normalize_or_zero();
        let mut best: Option<(f32, usize)> = None;
        for i in 0..buttons.len() {
            let td = buttons.transform_dense[i];
            if td == NONE || td as usize >= transforms.len() {
                continue;
            }
            let td = td as usize;
            let inv = transforms.world_mat[td].inverse();
            let lo = inv.transform_point3(ro);
            let ld_v = inv.transform_vector3(rd);
            let ld_len = ld_v.length();
            if ld_len < 1e-12 {
                continue;
            }
            let ld = ld_v / ld_len;
            let (t_in, t_out) = match ray_sphere(lo, ld, buttons.hit_radius[i]) {
                Some(x) => x,
                None => continue,
            };
            if t_out < 0.0 {
                continue;
            }
            if let Some(tl) = trace_local(lo, ld, buttons.morph[i], t_in, t_out) {
                // convert local param back to world distance along rd
                let tw = tl / ld_len;
                if best.map(|(bt, _)| tw < bt).unwrap_or(true) {
                    best = Some((tw, i));
                }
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
        if *t < target {
            *t = (*t + d).min(target);
        } else if *t > target {
            *t = (*t - d).max(target);
        }
        *m = smoothstep01(*t);
    }
    let toggled = &b.toggled[..];
    let speed = &b.transition_speed[..];
    let lt = SendPtr(b.linear_t.as_mut_ptr());
    let mp = SendPtr(b.morph.as_mut_ptr());
    pool.parallel_for_batches(n, BATCH_SIZE, &|_worker, range| {
        for i in range {
            // SAFETY: disjoint batch ranges.
            unsafe {
                step(
                    &mut *lt.get().add(i),
                    &mut *mp.get().add(i),
                    toggled[i],
                    speed[i],
                    dt,
                );
            }
        }
    });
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
    pub fn new() -> Self {
        Self::default()
    }
    pub fn len(&self) -> usize {
        self.dense_entities.len()
    }
    pub fn is_empty(&self) -> bool {
        self.dense_entities.is_empty()
    }
    pub fn dense_of(&self, e: Entity) -> Option<usize> {
        sparse_lookup(&self.sparse, e.index)
    }
    pub fn insert(&mut self, e: Entity) {
        if self.dense_of(e).is_some() {
            return;
        }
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
        let d = match self.dense_of(e) {
            Some(d) => d,
            None => return false,
        };
        self.sparse[e.index as usize] = NONE;
        let last = self.dense_entities.len() - 1;
        self.dense_entities.swap_remove(d);
        self.move_axes.swap_remove(d);
        self.look_delta.swap_remove(d);
        self.jump.swap_remove(d);
        self.sprint.swap_remove(d);
        self.vertical.swap_remove(d);
        self.cycle_mode.swap_remove(d);
        if d != last {
            self.sparse[self.dense_entities[d] as usize] = d as u32;
        }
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
    fn default() -> Self {
        CharacterController {
            yaw: 0.0,
            pitch: 0.0,
            move_speed: 4.0,
            look_sensitivity: 1.0,
        }
    }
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
    pub fn new() -> Self {
        Self::default()
    }
    pub fn len(&self) -> usize {
        self.dense_entities.len()
    }
    pub fn is_empty(&self) -> bool {
        self.dense_entities.is_empty()
    }
    pub fn dense_of(&self, e: Entity) -> Option<usize> {
        sparse_lookup(&self.sparse, e.index)
    }
    pub fn insert(
        &mut self,
        e: Entity,
        c: CharacterController,
        transforms: &TransformStore,
        inputs: &UserInputStore,
    ) {
        let td = transforms.dense_of(e).map(|d| d as u32).unwrap_or(NONE);
        let id = inputs.dense_of(e).map(|d| d as u32).unwrap_or(NONE);
        if let Some(d) = self.dense_of(e) {
            self.yaw[d] = c.yaw;
            self.pitch[d] = if c.pitch.is_nan() {
                0.0
            } else {
                c.pitch.clamp(MIN_PITCH, MAX_PITCH)
            };
            self.move_speed[d] = c.move_speed;
            self.look_sensitivity[d] = c.look_sensitivity;
            self.transform_dense[d] = td;
            self.input_dense[d] = id;
            return;
        }
        sparse_set(&mut self.sparse, e.index, self.dense_entities.len() as u32);
        self.dense_entities.push(e.index);
        self.transform_dense.push(td);
        self.input_dense.push(id);
        self.yaw.push(c.yaw);
        self.pitch.push(if c.pitch.is_nan() {
            0.0
        } else {
            c.pitch.clamp(MIN_PITCH, MAX_PITCH)
        });
        self.move_speed.push(c.move_speed);
        self.look_sensitivity.push(c.look_sensitivity);
        self.velocity.push(Vec3A::ZERO);
    }
    pub fn remove(&mut self, e: Entity) -> bool {
        let d = match self.dense_of(e) {
            Some(d) => d,
            None => return false,
        };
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
        if d != last {
            self.sparse[self.dense_entities[d] as usize] = d as u32;
        }
        true
    }
    pub fn relink(&mut self, transforms: &TransformStore, inputs: &UserInputStore) {
        for i in 0..self.dense_entities.len() {
            let e = self.dense_entities[i];
            self.transform_dense[i] = sparse_lookup(&transforms.sparse, e)
                .map(|d| d as u32)
                .unwrap_or(NONE);
            self.input_dense[i] = sparse_lookup(&inputs.sparse, e)
                .map(|d| d as u32)
                .unwrap_or(NONE);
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
    if n == 0 {
        return;
    }
    let tlen = transforms.pos.len();
    let ilen = inputs.len();
    let pos_ptr = SendPtr(transforms.pos.as_mut_ptr());
    let rot_ptr = SendPtr(transforms.rot.as_mut_ptr());
    let look_ptr = SendPtr(inputs.look_delta.as_mut_ptr());
    let axes: &[Vec2] = &inputs.move_axes;
    let CharacterControllerStore {
        dense_entities,
        transform_dense,
        input_dense,
        yaw,
        pitch,
        move_speed,
        look_sensitivity,
        velocity,
        ..
    } = c;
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
            } else {
                (Vec2::ZERO, Vec2::ZERO)
            };
            let has_loco = sparse_lookup(loco_sparse, de[i]).is_some();
            // SAFETY: disjoint batch ranges over controller columns.
            unsafe {
                let y = &mut *yaw_p.get().add(i);
                let p = &mut *pitch_p.get().add(i);
                *y = (*y + look.x * ls[i]).rem_euclid(std::f32::consts::TAU);
                // hard pitch lock: never beyond +/-85 deg, no wraparound, no upside-down flip
                let np = *p + look.y * ls[i];
                *p = if np.is_nan() {
                    *p
                } else {
                    np.clamp(MIN_PITCH, MAX_PITCH)
                };
                let rot = Quat::from_euler(EulerRot::YXZ, *y, *p, 0.0);
                let t = td[i];
                if has_loco {
                    if t != NONE && (t as usize) < tlen {
                        *rot_ptr.get().add(t as usize) = rot;
                    }
                } else {
                    let forward = rot * Vec3::NEG_Z;
                    let right = rot * Vec3::X;
                    if axes_v.length_squared() > 1.0 {
                        axes_v = axes_v.normalize();
                    }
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

// ---------------------------------------------------------------- MeshRenderer (SoA)

/// Renders an entity using a generational `MeshHandle` stored in `World::meshes`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MeshRenderer {
    pub mesh: mesh::MeshHandle,
    pub visible: bool,
    pub cast_shadows: bool,
}

impl Default for MeshRenderer {
    fn default() -> Self {
        Self {
            mesh: mesh::MeshHandle::new(0, 1),
            visible: true,
            cast_shadows: true,
        }
    }
}

impl MeshRenderer {
    #[inline]
    pub const fn new(mesh: mesh::MeshHandle) -> Self {
        Self {
            mesh,
            visible: true,
            cast_shadows: true,
        }
    }
}

crate::define_soa_store!(MeshRendererStore, MeshRenderer, {
    mesh: mesh::MeshHandle,
    visible: bool,
    cast_shadows: bool,
}, reflect("MeshRenderer") {
    "mesh_index": FieldKind::Int { min: 0, max: 1024 } =>
        get(|s, d| FieldValue::Int(s.mesh[d].index as i32)),
        set(|s, d, v| {
            let idx = v.as_i32().max(0) as u32;
            let generation = s.mesh[d].generation.max(1);
            s.mesh[d] = mesh::MeshHandle::new(idx, generation);
        }),
    "visible": FieldKind::Bool =>
        get(|s, d| FieldValue::Int(i32::from(s.visible[d]))),
        set(|s, d, v| { s.visible[d] = v.as_i32() != 0; }),
    "cast_shadows": FieldKind::Bool =>
        get(|s, d| FieldValue::Int(i32::from(s.cast_shadows[d]))),
        set(|s, d, v| { s.cast_shadows[d] = v.as_i32() != 0; }),
});

/// Compatibility alias for legacy code referencing `RenderableStore`.
pub type RenderableStore = MeshRendererStore;

// ---------------------------------------------------------------- Declarative ErasedStore reflection

crate::impl_erased_store!(
    TransformStore,
    "Transform",
    reflect {
        "pos.x": FieldKind::Float { min: -10000.0, max: 10000.0 } =>
            get(|s, d| FieldValue::Float(s.pos[d].x)),
            set(|s, d, v| { s.pos[d].x = v.as_f32(); s.revision = s.revision.wrapping_add(1); }),
        "pos.y": FieldKind::Float { min: -10000.0, max: 10000.0 } =>
            get(|s, d| FieldValue::Float(s.pos[d].y)),
            set(|s, d, v| { s.pos[d].y = v.as_f32(); s.revision = s.revision.wrapping_add(1); }),
        "pos.z": FieldKind::Float { min: -10000.0, max: 10000.0 } =>
            get(|s, d| FieldValue::Float(s.pos[d].z)),
            set(|s, d, v| { s.pos[d].z = v.as_f32(); s.revision = s.revision.wrapping_add(1); }),
        "rot.x": FieldKind::Float { min: -360.0, max: 360.0 } =>
            get(|s, d| { let (_, rx, _) = s.rot[d].to_euler(EulerRot::YXZ); FieldValue::Float(rx.to_degrees()) }),
            set(|s, d, v| {
                let (ry, _, rz) = s.rot[d].to_euler(EulerRot::YXZ);
                s.rot[d] = Quat::from_euler(EulerRot::YXZ, ry, v.as_f32().to_radians(), rz);
                s.revision = s.revision.wrapping_add(1);
            }),
        "rot.y": FieldKind::Float { min: -360.0, max: 360.0 } =>
            get(|s, d| { let (ry, _, _) = s.rot[d].to_euler(EulerRot::YXZ); FieldValue::Float(ry.to_degrees()) }),
            set(|s, d, v| {
                let (_, rx, rz) = s.rot[d].to_euler(EulerRot::YXZ);
                s.rot[d] = Quat::from_euler(EulerRot::YXZ, v.as_f32().to_radians(), rx, rz);
                s.revision = s.revision.wrapping_add(1);
            }),
        "rot.z": FieldKind::Float { min: -360.0, max: 360.0 } =>
            get(|s, d| { let (_, _, rz) = s.rot[d].to_euler(EulerRot::YXZ); FieldValue::Float(rz.to_degrees()) }),
            set(|s, d, v| {
                let (ry, rx, _) = s.rot[d].to_euler(EulerRot::YXZ);
                s.rot[d] = Quat::from_euler(EulerRot::YXZ, ry, rx, v.as_f32().to_radians());
                s.revision = s.revision.wrapping_add(1);
            }),
        "scale.x": FieldKind::Float { min: -1000.0, max: 1000.0 } =>
            get(|s, d| FieldValue::Float(s.scale[d].x)),
            set(|s, d, v| { s.scale[d].x = v.as_f32(); s.revision = s.revision.wrapping_add(1); }),
        "scale.y": FieldKind::Float { min: -1000.0, max: 1000.0 } =>
            get(|s, d| FieldValue::Float(s.scale[d].y)),
            set(|s, d, v| { s.scale[d].y = v.as_f32(); s.revision = s.revision.wrapping_add(1); }),
        "scale.z": FieldKind::Float { min: -1000.0, max: 1000.0 } =>
            get(|s, d| FieldValue::Float(s.scale[d].z)),
            set(|s, d, v| { s.scale[d].z = v.as_f32(); s.revision = s.revision.wrapping_add(1); }),
    }
);

crate::impl_erased_store!(
    SpinnerStore,
    "Spinner",
    reflect {
        "axis.x": FieldKind::Float { min: -1.0, max: 1.0 } =>
            get(|s, d| FieldValue::Float(s.axis[d].x)),
            set(|s, d, v| {
                let mut a = s.axis[d];
                a.x = v.as_f32();
                if a.length_squared() > 1e-10 { s.axis[d] = a.normalize(); }
            }),
        "axis.y": FieldKind::Float { min: -1.0, max: 1.0 } =>
            get(|s, d| FieldValue::Float(s.axis[d].y)),
            set(|s, d, v| {
                let mut a = s.axis[d];
                a.y = v.as_f32();
                if a.length_squared() > 1e-10 { s.axis[d] = a.normalize(); }
            }),
        "axis.z": FieldKind::Float { min: -1.0, max: 1.0 } =>
            get(|s, d| FieldValue::Float(s.axis[d].z)),
            set(|s, d, v| {
                let mut a = s.axis[d];
                a.z = v.as_f32();
                if a.length_squared() > 1e-10 { s.axis[d] = a.normalize(); }
            }),
        "speed": FieldKind::Float { min: -100.0, max: 100.0 } =>
            get(|s, d| FieldValue::Float(s.speed[d])),
            set(|s, d, v| { s.speed[d] = v.as_f32(); }),
    }
);

crate::impl_erased_store!(
    ButtonStore,
    "Button",
    reflect {
        "toggled": FieldKind::Bool =>
            get(|s, d| FieldValue::Int(s.toggled[d] as i32)),
            set(|s, d, v| { s.toggled[d] = u8::from(v.as_i32() != 0); }),
        "trans_spd": FieldKind::Float { min: 0.05, max: 100.0 } =>
            get(|s, d| FieldValue::Float(s.transition_speed[d])),
            set(|s, d, v| { s.transition_speed[d] = v.as_f32().max(0.05); }),
        "hit_rad": FieldKind::Float { min: 0.05, max: 100.0 } =>
            get(|s, d| FieldValue::Float(s.hit_radius[d])),
            set(|s, d, v| { s.hit_radius[d] = v.as_f32().max(0.05); }),
    }
);

crate::impl_erased_store!(
    CharacterControllerStore,
    "Controller",
    reflect {
        "move_spd": FieldKind::Float { min: 0.0, max: 100.0 } =>
            get(|s, d| FieldValue::Float(s.move_speed[d])),
            set(|s, d, v| { s.move_speed[d] = v.as_f32().max(0.0); }),
        "look_sens": FieldKind::Float { min: 0.01, max: 10.0 } =>
            get(|s, d| FieldValue::Float(s.look_sensitivity[d])),
            set(|s, d, v| { s.look_sensitivity[d] = v.as_f32().max(0.01); }),
        "yaw_deg": FieldKind::Float { min: 0.0, max: 360.0 } =>
            get(|s, d| FieldValue::Float(s.yaw[d].to_degrees())),
            set(|s, d, v| { s.yaw[d] = v.as_f32().to_radians().rem_euclid(std::f32::consts::TAU); }),
        "pitch_deg": FieldKind::Float { min: -85.0, max: 85.0 } =>
            get(|s, d| FieldValue::Float(s.pitch[d].to_degrees())),
            set(|s, d, v| { s.pitch[d] = v.as_f32().to_radians().clamp(MIN_PITCH, MAX_PITCH); }),
    }
);

crate::impl_erased_store!(UserInputStore, "UserInput", marker);
