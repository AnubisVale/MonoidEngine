//! UserInput and CharacterController SoA stores and locomotion systems.

use glam::{EulerRot, Quat, Vec2, Vec3, Vec3A};

use super::super::entity::{sparse_lookup, sparse_set, Entity, NONE};
use super::super::reflect::{FieldKind, FieldValue};
use super::{SendPtr, TransformStore};
use crate::input_state::InputFrame;
use crate::scheduler::{BatchPool, BATCH_SIZE};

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
