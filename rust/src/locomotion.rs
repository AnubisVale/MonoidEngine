//! Parameterized LocomotionController ECS component & system complementing CharacterController.
//!
//! * `CharacterController` owns look orientation (yaw/pitch/sensitivity).
//! * `LocomotionController` owns movement dynamics across 4 modes:
//!   - `0 = Walk`: 3D gravity, ground/air accel & friction/drag, jumping (coyote time + jump buffer),
//!     slope-limited grounding, ledge step-up, and substepped collide-and-slide.
//!   - `1 = Flight`: damped 3D camera-aligned flight with solid collide-and-slide.
//!   - `2 = Noclip`: damped 3D camera-aligned flight with collision bypassed.
//!   - `3 = ZeroG`: Newtonian inertial 3D thrust & drift with solid collide-and-slide.

use crate::define_soa_store;
use crate::ecs::{Entity, FieldKind, FieldValue, World};
use crate::physics::{collect_world_colliders, entity_mover_shape, move_and_slide};
use glam::{Vec3, Vec3A};

#[repr(u8)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LocomotionMode {
    Walk = 0,
    Flight = 1,
    Noclip = 2,
    ZeroG = 3,
}

impl LocomotionMode {
    pub fn from_u8(v: u8) -> Self {
        match v {
            0 => Self::Walk,
            1 => Self::Flight,
            2 => Self::Noclip,
            3 => Self::ZeroG,
            _ => Self::Walk,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Walk => "Walk",
            Self::Flight => "Flight",
            Self::Noclip => "Noclip",
            Self::ZeroG => "ZeroG",
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct LocomotionController {
    /// 0 = Walk, 1 = Flight, 2 = Noclip, 3 = ZeroG
    pub mode: u8,
    pub gravity: [f32; 3],
    pub gravity_scale: f32,
    pub walk_speed: f32,
    pub sprint_multiplier: f32,
    pub ground_accel: f32,
    pub ground_friction: f32,
    pub air_accel: f32,
    pub air_drag: f32,
    pub jump_speed: f32,
    pub coyote_time: f32,
    pub jump_buffer_time: f32,
    pub max_slope_deg: f32,
    pub step_height: f32,
    pub fly_speed: f32,
    pub fly_accel: f32,
    pub fly_drag: f32,
    pub velocity: [f32; 3],
    pub grounded: bool,
    pub coyote_timer: f32,
    pub jump_buffer_timer: f32,
}

impl Default for LocomotionController {
    fn default() -> Self {
        Self {
            mode: LocomotionMode::Walk as u8,
            gravity: [0.0, -9.81, 0.0],
            gravity_scale: 1.0,
            walk_speed: 4.2,
            sprint_multiplier: 1.65,
            ground_accel: 36.0,
            ground_friction: 10.0,
            air_accel: 12.0,
            air_drag: 0.4,
            jump_speed: 5.2,
            coyote_time: 0.12,
            jump_buffer_time: 0.12,
            max_slope_deg: 48.0,
            step_height: 0.30,
            fly_speed: 5.0,
            fly_accel: 28.0,
            fly_drag: 6.0,
            velocity: [0.0; 3],
            grounded: false,
            coyote_timer: 0.0,
            jump_buffer_timer: 0.0,
        }
    }
}

pub const LOCOMOTION_MODES: &[&str] = &["Walk", "Fly", "NoClip", "ZeroG"];

define_soa_store!(LocomotionControllerStore, LocomotionController, {
    mode: u8,
    gravity: [f32; 3],
    gravity_scale: f32,
    walk_speed: f32,
    sprint_multiplier: f32,
    ground_accel: f32,
    ground_friction: f32,
    air_accel: f32,
    air_drag: f32,
    jump_speed: f32,
    coyote_time: f32,
    jump_buffer_time: f32,
    max_slope_deg: f32,
    step_height: f32,
    fly_speed: f32,
    fly_accel: f32,
    fly_drag: f32,
    velocity: [f32; 3],
    grounded: bool,
    coyote_timer: f32,
    jump_buffer_timer: f32,
}, reflect("Locomotion") {
    "mode": FieldKind::Enum(LOCOMOTION_MODES) => get(|s, d| FieldValue::Int(s.mode[d] as i32)), set(|s, d, v| { s.mode[d] = v.as_i32().clamp(0, 3) as u8; }),
    "grav_x": FieldKind::Float { min: -100.0, max: 100.0 } => get(|s, d| FieldValue::Float(s.gravity[d][0])), set(|s, d, v| { s.gravity[d][0] = v.as_f32().clamp(-100.0, 100.0); }),
    "grav_y": FieldKind::Float { min: -100.0, max: 100.0 } => get(|s, d| FieldValue::Float(s.gravity[d][1])), set(|s, d, v| { s.gravity[d][1] = v.as_f32().clamp(-100.0, 100.0); }),
    "grav_z": FieldKind::Float { min: -100.0, max: 100.0 } => get(|s, d| FieldValue::Float(s.gravity[d][2])), set(|s, d, v| { s.gravity[d][2] = v.as_f32().clamp(-100.0, 100.0); }),
    "grav_scale": FieldKind::Float { min: -10.0, max: 10.0 } => get(|s, d| FieldValue::Float(s.gravity_scale[d])), set(|s, d, v| { s.gravity_scale[d] = v.as_f32().clamp(-10.0, 10.0); }),
    "walk_spd": FieldKind::Float { min: 0.0, max: 50.0 } => get(|s, d| FieldValue::Float(s.walk_speed[d])), set(|s, d, v| { s.walk_speed[d] = v.as_f32().clamp(0.0, 50.0); }),
    "sprint_mul": FieldKind::Float { min: 0.1, max: 10.0 } => get(|s, d| FieldValue::Float(s.sprint_multiplier[d])), set(|s, d, v| { s.sprint_multiplier[d] = v.as_f32().clamp(0.1, 10.0); }),
    "gnd_accel": FieldKind::Float { min: 0.0, max: 200.0 } => get(|s, d| FieldValue::Float(s.ground_accel[d])), set(|s, d, v| { s.ground_accel[d] = v.as_f32().clamp(0.0, 200.0); }),
    "gnd_fric": FieldKind::Float { min: 0.0, max: 100.0 } => get(|s, d| FieldValue::Float(s.ground_friction[d])), set(|s, d, v| { s.ground_friction[d] = v.as_f32().clamp(0.0, 100.0); }),
    "air_accel": FieldKind::Float { min: 0.0, max: 200.0 } => get(|s, d| FieldValue::Float(s.air_accel[d])), set(|s, d, v| { s.air_accel[d] = v.as_f32().clamp(0.0, 200.0); }),
    "air_drag": FieldKind::Float { min: 0.0, max: 50.0 } => get(|s, d| FieldValue::Float(s.air_drag[d])), set(|s, d, v| { s.air_drag[d] = v.as_f32().clamp(0.0, 50.0); }),
    "jump_spd": FieldKind::Float { min: 0.0, max: 50.0 } => get(|s, d| FieldValue::Float(s.jump_speed[d])), set(|s, d, v| { s.jump_speed[d] = v.as_f32().clamp(0.0, 50.0); }),
    "coyote_s": FieldKind::Float { min: 0.0, max: 2.0 } => get(|s, d| FieldValue::Float(s.coyote_time[d])), set(|s, d, v| { s.coyote_time[d] = v.as_f32().clamp(0.0, 2.0); }),
    "jbuf_s": FieldKind::Float { min: 0.0, max: 2.0 } => get(|s, d| FieldValue::Float(s.jump_buffer_time[d])), set(|s, d, v| { s.jump_buffer_time[d] = v.as_f32().clamp(0.0, 2.0); }),
    "slope_deg": FieldKind::Float { min: 0.0, max: 89.0 } => get(|s, d| FieldValue::Float(s.max_slope_deg[d])), set(|s, d, v| { s.max_slope_deg[d] = v.as_f32().clamp(0.0, 89.0); }),
    "step_h": FieldKind::Float { min: 0.0, max: 2.0 } => get(|s, d| FieldValue::Float(s.step_height[d])), set(|s, d, v| { s.step_height[d] = v.as_f32().clamp(0.0, 2.0); }),
    "fly_spd": FieldKind::Float { min: 0.0, max: 100.0 } => get(|s, d| FieldValue::Float(s.fly_speed[d])), set(|s, d, v| { s.fly_speed[d] = v.as_f32().clamp(0.0, 100.0); }),
    "fly_accel": FieldKind::Float { min: 0.0, max: 200.0 } => get(|s, d| FieldValue::Float(s.fly_accel[d])), set(|s, d, v| { s.fly_accel[d] = v.as_f32().clamp(0.0, 200.0); }),
    "fly_drag": FieldKind::Float { min: 0.0, max: 50.0 } => get(|s, d| FieldValue::Float(s.fly_drag[d])), set(|s, d, v| { s.fly_drag[d] = v.as_f32().clamp(0.0, 50.0); }),
    "vel_x": FieldKind::Float { min: -200.0, max: 200.0 } => get(|s, d| FieldValue::Float(s.velocity[d][0])), set(|s, d, v| { s.velocity[d][0] = v.as_f32().clamp(-200.0, 200.0); }),
    "vel_y": FieldKind::Float { min: -200.0, max: 200.0 } => get(|s, d| FieldValue::Float(s.velocity[d][1])), set(|s, d, v| { s.velocity[d][1] = v.as_f32().clamp(-200.0, 200.0); }),
    "vel_z": FieldKind::Float { min: -200.0, max: 200.0 } => get(|s, d| FieldValue::Float(s.velocity[d][2])), set(|s, d, v| { s.velocity[d][2] = v.as_f32().clamp(-200.0, 200.0); }),
    "grounded": readonly(FieldKind::Bool) => get(|s, d| FieldValue::Int(i32::from(s.grounded[d]))),
});

#[inline]
fn move_toward_vec3(cur: Vec3, target: Vec3, max_delta: f32) -> Vec3 {
    let diff = target - cur;
    let len_sq = diff.length_squared();
    if len_sq <= max_delta * max_delta || len_sq < 1e-12 {
        target
    } else {
        cur + diff * (max_delta / len_sq.sqrt())
    }
}

/// Advance all entities with a `LocomotionController` component:
/// applies mode dynamics, gravity, jumping, and broadphase+GJK/EPA collide-and-slide.
pub fn locomotion_system(dt: f32, world: &mut World) {
    let n = world.locomotions().len();
    if n == 0 {
        return;
    }
    let dt = dt.clamp(0.0, 0.05);

    // Gather all enabled world colliders into reusable scratch (zero steady-state allocs).
    let mut entries = std::mem::take(&mut world.physics_scratch.entries);
    let mut epa = std::mem::take(&mut world.physics_scratch.epa);
    collect_world_colliders(world, &mut entries);

    for i in 0..n {
        let idx = world.locomotions().dense_entities[i];
        let e = Entity {
            index: idx,
            generation: world.entities.generations[idx as usize],
        };
        let Some(td) = world.transforms().dense_of(e) else {
            continue;
        };

        let (mut axes, jump_pressed, sprint, vertical, cycle_mode) =
            if let Some(id) = world.inputs().dense_of(e) {
                let jp = world.inputs().jump[id];
                let cm = world.inputs().cycle_mode[id];
                world.inputs_mut().jump[id] = false;
                world.inputs_mut().cycle_mode[id] = false;
                (
                    world.inputs().move_axes[id],
                    jp,
                    world.inputs().sprint[id],
                    world.inputs().vertical[id],
                    cm,
                )
            } else {
                (glam::Vec2::ZERO, false, false, 0.0, false)
            };

        if cycle_mode {
            let next_mode = (world.locomotions().mode[i] + 1) % 4;
            world.locomotions_mut().mode[i] = next_mode;
            if next_mode != LocomotionMode::Walk as u8 {
                world.locomotions_mut().grounded[i] = false;
                world.locomotions_mut().coyote_timer[i] = 0.0;
                world.locomotions_mut().jump_buffer_timer[i] = 0.0;
            }
        }

        if dt <= 0.0 {
            continue;
        }

        if axes.length_squared() > 1.0 {
            axes = axes.normalize();
        }

        let pos = Vec3::from(world.transforms().pos[td]);
        let rot = world.transforms().rot[td];
        let scale = Vec3::from(world.transforms().scale[td]);

        let mode = LocomotionMode::from_u8(world.locomotions().mode[i]);
        let gravity = Vec3::from(world.locomotions().gravity[i]);
        let gravity_scale = world.locomotions().gravity_scale[i];
        let up = (-gravity).normalize_or(Vec3::Y);
        let sprint_mul = if sprint {
            world.locomotions().sprint_multiplier[i].max(0.1)
        } else {
            1.0
        };

        let look_fwd = rot * Vec3::NEG_Z;
        let look_right = rot * Vec3::X;
        // Keep the physics collision capsule aligned with world `up` so camera look pitch
        // never tilts the capsule or swings its feet horizontally off ledges/cubes.
        let body_rot = glam::Quat::from_rotation_arc(Vec3::Y, up);
        let mut vel = Vec3::from(world.locomotions().velocity[i]);
        let was_grounded = world.locomotions().grounded[i];

        match mode {
            LocomotionMode::Walk => {
                // Project camera basis onto horizontal plane orthogonal to `up`.
                let mut horiz_fwd = look_fwd - up * look_fwd.dot(up);
                if horiz_fwd.length_squared() < 1e-6 {
                    horiz_fwd = (rot * Vec3::Y) - up * (rot * Vec3::Y).dot(up);
                }
                horiz_fwd = horiz_fwd.normalize_or(Vec3::NEG_Z);
                let horiz_right = (look_right - up * look_right.dot(up)).normalize_or(Vec3::X);

                // Coyote time & jump buffer timers.
                if was_grounded {
                    {
                        let ct = world.locomotions().coyote_time[i].max(0.0);
                        world.locomotions_mut().coyote_timer[i] = ct;
                    }
                } else {
                    {
                        let ct = (world.locomotions().coyote_timer[i] - dt).max(0.0);
                        world.locomotions_mut().coyote_timer[i] = ct;
                    }
                }
                if jump_pressed {
                    {
                        let jb = world.locomotions().jump_buffer_time[i].max(0.0);
                        world.locomotions_mut().jump_buffer_timer[i] = jb;
                    }
                } else {
                    {
                        let jb = (world.locomotions().jump_buffer_timer[i] - dt).max(0.0);
                        world.locomotions_mut().jump_buffer_timer[i] = jb;
                    }
                }

                let v_up_scalar = vel.dot(up);
                let mut v_up = up * v_up_scalar;
                let mut v_horiz = vel - v_up;

                let wish_dir = horiz_fwd * axes.y + horiz_right * axes.x;
                let target_speed = world.locomotions().walk_speed[i].max(0.0) * sprint_mul;
                let wish_vel = wish_dir * target_speed;

                if was_grounded {
                    if wish_dir.length_squared() > 1e-4 {
                        let accel = world.locomotions().ground_accel[i].max(0.0);
                        v_horiz = move_toward_vec3(v_horiz, wish_vel, accel * dt);
                    } else {
                        let friction = world.locomotions().ground_friction[i].max(0.0);
                        v_horiz *= (-friction * dt).exp();
                        if v_horiz.length_squared() < 1e-6 {
                            v_horiz = Vec3::ZERO;
                        }
                    }
                } else {
                    let drag = world.locomotions().air_drag[i].max(0.0);
                    v_horiz *= (-drag * dt).exp();
                    if wish_dir.length_squared() > 1e-4 {
                        let air_accel = world.locomotions().air_accel[i].max(0.0);
                        v_horiz = move_toward_vec3(v_horiz, wish_vel, air_accel * dt);
                    }
                }

                // Gravity integration.
                v_up += gravity * gravity_scale * dt;
                vel = v_horiz + v_up;

                // Execute jump if buffered and within coyote window.
                let mut just_jumped = false;
                if world.locomotions().jump_buffer_timer[i] > 0.0
                    && world.locomotions().coyote_timer[i] > 0.0
                {
                    let jump_speed = world.locomotions().jump_speed[i].max(0.0);
                    vel = (vel - up * vel.dot(up)) + up * jump_speed;
                    world.locomotions_mut().coyote_timer[i] = 0.0;
                    world.locomotions_mut().jump_buffer_timer[i] = 0.0;
                    just_jumped = true;
                }

                let (mover_shape, layer_mask) = entity_mover_shape(world, e, pos, body_rot, scale);
                let slide = move_and_slide(
                    e,
                    mover_shape,
                    pos,
                    vel,
                    dt,
                    up,
                    world.locomotions().max_slope_deg[i],
                    if just_jumped {
                        0.0
                    } else {
                        world.locomotions().step_height[i]
                    },
                    was_grounded && !just_jumped,
                    layer_mask,
                    &entries,
                    &mut epa,
                );

                world.transforms_mut().pos[td] = Vec3A::from(slide.pos);
                world.locomotions_mut().velocity[i] = slide.velocity.to_array();
                world.locomotions_mut().grounded[i] = slide.grounded && !just_jumped;
                if let Some(cd) = world.controllers().dense_of(e) {
                    world.controllers_mut().velocity[cd] = Vec3A::from(slide.velocity);
                }
            }

            LocomotionMode::Flight => {
                let vert = (vertical + if jump_pressed { 1.0 } else { 0.0 }).clamp(-1.0, 1.0);
                let mut wish = look_fwd * axes.y + look_right * axes.x + up * vert;
                if wish.length_squared() > 1.0 {
                    wish = wish.normalize();
                }
                let target_speed = world.locomotions().fly_speed[i].max(0.0) * sprint_mul;
                if wish.length_squared() > 1e-4 {
                    let accel = world.locomotions().fly_accel[i].max(0.0);
                    vel = move_toward_vec3(vel, wish * target_speed, accel * dt);
                } else {
                    let drag = world.locomotions().fly_drag[i].max(0.0);
                    vel *= (-drag * dt).exp();
                    if vel.length_squared() < 1e-6 {
                        vel = Vec3::ZERO;
                    }
                }

                let (mover_shape, layer_mask) = entity_mover_shape(world, e, pos, body_rot, scale);
                let slide = move_and_slide(
                    e,
                    mover_shape,
                    pos,
                    vel,
                    dt,
                    up,
                    world.locomotions().max_slope_deg[i],
                    0.0,
                    false,
                    layer_mask,
                    &entries,
                    &mut epa,
                );

                world.transforms_mut().pos[td] = Vec3A::from(slide.pos);
                world.locomotions_mut().velocity[i] = slide.velocity.to_array();
                world.locomotions_mut().grounded[i] = false;
                if let Some(cd) = world.controllers().dense_of(e) {
                    world.controllers_mut().velocity[cd] = Vec3A::from(slide.velocity);
                }
            }

            LocomotionMode::Noclip => {
                let vert = (vertical + if jump_pressed { 1.0 } else { 0.0 }).clamp(-1.0, 1.0);
                let mut wish = look_fwd * axes.y + look_right * axes.x + up * vert;
                if wish.length_squared() > 1.0 {
                    wish = wish.normalize();
                }
                let target_speed = world.locomotions().fly_speed[i].max(0.0) * sprint_mul;
                if wish.length_squared() > 1e-4 {
                    let accel = world.locomotions().fly_accel[i].max(0.0);
                    vel = move_toward_vec3(vel, wish * target_speed, accel * dt);
                } else {
                    let drag = world.locomotions().fly_drag[i].max(0.0);
                    vel *= (-drag * dt).exp();
                    if vel.length_squared() < 1e-6 {
                        vel = Vec3::ZERO;
                    }
                }

                world.transforms_mut().pos[td] = Vec3A::from(pos + vel * dt);
                world.locomotions_mut().velocity[i] = vel.to_array();
                world.locomotions_mut().grounded[i] = false;
                if let Some(cd) = world.controllers().dense_of(e) {
                    world.controllers_mut().velocity[cd] = Vec3A::from(vel);
                }
            }

            LocomotionMode::ZeroG => {
                let vert = (vertical + if jump_pressed { 1.0 } else { 0.0 }).clamp(-1.0, 1.0);
                let mut wish = look_fwd * axes.y + look_right * axes.x + up * vert;
                if wish.length_squared() > 1.0 {
                    wish = wish.normalize();
                }
                let thrust = world.locomotions().air_accel[i].max(0.0);
                let drag = world.locomotions().air_drag[i].max(0.0);
                vel += wish * thrust * dt;
                vel *= (-drag * dt).exp();
                let max_spd = world.locomotions().fly_speed[i].max(0.0) * sprint_mul;
                if max_spd > 0.0 && vel.length_squared() > max_spd * max_spd {
                    vel = vel.normalize() * max_spd;
                }

                let (mover_shape, layer_mask) = entity_mover_shape(world, e, pos, body_rot, scale);
                let slide = move_and_slide(
                    e,
                    mover_shape,
                    pos,
                    vel,
                    dt,
                    up,
                    world.locomotions().max_slope_deg[i],
                    0.0,
                    false,
                    layer_mask,
                    &entries,
                    &mut epa,
                );

                world.transforms_mut().pos[td] = Vec3A::from(slide.pos);
                world.locomotions_mut().velocity[i] = slide.velocity.to_array();
                world.locomotions_mut().grounded[i] = false;
                if let Some(cd) = world.controllers().dense_of(e) {
                    world.controllers_mut().velocity[cd] = Vec3A::from(slide.velocity);
                }
            }
        }
    }

    world.physics_scratch.entries = entries;
    world.physics_scratch.epa = epa;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ecs::{CharacterController, Transform, World};
    use crate::physics::{BoxCollider, CapsuleCollider};
    use crate::scheduler::{BatchPool, Scheduler, TickContext};
    use glam::Vec3A;

    fn world_with_floor_and_player() -> World {
        let mut w = World::default();
        let floor = w.spawn();
        w.insert_transform(
            floor,
            Transform {
                pos: Vec3A::new(0.0, -0.5, 0.0),
                ..Default::default()
            },
        );
        w.insert_box_collider(
            floor,
            BoxCollider {
                half_extents: [10.0, 0.5, 10.0],
                ..Default::default()
            },
        );

        let player = w.spawn();
        w.insert_transform(
            player,
            Transform {
                pos: Vec3A::new(0.0, 1.05, 0.0),
                ..Default::default()
            },
        );
        w.insert_user_input(player);
        w.insert_controller(player, CharacterController::default());
        w.insert_locomotion(player, LocomotionController::default());
        w.insert_capsule_collider(
            player,
            CapsuleCollider {
                center: [0.0, -0.55, 0.0],
                radius: 0.3,
                half_height: 0.45,
                ..Default::default()
            },
        );
        w.player = player;
        w
    }

    #[test]
    fn locomotion_modes_walk_jump_flight_noclip_zerog() {
        assert_eq!(LocomotionMode::from_u8(0).name(), "Walk");
        assert_eq!(LocomotionMode::from_u8(1).name(), "Flight");
        assert_eq!(LocomotionMode::from_u8(2).name(), "Noclip");
        assert_eq!(LocomotionMode::from_u8(3).name(), "ZeroG");
        assert_eq!(LocomotionMode::from_u8(99), LocomotionMode::Walk);

        let mut w = world_with_floor_and_player();
        let mut pool = BatchPool::new();
        let sched = Scheduler::engine_default();
        let mut ctx = TickContext::new(pool.num_workers());
        for _ in 0..30 {
            w.tick(1.0 / 60.0, &pool, &sched, &mut ctx);
        }
        let loco = w.locomotions().get(w.player).unwrap();
        assert!(loco.grounded, "player should settle grounded on floor");

        let d = w.inputs().dense_of(w.player).unwrap();
        w.inputs_mut().move_axes[d] = glam::Vec2::new(0.0, 1.0);
        w.inputs_mut().sprint[d] = true;
        w.inputs_mut().jump[d] = true;
        w.tick(1.0 / 60.0, &pool, &sched, &mut ctx);
        w.inputs_mut().jump[d] = false;
        let after_jump = w.locomotions().get(w.player).unwrap();
        assert!(after_jump.velocity[1] > 3.0);

        for expected_mode in [1u8, 2u8, 3u8, 0u8] {
            w.inputs_mut().cycle_mode[d] = true;
            w.inputs_mut().vertical[d] = 1.0;
            w.tick(1.0 / 60.0, &pool, &sched, &mut ctx);
            w.inputs_mut().cycle_mode[d] = false;
            assert_eq!(w.locomotions().get(w.player).unwrap().mode, expected_mode);
        }
        pool.shutdown();
    }
}
