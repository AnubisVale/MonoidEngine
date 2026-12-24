//! Broadphase world collider collection, overlap queries, and collide-and-slide.

use glam::{Quat, Vec3};

use super::colliders::{BoxCollider, CapsuleCollider, SphereCollider, DEFAULT_LAYER_MASK};
use super::gjk_epa::{collide_shapes, Aabb, ContactManifold, ConvexShape, EpaScratch};
use crate::ecs::{Entity, World};

// ------------------------------------------------------------------ Broadphase World Snapshot & Collide-and-Slide

#[derive(Clone, Copy, Debug)]
pub struct WorldColliderEntry {
    pub entity: Entity,
    pub aabb: Aabb,
    pub shape: ConvexShape,
    pub is_trigger: bool,
    pub layer_mask: u32,
}

#[derive(Default, Debug)]
pub struct PhysicsScratch {
    pub entries: Vec<WorldColliderEntry>,
    pub epa: EpaScratch,
}

impl PhysicsScratch {
    pub fn new() -> Self {
        Self {
            entries: Vec::with_capacity(64),
            epa: EpaScratch::new(),
        }
    }
}

/// Extract world-space (scale, rot, pos) for an entity: exact local transform for roots,
/// or decomposed `world_mat` for parented entities (e.g. Child Cube).
fn entity_world_trs(world: &World, e: Entity) -> Option<(Vec3, Quat, Vec3)> {
    let td = world.transforms().dense_of(e)?;
    let has_parent = world.parenting().parent_of(e).is_some();
    if has_parent {
        let (s, r, t) = world.transforms().world_mat[td].to_scale_rotation_translation();
        Some((s, r, t))
    } else {
        Some((
            Vec3::from(world.transforms().scale[td]),
            world.transforms().rot[td],
            Vec3::from(world.transforms().pos[td]),
        ))
    }
}

/// Gather all enabled colliders in the ECS world into `out` (clears `out` while keeping capacity).
pub fn collect_world_colliders(world: &World, out: &mut Vec<WorldColliderEntry>) {
    out.clear();

    for i in 0..world.box_colliders().len() {
        if !world.box_colliders().enabled[i] {
            continue;
        }
        let idx = world.box_colliders().dense_entities[i];
        let e = Entity { index: idx, generation: world.entities.generations[idx as usize] };
        let Some((scale, rot, pos)) = entity_world_trs(world, e) else { continue };
        let c = BoxCollider {
            center: world.box_colliders().center[i],
            half_extents: world.box_colliders().half_extents[i],
            is_trigger: world.box_colliders().is_trigger[i],
            enabled: true,
            layer_mask: world.box_colliders().layer_mask[i],
        };
        let shape = ConvexShape::from_box(&c, pos, rot, scale);
        out.push(WorldColliderEntry {
            entity: e,
            aabb: shape.world_aabb(),
            shape,
            is_trigger: c.is_trigger,
            layer_mask: c.layer_mask,
        });
    }

    for i in 0..world.sphere_colliders().len() {
        if !world.sphere_colliders().enabled[i] {
            continue;
        }
        let idx = world.sphere_colliders().dense_entities[i];
        let e = Entity { index: idx, generation: world.entities.generations[idx as usize] };
        let Some((scale, rot, pos)) = entity_world_trs(world, e) else { continue };
        let c = SphereCollider {
            center: world.sphere_colliders().center[i],
            radius: world.sphere_colliders().radius[i],
            is_trigger: world.sphere_colliders().is_trigger[i],
            enabled: true,
            layer_mask: world.sphere_colliders().layer_mask[i],
        };
        let shape = ConvexShape::from_sphere(&c, pos, rot, scale);
        out.push(WorldColliderEntry {
            entity: e,
            aabb: shape.world_aabb(),
            shape,
            is_trigger: c.is_trigger,
            layer_mask: c.layer_mask,
        });
    }

    for i in 0..world.capsule_colliders().len() {
        if !world.capsule_colliders().enabled[i] {
            continue;
        }
        let idx = world.capsule_colliders().dense_entities[i];
        let e = Entity { index: idx, generation: world.entities.generations[idx as usize] };
        let Some((scale, rot, pos)) = entity_world_trs(world, e) else { continue };
        let c = CapsuleCollider {
            center: world.capsule_colliders().center[i],
            radius: world.capsule_colliders().radius[i],
            half_height: world.capsule_colliders().half_height[i],
            is_trigger: world.capsule_colliders().is_trigger[i],
            enabled: true,
            layer_mask: world.capsule_colliders().layer_mask[i],
        };
        let shape = ConvexShape::from_capsule(&c, pos, rot, scale);
        out.push(WorldColliderEntry {
            entity: e,
            aabb: shape.world_aabb(),
            shape,
            is_trigger: c.is_trigger,
            layer_mask: c.layer_mask,
        });
    }
}

/// Build the mover's world-space convex shape at `pos`, checking Capsule -> Sphere -> Box
/// and falling back to a compact 0.30 m sphere if the entity has no collider attached.
pub fn entity_mover_shape(world: &World, e: Entity, pos: Vec3, rot: Quat, scale: Vec3) -> (ConvexShape, u32) {
    if let Some(c) = world.capsule_colliders().get(e) {
        return (ConvexShape::from_capsule(&c, pos, rot, scale), c.layer_mask);
    }
    if let Some(c) = world.sphere_colliders().get(e) {
        return (ConvexShape::from_sphere(&c, pos, rot, scale), c.layer_mask);
    }
    if let Some(c) = world.box_colliders().get(e) {
        return (ConvexShape::from_box(&c, pos, rot, scale), c.layer_mask);
    }
    (ConvexShape::Sphere { center: pos, radius: 0.30 }, DEFAULT_LAYER_MASK)
}

/// Query all colliders (including triggers if `include_triggers`) overlapping `shape`.
pub fn overlap_query(
    shape: &ConvexShape,
    ignore: Entity,
    layer_mask: u32,
    include_triggers: bool,
    entries: &[WorldColliderEntry],
    epa: &mut EpaScratch,
    out: &mut Vec<(Entity, ContactManifold)>,
) {
    out.clear();
    let aabb = shape.world_aabb();
    for entry in entries {
        if entry.entity == ignore {
            continue;
        }
        if !include_triggers && entry.is_trigger {
            continue;
        }
        if (entry.layer_mask & layer_mask) == 0 {
            continue;
        }
        if !aabb.overlaps(&entry.aabb) {
            continue;
        }
        if let Some(m) = collide_shapes(shape, &entry.shape, epa) {
            if m.depth > 1e-6 {
                out.push((entry.entity, m));
            }
        }
    }
}

fn deepest_solid_contact(
    shape: &ConvexShape,
    ignore: Entity,
    layer_mask: u32,
    entries: &[WorldColliderEntry],
    epa: &mut EpaScratch,
) -> Option<ContactManifold> {
    let aabb = shape.world_aabb();
    let mut deepest: Option<ContactManifold> = None;
    for entry in entries {
        if entry.is_trigger || entry.entity == ignore {
            continue;
        }
        if (entry.layer_mask & layer_mask) == 0 {
            continue;
        }
        if !aabb.overlaps(&entry.aabb) {
            continue;
        }
        if let Some(m) = collide_shapes(shape, &entry.shape, epa) {
            if m.depth > 1e-5 && deepest.is_none_or(|d| m.depth > d.depth) {
                deepest = Some(m);
            }
        }
    }
    deepest
}

#[derive(Clone, Copy, Debug)]
pub struct SlideResult {
    pub pos: Vec3,
    pub velocity: Vec3,
    pub grounded: bool,
    pub ground_normal: Vec3,
    pub hit_count: u32,
}

/// Substepped iterative collide-and-slide against all solid world colliders.
/// Prevents tunneling through thin slabs (such as the 0.12 m floor), supports slope-based
/// ground detection, and optional ledge step-up when grounded.
#[allow(clippy::too_many_arguments)]
pub fn move_and_slide(
    mover_entity: Entity,
    base_shape_at_start: ConvexShape,
    start_pos: Vec3,
    velocity: Vec3,
    dt: f32,
    up: Vec3,
    max_slope_deg: f32,
    step_height: f32,
    was_grounded: bool,
    layer_mask: u32,
    entries: &[WorldColliderEntry],
    epa: &mut EpaScratch,
) -> SlideResult {
    let cos_max_slope = max_slope_deg.clamp(0.0, 89.0).to_radians().cos();
    let mut pos = start_pos;
    let mut vel = velocity;
    let mut grounded = false;
    let mut ground_normal = up;
    let mut hit_count = 0u32;

    let total_disp = vel * dt;
    let max_step_dist = 0.08f32;
    let substeps = ((total_disp.length() / max_step_dist).ceil() as usize).clamp(1, 16);
    let sub_dt = dt / substeps as f32;

    for _ in 0..substeps {
        pos += vel * sub_dt;

        for _ in 0..4 {
            let cur_shape = base_shape_at_start.translated(pos - start_pos);
            let Some(contact) = deepest_solid_contact(&cur_shape, mover_entity, layer_mask, entries, epa) else {
                break;
            };
            hit_count += 1;

            // Optional step-up for low vertical ledges while grounded.
            let is_wall_like = contact.normal.dot(up) < cos_max_slope && contact.normal.dot(up).abs() < 0.35;
            if (was_grounded || grounded) && step_height > 1e-3 && is_wall_like {
                let lifted_pos = pos + up * step_height;
                let lifted_shape = base_shape_at_start.translated(lifted_pos - start_pos);
                if deepest_solid_contact(&lifted_shape, mover_entity, layer_mask, entries, epa).is_none() {
                    // Binary-search snap down onto the ledge within [0, step_height].
                    let mut lo = 0.0f32;
                    let mut hi = step_height;
                    let mut step_normal = up;
                    let mut landed = false;
                    for _ in 0..6 {
                        let mid = 0.5 * (lo + hi);
                        let test_pos = lifted_pos - up * mid;
                        let test_shape = base_shape_at_start.translated(test_pos - start_pos);
                        if let Some(m) = deepest_solid_contact(&test_shape, mover_entity, layer_mask, entries, epa) {
                            hi = mid;
                            step_normal = m.normal;
                            landed = true;
                        } else {
                            lo = mid;
                        }
                    }
                    if landed && step_normal.dot(up) >= cos_max_slope {
                        pos = lifted_pos - up * lo;
                        grounded = true;
                        ground_normal = step_normal;
                        continue;
                    }
                }
            }

            // Push out along MTV normal.
            pos += contact.normal * (contact.depth + 1e-4);

            if contact.normal.dot(up) >= cos_max_slope {
                grounded = true;
                ground_normal = contact.normal;
            }

            // Project velocity onto contact plane (slide smoothly).
            let vn = vel.dot(contact.normal);
            if vn < 0.0 {
                vel -= contact.normal * vn;
            }
        }
    }

    // Subtle ground probe so resting on a flat floor stays reliably grounded when velocity is ~0.
    if !grounded && vel.dot(up) <= 0.05 {
        let probe_shape = base_shape_at_start.translated((pos - start_pos) - up * 0.02);
        if let Some(contact) = deepest_solid_contact(&probe_shape, mover_entity, layer_mask, entries, epa) {
            if contact.normal.dot(up) >= cos_max_slope {
                grounded = true;
                ground_normal = contact.normal;
            }
        }
    }

    SlideResult { pos, velocity: vel, grounded, ground_normal, hit_count }
}


#[cfg(test)]
mod tests {
    use super::*;
    use crate::physics::*;
    use crate::ecs::{Transform, World};
    use crate::error::PhysicsError;
    use glam::Vec3A;

    #[test]
    fn collider_validation_and_aabb_overlap() {
        assert!(validate_box_collider(&BoxCollider::default()).is_ok());
        assert!(matches!(
            validate_box_collider(&BoxCollider { half_extents: [-1.0, 1.0, 1.0], ..Default::default() }),
            Err(PhysicsError::InvalidShape { shape: "Box", .. })
        ));
        assert_eq!(
            validate_box_collider(&BoxCollider { layer_mask: 0, ..Default::default() }),
            Err(PhysicsError::InvalidLayerMask)
        );
        assert!(validate_sphere_collider(&SphereCollider::default()).is_ok());
        assert!(matches!(
            validate_sphere_collider(&SphereCollider { radius: 0.0, ..Default::default() }),
            Err(PhysicsError::InvalidShape { shape: "Sphere", .. })
        ));
        assert!(validate_capsule_collider(&CapsuleCollider::default()).is_ok());
        assert!(matches!(
            validate_capsule_collider(&CapsuleCollider { radius: -0.1, ..Default::default() }),
            Err(PhysicsError::InvalidShape { shape: "Capsule", .. })
        ));

        let a = Aabb { min: Vec3::ZERO, max: Vec3::ONE };
        let b = Aabb { min: Vec3::splat(0.5), max: Vec3::splat(1.5) };
        let c = Aabb { min: Vec3::splat(2.0), max: Vec3::splat(3.0) };
        assert!(a.overlaps(&b));
        assert!(!a.overlaps(&c));
    }

    #[test]
    fn analytical_fast_paths_and_3d_gjk_epa_narrowphase() {
        let mut epa = EpaScratch::default();
        let s1 = ConvexShape::Sphere { center: Vec3::ZERO, radius: 1.0 };
        let s2 = ConvexShape::Sphere { center: Vec3::new(1.5, 0.0, 0.0), radius: 1.0 };
        let s3 = ConvexShape::Sphere { center: Vec3::new(5.0, 0.0, 0.0), radius: 1.0 };
        let m = collide_shapes(&s1, &s2, &mut epa).expect("overlapping spheres");
        assert!((m.depth - 0.5).abs() < 1e-3);
        assert!(collide_shapes(&s1, &s3, &mut epa).is_none());

        let cap = ConvexShape::Capsule { a: Vec3::new(0.0, -0.5, 0.0), b: Vec3::new(0.0, 0.5, 0.0), radius: 0.4 };
        let sp = ConvexShape::Sphere { center: Vec3::new(0.7, 0.0, 0.0), radius: 0.5 };
        let cs = collide_shapes(&cap, &sp, &mut epa).expect("capsule-sphere overlap");
        assert!(cs.depth > 0.15);

        let obb = ConvexShape::Obb {
            center: Vec3::ZERO,
            axes: [Vec3::X, Vec3::Y, Vec3::Z],
            half_extents: Vec3::ONE,
        };
        let sp_obb = ConvexShape::Sphere { center: Vec3::new(1.2, 0.0, 0.0), radius: 0.5 };
        let so = collide_shapes(&sp_obb, &obb, &mut epa).expect("sphere-obb overlap");
        assert!((so.depth - 0.3).abs() < 1e-3);

        let rot = Quat::from_euler(glam::EulerRot::YXZ, 0.6, 0.4, 0.2);
        let obb_rot = ConvexShape::Obb {
            center: Vec3::new(1.1, 0.2, 0.0),
            axes: [rot * Vec3::X, rot * Vec3::Y, rot * Vec3::Z],
            half_extents: Vec3::splat(0.8),
        };
        let gjk = gjk_epa(&obb, &obb_rot).expect("rotated obb-obb GJK/EPA");
        assert!(gjk.depth > 0.0);
        assert!((gjk.normal.length() - 1.0).abs() < 1e-3);

        let cap_obb = gjk_epa(&cap, &obb).expect("capsule-obb GJK/EPA");
        assert!(cap_obb.depth > 0.0);
    }

    #[test]
    fn world_overlap_query_and_move_and_slide_step_up() {
        let mut w = World::default();
        let floor = w.spawn();
        w.insert_transform(floor, Transform { pos: Vec3A::new(0.0, -0.5, 0.0), ..Default::default() });
        w.insert_box_collider(floor, BoxCollider { half_extents: [10.0, 0.5, 10.0], ..Default::default() });

        let step = w.spawn();
        w.insert_transform(step, Transform { pos: Vec3A::new(2.0, 0.1, 0.0), ..Default::default() });
        w.insert_box_collider(step, BoxCollider { half_extents: [1.0, 0.1, 2.0], ..Default::default() });

        let trig = w.spawn();
        w.insert_transform(trig, Transform { pos: Vec3A::new(0.0, 0.5, 0.0), ..Default::default() });
        w.insert_sphere_collider(trig, SphereCollider { radius: 0.5, is_trigger: true, ..Default::default() });

        let mover = w.spawn();
        w.insert_transform(mover, Transform { pos: Vec3A::new(0.0, 0.85, 0.0), ..Default::default() });
        w.insert_capsule_collider(mover, CapsuleCollider { center: [0.0, -0.5, 0.0], radius: 0.3, half_height: 0.35, ..Default::default() });

        let mut scratch = PhysicsScratch::default();
        collect_world_colliders(&w, &mut scratch.entries);
        assert_eq!(scratch.entries.len(), 4);

        let (shape, mask) = entity_mover_shape(&w, mover, Vec3::new(0.0, 0.85, 0.0), Quat::IDENTITY, Vec3::ONE);
        let mut hits = Vec::new();
        overlap_query(&shape, mover, mask, true, &scratch.entries, &mut scratch.epa, &mut hits);
        assert!(hits.iter().any(|&(e, _)| e == trig));

        let res = move_and_slide(
            mover,
            shape,
            Vec3::new(0.65, 1.0, 0.0),
            Vec3::new(4.0, -1.0, 0.0),
            0.25,
            Vec3::Y,
            45.0,
            0.35,
            true,
            mask,
            &scratch.entries,
            &mut scratch.epa,
        );
        assert!(res.grounded);
        assert!(res.pos.x > 1.0);
    }
}

