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
/// cached `world_mat` for parented entities once clean, or exact composed ancestor chain when dirty.
fn entity_world_trs(world: &World, e: Entity) -> Option<(Vec3, Quat, Vec3)> {
    let td = world.transforms().dense_of(e)?;
    if world.parenting().parent_of(e).is_none() {
        return Some((
            Vec3::from(world.transforms().scale[td]),
            world.transforms().rot[td],
            Vec3::from(world.transforms().pos[td]),
        ));
    }
    if !world.parenting().dirty {
        return Some(world.transforms().world_mat[td].to_scale_rotation_translation());
    }
    let mut mat = glam::Mat4::from_scale_rotation_translation(
        Vec3::from(world.transforms().scale[td]),
        world.transforms().rot[td],
        Vec3::from(world.transforms().pos[td]),
    );
    let mut cur = world.parenting().parent_of(e);
    let mut guard = 0u32;
    while let Some(p) = cur {
        if let Some(ptd) = world.transforms().dense_of(p) {
            let pmat = glam::Mat4::from_scale_rotation_translation(
                Vec3::from(world.transforms().scale[ptd]),
                world.transforms().rot[ptd],
                Vec3::from(world.transforms().pos[ptd]),
            );
            mat = pmat * mat;
        }
        cur = world.parenting().parent_of(p);
        guard += 1;
        if guard > 64 {
            break;
        }
    }
    Some(mat.to_scale_rotation_translation())
}

/// Gather all enabled colliders in the ECS world into `out` (clears `out` while keeping capacity).
pub fn collect_world_colliders(world: &World, out: &mut Vec<WorldColliderEntry>) {
    out.clear();

    for i in 0..world.box_colliders().len() {
        if !world.box_colliders().enabled[i] {
            continue;
        }
        let idx = world.box_colliders().dense_entities[i];
        let e = Entity {
            index: idx,
            generation: world.entities.generations[idx as usize],
        };
        let Some((scale, rot, pos)) = entity_world_trs(world, e) else {
            continue;
        };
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
        let e = Entity {
            index: idx,
            generation: world.entities.generations[idx as usize],
        };
        let Some((scale, rot, pos)) = entity_world_trs(world, e) else {
            continue;
        };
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
        let e = Entity {
            index: idx,
            generation: world.entities.generations[idx as usize],
        };
        let Some((scale, rot, pos)) = entity_world_trs(world, e) else {
            continue;
        };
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
pub fn entity_mover_shape(
    world: &World,
    e: Entity,
    pos: Vec3,
    rot: Quat,
    scale: Vec3,
) -> (ConvexShape, u32) {
    if let Some(c) = world.capsule_colliders().get(e) {
        return (ConvexShape::from_capsule(&c, pos, rot, scale), c.layer_mask);
    }
    if let Some(c) = world.sphere_colliders().get(e) {
        return (ConvexShape::from_sphere(&c, pos, rot, scale), c.layer_mask);
    }
    if let Some(c) = world.box_colliders().get(e) {
        return (ConvexShape::from_box(&c, pos, rot, scale), c.layer_mask);
    }
    (
        ConvexShape::Sphere {
            center: pos,
            radius: 0.30,
        },
        DEFAULT_LAYER_MASK,
    )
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

        // Track up to 3 distinct contact planes per substep for Quake PM_SlideMove crease/corner clipping.
        let mut planes = [Vec3::ZERO; 3];
        let mut plane_count = 0usize;

        for _ in 0..4 {
            let cur_shape = base_shape_at_start.translated(pos - start_pos);
            let Some(contact) =
                deepest_solid_contact(&cur_shape, mover_entity, layer_mask, entries, epa)
            else {
                break;
            };
            hit_count += 1;

            let n_dot_up = contact.normal.dot(up);

            // Optional step-up for low vertical ledges while grounded.
            let is_wall_like = n_dot_up < cos_max_slope && n_dot_up.abs() < 0.35;
            if (was_grounded || grounded) && step_height > 1e-3 && is_wall_like {
                let lifted_pos = pos + up * step_height;
                let lifted_shape = base_shape_at_start.translated(lifted_pos - start_pos);
                if deepest_solid_contact(&lifted_shape, mover_entity, layer_mask, entries, epa)
                    .is_none()
                {
                    // Binary-search snap down onto the ledge within [0, step_height].
                    let mut lo = 0.0f32;
                    let mut hi = step_height;
                    let mut step_normal = up;
                    let mut landed = false;
                    for _ in 0..6 {
                        let mid = 0.5 * (lo + hi);
                        let test_pos = lifted_pos - up * mid;
                        let test_shape = base_shape_at_start.translated(test_pos - start_pos);
                        if let Some(m) = deepest_solid_contact(
                            &test_shape,
                            mover_entity,
                            layer_mask,
                            entries,
                            epa,
                        ) {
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
                        if vel.dot(up) < 0.0 {
                            vel -= up * vel.dot(up);
                        }
                        continue;
                    }
                }
            }

            let is_walkable = n_dot_up >= cos_max_slope;
            let vel_up_scalar = vel.dot(up);
            let vel_horiz = vel - up * vel_up_scalar;

            if is_walkable {
                grounded = true;
                ground_normal = contact.normal;

                // Stop-on-slope (Godot CharacterBody3D / Jolt CharacterVirtual):
                // When standing still horizontally on a walkable surface or cube top edge,
                // resolve gravity penetration purely vertically along `up` and cancel downward
                // velocity without projecting gravity into sideways sliding velocity.
                if vel_horiz.length_squared() < 1e-4 {
                    let push_up =
                        (contact.depth / n_dot_up.max(0.25)).min(contact.depth * 2.5) + 1e-4;
                    pos += up * push_up;
                    if vel_up_scalar < 0.0 {
                        vel -= up * vel_up_scalar;
                    }
                    continue;
                }
            }

            // General depenetration along MTV normal.
            pos += contact.normal * (contact.depth + 1e-4);

            // Multi-plane velocity clipping (Quake PM_SlideMove: plane -> crease -> corner stop).
            let duplicate_plane = (0..plane_count).any(|pi| planes[pi].dot(contact.normal) > 0.99);
            if !duplicate_plane && plane_count < 3 {
                planes[plane_count] = contact.normal;
                plane_count += 1;
            }

            if plane_count == 1 {
                let vn = vel.dot(planes[0]);
                if vn < 0.0 {
                    vel -= planes[0] * vn;
                }
            } else if plane_count == 2 {
                let crease = planes[0].cross(planes[1]);
                let crease_len_sq = crease.length_squared();
                if crease_len_sq > 1e-8 {
                    let crease_dir = crease / crease_len_sq.sqrt();
                    vel = crease_dir * vel.dot(crease_dir);
                } else {
                    vel = Vec3::ZERO;
                }
            } else {
                vel = Vec3::ZERO;
            }
        }
    }

    // Ground probe / gentle floor snap so resting on flat floors and cube tops stays reliably grounded.
    if !grounded && vel.dot(up) <= 0.05 {
        let probe_dist = if was_grounded { 0.04 } else { 0.02 };
        let probe_shape = base_shape_at_start.translated((pos - start_pos) - up * probe_dist);
        if let Some(contact) =
            deepest_solid_contact(&probe_shape, mover_entity, layer_mask, entries, epa)
        {
            if contact.normal.dot(up) >= cos_max_slope {
                if was_grounded && contact.depth < probe_dist {
                    let gap = (probe_dist - contact.depth).max(0.0);
                    pos -= up * gap;
                }
                grounded = true;
                ground_normal = contact.normal;
                if vel.dot(up) < 0.0 {
                    vel -= up * vel.dot(up);
                }
            }
        }
    }

    SlideResult {
        pos,
        velocity: vel,
        grounded,
        ground_normal,
        hit_count,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ecs::{Transform, World};
    use crate::error::PhysicsError;
    use crate::physics::*;
    use glam::Vec3A;

    #[test]
    fn collider_validation_and_aabb_overlap() {
        assert!(validate_box_collider(&BoxCollider::default()).is_ok());
        assert!(matches!(
            validate_box_collider(&BoxCollider {
                half_extents: [-1.0, 1.0, 1.0],
                ..Default::default()
            }),
            Err(PhysicsError::InvalidShape { shape: "Box", .. })
        ));
        assert_eq!(
            validate_box_collider(&BoxCollider {
                layer_mask: 0,
                ..Default::default()
            }),
            Err(PhysicsError::InvalidLayerMask)
        );
        assert!(validate_sphere_collider(&SphereCollider::default()).is_ok());
        assert!(matches!(
            validate_sphere_collider(&SphereCollider {
                radius: 0.0,
                ..Default::default()
            }),
            Err(PhysicsError::InvalidShape {
                shape: "Sphere",
                ..
            })
        ));
        assert!(validate_capsule_collider(&CapsuleCollider::default()).is_ok());
        assert!(matches!(
            validate_capsule_collider(&CapsuleCollider {
                radius: -0.1,
                ..Default::default()
            }),
            Err(PhysicsError::InvalidShape {
                shape: "Capsule",
                ..
            })
        ));

        let a = Aabb {
            min: Vec3::ZERO,
            max: Vec3::ONE,
        };
        let b = Aabb {
            min: Vec3::splat(0.5),
            max: Vec3::splat(1.5),
        };
        let c = Aabb {
            min: Vec3::splat(2.0),
            max: Vec3::splat(3.0),
        };
        assert!(a.overlaps(&b));
        assert!(!a.overlaps(&c));
    }

    #[test]
    fn analytical_fast_paths_and_3d_gjk_epa_narrowphase() {
        let mut epa = EpaScratch::default();
        let s1 = ConvexShape::Sphere {
            center: Vec3::ZERO,
            radius: 1.0,
        };
        let s2 = ConvexShape::Sphere {
            center: Vec3::new(1.5, 0.0, 0.0),
            radius: 1.0,
        };
        let s3 = ConvexShape::Sphere {
            center: Vec3::new(5.0, 0.0, 0.0),
            radius: 1.0,
        };
        let m = collide_shapes(&s1, &s2, &mut epa).expect("overlapping spheres");
        assert!((m.depth - 0.5).abs() < 1e-3);
        assert!(collide_shapes(&s1, &s3, &mut epa).is_none());

        let cap = ConvexShape::Capsule {
            a: Vec3::new(0.0, -0.5, 0.0),
            b: Vec3::new(0.0, 0.5, 0.0),
            radius: 0.4,
        };
        let sp = ConvexShape::Sphere {
            center: Vec3::new(0.7, 0.0, 0.0),
            radius: 0.5,
        };
        let cs = collide_shapes(&cap, &sp, &mut epa).expect("capsule-sphere overlap");
        assert!(cs.depth > 0.15);

        let obb = ConvexShape::Obb {
            center: Vec3::ZERO,
            axes: [Vec3::X, Vec3::Y, Vec3::Z],
            half_extents: Vec3::ONE,
        };
        let sp_obb = ConvexShape::Sphere {
            center: Vec3::new(1.2, 0.0, 0.0),
            radius: 0.5,
        };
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

        let step = w.spawn();
        w.insert_transform(
            step,
            Transform {
                pos: Vec3A::new(2.0, 0.1, 0.0),
                ..Default::default()
            },
        );
        w.insert_box_collider(
            step,
            BoxCollider {
                half_extents: [1.0, 0.1, 2.0],
                ..Default::default()
            },
        );

        let trig = w.spawn();
        w.insert_transform(
            trig,
            Transform {
                pos: Vec3A::new(0.0, 0.5, 0.0),
                ..Default::default()
            },
        );
        w.insert_sphere_collider(
            trig,
            SphereCollider {
                radius: 0.5,
                is_trigger: true,
                ..Default::default()
            },
        );

        let mover = w.spawn();
        w.insert_transform(
            mover,
            Transform {
                pos: Vec3A::new(0.0, 0.85, 0.0),
                ..Default::default()
            },
        );
        w.insert_capsule_collider(
            mover,
            CapsuleCollider {
                center: [0.0, -0.5, 0.0],
                radius: 0.3,
                half_height: 0.35,
                ..Default::default()
            },
        );

        let mut scratch = PhysicsScratch::default();
        collect_world_colliders(&w, &mut scratch.entries);
        assert_eq!(scratch.entries.len(), 4);

        let (shape, mask) = entity_mover_shape(
            &w,
            mover,
            Vec3::new(0.0, 0.85, 0.0),
            Quat::IDENTITY,
            Vec3::ONE,
        );
        let mut hits = Vec::new();
        overlap_query(
            &shape,
            mover,
            mask,
            true,
            &scratch.entries,
            &mut scratch.epa,
            &mut hits,
        );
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

    #[test]
    fn analytical_capsule_obb_face_edge_corner_rotated_and_interior() {
        let mut epa = EpaScratch::new();
        let obb = ConvexShape::Obb {
            center: Vec3::ZERO,
            axes: [Vec3::X, Vec3::Y, Vec3::Z],
            half_extents: Vec3::ONE,
        };

        // 1. Vertical capsule touching top face: exact +Y normal, exact depth = 0.05.
        let cap_top = ConvexShape::Capsule {
            a: Vec3::new(0.2, 1.25, -0.3),
            b: Vec3::new(0.2, 2.15, -0.3),
            radius: 0.30,
        };
        let m_top = collide_shapes(&cap_top, &obb, &mut epa).expect("top face hit");
        assert!(
            (m_top.normal - Vec3::Y).length() < 1e-4,
            "normal={:?}",
            m_top.normal
        );
        assert!((m_top.depth - 0.05).abs() < 1e-4, "depth={}", m_top.depth);

        // 2. Capsule touching top +X edge (overhanging by 0.15 m, bottom sphere center at y = 1.20):
        // Distance to edge (1.0, 1.0, 0.0) = sqrt(0.15^2 + 0.20^2) = 0.25, depth = 0.30 - 0.25 = 0.05.
        let cap_edge = ConvexShape::Capsule {
            a: Vec3::new(1.15, 1.20, 0.0),
            b: Vec3::new(1.15, 2.10, 0.0),
            radius: 0.30,
        };
        let m_edge = collide_shapes(&cap_edge, &obb, &mut epa).expect("top edge hit");
        let exp_n = Vec3::new(0.15, 0.20, 0.0).normalize();
        assert!(
            (m_edge.normal - exp_n).length() < 1e-4,
            "edge normal={:?} exp={:?}",
            m_edge.normal,
            exp_n
        );
        assert!(
            (m_edge.depth - 0.05).abs() < 1e-4,
            "edge depth={}",
            m_edge.depth
        );

        // 3. Capsule touching corner (1, 1, 1):
        let cap_corner = ConvexShape::Capsule {
            a: Vec3::new(1.1, 1.1, 1.1),
            b: Vec3::new(1.1, 2.0, 1.1),
            radius: 0.30,
        };
        let m_corner = collide_shapes(&cap_corner, &obb, &mut epa).expect("corner hit");
        let exp_cn = Vec3::ONE.normalize();
        let exp_cd = 0.30 - (0.03f32).sqrt();
        assert!((m_corner.normal - exp_cn).length() < 1e-4);
        assert!((m_corner.depth - exp_cd).abs() < 1e-4);

        // 4. Deeply penetrating inner segment inside box near +Y face: pushes straight out +Y.
        let cap_inside = ConvexShape::Capsule {
            a: Vec3::new(0.0, 0.90, 0.0),
            b: Vec3::new(0.0, 1.80, 0.0),
            radius: 0.30,
        };
        let m_in = collide_shapes(&cap_inside, &obb, &mut epa).expect("interior hit");
        assert!(
            (m_in.normal - Vec3::Y).length() < 1e-4,
            "in normal={:?}",
            m_in.normal
        );
        assert!((m_in.depth - 0.40).abs() < 1e-4, "in depth={}", m_in.depth);

        // 5. Arbitrarily rotated OBB: translating capsule by normal * (depth + 1e-3) separates cleanly.
        let rot = Quat::from_euler(glam::EulerRot::YXZ, 0.7, 0.5, -0.3);
        let obb_rot = ConvexShape::Obb {
            center: Vec3::new(0.5, 0.2, -0.4),
            axes: [rot * Vec3::X, rot * Vec3::Y, rot * Vec3::Z],
            half_extents: Vec3::new(0.8, 0.6, 0.9),
        };
        let cap_rot = ConvexShape::Capsule {
            a: Vec3::new(0.5, 0.95, -0.4),
            b: Vec3::new(0.5, 1.85, -0.4),
            radius: 0.30,
        };
        let m_rot = collide_shapes(&cap_rot, &obb_rot, &mut epa).expect("rotated obb hit");
        assert!(m_rot.depth > 0.0);
        let separated = cap_rot.translated(m_rot.normal * (m_rot.depth + 1e-3));
        assert!(
            collide_shapes(&separated, &obb_rot, &mut epa).is_none(),
            "MTV must separate shapes"
        );

        // 6. Symmetric OBB-vs-Capsule returns negated normal.
        let m_sym = collide_shapes(&obb, &cap_top, &mut epa).expect("obb-capsule sym");
        assert!((m_sym.normal + m_top.normal).length() < 1e-4);
        assert!((m_sym.depth - m_top.depth).abs() < 1e-4);

        // 7. Analytical Capsule-vs-Capsule.
        let cap2 = ConvexShape::Capsule {
            a: Vec3::new(0.45, 1.5, -0.3),
            b: Vec3::new(0.45, 2.2, -0.3),
            radius: 0.25,
        };
        let m_cc = collide_shapes(&cap_top, &cap2, &mut epa).expect("capsule-capsule hit");
        assert!(
            (m_cc.normal - Vec3::NEG_X).length() < 1e-4,
            "cc normal={:?}",
            m_cc.normal
        );
        assert!((m_cc.depth - 0.30).abs() < 1e-4, "cc depth={}", m_cc.depth);
    }

    #[test]
    fn move_and_slide_two_plane_corner_and_stop_on_slope() {
        let mut w = World::default();
        // Floor + two orthogonal walls forming a 90-degree corner at x = -1, z = -1.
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

        let wall_x = w.spawn();
        w.insert_transform(
            wall_x,
            Transform {
                pos: Vec3A::new(-1.5, 1.0, 0.0),
                ..Default::default()
            },
        );
        w.insert_box_collider(
            wall_x,
            BoxCollider {
                half_extents: [0.5, 1.5, 5.0],
                ..Default::default()
            },
        );

        let wall_z = w.spawn();
        w.insert_transform(
            wall_z,
            Transform {
                pos: Vec3A::new(0.0, 1.0, -1.5),
                ..Default::default()
            },
        );
        w.insert_box_collider(
            wall_z,
            BoxCollider {
                half_extents: [5.0, 1.5, 0.5],
                ..Default::default()
            },
        );

        let mover = w.spawn();
        w.insert_transform(
            mover,
            Transform {
                pos: Vec3A::new(-0.5, 1.3, -0.5),
                ..Default::default()
            },
        );
        w.insert_capsule_collider(
            mover,
            CapsuleCollider {
                center: [0.0, -0.55, 0.0],
                radius: 0.30,
                half_height: 0.45,
                ..Default::default()
            },
        );

        let mut scratch = PhysicsScratch::default();
        collect_world_colliders(&w, &mut scratch.entries);
        let (shape, mask) = entity_mover_shape(
            &w,
            mover,
            Vec3::new(-0.5, 1.3, -0.5),
            Quat::IDENTITY,
            Vec3::ONE,
        );

        // Push diagonally into the corner: must stop cleanly at x >= -0.70, z >= -0.70 without penetrating either wall.
        let res = move_and_slide(
            mover,
            shape,
            Vec3::new(-0.5, 1.3, -0.5),
            Vec3::new(-4.0, -1.0, -4.0),
            0.25,
            Vec3::Y,
            48.0,
            0.0,
            true,
            mask,
            &scratch.entries,
            &mut scratch.epa,
        );
        assert!(
            res.pos.x >= -0.72 && res.pos.z >= -0.72,
            "penetrated 2-plane corner: {:?}",
            res.pos
        );
    }
}
