//! Broadphase AABBs, convex shapes, analytical fast-paths, and 3D GJK + EPA narrowphase.

use super::colliders::{BoxCollider, CapsuleCollider, SphereCollider};
use glam::{Quat, Vec3};

// ------------------------------------------------------------------ Broadphase AABB & Convex Shapes

#[derive(Clone, Copy, Debug, Default)]
pub struct Aabb {
    pub min: Vec3,
    pub max: Vec3,
}

impl Aabb {
    #[inline]
    pub fn overlaps(&self, other: &Aabb) -> bool {
        self.min.x <= other.max.x
            && self.max.x >= other.min.x
            && self.min.y <= other.max.y
            && self.max.y >= other.min.y
            && self.min.z <= other.max.z
            && self.max.z >= other.min.z
    }

    #[inline]
    pub fn expanded(&self, margin: f32) -> Aabb {
        let m = Vec3::splat(margin);
        Aabb {
            min: self.min - m,
            max: self.max + m,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub enum ConvexShape {
    Obb {
        center: Vec3,
        axes: [Vec3; 3],
        half_extents: Vec3,
    },
    Sphere {
        center: Vec3,
        radius: f32,
    },
    Capsule {
        a: Vec3,
        b: Vec3,
        radius: f32,
    },
}

impl ConvexShape {
    pub fn from_box(c: &BoxCollider, pos: Vec3, rot: Quat, scale: Vec3) -> Self {
        let s = scale.abs();
        let center = pos + rot * (Vec3::from(c.center) * scale);
        let axes = [rot * Vec3::X, rot * Vec3::Y, rot * Vec3::Z];
        let half_extents = (Vec3::from(c.half_extents).abs() * s).max(Vec3::splat(1e-4));
        ConvexShape::Obb {
            center,
            axes,
            half_extents,
        }
    }

    pub fn from_sphere(c: &SphereCollider, pos: Vec3, rot: Quat, scale: Vec3) -> Self {
        let center = pos + rot * (Vec3::from(c.center) * scale);
        let radius = (c.radius.abs() * scale.abs().max_element()).max(1e-4);
        ConvexShape::Sphere { center, radius }
    }

    pub fn from_capsule(c: &CapsuleCollider, pos: Vec3, rot: Quat, scale: Vec3) -> Self {
        let s = scale.abs();
        let center = pos + rot * (Vec3::from(c.center) * scale);
        let axis = rot * Vec3::Y;
        let hh = (c.half_height.abs() * s.y).max(0.0);
        let radius = (c.radius.abs() * s.x.max(s.z)).max(1e-4);
        ConvexShape::Capsule {
            a: center - axis * hh,
            b: center + axis * hh,
            radius,
        }
    }

    #[inline]
    pub fn translated(&self, delta: Vec3) -> Self {
        match *self {
            ConvexShape::Obb {
                center,
                axes,
                half_extents,
            } => ConvexShape::Obb {
                center: center + delta,
                axes,
                half_extents,
            },
            ConvexShape::Sphere { center, radius } => ConvexShape::Sphere {
                center: center + delta,
                radius,
            },
            ConvexShape::Capsule { a, b, radius } => ConvexShape::Capsule {
                a: a + delta,
                b: b + delta,
                radius,
            },
        }
    }

    #[inline]
    pub fn center(&self) -> Vec3 {
        match *self {
            ConvexShape::Obb { center, .. } => center,
            ConvexShape::Sphere { center, .. } => center,
            ConvexShape::Capsule { a, b, .. } => (a + b) * 0.5,
        }
    }

    #[inline]
    pub fn world_aabb(&self) -> Aabb {
        match *self {
            ConvexShape::Obb {
                center,
                axes,
                half_extents: h,
            } => {
                let ext = axes[0].abs() * h.x + axes[1].abs() * h.y + axes[2].abs() * h.z;
                Aabb {
                    min: center - ext,
                    max: center + ext,
                }
            }
            ConvexShape::Sphere { center, radius } => {
                let r = Vec3::splat(radius);
                Aabb {
                    min: center - r,
                    max: center + r,
                }
            }
            ConvexShape::Capsule { a, b, radius } => {
                let r = Vec3::splat(radius);
                Aabb {
                    min: a.min(b) - r,
                    max: a.max(b) + r,
                }
            }
        }
    }

    #[inline]
    pub fn support(&self, dir: Vec3) -> Vec3 {
        match *self {
            ConvexShape::Obb {
                center,
                axes,
                half_extents: h,
            } => {
                let sx = if dir.dot(axes[0]) >= 0.0 { h.x } else { -h.x };
                let sy = if dir.dot(axes[1]) >= 0.0 { h.y } else { -h.y };
                let sz = if dir.dot(axes[2]) >= 0.0 { h.z } else { -h.z };
                center + axes[0] * sx + axes[1] * sy + axes[2] * sz
            }
            ConvexShape::Sphere { center, radius } => {
                let len_sq = dir.length_squared();
                if len_sq > 1e-12 {
                    center + dir * (radius / len_sq.sqrt())
                } else {
                    center + Vec3::X * radius
                }
            }
            ConvexShape::Capsule { a, b, radius } => {
                let tip = if dir.dot(b - a) >= 0.0 { b } else { a };
                let len_sq = dir.length_squared();
                if len_sq > 1e-12 {
                    tip + dir * (radius / len_sq.sqrt())
                } else {
                    tip + Vec3::X * radius
                }
            }
        }
    }
}

/// Exact contact manifold pushing shape A out of shape B:
/// translating shape A by `normal * depth` resolves the penetration.
#[derive(Clone, Copy, Debug)]
pub struct ContactManifold {
    pub normal: Vec3,
    pub depth: f32,
    pub point: Vec3,
}

mod analytical;
mod narrowphase;

use analytical::{
    capsule_vs_capsule, capsule_vs_obb, closest_point_on_segment, sphere_vs_obb, sphere_vs_sphere,
};
pub use narrowphase::{gjk_epa, gjk_epa_with_scratch, EpaScratch};

/// Unified narrowphase: uses exact analytical algorithms for Sphere–Sphere, Capsule–Sphere,
/// Sphere–OBB, Capsule–OBB, and Capsule–Capsule, and hardened 3D GJK+EPA for OBB–OBB.
pub fn collide_shapes(
    a: &ConvexShape,
    b: &ConvexShape,
    scratch: &mut EpaScratch,
) -> Option<ContactManifold> {
    match (*a, *b) {
        (
            ConvexShape::Sphere {
                center: ca,
                radius: ra,
            },
            ConvexShape::Sphere {
                center: cb,
                radius: rb,
            },
        ) => sphere_vs_sphere(ca, ra, cb, rb),
        (
            ConvexShape::Capsule {
                a: ca,
                b: cb,
                radius: ra,
            },
            ConvexShape::Sphere {
                center: sc,
                radius: rb,
            },
        ) => {
            let p = closest_point_on_segment(ca, cb, sc);
            sphere_vs_sphere(p, ra, sc, rb)
        }
        (
            ConvexShape::Sphere {
                center: sc,
                radius: ra,
            },
            ConvexShape::Capsule {
                a: ca,
                b: cb,
                radius: rb,
            },
        ) => {
            let p = closest_point_on_segment(ca, cb, sc);
            sphere_vs_sphere(sc, ra, p, rb)
        }
        (
            ConvexShape::Sphere {
                center: sc,
                radius: sr,
            },
            ConvexShape::Obb {
                center: bc,
                axes,
                half_extents: h,
            },
        ) => sphere_vs_obb(sc, sr, bc, axes, h),
        (
            ConvexShape::Obb {
                center: bc,
                axes,
                half_extents: h,
            },
            ConvexShape::Sphere {
                center: sc,
                radius: sr,
            },
        ) => sphere_vs_obb(sc, sr, bc, axes, h).map(|m| ContactManifold {
            normal: -m.normal,
            depth: m.depth,
            point: m.point,
        }),
        (
            ConvexShape::Capsule {
                a: ca,
                b: cb,
                radius: cr,
            },
            ConvexShape::Obb {
                center: bc,
                axes,
                half_extents: h,
            },
        ) => capsule_vs_obb(ca, cb, cr, bc, axes, h),
        (
            ConvexShape::Obb {
                center: bc,
                axes,
                half_extents: h,
            },
            ConvexShape::Capsule {
                a: ca,
                b: cb,
                radius: cr,
            },
        ) => capsule_vs_obb(ca, cb, cr, bc, axes, h).map(|m| ContactManifold {
            normal: -m.normal,
            depth: m.depth,
            point: m.point,
        }),
        (
            ConvexShape::Capsule {
                a: a1,
                b: b1,
                radius: r1,
            },
            ConvexShape::Capsule {
                a: a2,
                b: b2,
                radius: r2,
            },
        ) => capsule_vs_capsule(a1, b1, r1, a2, b2, r2),
        _ => gjk_epa_with_scratch(a, b, scratch),
    }
}
