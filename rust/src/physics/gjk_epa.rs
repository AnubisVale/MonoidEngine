//! Broadphase AABBs, convex shapes, analytical fast-paths, and 3D GJK + EPA narrowphase.

use glam::{Quat, Vec3};
use super::colliders::{BoxCollider, CapsuleCollider, SphereCollider};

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
        Aabb { min: self.min - m, max: self.max + m }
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
        ConvexShape::Obb { center, axes, half_extents }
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
            ConvexShape::Obb { center, axes, half_extents } => {
                ConvexShape::Obb { center: center + delta, axes, half_extents }
            }
            ConvexShape::Sphere { center, radius } => {
                ConvexShape::Sphere { center: center + delta, radius }
            }
            ConvexShape::Capsule { a, b, radius } => {
                ConvexShape::Capsule { a: a + delta, b: b + delta, radius }
            }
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
            ConvexShape::Obb { center, axes, half_extents: h } => {
                let ext = axes[0].abs() * h.x + axes[1].abs() * h.y + axes[2].abs() * h.z;
                Aabb { min: center - ext, max: center + ext }
            }
            ConvexShape::Sphere { center, radius } => {
                let r = Vec3::splat(radius);
                Aabb { min: center - r, max: center + r }
            }
            ConvexShape::Capsule { a, b, radius } => {
                let r = Vec3::splat(radius);
                Aabb { min: a.min(b) - r, max: a.max(b) + r }
            }
        }
    }

    #[inline]
    pub fn support(&self, dir: Vec3) -> Vec3 {
        match *self {
            ConvexShape::Obb { center, axes, half_extents: h } => {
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

// ------------------------------------------------------------------ Analytical Fast-Paths

#[inline]
fn closest_point_on_segment(a: Vec3, b: Vec3, p: Vec3) -> Vec3 {
    let ab = b - a;
    let denom = ab.length_squared();
    if denom <= 1e-12 {
        return a;
    }
    let t = ((p - a).dot(ab) / denom).clamp(0.0, 1.0);
    a + ab * t
}

#[inline]
fn sphere_vs_sphere(ca: Vec3, ra: f32, cb: Vec3, rb: f32) -> Option<ContactManifold> {
    let diff = ca - cb;
    let dist_sq = diff.length_squared();
    let sum_r = ra + rb;
    if dist_sq >= sum_r * sum_r {
        return None;
    }
    let (normal, dist) = if dist_sq > 1e-12 {
        let d = dist_sq.sqrt();
        (diff / d, d)
    } else {
        (Vec3::Y, 0.0)
    };
    let depth = sum_r - dist;
    let point = cb + normal * (rb - depth * 0.5);
    Some(ContactManifold { normal, depth, point })
}

#[inline]
fn sphere_vs_obb(
    sc: Vec3,
    sr: f32,
    bc: Vec3,
    axes: [Vec3; 3],
    h: Vec3,
) -> Option<ContactManifold> {
    let rel = sc - bc;
    let local = Vec3::new(rel.dot(axes[0]), rel.dot(axes[1]), rel.dot(axes[2]));
    let clamped = local.clamp(-h, h);
    let diff_local = local - clamped;
    let dist_sq = diff_local.length_squared();

    if dist_sq > sr * sr {
        return None;
    }

    if dist_sq > 1e-10 {
        let dist = dist_sq.sqrt();
        let n_local = diff_local / dist;
        let normal = (axes[0] * n_local.x + axes[1] * n_local.y + axes[2] * n_local.z)
            .normalize_or(Vec3::Y);
        let closest_world = bc + axes[0] * clamped.x + axes[1] * clamped.y + axes[2] * clamped.z;
        Some(ContactManifold {
            normal,
            depth: sr - dist,
            point: closest_world,
        })
    } else {
        // Sphere center is inside the OBB: push out along nearest face.
        let dx = h.x - local.x.abs();
        let dy = h.y - local.y.abs();
        let dz = h.z - local.z.abs();
        let (axis_idx, pen) = if dx <= dy && dx <= dz {
            (0usize, dx)
        } else if dy <= dz {
            (1usize, dy)
        } else {
            (2usize, dz)
        };
        let sign = if local[axis_idx] >= 0.0 { 1.0 } else { -1.0 };
        let normal = axes[axis_idx] * sign;
        let depth = pen + sr;
        let point = sc - normal * sr;
        Some(ContactManifold { normal, depth, point })
    }
}

/// Exact closest points between two line segments [p1, q1] and [p2, q2].
/// Reference: Christer Ericson, *Real-Time Collision Detection*, §5.1.9 (`ClosestPtSegmentSegment`).
#[inline]
fn closest_points_segments(p1: Vec3, q1: Vec3, p2: Vec3, q2: Vec3) -> (Vec3, Vec3) {
    let d1 = q1 - p1;
    let d2 = q2 - p2;
    let r = p1 - p2;
    let a = d1.length_squared();
    let e = d2.length_squared();
    let f = d2.dot(r);

    let (s, t) = if a <= 1e-12 && e <= 1e-12 {
        (0.0f32, 0.0f32)
    } else if a <= 1e-12 {
        (0.0, (f / e).clamp(0.0, 1.0))
    } else {
        let c = d1.dot(r);
        if e <= 1e-12 {
            ((-c / a).clamp(0.0, 1.0), 0.0)
        } else {
            let b = d1.dot(d2);
            let denom = a * e - b * b;
            let mut s = if denom.abs() > 1e-12 {
                ((b * f - c * e) / denom).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let mut t = (b * s + f) / e;
            if t < 0.0 {
                t = 0.0;
                s = (-c / a).clamp(0.0, 1.0);
            } else if t > 1.0 {
                t = 1.0;
                s = ((b - c) / a).clamp(0.0, 1.0);
            }
            (s, t)
        }
    };
    (p1 + d1 * s, p2 + d2 * t)
}

#[inline]
fn capsule_vs_capsule(
    a1: Vec3,
    b1: Vec3,
    r1: f32,
    a2: Vec3,
    b2: Vec3,
    r2: f32,
) -> Option<ContactManifold> {
    let (p1, p2) = closest_points_segments(a1, b1, a2, b2);
    sphere_vs_sphere(p1, r1, p2, r2)
}

/// Exact analytical Segment-vs-AABB closest point in AABB local space `[-h, +h]`.
/// Minimizes the piecewise-quadratic squared distance `||(a + t*d) - clamp(a + t*d, -h, h)||^2`
/// over `t in [0, 1]` across all slab breakpoint sub-intervals (zero iteration, stack-only).
/// Reference: Ericson, *Real-Time Collision Detection*, §5.1.3 & §5.1.9.
#[inline]
fn closest_point_segment_aabb(a: Vec3, b: Vec3, h: Vec3) -> (Vec3, Vec3, f32) {
    let d = b - a;
    if d.length_squared() <= 1e-12 {
        let q = a.clamp(-h, h);
        return (a, q, (a - q).length_squared());
    }

    // Collect breakpoints where a_i + t * d_i crosses -h_i or +h_i within (0, 1).
    let mut ts = [0.0f32; 8];
    let mut count = 2usize;
    ts[0] = 0.0;
    ts[1] = 1.0;
    for axis in 0..3 {
        let da = d[axis];
        if da.abs() > 1e-12 {
            let t0 = (-h[axis] - a[axis]) / da;
            if t0 > 0.0 && t0 < 1.0 {
                ts[count] = t0;
                count += 1;
            }
            let t1 = (h[axis] - a[axis]) / da;
            if t1 > 0.0 && t1 < 1.0 {
                ts[count] = t1;
                count += 1;
            }
        }
    }
    // Insertion sort on <= 8 elements.
    for i in 1..count {
        let key = ts[i];
        let mut j = i;
        while j > 0 && ts[j - 1] > key {
            ts[j] = ts[j - 1];
            j -= 1;
        }
        ts[j] = key;
    }

    let mut best_p = a;
    let mut best_q = a.clamp(-h, h);
    let mut best_d2 = (best_p - best_q).length_squared();

    let mut eval_t = |t: f32| {
        let p = a + d * t;
        let q = p.clamp(-h, h);
        let d2 = (p - q).length_squared();
        if d2 < best_d2 {
            best_d2 = d2;
            best_p = p;
            best_q = q;
        }
    };
    eval_t(1.0);

    for i in 0..(count - 1) {
        let t_lo = ts[i];
        let t_hi = ts[i + 1];
        if t_hi - t_lo <= 1e-9 {
            continue;
        }
        let t_mid = 0.5 * (t_lo + t_hi);
        let p_mid = a + d * t_mid;
        // On (t_lo, t_hi), each coordinate stays strictly in one of { < -h, [-h, h], > +h }.
        let mut num = 0.0f32;
        let mut den = 0.0f32;
        for axis in 0..3 {
            if p_mid[axis] < -h[axis] {
                num += (a[axis] + h[axis]) * d[axis];
                den += d[axis] * d[axis];
            } else if p_mid[axis] > h[axis] {
                num += (a[axis] - h[axis]) * d[axis];
                den += d[axis] * d[axis];
            }
        }
        if den > 1e-12 {
            let t_opt = (-num / den).clamp(t_lo, t_hi);
            eval_t(t_opt);
        }
        eval_t(t_hi);
    }

    (best_p, best_q, best_d2)
}

/// Exact analytical Capsule-vs-OBB narrowphase (zero GJK/EPA simplex jitter).
/// Transforms the capsule segment into OBB local space, solves exact Segment-vs-AABB closest
/// points when outside, and uses exact 12-axis SAT (6 face normals + 6 segment-edge cross
/// normals) when the capsule inner segment penetrates the box interior.
#[inline]
fn capsule_vs_obb(
    ca: Vec3,
    cb: Vec3,
    cr: f32,
    bc: Vec3,
    axes: [Vec3; 3],
    h: Vec3,
) -> Option<ContactManifold> {
    let to_local = |p: Vec3| -> Vec3 {
        let rel = p - bc;
        Vec3::new(rel.dot(axes[0]), rel.dot(axes[1]), rel.dot(axes[2]))
    };
    let to_world_dir = |v: Vec3| -> Vec3 {
        (axes[0] * v.x + axes[1] * v.y + axes[2] * v.z).normalize_or(Vec3::Y)
    };
    let to_world_pt = |v: Vec3| -> Vec3 {
        bc + axes[0] * v.x + axes[1] * v.y + axes[2] * v.z
    };

    let a = to_local(ca);
    let b = to_local(cb);
    let (p_seg, p_box, dist_sq) = closest_point_segment_aabb(a, b, h);

    if dist_sq >= cr * cr {
        return None;
    }

    if dist_sq > 1e-10 {
        let dist = dist_sq.sqrt();
        let n_local = (p_seg - p_box) / dist;
        return Some(ContactManifold {
            normal: to_world_dir(n_local),
            depth: cr - dist,
            point: to_world_pt(p_box),
        });
    }

    // Inner segment intersects or lies inside the AABB: exact SAT over 6 box face normals
    // and 6 segment-vs-box-edge cross-product normals.
    let seg_dir = b - a;
    let mut best_normal = Vec3::Y;
    let mut best_depth = f32::INFINITY;

    let mut test_axis = |n: Vec3, bias: f32| {
        let r_box = h.x * n.x.abs() + h.y * n.y.abs() + h.z * n.z.abs();
        let s_min = a.dot(n).min(b.dot(n));
        let pen = r_box - s_min + cr;
        if pen + bias < best_depth {
            best_depth = pen;
            best_normal = n;
        }
    };

    const FACE_DIRS: [Vec3; 6] = [
        Vec3::Y,
        Vec3::NEG_Y,
        Vec3::X,
        Vec3::NEG_X,
        Vec3::Z,
        Vec3::NEG_Z,
    ];
    for &n in &FACE_DIRS {
        test_axis(n, 0.0);
    }

    if seg_dir.length_squared() > 1e-10 {
        for &box_axis in &[Vec3::X, Vec3::Y, Vec3::Z] {
            let c = seg_dir.cross(box_axis);
            let len_sq = c.length_squared();
            if len_sq > 1e-10 {
                let n = c / len_sq.sqrt();
                // Slight tie-break bias favoring face normals when equal depth.
                test_axis(n, 1e-5);
                test_axis(-n, 1e-5);
            }
        }
    }

    Some(ContactManifold {
        normal: to_world_dir(best_normal),
        depth: best_depth.max(0.0),
        point: to_world_pt(p_box),
    })
}

// ------------------------------------------------------------------ 3D GJK + EPA

#[derive(Clone, Copy, Debug, Default)]
struct SupportPt {
    p: Vec3,
    a: Vec3,
    b: Vec3,
}

#[inline]
fn minkowski_support(a: &ConvexShape, b: &ConvexShape, dir: Vec3) -> SupportPt {
    let sa = a.support(dir);
    let sb = b.support(-dir);
    SupportPt { p: sa - sb, a: sa, b: sb }
}

struct Simplex {
    pts: [SupportPt; 4],
    len: usize,
}

impl Simplex {
    fn new() -> Self {
        Self { pts: [SupportPt::default(); 4], len: 0 }
    }
    #[inline]
    fn push_front(&mut self, pt: SupportPt) {
        self.pts[3] = self.pts[2];
        self.pts[2] = self.pts[1];
        self.pts[1] = self.pts[0];
        self.pts[0] = pt;
        self.len = (self.len + 1).min(4);
    }
    fn set2(&mut self, a: SupportPt, b: SupportPt) {
        self.pts[0] = a;
        self.pts[1] = b;
        self.len = 2;
    }
    fn set3(&mut self, a: SupportPt, b: SupportPt, c: SupportPt) {
        self.pts[0] = a;
        self.pts[1] = b;
        self.pts[2] = c;
        self.len = 3;
    }
}

fn same_dir(a: Vec3, b: Vec3) -> bool {
    a.dot(b) > 0.0
}

fn evolve_simplex(s: &mut Simplex, dir: &mut Vec3) -> bool {
    match s.len {
        2 => evolve_line(s, dir),
        3 => evolve_triangle(s, dir),
        4 => evolve_tetrahedron(s, dir),
        _ => false,
    }
}

fn evolve_line(s: &mut Simplex, dir: &mut Vec3) -> bool {
    let a = s.pts[0];
    let b = s.pts[1];
    let ab = b.p - a.p;
    let ao = -a.p;
    if same_dir(ab, ao) {
        let perp = ab.cross(ao).cross(ab);
        if perp.length_squared() < 1e-12 {
            // Origin lies on the segment AB.
            return true;
        }
        *dir = perp;
    } else {
        s.pts[0] = a;
        s.len = 1;
        *dir = ao;
    }
    false
}

fn evolve_triangle(s: &mut Simplex, dir: &mut Vec3) -> bool {
    let a = s.pts[0];
    let b = s.pts[1];
    let c = s.pts[2];
    let ab = b.p - a.p;
    let ac = c.p - a.p;
    let ao = -a.p;
    let abc = ab.cross(ac);

    if same_dir(abc.cross(ac), ao) {
        if same_dir(ac, ao) {
            s.set2(a, c);
            *dir = ac.cross(ao).cross(ac);
        } else {
            s.set2(a, b);
            return evolve_line(s, dir);
        }
    } else if same_dir(ab.cross(abc), ao) {
        s.set2(a, b);
        return evolve_line(s, dir);
    } else if same_dir(abc, ao) {
        *dir = abc;
    } else {
        s.set3(a, c, b);
        *dir = -abc;
    }
    dir.length_squared() < 1e-12
}

fn evolve_tetrahedron(s: &mut Simplex, dir: &mut Vec3) -> bool {
    let a = s.pts[0];
    let b = s.pts[1];
    let c = s.pts[2];
    let d = s.pts[3];
    let ab = b.p - a.p;
    let ac = c.p - a.p;
    let ad = d.p - a.p;
    let ao = -a.p;

    let abc = ab.cross(ac);
    let acd = ac.cross(ad);
    let adb = ad.cross(ab);

    if same_dir(abc, ao) {
        s.set3(a, b, c);
        return evolve_triangle(s, dir);
    }
    if same_dir(acd, ao) {
        s.set3(a, c, d);
        return evolve_triangle(s, dir);
    }
    if same_dir(adb, ao) {
        s.set3(a, d, b);
        return evolve_triangle(s, dir);
    }
    true
}

#[derive(Clone, Copy, Debug)]
struct EpaFace {
    idx: [usize; 3],
    normal: Vec3,
    dist: f32,
}

/// Reusable scratch buffers for zero-allocation steady-state EPA & broadphase queries.
#[derive(Default, Debug)]
pub struct EpaScratch {
    verts: Vec<SupportPt>,
    faces: Vec<EpaFace>,
    edges: Vec<(usize, usize)>,
}

impl EpaScratch {
    pub fn new() -> Self {
        Self {
            verts: Vec::with_capacity(64),
            faces: Vec::with_capacity(128),
            edges: Vec::with_capacity(64),
        }
    }
}

/// Build an EPA face oriented outward away from `interior` (used for initial tetrahedron).
fn make_init_face(verts: &[SupportPt], i0: usize, i1: usize, i2: usize, interior: Vec3) -> Option<EpaFace> {
    let a = verts[i0].p;
    let b = verts[i1].p;
    let c = verts[i2].p;
    let n = (b - a).cross(c - a);
    let len_sq = n.length_squared();
    if len_sq < 1e-14 {
        return None;
    }
    let mut normal = n / len_sq.sqrt();
    let mut idx = [i0, i1, i2];
    if normal.dot(a - interior) < 0.0 {
        normal = -normal;
        idx.swap(1, 2);
    }
    let dist = normal.dot(a).max(0.0);
    Some(EpaFace { idx, normal, dist })
}

/// Build an EPA expansion face preserving exact silhouette edge winding `(i0, i1, i2)`.
/// Never flips winding so polytope orientation remains globally consistent across expansions.
fn make_expansion_face(verts: &[SupportPt], i0: usize, i1: usize, i2: usize) -> Option<EpaFace> {
    let a = verts[i0].p;
    let b = verts[i1].p;
    let c = verts[i2].p;
    let n = (b - a).cross(c - a);
    let len_sq = n.length_squared();
    if len_sq < 1e-14 {
        return None;
    }
    let normal = n / len_sq.sqrt();
    let dist = normal.dot(a).max(0.0);
    Some(EpaFace { idx: [i0, i1, i2], normal, dist })
}

fn add_silhouette_edge(edges: &mut Vec<(usize, usize)>, u: usize, v: usize) {
    if let Some(pos) = edges.iter().position(|&(eu, ev)| eu == v && ev == u) {
        edges.swap_remove(pos);
    } else {
        edges.push((u, v));
    }
}

fn expand_to_tetrahedron(s: &mut Simplex, a: &ConvexShape, b: &ConvexShape) {
    const DIRS: [Vec3; 6] = [
        Vec3::X,
        Vec3::NEG_X,
        Vec3::Y,
        Vec3::NEG_Y,
        Vec3::Z,
        Vec3::NEG_Z,
    ];
    while s.len < 4 {
        let mut added = false;
        if s.len == 2 {
            let ab = s.pts[1].p - s.pts[0].p;
            let perp = if ab.x.abs() < 0.9 { ab.cross(Vec3::X) } else { ab.cross(Vec3::Y) };
            let pt = minkowski_support(a, b, perp);
            if (pt.p - s.pts[0].p).cross(ab).length_squared() > 1e-10 {
                s.push_front(pt);
                added = true;
            }
        } else if s.len == 3 {
            let n = (s.pts[1].p - s.pts[0].p).cross(s.pts[2].p - s.pts[0].p);
            for sign in [1.0f32, -1.0] {
                let d = n * sign;
                if d.length_squared() > 1e-12 {
                    let pt = minkowski_support(a, b, d);
                    if (pt.p - s.pts[0].p).dot(n).abs() > 1e-6 {
                        s.push_front(pt);
                        added = true;
                        break;
                    }
                }
            }
        }
        if !added {
            for &d in &DIRS {
                let pt = minkowski_support(a, b, d);
                let dup = (0..s.len).any(|i| (s.pts[i].p - pt.p).length_squared() < 1e-10);
                if !dup {
                    s.push_front(pt);
                    added = true;
                    break;
                }
            }
        }
        if !added {
            break;
        }
    }
}

fn barycentric_on_triangle(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> (f32, f32, f32) {
    let v0 = b - a;
    let v1 = c - a;
    let v2 = p - a;
    let d00 = v0.dot(v0);
    let d01 = v0.dot(v1);
    let d11 = v1.dot(v1);
    let d20 = v2.dot(v0);
    let d21 = v2.dot(v1);
    let denom = d00 * d11 - d01 * d01;
    if denom.abs() < 1e-12 {
        return (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0);
    }
    let v = (d11 * d20 - d01 * d21) / denom;
    let w = (d00 * d21 - d01 * d20) / denom;
    let u = 1.0 - v - w;
    (u, v, w)
}

/// Full 3D GJK + EPA narrowphase over any two convex shapes.
/// Returns a `ContactManifold` whose `normal * depth` pushes `a` out of `b`.
pub fn gjk_epa_with_scratch(
    a: &ConvexShape,
    b: &ConvexShape,
    scratch: &mut EpaScratch,
) -> Option<ContactManifold> {
    let mut dir = a.center() - b.center();
    if dir.length_squared() < 1e-10 {
        dir = Vec3::X;
    }

    let first = minkowski_support(a, b, dir);
    let mut simplex = Simplex::new();
    simplex.push_front(first);
    dir = -first.p;
    if dir.length_squared() < 1e-12 {
        dir = Vec3::Y;
    }

    let mut hit = false;
    for _ in 0..32 {
        let pt = minkowski_support(a, b, dir);
        if pt.p.dot(dir) < 0.0 {
            return None;
        }
        simplex.push_front(pt);
        if evolve_simplex(&mut simplex, &mut dir) {
            hit = true;
            break;
        }
        if dir.length_squared() < 1e-12 {
            hit = true;
            break;
        }
    }
    if !hit {
        return None;
    }

    expand_to_tetrahedron(&mut simplex, a, b);
    if simplex.len < 4 {
        return None;
    }

    // EPA polytope initialization
    scratch.verts.clear();
    scratch.faces.clear();
    scratch.verts.extend_from_slice(&simplex.pts[..4]);

    let interior = (scratch.verts[0].p
        + scratch.verts[1].p
        + scratch.verts[2].p
        + scratch.verts[3].p)
        * 0.25;
    let init_tris = [[0, 1, 2], [0, 3, 1], [0, 2, 3], [1, 3, 2]];
    for [i0, i1, i2] in init_tris {
        if let Some(f) = make_init_face(&scratch.verts, i0, i1, i2, interior) {
            scratch.faces.push(f);
        }
    }
    if scratch.faces.is_empty() {
        return None;
    }

    let mut best_face = scratch.faces[0];

    for _ in 0..64 {
        let mut min_idx = 0;
        let mut min_dist = scratch.faces[0].dist;
        for (i, f) in scratch.faces.iter().enumerate().skip(1) {
            if f.dist < min_dist {
                min_dist = f.dist;
                min_idx = i;
            }
        }
        best_face = scratch.faces[min_idx];
        let sup = minkowski_support(a, b, best_face.normal);
        let sup_dist = sup.p.dot(best_face.normal);

        if sup_dist - best_face.dist < 1e-4 || scratch.verts.len() >= 128 {
            break;
        }

        let new_vi = scratch.verts.len();
        scratch.verts.push(sup);
        scratch.edges.clear();

        let mut i = 0;
        while i < scratch.faces.len() {
            let f = scratch.faces[i];
            if f.normal.dot(sup.p - scratch.verts[f.idx[0]].p) > 1e-6 {
                add_silhouette_edge(&mut scratch.edges, f.idx[0], f.idx[1]);
                add_silhouette_edge(&mut scratch.edges, f.idx[1], f.idx[2]);
                add_silhouette_edge(&mut scratch.edges, f.idx[2], f.idx[0]);
                scratch.faces.swap_remove(i);
            } else {
                i += 1;
            }
        }

        if scratch.edges.is_empty() {
            break;
        }

        for &(u, v) in &scratch.edges {
            if let Some(nf) = make_expansion_face(&scratch.verts, u, v, new_vi) {
                scratch.faces.push(nf);
            }
        }
        if scratch.faces.is_empty() {
            break;
        }
    }

    // Closest point on Minkowski boundary (A - B) to origin is `best_face.normal * best_face.dist`.
    // Translating A by `-best_face.normal * best_face.dist` pushes A cleanly out of B.
    let v0 = scratch.verts[best_face.idx[0]];
    let v1 = scratch.verts[best_face.idx[1]];
    let v2 = scratch.verts[best_face.idx[2]];
    let closest = best_face.normal * best_face.dist;
    let (bu, bv, bw) = barycentric_on_triangle(closest, v0.p, v1.p, v2.p);
    let pa = v0.a * bu + v1.a * bv + v2.a * bw;
    let pb = v0.b * bu + v1.b * bv + v2.b * bw;

    Some(ContactManifold {
        normal: -best_face.normal,
        depth: best_face.dist.max(0.0),
        point: (pa + pb) * 0.5,
    })
}

/// Convenience wrapper for one-off GJK+EPA queries.
pub fn gjk_epa(a: &ConvexShape, b: &ConvexShape) -> Option<ContactManifold> {
    let mut scratch = EpaScratch::new();
    gjk_epa_with_scratch(a, b, &mut scratch)
}

/// Unified narrowphase: uses exact analytical algorithms for Sphere–Sphere, Capsule–Sphere,
/// Sphere–OBB, Capsule–OBB, and Capsule–Capsule, and hardened 3D GJK+EPA for OBB–OBB.
pub fn collide_shapes(
    a: &ConvexShape,
    b: &ConvexShape,
    scratch: &mut EpaScratch,
) -> Option<ContactManifold> {
    match (*a, *b) {
        (ConvexShape::Sphere { center: ca, radius: ra }, ConvexShape::Sphere { center: cb, radius: rb }) => {
            sphere_vs_sphere(ca, ra, cb, rb)
        }
        (ConvexShape::Capsule { a: ca, b: cb, radius: ra }, ConvexShape::Sphere { center: sc, radius: rb }) => {
            let p = closest_point_on_segment(ca, cb, sc);
            sphere_vs_sphere(p, ra, sc, rb)
        }
        (ConvexShape::Sphere { center: sc, radius: ra }, ConvexShape::Capsule { a: ca, b: cb, radius: rb }) => {
            let p = closest_point_on_segment(ca, cb, sc);
            sphere_vs_sphere(sc, ra, p, rb)
        }
        (ConvexShape::Sphere { center: sc, radius: sr }, ConvexShape::Obb { center: bc, axes, half_extents: h }) => {
            sphere_vs_obb(sc, sr, bc, axes, h)
        }
        (ConvexShape::Obb { center: bc, axes, half_extents: h }, ConvexShape::Sphere { center: sc, radius: sr }) => {
            sphere_vs_obb(sc, sr, bc, axes, h).map(|m| ContactManifold {
                normal: -m.normal,
                depth: m.depth,
                point: m.point,
            })
        }
        (ConvexShape::Capsule { a: ca, b: cb, radius: cr }, ConvexShape::Obb { center: bc, axes, half_extents: h }) => {
            capsule_vs_obb(ca, cb, cr, bc, axes, h)
        }
        (ConvexShape::Obb { center: bc, axes, half_extents: h }, ConvexShape::Capsule { a: ca, b: cb, radius: cr }) => {
            capsule_vs_obb(ca, cb, cr, bc, axes, h).map(|m| ContactManifold {
                normal: -m.normal,
                depth: m.depth,
                point: m.point,
            })
        }
        (ConvexShape::Capsule { a: a1, b: b1, radius: r1 }, ConvexShape::Capsule { a: a2, b: b2, radius: r2 }) => {
            capsule_vs_capsule(a1, b1, r1, a2, b2, r2)
        }
        _ => gjk_epa_with_scratch(a, b, scratch),
    }
}

