//! Sparse-set SoA collision shapes + high-performance broadphase AABB and narrowphase
//! analytical + 3D GJK/EPA convex collision detection and substepped collide-and-slide.
//!
//! No rigidbodies required: provides exact Minimum Translation Vectors (MTV) for arbitrarily
//! oriented boxes (OBB), spheres, and capsules, with reusable scratch buffers for zero
//! steady-state heap allocations.

use crate::define_soa_store;
use crate::ecs::{Entity, World};
use glam::{Quat, Vec3};

pub const DEFAULT_LAYER_MASK: u32 = 0xFFFF_FFFF;

// ------------------------------------------------------------------ Collider Components (SoA)

#[derive(Clone, Copy, Debug)]
pub struct BoxCollider {
    pub center: [f32; 3],
    pub half_extents: [f32; 3],
    pub is_trigger: bool,
    pub enabled: bool,
    pub layer_mask: u32,
}

impl Default for BoxCollider {
    fn default() -> Self {
        Self {
            center: [0.0; 3],
            half_extents: [0.5; 3],
            is_trigger: false,
            enabled: true,
            layer_mask: DEFAULT_LAYER_MASK,
        }
    }
}

define_soa_store!(BoxColliderStore, BoxCollider, {
    center: [f32; 3],
    half_extents: [f32; 3],
    is_trigger: bool,
    enabled: bool,
    layer_mask: u32,
});

#[derive(Clone, Copy, Debug)]
pub struct SphereCollider {
    pub center: [f32; 3],
    pub radius: f32,
    pub is_trigger: bool,
    pub enabled: bool,
    pub layer_mask: u32,
}

impl Default for SphereCollider {
    fn default() -> Self {
        Self {
            center: [0.0; 3],
            radius: 0.5,
            is_trigger: false,
            enabled: true,
            layer_mask: DEFAULT_LAYER_MASK,
        }
    }
}

define_soa_store!(SphereColliderStore, SphereCollider, {
    center: [f32; 3],
    radius: f32,
    is_trigger: bool,
    enabled: bool,
    layer_mask: u32,
});

/// Capsule aligned along local +Y: inner segment spans `[-half_height, +half_height]`,
/// total height = `2 * (half_height + radius)`.
#[derive(Clone, Copy, Debug)]
pub struct CapsuleCollider {
    pub center: [f32; 3],
    pub radius: f32,
    pub half_height: f32,
    pub is_trigger: bool,
    pub enabled: bool,
    pub layer_mask: u32,
}

impl Default for CapsuleCollider {
    fn default() -> Self {
        Self {
            center: [0.0; 3],
            radius: 0.30,
            half_height: 0.45,
            is_trigger: false,
            enabled: true,
            layer_mask: DEFAULT_LAYER_MASK,
        }
    }
}

define_soa_store!(CapsuleColliderStore, CapsuleCollider, {
    center: [f32; 3],
    radius: f32,
    half_height: f32,
    is_trigger: bool,
    enabled: bool,
    layer_mask: u32,
});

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
    if dir.length_squared() < 1e-12 {
        return true;
    }
    false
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

fn make_face(verts: &[SupportPt], i0: usize, i1: usize, i2: usize) -> Option<EpaFace> {
    let a = verts[i0].p;
    let b = verts[i1].p;
    let c = verts[i2].p;
    let n = (b - a).cross(c - a);
    let len_sq = n.length_squared();
    if len_sq < 1e-14 {
        return None;
    }
    let mut normal = n / len_sq.sqrt();
    let mut dist = normal.dot(a);
    let mut idx = [i0, i1, i2];
    if dist < 0.0 {
        normal = -normal;
        dist = -dist;
        idx.swap(1, 2);
    }
    Some(EpaFace { idx, normal, dist })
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

    let init_tris = [[0, 1, 2], [0, 3, 1], [0, 2, 3], [1, 3, 2]];
    for [i0, i1, i2] in init_tris {
        if let Some(f) = make_face(&scratch.verts, i0, i1, i2) {
            scratch.faces.push(f);
        }
    }
    if scratch.faces.is_empty() {
        return None;
    }

    let mut best_face = scratch.faces[0];

    for _ in 0..48 {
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

        if sup_dist - best_face.dist < 1e-4 || scratch.verts.len() >= 64 {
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
            if let Some(nf) = make_face(&scratch.verts, u, v, new_vi) {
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

/// Unified narrowphase: uses exact analytical fast-paths for Sphere–Sphere, Capsule–Sphere,
/// and Sphere–OBB, and full 3D GJK+EPA for OBB–OBB, Capsule–OBB, and Capsule–Capsule.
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
        _ => gjk_epa_with_scratch(a, b, scratch),
    }
}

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
    let td = world.transforms.dense_of(e)?;
    let has_parent = world.parenting.parent_of(e).is_some();
    if has_parent {
        let (s, r, t) = world.transforms.world_mat[td].to_scale_rotation_translation();
        Some((s, r, t))
    } else {
        Some((
            Vec3::from(world.transforms.scale[td]),
            world.transforms.rot[td],
            Vec3::from(world.transforms.pos[td]),
        ))
    }
}

/// Gather all enabled colliders in the ECS world into `out` (clears `out` while keeping capacity).
pub fn collect_world_colliders(world: &World, out: &mut Vec<WorldColliderEntry>) {
    out.clear();

    for i in 0..world.box_colliders.len() {
        if !world.box_colliders.enabled[i] {
            continue;
        }
        let idx = world.box_colliders.dense_entities[i];
        let e = Entity { index: idx, generation: world.entities.generations[idx as usize] };
        let Some((scale, rot, pos)) = entity_world_trs(world, e) else { continue };
        let c = BoxCollider {
            center: world.box_colliders.center[i],
            half_extents: world.box_colliders.half_extents[i],
            is_trigger: world.box_colliders.is_trigger[i],
            enabled: true,
            layer_mask: world.box_colliders.layer_mask[i],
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

    for i in 0..world.sphere_colliders.len() {
        if !world.sphere_colliders.enabled[i] {
            continue;
        }
        let idx = world.sphere_colliders.dense_entities[i];
        let e = Entity { index: idx, generation: world.entities.generations[idx as usize] };
        let Some((scale, rot, pos)) = entity_world_trs(world, e) else { continue };
        let c = SphereCollider {
            center: world.sphere_colliders.center[i],
            radius: world.sphere_colliders.radius[i],
            is_trigger: world.sphere_colliders.is_trigger[i],
            enabled: true,
            layer_mask: world.sphere_colliders.layer_mask[i],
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

    for i in 0..world.capsule_colliders.len() {
        if !world.capsule_colliders.enabled[i] {
            continue;
        }
        let idx = world.capsule_colliders.dense_entities[i];
        let e = Entity { index: idx, generation: world.entities.generations[idx as usize] };
        let Some((scale, rot, pos)) = entity_world_trs(world, e) else { continue };
        let c = CapsuleCollider {
            center: world.capsule_colliders.center[i],
            radius: world.capsule_colliders.radius[i],
            half_height: world.capsule_colliders.half_height[i],
            is_trigger: world.capsule_colliders.is_trigger[i],
            enabled: true,
            layer_mask: world.capsule_colliders.layer_mask[i],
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
    if let Some(c) = world.capsule_colliders.get(e) {
        return (ConvexShape::from_capsule(&c, pos, rot, scale), c.layer_mask);
    }
    if let Some(c) = world.sphere_colliders.get(e) {
        return (ConvexShape::from_sphere(&c, pos, rot, scale), c.layer_mask);
    }
    if let Some(c) = world.box_colliders.get(e) {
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
            if m.depth > 1e-5 {
                if deepest.map_or(true, |d| m.depth > d.depth) {
                    deepest = Some(m);
                }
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

/// Validate a BoxCollider returning PhysicsError on non-finite or non-positive extents.
pub fn validate_box_collider(c: &BoxCollider) -> Result<(), crate::error::PhysicsError> {
    if c.half_extents.iter().any(|&v| !v.is_finite() || v <= 0.0) {
        return Err(crate::error::PhysicsError::InvalidShape {
            shape: "Box",
            detail: format!("half_extents {:?} must be finite and > 0", c.half_extents),
        });
    }
    if c.layer_mask == 0 {
        return Err(crate::error::PhysicsError::InvalidLayerMask);
    }
    Ok(())
}

/// Validate a SphereCollider returning PhysicsError on invalid radius.
pub fn validate_sphere_collider(c: &SphereCollider) -> Result<(), crate::error::PhysicsError> {
    if !c.radius.is_finite() || c.radius <= 0.0 {
        return Err(crate::error::PhysicsError::InvalidShape {
            shape: "Sphere",
            detail: format!("radius {} must be finite and > 0", c.radius),
        });
    }
    if c.layer_mask == 0 {
        return Err(crate::error::PhysicsError::InvalidLayerMask);
    }
    Ok(())
}

/// Validate a CapsuleCollider returning PhysicsError on invalid dimensions.
pub fn validate_capsule_collider(c: &CapsuleCollider) -> Result<(), crate::error::PhysicsError> {
    if !c.radius.is_finite() || c.radius <= 0.0 || !c.half_height.is_finite() || c.half_height < 0.0 {
        return Err(crate::error::PhysicsError::InvalidShape {
            shape: "Capsule",
            detail: format!("radius={} half_height={} invalid", c.radius, c.half_height),
        });
    }
    if c.layer_mask == 0 {
        return Err(crate::error::PhysicsError::InvalidLayerMask);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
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
        w.box_colliders.insert(floor, BoxCollider { half_extents: [10.0, 0.5, 10.0], ..Default::default() });

        let step = w.spawn();
        w.insert_transform(step, Transform { pos: Vec3A::new(2.0, 0.1, 0.0), ..Default::default() });
        w.box_colliders.insert(step, BoxCollider { half_extents: [1.0, 0.1, 2.0], ..Default::default() });

        let trig = w.spawn();
        w.insert_transform(trig, Transform { pos: Vec3A::new(0.0, 0.5, 0.0), ..Default::default() });
        w.sphere_colliders.insert(trig, SphereCollider { radius: 0.5, is_trigger: true, ..Default::default() });

        let mover = w.spawn();
        w.insert_transform(mover, Transform { pos: Vec3A::new(0.0, 0.85, 0.0), ..Default::default() });
        w.capsule_colliders.insert(mover, CapsuleCollider { center: [0.0, -0.5, 0.0], radius: 0.3, half_height: 0.35, ..Default::default() });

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
