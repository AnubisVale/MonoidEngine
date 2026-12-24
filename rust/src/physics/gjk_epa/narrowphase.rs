//! 3D GJK intersection test + EPA penetration depth (with reusable EpaScratch).

use super::*;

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
    SupportPt {
        p: sa - sb,
        a: sa,
        b: sb,
    }
}

struct Simplex {
    pts: [SupportPt; 4],
    len: usize,
}

impl Simplex {
    fn new() -> Self {
        Self {
            pts: [SupportPt::default(); 4],
            len: 0,
        }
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
fn make_init_face(
    verts: &[SupportPt],
    i0: usize,
    i1: usize,
    i2: usize,
    interior: Vec3,
) -> Option<EpaFace> {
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
    Some(EpaFace {
        idx: [i0, i1, i2],
        normal,
        dist,
    })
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
            let perp = if ab.x.abs() < 0.9 {
                ab.cross(Vec3::X)
            } else {
                ab.cross(Vec3::Y)
            };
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

    let interior =
        (scratch.verts[0].p + scratch.verts[1].p + scratch.verts[2].p + scratch.verts[3].p) * 0.25;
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
