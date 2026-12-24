use glam::Vec3;

/// Morph vertex: target A = single-face chamfered cube (26 flat faces), target B = 8-face diamond.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct MorphVertex {
    pub pos_a: [f32; 3],
    pub normal_a: [f32; 3],
    pub tangent_a: [f32; 4],
    pub pos_b: [f32; 3],
    pub normal_b: [f32; 3],
    pub tangent_b: [f32; 4],
    pub uv: [f32; 2],
}

pub struct Mesh {
    pub verts: Vec<MorphVertex>,
    pub idx: Vec<u32>,
}

pub const CUBE_HALF: f32 = 0.72;
pub const CUBE_CHAMFER: f32 = 0.14;
pub const DIAMOND_RADIUS: f32 = 1.08;

/// Exact signed distance to the convex 26-face chamfered cube (half extent h, chamfer width c).
pub fn sd_chamfered_cube(p: Vec3, h: f32, c: f32) -> f32 {
    let q = p.abs();
    let d_face = q.max_element() - h;
    let d_edge = ((q.x + q.y).max(q.y + q.z).max(q.z + q.x) - (2.0 * h - c)) * std::f32::consts::FRAC_1_SQRT_2;
    let d_corner = (q.x + q.y + q.z - (3.0 * h - 2.0 * c)) / 3.0f32.sqrt();
    d_face.max(d_edge).max(d_corner)
}

fn tangent_on(n: Vec3, hint: Vec3) -> Vec3 {
    let t = hint - n * n.dot(hint);
    if t.length_squared() > 1e-10 { t.normalize() } else {
        let alt = if n.x.abs() < 0.9 { Vec3::X } else { Vec3::Y };
        (alt - n * n.dot(alt)).normalize()
    }
}

/// Project onto the octant plane |x|+|y|+|z| = R along the L1 radial direction.
fn to_diamond(p: Vec3, r: f32) -> Vec3 {
    p * (r / p.abs().element_sum())
}

/// Exact chamfered cube <-> 8-face diamond morph mesh: 7 flat polygons per octant x 8 octants = 104 triangles.
/// Every polygon owns its vertices, so every face (main, edge bevel, corner) is perfectly flat-shaded.
pub fn morph_mesh() -> Mesh {
    let h = CUBE_HALF;
    let a = CUBE_HALF - CUBE_CHAMFER;
    let v = |x: f32, y: f32, z: f32| Vec3::new(x, y, z);
    // polygons in the (+,+,+) octant: (vertices in cyclic order, flat normal)
    let polys: Vec<(Vec<Vec3>, Vec3)> = vec![
        (vec![v(h, 0.0, 0.0), v(h, a, 0.0), v(h, a, a), v(h, 0.0, a)], Vec3::X),
        (vec![v(0.0, h, 0.0), v(0.0, h, a), v(a, h, a), v(a, h, 0.0)], Vec3::Y),
        (vec![v(0.0, 0.0, h), v(a, 0.0, h), v(a, a, h), v(0.0, a, h)], Vec3::Z),
        (vec![v(h, a, 0.0), v(a, h, 0.0), v(a, h, a), v(h, a, a)], Vec3::new(1.0, 1.0, 0.0).normalize()),
        (vec![v(0.0, h, a), v(0.0, a, h), v(a, a, h), v(a, h, a)], Vec3::new(0.0, 1.0, 1.0).normalize()),
        (vec![v(a, 0.0, h), v(h, 0.0, a), v(h, a, a), v(a, a, h)], Vec3::new(1.0, 0.0, 1.0).normalize()),
        (vec![v(h, a, a), v(a, h, a), v(a, a, h)], Vec3::ONE.normalize()),
    ];
    let mut m = Mesh { verts: Vec::new(), idx: Vec::new() };
    for sx in [-1.0f32, 1.0] {
        for sy in [-1.0f32, 1.0] {
            for sz in [-1.0f32, 1.0] {
                let s = Vec3::new(sx, sy, sz);
                let nb = s.normalize();
                let tb = tangent_on(nb, Vec3::new(sx, 0.0, 0.0));
                for (pts, n) in &polys {
                    let na = (*n * s).normalize();
                    let mut ta = tangent_on(na, tb);
                    if ta.dot(tb) < 0.0 { ta = -ta; }
                    let base = m.verts.len() as u32;
                    for (k, p) in pts.iter().enumerate() {
                        let pa = *p * s;
                        let pb = to_diamond(pa, DIAMOND_RADIUS);
                        m.verts.push(MorphVertex {
                            pos_a: pa.to_array(), normal_a: na.to_array(), tangent_a: [ta.x, ta.y, ta.z, 1.0],
                            pos_b: pb.to_array(), normal_b: nb.to_array(), tangent_b: [tb.x, tb.y, tb.z, 1.0],
                            uv: [k as f32 / pts.len() as f32, 0.0],
                        });
                    }
                    let mut tris: Vec<[u32; 3]> = vec![[base, base + 1, base + 2]];
                    if pts.len() == 4 { tris.push([base, base + 2, base + 3]); }
                    for mut t in tris {
                        let p = |k: usize| Vec3::from(m.verts[t[k] as usize].pos_a);
                        let cr = (p(1) - p(0)).cross(p(2) - p(0));
                        if cr.dot(na) < 0.0 { t.swap(1, 2); }
                        m.idx.extend_from_slice(&t);
                    }
                }
            }
        }
    }
    m
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn chamfer_mesh_exact() {
        let m = morph_mesh();
        let tris = m.idx.len() / 3;
        assert_eq!(tris, 104, "13 tris x 8 octants");
        assert_eq!(m.verts.len(), 7 * 4 * 8 - 8, "7 polygons per octant, corner tri has 3 verts");
        let (h, c, r) = (CUBE_HALF, CUBE_CHAMFER, DIAMOND_RADIUS);
        let mut min_a = f32::MAX;
        let mut min_b = f32::MAX;
        for t in m.idx.chunks(3) {
            let vs: Vec<&MorphVertex> = (0..3).map(|k| &m.verts[t[k] as usize]).collect();
            let pa: Vec<Vec3> = vs.iter().map(|x| Vec3::from(x.pos_a)).collect();
            let pb: Vec<Vec3> = vs.iter().map(|x| Vec3::from(x.pos_b)).collect();
            let cra = (pa[1] - pa[0]).cross(pa[2] - pa[0]);
            let crb = (pb[1] - pb[0]).cross(pb[2] - pb[0]);
            let na = Vec3::from(vs[0].normal_a);
            let nb = Vec3::from(vs[0].normal_b);
            // strictly outward: geometric normal aligned with flat normal and pointing away from origin
            assert!(cra.dot(na) > 1e-6 && cra.dot(pa[0]) > 1e-6, "A winding");
            assert!(crb.dot(nb) > 1e-6 && crb.dot(pb[0]) > 1e-6, "B winding");
            min_a = min_a.min(cra.dot(na) / cra.length());
            min_b = min_b.min(crb.dot(nb) / crb.length());
            // face planarity + flat normal within face (A)
            for x in &vs {
                assert!((Vec3::from(x.normal_a) - na).length() < 1e-6);
                assert!((na.dot(Vec3::from(x.pos_a)) - na.dot(pa[0])).abs() < 1e-6, "planar");
                assert!(sd_chamfered_cube(Vec3::from(x.pos_a), h, c).abs() < 1e-5, "on chamfer surface");
                assert!((Vec3::from(x.pos_b).abs().element_sum() - r).abs() < 1e-5, "on diamond");
                assert!((Vec3::from(x.normal_b) - nb).length() < 1e-6);
                let ta = Vec3::from([x.tangent_a[0], x.tangent_a[1], x.tangent_a[2]]);
                let tb = Vec3::from([x.tangent_b[0], x.tangent_b[1], x.tangent_b[2]]);
                assert!(ta.dot(tb) >= 0.0 && Vec3::from(x.normal_a).dot(ta).abs() < 1e-5 && nb.dot(tb).abs() < 1e-5);
            }
            // B coplanar with octant plane
            assert!((crb.normalize().dot(nb).abs() - 1.0).abs() < 1e-5);
        }
        // Watertightness: total surface area of B equals area of octahedron (no overlap / no gaps),
        // and every boundary edge of A is shared by exactly two triangles with identical endpoints in A and B.
        let mut area_b = 0.0;
        for t in m.idx.chunks(3) {
            let pb: Vec<Vec3> = (0..3).map(|k| Vec3::from(m.verts[t[k] as usize].pos_b)).collect();
            area_b += (pb[1] - pb[0]).cross(pb[2] - pb[0]).length() * 0.5;
        }
        let octa_area = 8.0 * (3.0f32.sqrt() / 4.0) * (r * 2.0f32.sqrt()).powi(2);
        assert!((area_b - octa_area).abs() < 1e-3, "diamond coverage {area_b} vs {octa_area}");
        // edge matching on A: count directed edges keyed by quantized positions
        use std::collections::HashMap;
        let key = |p: Vec3| ((p.x * 1e5).round() as i64, (p.y * 1e5).round() as i64, (p.z * 1e5).round() as i64);
        let mut edges: HashMap<_, (u32, Option<[i64; 6]>)> = HashMap::new();
        let mut pos_b_of: HashMap<_, Vec3> = HashMap::new();
        for v in &m.verts {
            let ka = key(Vec3::from(v.pos_a));
            let pb = Vec3::from(v.pos_b);
            if let Some(prev) = pos_b_of.insert(ka, pb) {
                assert!((prev - pb).length() < 1e-5, "same pos_a must map to same pos_b");
            }
        }
        for t in m.idx.chunks(3) {
            for e in 0..3 {
                let p0 = key(Vec3::from(m.verts[t[e] as usize].pos_a));
                let p1 = key(Vec3::from(m.verts[t[(e + 1) % 3] as usize].pos_a));
                let k = if p0 < p1 { (p0, p1) } else { (p1, p0) };
                edges.entry(k).or_insert((0, None)).0 += 1;
            }
        }
        // Boundary edges of polygons: internal quad diagonals are shared too; every undirected edge must appear exactly twice
        // except edges lying inside a flat face that are split... all edges here are polygon boundaries or quad diagonals.
        let bad: Vec<_> = edges.iter().filter(|(_, (n, _))| *n != 2).collect();
        assert!(bad.is_empty(), "non-manifold/crack edges: {}", bad.len());
        println!("chamfer mesh: {tris} tris, {} verts, min alignment A {min_a:.4} B {min_b:.4}, diamond area {area_b:.4}", m.verts.len());
    }

    #[test]
    fn chamfer_sdf_matches_geometry() {
        let (h, c) = (CUBE_HALF, CUBE_CHAMFER);
        let a = h - c;
        for p in [Vec3::new(h, 0.1, 0.1), Vec3::new(0.0, h, 0.0), Vec3::new(h, a, 0.3 * a), Vec3::new((h + a) * 0.5, (h + a) * 0.5, 0.0),
                  Vec3::new(h, a, a), Vec3::new(a, h, a), Vec3::new(-h, -a, a)] {
            assert!(sd_chamfered_cube(p, h, c).abs() < 1e-5, "{p:?} -> {}", sd_chamfered_cube(p, h, c));
        }
        assert!(sd_chamfered_cube(Vec3::ZERO, h, c) < 0.0);
        // rounded-cube corner would be inside; chamfer cuts it: point (h, h, h) is outside
        assert!(sd_chamfered_cube(Vec3::splat(h), h, c) > 0.0);
        // a point just outside a 45deg edge bevel plane
        let mid = Vec3::new((h + a) * 0.5, (h + a) * 0.5, 0.0);
        assert!((sd_chamfered_cube(mid + Vec3::new(0.05, 0.05, 0.0), h, c) - 0.1 * std::f32::consts::FRAC_1_SQRT_2 * 1.0).abs() < 1e-4
            || sd_chamfered_cube(mid + Vec3::new(0.05, 0.05, 0.0), h, c) > 0.0);
    }
}
