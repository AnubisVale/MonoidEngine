//! Chamfered cube <-> 8-face diamond morph mesh and exact SDF.

use glam::Vec3;

use super::primitives::MeshData;

/// Vertex format shared by all procedural meshes and the PBR forward shader.
///
/// For static procedural meshes (`Box`, `Quad`, `Cylinder`, `Sphere`, `Capsule`),
/// target B equals target A so `morph` interpolation is an exact identity.
/// For `ChamferCube`, target A is the 26-face chamfered cube and target B is the 8-face diamond.
#[repr(C)]
#[derive(Clone, Copy, Debug, bytemuck::Pod, bytemuck::Zeroable)]
pub struct MorphVertex {
    pub pos_a: [f32; 3],
    pub normal_a: [f32; 3],
    pub tangent_a: [f32; 4],
    pub pos_b: [f32; 3],
    pub normal_b: [f32; 3],
    pub tangent_b: [f32; 4],
    pub uv: [f32; 2],
}

impl MorphVertex {
    /// Construct a static (non-morphing) vertex with identical target A and target B poses.
    #[inline]
    pub fn static_vert(
        pos: Vec3,
        normal: Vec3,
        tangent: Vec3,
        handedness: f32,
        uv: [f32; 2],
    ) -> Self {
        let p = pos.to_array();
        let n = normal.to_array();
        let t = [tangent.x, tangent.y, tangent.z, handedness];
        Self {
            pos_a: p,
            normal_a: n,
            tangent_a: t,
            pos_b: p,
            normal_b: n,
            tangent_b: t,
            uv,
        }
    }
}

pub const CUBE_HALF: f32 = 0.72;
pub const CUBE_CHAMFER: f32 = 0.14;
pub const DIAMOND_RADIUS: f32 = 1.08;

/// Exact signed distance to the convex 26-face chamfered cube (half extent `h`, chamfer width `c`).
pub fn sd_chamfered_cube(p: Vec3, h: f32, c: f32) -> f32 {
    let q = p.abs();
    let d_face = q.max_element() - h;
    let d_edge = ((q.x + q.y).max(q.y + q.z).max(q.z + q.x) - (2.0 * h - c))
        * std::f32::consts::FRAC_1_SQRT_2;
    let d_corner = (q.x + q.y + q.z - (3.0 * h - 2.0 * c)) / 3.0f32.sqrt();
    d_face.max(d_edge).max(d_corner)
}

pub(crate) fn tangent_on(n: Vec3, hint: Vec3) -> Vec3 {
    let t = hint - n * n.dot(hint);
    if t.length_squared() > 1e-10 {
        t.normalize()
    } else {
        let alt = if n.x.abs() < 0.9 { Vec3::X } else { Vec3::Y };
        (alt - n * n.dot(alt)).normalize()
    }
}

/// Project onto the octant plane `|x|+|y|+|z| = R` along the L1 radial direction.
fn to_diamond(p: Vec3, r: f32) -> Vec3 {
    p * (r / p.abs().element_sum())
}

/// Exact chamfered cube <-> 8-face diamond morph mesh: 7 flat polygons per octant x 8 octants = 104 triangles.
/// Every polygon owns its vertices, so every face (main, edge bevel, corner) is perfectly flat-shaded.
pub fn morph_mesh() -> MeshData {
    generate_chamfer_cube(0.0)
}

/// Generate the chamfered cube <-> diamond mesh with an optional baked initial morph factor in `[0, 1]`.
/// When `morph == 0.0`, target A is the chamfered cube and target B is the diamond for live GPU morphing.
pub fn generate_chamfer_cube(morph: f32) -> MeshData {
    let m_bake = morph.clamp(0.0, 1.0);
    let h = CUBE_HALF;
    let a = CUBE_HALF - CUBE_CHAMFER;
    let v = |x: f32, y: f32, z: f32| Vec3::new(x, y, z);
    let polys: Vec<(Vec<Vec3>, Vec3)> = vec![
        (
            vec![v(h, 0.0, 0.0), v(h, a, 0.0), v(h, a, a), v(h, 0.0, a)],
            Vec3::X,
        ),
        (
            vec![v(0.0, h, 0.0), v(0.0, h, a), v(a, h, a), v(a, h, 0.0)],
            Vec3::Y,
        ),
        (
            vec![v(0.0, 0.0, h), v(a, 0.0, h), v(a, a, h), v(0.0, a, h)],
            Vec3::Z,
        ),
        (
            vec![v(h, a, 0.0), v(a, h, 0.0), v(a, h, a), v(h, a, a)],
            Vec3::new(1.0, 1.0, 0.0).normalize(),
        ),
        (
            vec![v(0.0, h, a), v(0.0, a, h), v(a, a, h), v(a, h, a)],
            Vec3::new(0.0, 1.0, 1.0).normalize(),
        ),
        (
            vec![v(a, 0.0, h), v(h, 0.0, a), v(h, a, a), v(a, a, h)],
            Vec3::new(1.0, 0.0, 1.0).normalize(),
        ),
        (
            vec![v(h, a, a), v(a, h, a), v(a, a, h)],
            Vec3::ONE.normalize(),
        ),
    ];
    let mut verts = Vec::with_capacity(216);
    let mut idx = Vec::with_capacity(312);
    for sx in [-1.0f32, 1.0] {
        for sy in [-1.0f32, 1.0] {
            for sz in [-1.0f32, 1.0] {
                let s = Vec3::new(sx, sy, sz);
                let nb = s.normalize();
                let tb = tangent_on(nb, Vec3::new(sx, 0.0, 0.0));
                for (pts, n) in &polys {
                    let na = (*n * s).normalize();
                    let mut ta = tangent_on(na, tb);
                    if ta.dot(tb) < 0.0 {
                        ta = -ta;
                    }
                    let base = verts.len() as u32;
                    for (k, p) in pts.iter().enumerate() {
                        let pa_raw = *p * s;
                        let pb = to_diamond(pa_raw, DIAMOND_RADIUS);
                        let (pa, n_out, t_out) = if m_bake > 0.0 {
                            let n_interp = na.lerp(nb, m_bake).normalize();
                            let t_interp = tangent_on(n_interp, ta.lerp(tb, m_bake));
                            (pa_raw.lerp(pb, m_bake), n_interp, t_interp)
                        } else {
                            (pa_raw, na, ta)
                        };
                        verts.push(MorphVertex {
                            pos_a: pa.to_array(),
                            normal_a: n_out.to_array(),
                            tangent_a: [t_out.x, t_out.y, t_out.z, 1.0],
                            pos_b: pb.to_array(),
                            normal_b: nb.to_array(),
                            tangent_b: [tb.x, tb.y, tb.z, 1.0],
                            uv: [k as f32 / pts.len() as f32, 0.0],
                        });
                    }
                    let mut tris: Vec<[u32; 3]> = vec![[base, base + 1, base + 2]];
                    if pts.len() == 4 {
                        tris.push([base, base + 2, base + 3]);
                    }
                    for mut t in tris {
                        let p = |k: usize| Vec3::from(verts[t[k] as usize].pos_a);
                        let cr = (p(1) - p(0)).cross(p(2) - p(0));
                        if cr.dot(na) < 0.0 {
                            t.swap(1, 2);
                        }
                        idx.extend_from_slice(&t);
                    }
                }
            }
        }
    }
    MeshData::from_parts(verts, idx)
}
