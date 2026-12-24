//! Procedural indexed triangle mesh generators (`Box`, `Quad`, `Cylinder`, `Sphere`, `Capsule`, `ChamferCube`).

use std::f32::consts::{FRAC_PI_2, PI, TAU};

use glam::Vec3;

use super::chamfer::{generate_chamfer_cube, tangent_on, MorphVertex};

/// Indexed triangle mesh with exact local-space bounding box.
#[derive(Clone, Debug)]
pub struct MeshData {
    pub verts: Vec<MorphVertex>,
    pub idx: Vec<u32>,
    pub bounds_min: Vec3,
    pub bounds_max: Vec3,
}

impl MeshData {
    /// Construct `MeshData` and compute exact local-space AABB bounds from `pos_a`.
    pub fn from_parts(verts: Vec<MorphVertex>, idx: Vec<u32>) -> Self {
        let mut bounds_min = Vec3::splat(f32::INFINITY);
        let mut bounds_max = Vec3::splat(f32::NEG_INFINITY);
        for v in &verts {
            let p = Vec3::from(v.pos_a);
            bounds_min = bounds_min.min(p);
            bounds_max = bounds_max.max(p);
        }
        if verts.is_empty() {
            bounds_min = Vec3::ZERO;
            bounds_max = Vec3::ZERO;
        }
        Self {
            verts,
            idx,
            bounds_min,
            bounds_max,
        }
    }

    #[inline]
    pub fn vertices(&self) -> &[MorphVertex] {
        &self.verts
    }

    #[inline]
    pub fn indices(&self) -> &[u32] {
        &self.idx
    }

    #[inline]
    pub fn vertex_count(&self) -> usize {
        self.verts.len()
    }

    #[inline]
    pub fn index_count(&self) -> usize {
        self.idx.len()
    }

    #[inline]
    pub fn triangle_count(&self) -> usize {
        self.idx.len() / 3
    }
}

/// Compatibility alias for code referring to `mesh::Mesh`.
pub type Mesh = MeshData;

/// Declarative descriptor for procedural mesh generation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ProceduralMesh {
    /// Pure sharp axis-aligned box spanning `[-half_extents, +half_extents]` (default `0.5` -> 1x1x1 m cube).
    Box { half_extents: Vec3 },
    /// Horizontal XZ quad centered at the origin with outward `+Y` normal.
    Quad { width: f32, depth: f32 },
    /// Vertical Y-axis cylinder with smooth radial side normals and flat top/bottom caps.
    Cylinder {
        radius: f32,
        height: f32,
        segments: u32,
    },
    /// UV sphere centered at the origin with outward unit normals.
    Sphere {
        radius: f32,
        rings: u32,
        segments: u32,
    },
    /// Vertical Y-axis capsule (hemispheres + cylinder body, total height `2 * (half_height + radius)`).
    Capsule {
        radius: f32,
        half_height: f32,
        rings: u32,
        segments: u32,
    },
    /// 26-face chamfered cube <-> 8-face diamond morph mesh.
    ChamferCube { morph: f32 },
}

impl ProceduralMesh {
    /// Unit 1x1x1 m sharp cube (`half_extents = [0.5, 0.5, 0.5]`).
    pub const UNIT_BOX: Self = Self::Box {
        half_extents: Vec3::splat(0.5),
    };

    /// Short human-readable kind name.
    pub fn kind_name(&self) -> &'static str {
        match self {
            Self::Box { .. } => "Box",
            Self::Quad { .. } => "Quad",
            Self::Cylinder { .. } => "Cylinder",
            Self::Sphere { .. } => "Sphere",
            Self::Capsule { .. } => "Capsule",
            Self::ChamferCube { .. } => "ChamferCube",
        }
    }
}

/// Generate an indexed triangle `MeshData` from a `ProceduralMesh` descriptor.
pub fn generate_mesh(desc: ProceduralMesh) -> MeshData {
    match desc {
        ProceduralMesh::Box { half_extents } => generate_box(half_extents),
        ProceduralMesh::Quad { width, depth } => generate_quad(width, depth),
        ProceduralMesh::Cylinder {
            radius,
            height,
            segments,
        } => generate_cylinder(radius, height, segments),
        ProceduralMesh::Sphere {
            radius,
            rings,
            segments,
        } => generate_sphere(radius, rings, segments),
        ProceduralMesh::Capsule {
            radius,
            half_height,
            rings,
            segments,
        } => generate_capsule(radius, half_height, rings, segments),
        ProceduralMesh::ChamferCube { morph } => generate_chamfer_cube(morph),
    }
}

/// Generate a pure sharp box spanning `[-h, +h]` with 24 vertices, 12 triangles, exact flat face normals,
/// orthogonal tangents, and crisp `[0, 1]` per-face UVs.
pub fn generate_box(half_extents: Vec3) -> MeshData {
    let h = half_extents.abs().max(Vec3::splat(1e-4));
    let (hx, hy, hz) = (h.x, h.y, h.z);
    // 6 faces: (4 CCW corners viewed from outside, outward normal, tangent)
    let faces: [([Vec3; 4], Vec3, Vec3); 6] = [
        // +X
        (
            [
                Vec3::new(hx, -hy, hz),
                Vec3::new(hx, -hy, -hz),
                Vec3::new(hx, hy, -hz),
                Vec3::new(hx, hy, hz),
            ],
            Vec3::X,
            Vec3::NEG_Z,
        ),
        // -X
        (
            [
                Vec3::new(-hx, -hy, -hz),
                Vec3::new(-hx, -hy, hz),
                Vec3::new(-hx, hy, hz),
                Vec3::new(-hx, hy, -hz),
            ],
            Vec3::NEG_X,
            Vec3::Z,
        ),
        // +Y
        (
            [
                Vec3::new(-hx, hy, hz),
                Vec3::new(hx, hy, hz),
                Vec3::new(hx, hy, -hz),
                Vec3::new(-hx, hy, -hz),
            ],
            Vec3::Y,
            Vec3::X,
        ),
        // -Y
        (
            [
                Vec3::new(-hx, -hy, -hz),
                Vec3::new(hx, -hy, -hz),
                Vec3::new(hx, -hy, hz),
                Vec3::new(-hx, -hy, hz),
            ],
            Vec3::NEG_Y,
            Vec3::X,
        ),
        // +Z
        (
            [
                Vec3::new(-hx, -hy, hz),
                Vec3::new(hx, -hy, hz),
                Vec3::new(hx, hy, hz),
                Vec3::new(-hx, hy, hz),
            ],
            Vec3::Z,
            Vec3::X,
        ),
        // -Z
        (
            [
                Vec3::new(hx, -hy, -hz),
                Vec3::new(-hx, -hy, -hz),
                Vec3::new(-hx, hy, -hz),
                Vec3::new(hx, hy, -hz),
            ],
            Vec3::NEG_Z,
            Vec3::NEG_X,
        ),
    ];
    let uvs = [[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]];
    let mut verts = Vec::with_capacity(24);
    let mut idx = Vec::with_capacity(36);
    for (corners, n, t) in faces {
        let base = verts.len() as u32;
        for (k, p) in corners.into_iter().enumerate() {
            verts.push(MorphVertex::static_vert(p, n, t, 1.0, uvs[k]));
        }
        idx.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }
    MeshData::from_parts(verts, idx)
}

/// Generate a horizontal XZ quad centered at the origin with outward `+Y` normal.
pub fn generate_quad(width: f32, depth: f32) -> MeshData {
    let hw = (width.abs() * 0.5).max(1e-4);
    let hd = (depth.abs() * 0.5).max(1e-4);
    let n = Vec3::Y;
    let t = Vec3::X;
    let verts = vec![
        MorphVertex::static_vert(Vec3::new(-hw, 0.0, hd), n, t, 1.0, [0.0, 1.0]),
        MorphVertex::static_vert(Vec3::new(hw, 0.0, hd), n, t, 1.0, [1.0, 1.0]),
        MorphVertex::static_vert(Vec3::new(hw, 0.0, -hd), n, t, 1.0, [1.0, 0.0]),
        MorphVertex::static_vert(Vec3::new(-hw, 0.0, -hd), n, t, 1.0, [0.0, 0.0]),
    ];
    let idx = vec![0, 1, 2, 0, 2, 3];
    MeshData::from_parts(verts, idx)
}

/// Generate a Y-axis cylinder with smooth side normals and flat top/bottom caps.
pub fn generate_cylinder(radius: f32, height: f32, segments: u32) -> MeshData {
    let r = radius.abs().max(1e-4);
    let hh = (height.abs() * 0.5).max(1e-4);
    let segs = segments.max(3);
    let mut verts = Vec::with_capacity(((segs + 1) * 4 + 2) as usize);
    let mut idx = Vec::with_capacity((segs * 12) as usize);

    // Side wall: two rings (bottom at -hh, top at +hh) with smooth radial normals.
    let side_base = verts.len() as u32;
    for i in 0..=segs {
        let u = i as f32 / segs as f32;
        let theta = u * TAU;
        let (st, ct) = theta.sin_cos();
        let n = Vec3::new(ct, 0.0, st);
        let t = Vec3::new(-st, 0.0, ct);
        verts.push(MorphVertex::static_vert(
            Vec3::new(r * ct, -hh, r * st),
            n,
            t,
            1.0,
            [u, 1.0],
        ));
        verts.push(MorphVertex::static_vert(
            Vec3::new(r * ct, hh, r * st),
            n,
            t,
            1.0,
            [u, 0.0],
        ));
    }
    for i in 0..segs {
        let a = side_base + i * 2;
        let b = a + 1;
        let c = a + 2;
        let d = a + 3;
        // Outward CCW viewed from outside (+radial): (a -> b -> c) has (b-a) x (c-a) pointing +radial
        idx.extend_from_slice(&[a, b, c, c, b, d]);
    }

    // Top cap (+Y)
    let top_center = verts.len() as u32;
    verts.push(MorphVertex::static_vert(
        Vec3::new(0.0, hh, 0.0),
        Vec3::Y,
        Vec3::X,
        1.0,
        [0.5, 0.5],
    ));
    let top_ring = verts.len() as u32;
    for i in 0..=segs {
        let theta = (i as f32 / segs as f32) * TAU;
        let (st, ct) = theta.sin_cos();
        verts.push(MorphVertex::static_vert(
            Vec3::new(r * ct, hh, r * st),
            Vec3::Y,
            Vec3::X,
            1.0,
            [0.5 + 0.5 * ct, 0.5 + 0.5 * st],
        ));
    }
    for i in 0..segs {
        // CCW from +Y: center -> next -> cur
        idx.extend_from_slice(&[top_center, top_ring + i + 1, top_ring + i]);
    }

    // Bottom cap (-Y)
    let bot_center = verts.len() as u32;
    verts.push(MorphVertex::static_vert(
        Vec3::new(0.0, -hh, 0.0),
        Vec3::NEG_Y,
        Vec3::X,
        1.0,
        [0.5, 0.5],
    ));
    let bot_ring = verts.len() as u32;
    for i in 0..=segs {
        let theta = (i as f32 / segs as f32) * TAU;
        let (st, ct) = theta.sin_cos();
        verts.push(MorphVertex::static_vert(
            Vec3::new(r * ct, -hh, r * st),
            Vec3::NEG_Y,
            Vec3::X,
            1.0,
            [0.5 + 0.5 * ct, 0.5 - 0.5 * st],
        ));
    }
    for i in 0..segs {
        // CCW from -Y: center -> cur -> next
        idx.extend_from_slice(&[bot_center, bot_ring + i, bot_ring + i + 1]);
    }

    MeshData::from_parts(verts, idx)
}

/// Generate a UV sphere centered at the origin with outward unit normals.
pub fn generate_sphere(radius: f32, rings: u32, segments: u32) -> MeshData {
    let r = radius.abs().max(1e-4);
    let rings = rings.max(2);
    let segs = segments.max(3);
    let stride = segs + 1;
    let mut verts = Vec::with_capacity(((rings + 1) * stride) as usize);
    let mut idx = Vec::with_capacity((rings * segs * 6) as usize);

    for j in 0..=rings {
        let v = j as f32 / rings as f32;
        let phi = v * PI; // 0 (+Y pole) -> PI (-Y pole)
        let (sp, cp) = phi.sin_cos();
        for i in 0..=segs {
            let u = i as f32 / segs as f32;
            let theta = u * TAU;
            let (st, ct) = theta.sin_cos();
            let n = Vec3::new(sp * ct, cp, sp * st).normalize();
            let t = tangent_on(n, Vec3::new(-st, 0.0, ct));
            verts.push(MorphVertex::static_vert(n * r, n, t, 1.0, [u, v]));
        }
    }

    for j in 0..rings {
        for i in 0..segs {
            let a = j * stride + i;
            let b = a + 1;
            let c = a + stride;
            let d = c + 1;
            if j > 0 {
                idx.extend_from_slice(&[a, b, c]);
            }
            if j + 1 < rings {
                idx.extend_from_slice(&[b, d, c]);
            }
        }
    }

    MeshData::from_parts(verts, idx)
}

/// Generate a Y-axis capsule (top hemisphere + cylinder body + bottom hemisphere).
pub fn generate_capsule(radius: f32, half_height: f32, rings: u32, segments: u32) -> MeshData {
    let r = radius.abs().max(1e-4);
    let hh = half_height.abs();
    let hemi_rings = rings.max(2);
    let segs = segments.max(3);
    let stride = segs + 1;

    // Profile latitude rings from +Y pole down to -Y pole:
    // Top hemisphere: hemi_rings + 1 rings (phi in [0, PI/2], y_offset = +hh)
    // Bottom hemisphere: hemi_rings + 1 rings (phi in [PI/2, PI], y_offset = -hh)
    let mut profile: Vec<(f32, f32, f32, f32)> =
        Vec::with_capacity(((hemi_rings + 1) * 2) as usize);
    let total_rows = hemi_rings * 2 + 1;
    for j in 0..=hemi_rings {
        let phi = (j as f32 / hemi_rings as f32) * FRAC_PI_2;
        let (sp, cp) = phi.sin_cos();
        let v = j as f32 / total_rows as f32;
        profile.push((r * sp, hh + r * cp, sp, cp));
        let _ = v;
    }
    for j in 0..=hemi_rings {
        let phi = FRAC_PI_2 + (j as f32 / hemi_rings as f32) * FRAC_PI_2;
        let (sp, cp) = phi.sin_cos();
        profile.push((r * sp, -hh + r * cp, sp, cp));
    }

    let row_count = profile.len() as u32;
    let mut verts = Vec::with_capacity((row_count * stride) as usize);
    let mut idx = Vec::with_capacity(((row_count - 1) * segs * 6) as usize);

    for (row, &(ring_r, y, nr, ny)) in profile.iter().enumerate() {
        let v = row as f32 / (row_count - 1).max(1) as f32;
        for i in 0..=segs {
            let u = i as f32 / segs as f32;
            let theta = u * TAU;
            let (st, ct) = theta.sin_cos();
            let pos = Vec3::new(ring_r * ct, y, ring_r * st);
            let n = Vec3::new(nr * ct, ny, nr * st).normalize();
            let t = tangent_on(n, Vec3::new(-st, 0.0, ct));
            verts.push(MorphVertex::static_vert(pos, n, t, 1.0, [u, v]));
        }
    }

    for j in 0..(row_count - 1) {
        for i in 0..segs {
            let a = j * stride + i;
            let b = a + 1;
            let c = a + stride;
            let d = c + 1;
            if j > 0 {
                idx.extend_from_slice(&[a, b, c]);
            }
            if j + 1 < row_count - 1 {
                idx.extend_from_slice(&[b, d, c]);
            }
        }
    }

    MeshData::from_parts(verts, idx)
}
