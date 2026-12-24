//! Procedural mesh engine with generational `MeshHandle` references and a central `MeshAssets` slotmap.

pub mod assets;
pub mod chamfer;
pub mod handle;
pub mod primitives;

pub use assets::{BuiltinMeshes, MeshAsset, MeshAssets, MeshSlotSnapshot, MeshTableSnapshot};
pub use chamfer::{
    generate_chamfer_cube, morph_mesh, sd_chamfered_cube, MorphVertex, CUBE_CHAMFER, CUBE_HALF,
    DIAMOND_RADIUS,
};
pub use handle::MeshHandle;
pub use primitives::{
    generate_box, generate_capsule, generate_cylinder, generate_mesh, generate_quad,
    generate_sphere, Mesh, MeshData, ProceduralMesh,
};

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Vec3;
    use std::collections::HashMap;

    #[test]
    fn chamfer_mesh_exact() {
        let m = morph_mesh();
        let tris = m.idx.len() / 3;
        assert_eq!(tris, 104, "13 tris x 8 octants");
        assert_eq!(
            m.verts.len(),
            7 * 4 * 8 - 8,
            "7 polygons per octant, corner tri has 3 verts"
        );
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
            assert!(cra.dot(na) > 1e-6 && cra.dot(pa[0]) > 1e-6, "A winding");
            assert!(crb.dot(nb) > 1e-6 && crb.dot(pb[0]) > 1e-6, "B winding");
            min_a = min_a.min(cra.dot(na) / cra.length());
            min_b = min_b.min(crb.dot(nb) / crb.length());
            for x in &vs {
                assert!((Vec3::from(x.normal_a) - na).length() < 1e-6);
                assert!(
                    (na.dot(Vec3::from(x.pos_a)) - na.dot(pa[0])).abs() < 1e-6,
                    "planar"
                );
                assert!(
                    sd_chamfered_cube(Vec3::from(x.pos_a), h, c).abs() < 1e-5,
                    "on chamfer surface"
                );
                assert!(
                    (Vec3::from(x.pos_b).abs().element_sum() - r).abs() < 1e-5,
                    "on diamond"
                );
                assert!((Vec3::from(x.normal_b) - nb).length() < 1e-6);
                let ta = Vec3::from([x.tangent_a[0], x.tangent_a[1], x.tangent_a[2]]);
                let tb = Vec3::from([x.tangent_b[0], x.tangent_b[1], x.tangent_b[2]]);
                assert!(
                    ta.dot(tb) >= 0.0
                        && Vec3::from(x.normal_a).dot(ta).abs() < 1e-5
                        && nb.dot(tb).abs() < 1e-5
                );
            }
            assert!((crb.normalize().dot(nb).abs() - 1.0).abs() < 1e-5);
        }
        let mut area_b = 0.0;
        for t in m.idx.chunks(3) {
            let pb: Vec<Vec3> = (0..3)
                .map(|k| Vec3::from(m.verts[t[k] as usize].pos_b))
                .collect();
            area_b += (pb[1] - pb[0]).cross(pb[2] - pb[0]).length() * 0.5;
        }
        let octa_area = 8.0 * (3.0f32.sqrt() / 4.0) * (r * 2.0f32.sqrt()).powi(2);
        assert!(
            (area_b - octa_area).abs() < 1e-3,
            "diamond coverage {area_b} vs {octa_area}"
        );
        let key = |p: Vec3| {
            (
                (p.x * 1e5).round() as i64,
                (p.y * 1e5).round() as i64,
                (p.z * 1e5).round() as i64,
            )
        };
        let mut edges: HashMap<_, u32> = HashMap::new();
        let mut pos_b_of: HashMap<_, Vec3> = HashMap::new();
        for v in &m.verts {
            let ka = key(Vec3::from(v.pos_a));
            let pb = Vec3::from(v.pos_b);
            if let Some(prev) = pos_b_of.insert(ka, pb) {
                assert!(
                    (prev - pb).length() < 1e-5,
                    "same pos_a must map to same pos_b"
                );
            }
        }
        for t in m.idx.chunks(3) {
            for e in 0..3 {
                let p0 = key(Vec3::from(m.verts[t[e] as usize].pos_a));
                let p1 = key(Vec3::from(m.verts[t[(e + 1) % 3] as usize].pos_a));
                let k = if p0 < p1 { (p0, p1) } else { (p1, p0) };
                *edges.entry(k).or_insert(0) += 1;
            }
        }
        let bad: Vec<_> = edges.iter().filter(|(_, &n)| n != 2).collect();
        assert!(bad.is_empty(), "non-manifold/crack edges: {}", bad.len());
    }

    #[test]
    fn chamfer_sdf_matches_geometry() {
        let (h, c) = (CUBE_HALF, CUBE_CHAMFER);
        let a = h - c;
        for p in [
            Vec3::new(h, 0.1, 0.1),
            Vec3::new(0.0, h, 0.0),
            Vec3::new(h, a, 0.3 * a),
            Vec3::new((h + a) * 0.5, (h + a) * 0.5, 0.0),
            Vec3::new(h, a, a),
            Vec3::new(a, h, a),
            Vec3::new(-h, -a, a),
        ] {
            assert!(
                sd_chamfered_cube(p, h, c).abs() < 1e-5,
                "{p:?} -> {}",
                sd_chamfered_cube(p, h, c)
            );
        }
        assert!(sd_chamfered_cube(Vec3::ZERO, h, c) < 0.0);
        assert!(sd_chamfered_cube(Vec3::splat(h), h, c) > 0.0);
    }

    #[test]
    fn mesh_assets_slotmap_generational_lifecycle() {
        assert_eq!(std::mem::size_of::<MeshHandle>(), 8);
        assert!(!MeshHandle::INVALID.is_valid());
        assert!(!MeshHandle::default().is_valid());

        let mut assets = MeshAssets::new();
        assert_eq!(assets.len(), 6);
        assert_eq!(assets.find_by_name("Box"), Some(assets.builtins.unit_box));
        assert_eq!(assets.find_by_name("Quad"), Some(assets.builtins.quad));
        assert_eq!(
            assets.find_by_name("Cylinder"),
            Some(assets.builtins.cylinder)
        );
        assert_eq!(assets.find_by_name("Sphere"), Some(assets.builtins.sphere));
        assert_eq!(
            assets.find_by_name("Capsule"),
            Some(assets.builtins.capsule)
        );
        assert_eq!(
            assets.find_by_name("ChamferCube"),
            Some(assets.builtins.chamfer_cube)
        );

        let rev0 = assets.revision();
        let h1 = assets.insert_procedural(
            "CustomBox",
            ProceduralMesh::Box {
                half_extents: Vec3::new(1.0, 2.0, 3.0),
            },
        );
        assert!(h1.is_valid());
        assert!(assets.revision() > rev0);
        assert_eq!(assets.find_by_name("CustomBox"), Some(h1));
        assert_eq!(
            assets.get(h1).unwrap().mesh_data().bounds_max,
            Vec3::new(1.0, 2.0, 3.0)
        );

        // Replace in place bumps revision while keeping handle valid
        let rev1 = assets.revision();
        let desc2 = ProceduralMesh::Sphere {
            radius: 2.0,
            rings: 10,
            segments: 16,
        };
        assert!(assets.replace(h1, desc2, generate_mesh(desc2)));
        assert!(assets.revision() > rev1);
        assert_eq!(assets.get(h1).unwrap().desc, desc2);
        assert_eq!(assets.get(h1).unwrap().revision, assets.revision());

        // get_mut bumps revision
        let rev2 = assets.revision();
        {
            let m = assets.get_mut(h1).unwrap();
            m.name = "CustomSphere".to_string();
        }
        assert!(assets.revision() > rev2);

        // Snapshot caching reuses Arc when revision is unchanged
        let snap1 = assets.snapshot();
        let snap2 = assets.snapshot();
        assert!(std::sync::Arc::ptr_eq(&snap1, &snap2));

        // Remove invalidates h1; reusing slot bumps generation
        assert!(assets.remove(h1));
        assert!(assets.get(h1).is_none());
        assert!(!assets.remove(h1));
        assert!(!assets.replace(h1, desc2, generate_mesh(desc2)));
        assert!(assets.get_mut(h1).is_none());

        let h2 = assets.insert_procedural("ReusedSlot", ProceduralMesh::UNIT_BOX);
        assert_eq!(h2.index, h1.index, "free list reuses slot index");
        assert!(h2.generation > h1.generation, "slot reuse bumps generation");
        assert!(
            assets.get(h1).is_none(),
            "stale handle must remain None after slot reuse"
        );
        assert!(assets.get(h2).is_some());
        assert_eq!(assets.handle_for_slot(h2.index), Some(h2));
        assert_eq!(assets.iter().count(), assets.len());
    }

    #[test]
    fn all_procedural_mesh_generators_valid_bounds_normals_and_winding() {
        let cases: &[(ProceduralMesh, Vec3, Vec3)] = &[
            (
                ProceduralMesh::Box {
                    half_extents: Vec3::splat(0.5),
                },
                Vec3::splat(-0.5),
                Vec3::splat(0.5),
            ),
            (
                ProceduralMesh::Quad {
                    width: 4.0,
                    depth: 2.0,
                },
                Vec3::new(-2.0, 0.0, -1.0),
                Vec3::new(2.0, 0.0, 1.0),
            ),
            (
                ProceduralMesh::Cylinder {
                    radius: 0.5,
                    height: 2.0,
                    segments: 24,
                },
                Vec3::new(-0.5, -1.0, -0.5),
                Vec3::new(0.5, 1.0, 0.5),
            ),
            (
                ProceduralMesh::Sphere {
                    radius: 1.0,
                    rings: 16,
                    segments: 24,
                },
                Vec3::splat(-1.0),
                Vec3::splat(1.0),
            ),
            (
                ProceduralMesh::Capsule {
                    radius: 0.5,
                    half_height: 1.0,
                    rings: 8,
                    segments: 24,
                },
                Vec3::new(-0.5, -1.5, -0.5),
                Vec3::new(0.5, 1.5, 0.5),
            ),
            (
                ProceduralMesh::ChamferCube { morph: 0.0 },
                Vec3::splat(-CUBE_HALF),
                Vec3::splat(CUBE_HALF),
            ),
            (
                ProceduralMesh::ChamferCube { morph: 0.5 },
                Vec3::splat(-1.1),
                Vec3::splat(1.1),
            ),
        ];

        for &(desc, exp_min, exp_max) in cases {
            let m = generate_mesh(desc);
            assert!(
                !m.vertices().is_empty(),
                "{:?} empty vertices",
                desc.kind_name()
            );
            assert!(
                !m.indices().is_empty() && m.index_count() % 3 == 0,
                "{:?} invalid indices",
                desc.kind_name()
            );
            assert!(m.triangle_count() > 0);
            for &ix in m.indices() {
                assert!(
                    (ix as usize) < m.vertex_count(),
                    "{:?} index out of bounds",
                    desc.kind_name()
                );
            }
            // Unit-length normals and orthogonal unit tangents
            for v in m.vertices() {
                let n = Vec3::from(v.normal_a);
                let t = Vec3::new(v.tangent_a[0], v.tangent_a[1], v.tangent_a[2]);
                assert!(
                    (n.length() - 1.0).abs() < 1e-4,
                    "{:?} non-unit normal {n:?}",
                    desc.kind_name()
                );
                assert!(
                    (t.length() - 1.0).abs() < 1e-4,
                    "{:?} non-unit tangent {t:?}",
                    desc.kind_name()
                );
                assert!(
                    n.dot(t).abs() < 1e-4,
                    "{:?} tangent not orthogonal to normal",
                    desc.kind_name()
                );
            }
            // Outward winding check for non-degenerate triangles
            for tri in m.indices().chunks_exact(3) {
                let p0 = Vec3::from(m.verts[tri[0] as usize].pos_a);
                let p1 = Vec3::from(m.verts[tri[1] as usize].pos_a);
                let p2 = Vec3::from(m.verts[tri[2] as usize].pos_a);
                let cr = (p1 - p0).cross(p2 - p0);
                if cr.length_squared() > 1e-10 {
                    let avg_n = (Vec3::from(m.verts[tri[0] as usize].normal_a)
                        + Vec3::from(m.verts[tri[1] as usize].normal_a)
                        + Vec3::from(m.verts[tri[2] as usize].normal_a))
                    .normalize();
                    assert!(
                        cr.dot(avg_n) > 0.0,
                        "{:?} inverted triangle winding",
                        desc.kind_name()
                    );
                }
            }
            // Exact bounding box check (except morph=0.5 which is approximate bound check)
            if !matches!(desc, ProceduralMesh::ChamferCube { morph } if morph > 0.0) {
                assert!(
                    (m.bounds_min - exp_min).abs().max_element() < 1e-3,
                    "{:?} bounds_min {:?} vs {:?}",
                    desc.kind_name(),
                    m.bounds_min,
                    exp_min
                );
                assert!(
                    (m.bounds_max - exp_max).abs().max_element() < 1e-3,
                    "{:?} bounds_max {:?} vs {:?}",
                    desc.kind_name(),
                    m.bounds_max,
                    exp_max
                );
            }
        }

        // Pure unit Box specifically has 24 vertices, 12 triangles, exact [-0.5, 0.5]^3
        let unit_box = generate_box(Vec3::splat(0.5));
        assert_eq!(unit_box.vertex_count(), 24);
        assert_eq!(unit_box.triangle_count(), 12);
        assert_eq!(unit_box.bounds_min, Vec3::splat(-0.5));
        assert_eq!(unit_box.bounds_max, Vec3::splat(0.5));
    }
}
