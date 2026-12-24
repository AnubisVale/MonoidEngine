//! Analytical narrowphase fast paths: sphere, capsule, and OBB pairs.

use super::*;

#[inline]
pub(super) fn closest_point_on_segment(a: Vec3, b: Vec3, p: Vec3) -> Vec3 {
    let ab = b - a;
    let denom = ab.length_squared();
    if denom <= 1e-12 {
        return a;
    }
    let t = ((p - a).dot(ab) / denom).clamp(0.0, 1.0);
    a + ab * t
}

#[inline]
pub(super) fn sphere_vs_sphere(ca: Vec3, ra: f32, cb: Vec3, rb: f32) -> Option<ContactManifold> {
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
    Some(ContactManifold {
        normal,
        depth,
        point,
    })
}

#[inline]
pub(super) fn sphere_vs_obb(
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
        let normal =
            (axes[0] * n_local.x + axes[1] * n_local.y + axes[2] * n_local.z).normalize_or(Vec3::Y);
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
        Some(ContactManifold {
            normal,
            depth,
            point,
        })
    }
}

/// Exact closest points between two line segments [p1, q1] and [p2, q2].
/// Reference: Christer Ericson, *Real-Time Collision Detection*, §5.1.9 (`ClosestPtSegmentSegment`).
#[inline]
pub(super) fn closest_points_segments(p1: Vec3, q1: Vec3, p2: Vec3, q2: Vec3) -> (Vec3, Vec3) {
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
pub(super) fn capsule_vs_capsule(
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
pub(super) fn closest_point_segment_aabb(a: Vec3, b: Vec3, h: Vec3) -> (Vec3, Vec3, f32) {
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
pub(super) fn capsule_vs_obb(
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
    let to_world_dir =
        |v: Vec3| -> Vec3 { (axes[0] * v.x + axes[1] * v.y + axes[2] * v.z).normalize_or(Vec3::Y) };
    let to_world_pt = |v: Vec3| -> Vec3 { bc + axes[0] * v.x + axes[1] * v.y + axes[2] * v.z };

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
