//! 2.5D Tiled Forward+ helpers (16x16 screen tiles, 32-bit depth bitmask, 128-light fixed bitmask).

use crate::scene::{LocalLightGpu, FORWARD_PLUS_TILE_SIZE, LIGHT_MASK_WORDS, MAX_LOCAL_LIGHTS};
use glam::{Mat4, Vec3, Vec4};

/// Compute `(tiles_x, tiles_y)` covering a `width x height` framebuffer with 16x16 tiles.
#[inline]
pub fn compute_tile_dims(width: u32, height: u32) -> (u32, u32) {
    let w = width.max(1);
    let h = height.max(1);
    (
        w.div_ceil(FORWARD_PLUS_TILE_SIZE),
        h.div_ceil(FORWARD_PLUS_TILE_SIZE),
    )
}

/// Number of `u32` words required for the per-tile fixed light bitmask buffer (`tiles_x * tiles_y * 4`).
#[inline]
pub fn tile_mask_buffer_len(width: u32, height: u32) -> usize {
    let (tx, ty) = compute_tile_dims(width, height);
    (tx as usize) * (ty as usize) * LIGHT_MASK_WORDS
}

/// Map a linear positive view-space depth `lin_z` into its 32-bit depth slice index `0..=31`
/// over the tile depth interval `[min_z, max_z]`.
#[inline]
pub fn depth_slice_bit(lin_z: f32, min_z: f32, max_z: f32) -> u32 {
    let span = (max_z - min_z).max(1e-4);
    let t = ((lin_z - min_z) / span).clamp(0.0, 1.0);
    ((t * 32.0).floor() as u32).min(31)
}

/// Build the 32-bit `u32` depth bitmask for a light spanning `[z_near, z_far]` against a tile's
/// `[min_z, max_z]` range. Returns `0` if the intervals do not overlap.
#[inline]
pub fn depth_range_bitmask(z_near: f32, z_far: f32, min_z: f32, max_z: f32) -> u32 {
    if z_far < min_z || z_near > max_z {
        return 0;
    }
    let b0 = depth_slice_bit(z_near.max(min_z), min_z, max_z);
    let b1 = depth_slice_bit(z_far.min(max_z), min_z, max_z);
    let lo = b0.min(b1);
    let hi = b0.max(b1);
    let count = hi - lo + 1;
    let ones = if count >= 32 {
        u32::MAX
    } else {
        (1u32 << count) - 1
    };
    ones << lo
}

/// Inputs for CPU reference 2.5D tile light culling.
#[derive(Clone, Copy, Debug)]
pub struct TileCullInput {
    pub view_mat: Mat4,
    pub proj_mat: Mat4,
    pub tile_x: u32,
    pub tile_y: u32,
    pub full_w: u32,
    pub full_h: u32,
    pub min_z: f32,
    pub max_z: f32,
    pub tile_depth_mask: u32,
}

/// CPU reference implementation of 2.5D tile light culling (mirrors `light_cull.wgsl`).
/// Tests each light's bounding sphere against the tile's 4 view-space frustum planes and its
/// 32-bit depth bitmask `tile_depth_mask` over `[min_z, max_z]`.
pub fn cull_lights_25d_tile(
    lights: &[LocalLightGpu],
    input: &TileCullInput,
) -> [u32; LIGHT_MASK_WORDS] {
    let &TileCullInput {
        view_mat,
        proj_mat,
        tile_x,
        tile_y,
        full_w,
        full_h,
        min_z,
        max_z,
        tile_depth_mask,
    } = input;
    let mut out = [0u32; LIGHT_MASK_WORDS];
    if tile_depth_mask == 0 || min_z > max_z {
        return out;
    }
    let fw = full_w.max(1) as f32;
    let fh = full_h.max(1) as f32;
    let x0 = ((tile_x * FORWARD_PLUS_TILE_SIZE) as f32 / fw) * 2.0 - 1.0;
    let x1 = (((tile_x + 1) * FORWARD_PLUS_TILE_SIZE).min(full_w) as f32 / fw) * 2.0 - 1.0;
    let y1 = 1.0 - ((tile_y * FORWARD_PLUS_TILE_SIZE) as f32 / fh) * 2.0;
    let y0 = 1.0 - (((tile_y + 1) * FORWARD_PLUS_TILE_SIZE).min(full_h) as f32 / fh) * 2.0;

    // Extract tile frustum planes in view space from projection matrix rows (Gribb-Hartmann).
    let r0 = Vec4::new(
        proj_mat.x_axis.x,
        proj_mat.y_axis.x,
        proj_mat.z_axis.x,
        proj_mat.w_axis.x,
    );
    let r1 = Vec4::new(
        proj_mat.x_axis.y,
        proj_mat.y_axis.y,
        proj_mat.z_axis.y,
        proj_mat.w_axis.y,
    );
    let r3 = Vec4::new(
        proj_mat.x_axis.w,
        proj_mat.y_axis.w,
        proj_mat.z_axis.w,
        proj_mat.w_axis.w,
    );

    let norm_plane = |p: Vec4| -> Vec3 {
        let n = p.truncate();
        let len = n.length().max(1e-6);
        n / len
    };
    let planes = [
        norm_plane(r0 - r3 * x0), // left:   x >= x0 * w
        norm_plane(r3 * x1 - r0), // right:  x <= x1 * w
        norm_plane(r1 - r3 * y0), // bottom: y >= y0 * w
        norm_plane(r3 * y1 - r1), // top:    y <= y1 * w
    ];

    for (li, l) in lights.iter().take(MAX_LOCAL_LIGHTS).enumerate() {
        let radius = l.pos_range[3];
        if radius <= 0.0 || l.color_int[3] <= 0.0 {
            continue;
        }
        let pos_w = Vec3::new(l.pos_range[0], l.pos_range[1], l.pos_range[2]);
        let pos_v = (view_mat * pos_w.extend(1.0)).truncate();
        let lz = -pos_v.z;
        let lmask = depth_range_bitmask(lz - radius, lz + radius, min_z, max_z);
        if (lmask & tile_depth_mask) == 0 {
            continue;
        }
        let mut inside = true;
        for &n in &planes {
            if n.dot(pos_v) < -radius {
                inside = false;
                break;
            }
        }
        if inside {
            out[li >> 5] |= 1u32 << (li & 31);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scene::LocalLight;

    #[test]
    fn forward_plus_tile_dims_bitmasks_and_25d_cull() {
        assert_eq!(compute_tile_dims(1280, 720), (80, 45));
        assert_eq!(tile_mask_buffer_len(1280, 720), 80 * 45 * LIGHT_MASK_WORDS);
        assert_eq!(depth_slice_bit(2.0, 2.0, 20.0), 0);
        assert_eq!(depth_slice_bit(20.0, 2.0, 20.0), 31);
        assert_eq!(depth_range_bitmask(25.0, 30.0, 2.0, 20.0), 0);
        assert_eq!(depth_range_bitmask(1.0, 25.0, 2.0, 20.0), u32::MAX);

        let view = Mat4::look_to_rh(Vec3::ZERO, Vec3::NEG_Z, Vec3::Y);
        let proj = Mat4::perspective_rh(90.0_f32.to_radians(), 16.0 / 9.0, 0.1, 100.0);
        let tile_depth_mask =
            (1u32 << depth_slice_bit(2.0, 2.0, 20.0)) | (1u32 << depth_slice_bit(20.0, 2.0, 20.0));
        let lights = vec![
            LocalLight {
                intensity: 10.0,
                range: 1.5,
                ..Default::default()
            }
            .to_gpu(Vec3::new(0.0, 0.0, -2.1), Vec3::NEG_Y),
            LocalLight {
                intensity: 10.0,
                range: 1.5,
                ..Default::default()
            }
            .to_gpu(Vec3::new(0.0, 0.0, -11.0), Vec3::NEG_Y),
            LocalLight {
                intensity: 10.0,
                range: 1.5,
                ..Default::default()
            }
            .to_gpu(Vec3::new(40.0, 0.0, -2.1), Vec3::NEG_Y),
            LocalLightGpu::default(),
        ];
        let m = cull_lights_25d_tile(
            &lights,
            &TileCullInput {
                view_mat: view,
                proj_mat: proj,
                tile_x: 40,
                tile_y: 22,
                full_w: 1280,
                full_h: 720,
                min_z: 2.0,
                max_z: 20.0,
                tile_depth_mask,
            },
        );
        assert_eq!(m[0], 1u32);
        let empty = cull_lights_25d_tile(
            &lights,
            &TileCullInput {
                view_mat: view,
                proj_mat: proj,
                tile_x: 40,
                tile_y: 22,
                full_w: 1280,
                full_h: 720,
                min_z: 2.0,
                max_z: 20.0,
                tile_depth_mask: 0,
            },
        );
        assert_eq!(empty, [0; LIGHT_MASK_WORDS]);
    }
}
