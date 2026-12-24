//! 4-level power-of-two (POT) world-locked toroidal VX clipmaps (16 m -> 32 m -> 64 m -> 128 m).
//!
//! Each level is a 32x32x32 Rgba16Float 3D texture whose voxel size doubles exactly by 2x per level
//! (0.5 m, 1.0 m, 2.0 m, 4.0 m at default 16 m L0 base extent and 1.0x gi_scale), with coarse mips
//! on L3 (32 -> 16 -> 8 -> 4) for wide horizon/sky cones.

use glam::Vec3;

/// Number of nested power-of-two toroidal clipmap levels (L0..L3).
pub const CLIPMAP_LEVELS: usize = 4;
/// Per-level 3D voxel resolution (32x32x32).
pub const VOXEL_DIM: u32 = 32;
/// Number of mip levels on the outermost clipmap L3 (32 -> 16 -> 8 -> 4).
pub const CLIPMAP_L3_MIPS: u32 = 4;

/// World-space extent of clipmap level `level` (0..4) given the effective L0 base extent.
#[inline]
pub fn clipmap_level_extent(eff_l0_extent: f32, level: usize) -> f32 {
    let shift = level.min(CLIPMAP_LEVELS - 1) as u32;
    eff_l0_extent * (1u32 << shift) as f32
}

/// World-space voxel edge length of clipmap level `level` (0..4).
#[inline]
pub fn clipmap_level_voxel_size(eff_l0_extent: f32, level: usize) -> f32 {
    (clipmap_level_extent(eff_l0_extent, level) / VOXEL_DIM as f32).max(1e-5)
}

/// Continuous clipmap level selection from cone diameter and L0 voxel size:
/// `clamp(log2(max(1, cone_diameter / v0)), 0, 3)`.
#[inline]
pub fn select_clipmap_level(cone_diameter: f32, v0: f32) -> f32 {
    let ratio = (cone_diameter / v0.max(1e-5)).max(1.0);
    ratio.log2().clamp(0.0, (CLIPMAP_LEVELS - 1) as f32)
}

/// Integer world-space minimum voxel cell `origin_cell` for an active 32^3 toroidal clipmap window
/// `[origin_cell, origin_cell + 32)` with +0.22*extent forward frustum bias.
#[inline]
pub fn compute_voxel_origin_cell(eye: Vec3, fwd: Vec3, eff_extent: f32) -> [i32; 3] {
    let voxel_size = (eff_extent / VOXEL_DIM as f32).max(1e-5);
    let target = eye + fwd.normalize_or_zero() * (eff_extent * 0.22);
    let desired_min = target - Vec3::splat(eff_extent * 0.5);
    [
        (desired_min.x / voxel_size).floor() as i32,
        (desired_min.y / voxel_size).floor() as i32,
        (desired_min.z / voxel_size).floor() as i32,
    ]
}

/// Center of the active world-locked toroidal clipmap window `[origin_cell, origin_cell + 32)`.
/// Exact integer cell alignment: `world_min = voxel_center - 0.5 * eff_extent = origin_cell * voxel_size`.
#[inline]
pub fn compute_snapped_voxel_center(eye: Vec3, fwd: Vec3, eff_extent: f32) -> Vec3 {
    let voxel_size = (eff_extent / VOXEL_DIM as f32).max(1e-5);
    let origin = compute_voxel_origin_cell(eye, fwd, eff_extent);
    let half_dim = (VOXEL_DIM / 2) as f32;
    Vec3::new(
        (origin[0] as f32 + half_dim) * voxel_size,
        (origin[1] as f32 + half_dim) * voxel_size,
        (origin[2] as f32 + half_dim) * voxel_size,
    )
}

/// Bijection mapping a toroidal mip-0 storage texel `tid in [0, 32)^3` to its unique world-space
/// integer cell `wc in [origin_cell, origin_cell + 32)` such that `(wc as u32) & 31 == tid`.
#[inline]
pub fn toroidal_texel_to_world_cell(tid: [u32; 3], origin_cell: [i32; 3]) -> [i32; 3] {
    let mask = VOXEL_DIM - 1;
    let map = |t: u32, o: i32| -> i32 {
        let off = t.wrapping_sub(o as u32) & mask;
        o.wrapping_add(off as i32)
    };
    [
        map(tid[0], origin_cell[0]),
        map(tid[1], origin_cell[1]),
        map(tid[2], origin_cell[2]),
    ]
}

/// World-locked toroidal texel index for world cell `wc` at mip level `mip` (`0..CLIPMAP_L3_MIPS`).
/// Invariant to `origin_cell`: child `(wc >> (m-1)) & (2*dim - 1)` always maps to `2 * tid + {0, 1}`.
#[inline]
pub fn world_cell_to_toroidal_mip_texel(wc: [i32; 3], mip: u32) -> [u32; 3] {
    let dim = VOXEL_DIM >> mip;
    let mask = dim - 1;
    [
        ((wc[0] >> mip) as u32) & mask,
        ((wc[1] >> mip) as u32) & mask,
        ((wc[2] >> mip) as u32) & mask,
    ]
}

/// Round-robin clipmap update scheduler for 60+ FPS mobile Vulkan.
///
/// Updates L0 every frame and round-robins L1 -> L2 -> L3 (1 outer level per frame, 2 levels total).
/// Automatically forces a full 4-level refresh on startup, reset, large camera teleport, or `gi_scale` jump.
#[derive(Clone, Debug)]
pub struct ClipmapScheduler {
    centers: [Vec3; CLIPMAP_LEVELS],
    extents: [f32; CLIPMAP_LEVELS],
    last_eye: Vec3,
    last_gi_scale: f32,
    rr_cursor: usize,
    initialized: bool,
}

impl Default for ClipmapScheduler {
    fn default() -> Self {
        Self {
            centers: [Vec3::ZERO; CLIPMAP_LEVELS],
            extents: [16.0, 32.0, 64.0, 128.0],
            last_eye: Vec3::ZERO,
            last_gi_scale: 1.0,
            rr_cursor: 0,
            initialized: false,
        }
    }
}

impl ClipmapScheduler {
    /// Reset scheduler state so the next frame refreshes all 4 clipmap levels.
    pub fn reset(&mut self) {
        self.initialized = false;
        self.rr_cursor = 0;
    }

    /// Decide which clipmap levels to voxelize this frame and update their tracked active windows.
    /// Non-updated levels retain their previous snapped center/extent so `gi_resolve.wgsl` always
    /// reads the exact world-space window stored in each 3D texture (zero wrap-seam drift).
    pub fn plan_frame(
        &mut self,
        eye: Vec3,
        fwd: Vec3,
        eff_l0_extent: f32,
        gi_scale: f32,
        round_robin: bool,
        force_all: bool,
    ) -> [bool; CLIPMAP_LEVELS] {
        let safe_scale = gi_scale.clamp(1e-3, 1e3);
        let scale_ratio = if self.last_gi_scale > 0.0 {
            (safe_scale / self.last_gi_scale).max(self.last_gi_scale / safe_scale)
        } else {
            f32::INFINITY
        };
        let teleported = (eye - self.last_eye).length() > eff_l0_extent * 0.5;
        let extent_changed = (eff_l0_extent - self.extents[0]).abs() > eff_l0_extent * 0.05;

        let update = if !self.initialized
            || force_all
            || !round_robin
            || teleported
            || scale_ratio > 1.25
            || extent_changed
        {
            [true; CLIPMAP_LEVELS]
        } else {
            let outer = 1 + (self.rr_cursor % 3);
            self.rr_cursor = (self.rr_cursor + 1) % 3;
            let mut flags = [false; CLIPMAP_LEVELS];
            flags[0] = true;
            flags[outer] = true;
            flags
        };

        for (lvl, &should_update) in update.iter().enumerate() {
            if should_update {
                let ext = clipmap_level_extent(eff_l0_extent, lvl);
                self.centers[lvl] = compute_snapped_voxel_center(eye, fwd, ext);
                self.extents[lvl] = ext;
            }
        }
        self.last_eye = eye;
        self.last_gi_scale = safe_scale;
        self.initialized = true;
        update
    }

    /// Pack each level's currently-valid active window as `[center.x, center.y, center.z, extent]`.
    #[inline]
    pub fn packed_centers(&self) -> [[f32; 4]; CLIPMAP_LEVELS] {
        std::array::from_fn(|lvl| {
            let c = self.centers[lvl];
            [c.x, c.y, c.z, self.extents[lvl]]
        })
    }

    /// Whether the scheduler has completed at least one initialization frame.
    #[inline]
    pub fn is_initialized(&self) -> bool {
        self.initialized
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clipmap_pot_math_toroidal_bijection_and_scheduler() {
        for lvl in 0..CLIPMAP_LEVELS {
            let ext = clipmap_level_extent(16.0, lvl);
            let vs = clipmap_level_voxel_size(16.0, lvl);
            assert!((ext - 16.0 * (1 << lvl) as f32).abs() < 1e-4);
            assert!((vs - ext / VOXEL_DIM as f32).abs() < 1e-5);
        }
        assert!((select_clipmap_level(0.5, 0.5) - 0.0).abs() < 1e-5);
        assert!((select_clipmap_level(2.0, 0.5) - 2.0).abs() < 1e-5);
        assert!((select_clipmap_level(16.0, 0.5) - 3.0).abs() < 1e-5);

        let orig = compute_voxel_origin_cell(Vec3::new(1.2, 0.3, -2.4), Vec3::NEG_Z, 16.0);
        let center = compute_snapped_voxel_center(Vec3::new(1.2, 0.3, -2.4), Vec3::NEG_Z, 16.0);
        assert!(center.is_finite());
        let wc = toroidal_texel_to_world_cell([3, 7, 15], orig);
        let t0 = world_cell_to_toroidal_mip_texel(wc, 0);
        assert_eq!(t0, [3, 7, 15]);
        let t1 = world_cell_to_toroidal_mip_texel(wc, 1);
        assert_eq!(t1, [1, 3, 7]);

        let mut sched = ClipmapScheduler::default();
        assert!(!sched.is_initialized());
        assert_eq!(
            sched.plan_frame(Vec3::ZERO, Vec3::NEG_Z, 16.0, 1.0, true, false),
            [true; 4]
        );
        assert!(sched.is_initialized());
        assert_eq!(
            sched.plan_frame(
                Vec3::new(0.1, 0.0, 0.0),
                Vec3::NEG_Z,
                16.0,
                1.0,
                true,
                false
            ),
            [true, true, false, false]
        );
        assert_eq!(
            sched.plan_frame(
                Vec3::new(0.2, 0.0, 0.0),
                Vec3::NEG_Z,
                16.0,
                1.0,
                true,
                false
            ),
            [true, false, true, false]
        );
        assert_eq!(
            sched.plan_frame(
                Vec3::new(0.3, 0.0, 0.0),
                Vec3::NEG_Z,
                16.0,
                1.0,
                true,
                false
            ),
            [true, false, false, true]
        );
        assert_eq!(
            sched.plan_frame(
                Vec3::new(30.0, 0.0, 0.0),
                Vec3::NEG_Z,
                16.0,
                1.0,
                true,
                false
            ),
            [true; 4]
        );
        let packed = sched.packed_centers();
        assert!((packed[3][3] - 128.0).abs() < 1e-4);
        sched.reset();
        assert!(!sched.is_initialized());
    }
}
