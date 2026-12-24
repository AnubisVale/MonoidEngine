//! Generational mesh handles for zero-overhead, stale-safe mesh asset references.

/// Generational handle referencing a mesh stored in `MeshAssets`.
///
/// 8 bytes, `Copy`, zero `Arc` atomic overhead in hot ECS loops or `RenderSnapshot`.
/// Stale handles (after removal or slot reuse) fail the generation check and return `None`.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct MeshHandle {
    pub index: u32,
    pub generation: u32,
}

impl MeshHandle {
    /// Sentinel invalid handle that never resolves to a live mesh asset.
    pub const INVALID: Self = Self {
        index: u32::MAX,
        generation: 0,
    };

    #[inline]
    pub const fn new(index: u32, generation: u32) -> Self {
        Self { index, generation }
    }

    #[inline]
    pub const fn is_valid(self) -> bool {
        self.index != u32::MAX && self.generation != 0
    }

    #[inline]
    pub const fn slot(self) -> usize {
        self.index as usize
    }
}

impl Default for MeshHandle {
    fn default() -> Self {
        Self::INVALID
    }
}
