//! Central generational `MeshAssets` slotmap and lightweight immutable GPU-sync snapshots.

use std::collections::HashMap;
use std::sync::Arc;

use glam::Vec3;

use super::handle::MeshHandle;
use super::primitives::{generate_mesh, MeshData, ProceduralMesh};

/// Single mesh asset entry stored inside `MeshAssets`.
#[derive(Clone, Debug)]
pub struct MeshAsset {
    pub name: String,
    pub desc: ProceduralMesh,
    pub data: Arc<MeshData>,
    pub revision: u64,
}

impl MeshAsset {
    #[inline]
    pub fn mesh_data(&self) -> &MeshData {
        &self.data
    }
}

/// Handles to the built-in procedural meshes registered in every `MeshAssets` instance.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BuiltinMeshes {
    pub unit_box: MeshHandle,
    pub quad: MeshHandle,
    pub cylinder: MeshHandle,
    pub sphere: MeshHandle,
    pub capsule: MeshHandle,
    pub chamfer_cube: MeshHandle,
}

/// Lightweight per-slot snapshot shared via `Arc` with the renderer across the triple buffer.
#[derive(Clone, Debug)]
pub struct MeshSlotSnapshot {
    pub generation: u32,
    pub revision: u64,
    pub is_chamfer: bool,
    pub data: Arc<MeshData>,
}

/// Immutable snapshot of the mesh table; cloned by `Arc` per frame with zero vertex copying
/// whenever `MeshAssets::revision()` has not changed.
#[derive(Clone, Debug, Default)]
pub struct MeshTableSnapshot {
    pub revision: u64,
    pub slots: Vec<Option<MeshSlotSnapshot>>,
}

struct Slot {
    generation: u32,
    asset: Option<MeshAsset>,
}

/// Generational slotmap owning all procedural and runtime-registered meshes in a `World`.
pub struct MeshAssets {
    slots: Vec<Slot>,
    free_list: Vec<u32>,
    by_name: HashMap<String, MeshHandle>,
    revision: u64,
    cached_snapshot: Option<(u64, Arc<MeshTableSnapshot>)>,
    pub builtins: BuiltinMeshes,
}

impl std::fmt::Debug for MeshAssets {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MeshAssets")
            .field("len", &self.len())
            .field("slots", &self.slots.len())
            .field("revision", &self.revision)
            .field("builtins", &self.builtins)
            .finish()
    }
}

impl Default for MeshAssets {
    fn default() -> Self {
        Self::new()
    }
}

impl MeshAssets {
    /// Create a new `MeshAssets` slotmap pre-populated with all built-in procedural meshes.
    pub fn new() -> Self {
        let mut assets = Self {
            slots: Vec::with_capacity(16),
            free_list: Vec::new(),
            by_name: HashMap::with_capacity(16),
            revision: 0,
            cached_snapshot: None,
            builtins: BuiltinMeshes {
                unit_box: MeshHandle::INVALID,
                quad: MeshHandle::INVALID,
                cylinder: MeshHandle::INVALID,
                sphere: MeshHandle::INVALID,
                capsule: MeshHandle::INVALID,
                chamfer_cube: MeshHandle::INVALID,
            },
        };
        assets.builtins = BuiltinMeshes {
            unit_box: assets.insert_procedural(
                "Box",
                ProceduralMesh::Box {
                    half_extents: Vec3::splat(0.5),
                },
            ),
            quad: assets.insert_procedural(
                "Quad",
                ProceduralMesh::Quad {
                    width: 1.0,
                    depth: 1.0,
                },
            ),
            cylinder: assets.insert_procedural(
                "Cylinder",
                ProceduralMesh::Cylinder {
                    radius: 0.5,
                    height: 1.0,
                    segments: 24,
                },
            ),
            sphere: assets.insert_procedural(
                "Sphere",
                ProceduralMesh::Sphere {
                    radius: 0.5,
                    rings: 16,
                    segments: 24,
                },
            ),
            capsule: assets.insert_procedural(
                "Capsule",
                ProceduralMesh::Capsule {
                    radius: 0.35,
                    half_height: 0.45,
                    rings: 8,
                    segments: 24,
                },
            ),
            chamfer_cube: assets
                .insert_procedural("ChamferCube", ProceduralMesh::ChamferCube { morph: 0.0 }),
        };
        assets
    }

    /// Generate a procedural mesh and insert it under `name`.
    pub fn insert_procedural(
        &mut self,
        name: impl Into<String>,
        desc: ProceduralMesh,
    ) -> MeshHandle {
        let data = generate_mesh(desc);
        self.insert(name, desc, data)
    }

    /// Insert pre-built `MeshData` under `name` and return its generational `MeshHandle`.
    pub fn insert(
        &mut self,
        name: impl Into<String>,
        desc: ProceduralMesh,
        data: MeshData,
    ) -> MeshHandle {
        let name = name.into();
        self.revision = self.revision.wrapping_add(1);
        let asset = MeshAsset {
            name: name.clone(),
            desc,
            data: Arc::new(data),
            revision: self.revision,
        };
        let handle = if let Some(idx) = self.free_list.pop() {
            let slot = &mut self.slots[idx as usize];
            slot.asset = Some(asset);
            MeshHandle::new(idx, slot.generation)
        } else {
            let idx = self.slots.len() as u32;
            self.slots.push(Slot {
                generation: 1,
                asset: Some(asset),
            });
            MeshHandle::new(idx, 1)
        };
        self.by_name.insert(name, handle);
        self.cached_snapshot = None;
        handle
    }

    /// Look up an immutable reference to a live mesh asset. Returns `None` for stale/invalid handles.
    #[inline]
    pub fn get(&self, handle: MeshHandle) -> Option<&MeshAsset> {
        if !handle.is_valid() {
            return None;
        }
        let slot = self.slots.get(handle.slot())?;
        if slot.generation != handle.generation {
            return None;
        }
        slot.asset.as_ref()
    }

    /// Look up a mutable reference to a live mesh asset. Bumps both asset and table revisions.
    #[inline]
    pub fn get_mut(&mut self, handle: MeshHandle) -> Option<&mut MeshAsset> {
        if !handle.is_valid() {
            return None;
        }
        let slot = self.slots.get_mut(handle.slot())?;
        if slot.generation != handle.generation {
            return None;
        }
        let asset = slot.asset.as_mut()?;
        self.revision = self.revision.wrapping_add(1);
        asset.revision = self.revision;
        self.cached_snapshot = None;
        Some(asset)
    }

    /// Replace a live mesh asset's descriptor and geometry in place, bumping its revision so the
    /// renderer re-uploads its GPU vertex/index buffers on the next frame.
    pub fn replace(&mut self, handle: MeshHandle, desc: ProceduralMesh, data: MeshData) -> bool {
        if !handle.is_valid() {
            return false;
        }
        let Some(slot) = self.slots.get_mut(handle.slot()) else {
            return false;
        };
        if slot.generation != handle.generation {
            return false;
        }
        let Some(asset) = slot.asset.as_mut() else {
            return false;
        };
        self.revision = self.revision.wrapping_add(1);
        asset.desc = desc;
        asset.data = Arc::new(data);
        asset.revision = self.revision;
        self.cached_snapshot = None;
        true
    }

    /// Remove a live mesh asset and bump its slot generation so all existing handles become stale.
    pub fn remove(&mut self, handle: MeshHandle) -> bool {
        if !handle.is_valid() {
            return false;
        }
        let Some(slot) = self.slots.get_mut(handle.slot()) else {
            return false;
        };
        if slot.generation != handle.generation {
            return false;
        }
        let Some(removed) = slot.asset.take() else {
            return false;
        };
        slot.generation = slot.generation.wrapping_add(1).max(1);
        self.free_list.push(handle.index);
        if self.by_name.get(&removed.name) == Some(&handle) {
            self.by_name.remove(&removed.name);
        }
        self.revision = self.revision.wrapping_add(1);
        self.cached_snapshot = None;
        true
    }

    /// Resolve a mesh handle by its registered name.
    #[inline]
    pub fn find_by_name(&self, name: &str) -> Option<MeshHandle> {
        let h = *self.by_name.get(name)?;
        self.get(h).map(|_| h)
    }

    /// Resolve the currently live handle occupying `slot_index`, if any.
    #[inline]
    pub fn handle_for_slot(&self, slot_index: u32) -> Option<MeshHandle> {
        let slot = self.slots.get(slot_index as usize)?;
        slot.asset
            .as_ref()
            .map(|_| MeshHandle::new(slot_index, slot.generation))
    }

    /// Monotonically increasing revision counter for cheap dirty checking.
    #[inline]
    pub fn revision(&self) -> u64 {
        self.revision
    }

    /// Number of currently live mesh assets.
    pub fn len(&self) -> usize {
        self.slots.iter().filter(|s| s.asset.is_some()).count()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Total slot capacity currently allocated.
    #[inline]
    pub fn slot_count(&self) -> usize {
        self.slots.len()
    }

    /// Iterate over all live `(MeshHandle, &MeshAsset)` pairs.
    pub fn iter(&self) -> impl Iterator<Item = (MeshHandle, &MeshAsset)> {
        self.slots.iter().enumerate().filter_map(|(i, s)| {
            s.asset
                .as_ref()
                .map(|a| (MeshHandle::new(i as u32, s.generation), a))
        })
    }

    /// Build or return the cached immutable `Arc<MeshTableSnapshot>` for zero-copy triple-buffer sync.
    pub fn snapshot(&mut self) -> Arc<MeshTableSnapshot> {
        if let Some((rev, ref snap)) = self.cached_snapshot {
            if rev == self.revision {
                return Arc::clone(snap);
            }
        }
        let slots = self
            .slots
            .iter()
            .map(|s| {
                s.asset.as_ref().map(|a| MeshSlotSnapshot {
                    generation: s.generation,
                    revision: a.revision,
                    is_chamfer: matches!(a.desc, ProceduralMesh::ChamferCube { .. }),
                    data: Arc::clone(&a.data),
                })
            })
            .collect();
        let snap = Arc::new(MeshTableSnapshot {
            revision: self.revision,
            slots,
        });
        self.cached_snapshot = Some((self.revision, Arc::clone(&snap)));
        snap
    }

    /// Read-only snapshot builder (used by non-mutating `fill_snapshot(&World)`).
    /// Reuses the cached `Arc` when available, otherwise constructs a lightweight `Arc` table
    /// sharing each mesh's `Arc<MeshData>` with zero vertex copying.
    pub fn snapshot_ref(&self) -> Arc<MeshTableSnapshot> {
        if let Some((rev, ref snap)) = self.cached_snapshot {
            if rev == self.revision {
                return Arc::clone(snap);
            }
        }
        let slots = self
            .slots
            .iter()
            .map(|s| {
                s.asset.as_ref().map(|a| MeshSlotSnapshot {
                    generation: s.generation,
                    revision: a.revision,
                    is_chamfer: matches!(a.desc, ProceduralMesh::ChamferCube { .. }),
                    data: Arc::clone(&a.data),
                })
            })
            .collect();
        Arc::new(MeshTableSnapshot {
            revision: self.revision,
            slots,
        })
    }
}
