//! GPU mesh table cache keyed by MeshHandle slot + (generation, revision).

use super::super::uniforms::*;
use crate::mesh::MeshTableSnapshot;

pub(super) struct GpuMeshEntry {
    pub(super) generation: u32,
    pub(super) revision: u64,
    pub(super) gpu: GpuMesh,
}

pub(super) fn sync_gpu_meshes(
    device: &wgpu::Device,
    table: &MeshTableSnapshot,
    cache: &mut Vec<Option<GpuMeshEntry>>,
) {
    if cache.len() < table.slots.len() {
        cache.resize_with(table.slots.len(), || None);
    }
    for (idx, slot) in table.slots.iter().enumerate() {
        match slot {
            Some(s) => {
                let needs_upload = match &cache[idx] {
                    Some(e) => e.generation != s.generation || e.revision != s.revision,
                    None => true,
                };
                if needs_upload {
                    cache[idx] = Some(GpuMeshEntry {
                        generation: s.generation,
                        revision: s.revision,
                        gpu: upload(device, &s.data),
                    });
                }
            }
            None => {
                cache[idx] = None;
            }
        }
    }
    for entry in cache.iter_mut().skip(table.slots.len()) {
        *entry = None;
    }
}
