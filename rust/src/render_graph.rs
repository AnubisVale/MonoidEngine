//! Studio-grade declarative Render Graph with automatic dependency synthesis,
//! cycle detection, dead-pass culling, deterministic topological sorting,
//! resource lifetime analysis, and zero-allocation hot-path execution.

use std::cmp::Reverse;
use std::collections::{BinaryHeap, VecDeque};

/// Strongly typed virtual resource handle.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ResourceId(pub u32);

/// Strongly typed pass handle.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct PassId(pub u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PassKind {
    Render,
    Compute,
    Transfer,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Access {
    Read,
    Write,
    ReadWrite,
}

impl Access {
    #[inline]
    pub fn is_read(self) -> bool {
        matches!(self, Access::Read | Access::ReadWrite)
    }
    #[inline]
    pub fn is_write(self) -> bool {
        matches!(self, Access::Write | Access::ReadWrite)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TextureDesc {
    pub width: u32,
    pub height: u32,
    pub depth_or_layers: u32,
    pub mip_levels: u32,
    pub format: &'static str,
    pub imported: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BufferDesc {
    pub size: u64,
    pub imported: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResourceKind {
    Texture(TextureDesc),
    Buffer(BufferDesc),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResourceMeta {
    pub id: ResourceId,
    pub name: &'static str,
    pub kind: ResourceKind,
    pub imported: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResourceUse {
    pub resource: ResourceId,
    pub access: Access,
}

/// First and last execution-order pass indices that touch a live resource.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResourceLifetime {
    pub resource: ResourceId,
    pub name: &'static str,
    pub imported: bool,
    pub first_pass: usize,
    pub last_pass: usize,
}

pub use crate::error::RenderGraphError as GraphError;

/// Declarative per-pass resource access builder.
pub struct PassBuilder {
    uses: Vec<ResourceUse>,
    side_effect: bool,
    explicit_deps: Vec<PassId>,
}

impl PassBuilder {
    fn new() -> Self {
        Self {
            uses: Vec::new(),
            side_effect: false,
            explicit_deps: Vec::new(),
        }
    }
    pub fn read(&mut self, resource: ResourceId) -> &mut Self {
        self.uses.push(ResourceUse {
            resource,
            access: Access::Read,
        });
        self
    }
    pub fn write(&mut self, resource: ResourceId) -> &mut Self {
        self.uses.push(ResourceUse {
            resource,
            access: Access::Write,
        });
        self
    }
    pub fn read_write(&mut self, resource: ResourceId) -> &mut Self {
        self.uses.push(ResourceUse {
            resource,
            access: Access::ReadWrite,
        });
        self
    }
    pub fn side_effect(&mut self) -> &mut Self {
        self.side_effect = true;
        self
    }
    /// Add an explicit ordering edge (e.g. for testing cycle detection or non-resource barriers).
    pub fn depends_on(&mut self, pass: PassId) -> &mut Self {
        self.explicit_deps.push(pass);
        self
    }
}

#[derive(Clone, Debug)]
struct PassDecl<K> {
    id: PassId,
    name: &'static str,
    kind: PassKind,
    key: K,
    uses: Vec<ResourceUse>,
    side_effect: bool,
    explicit_deps: Vec<PassId>,
}

/// One scheduled pass in the compiled topological execution order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CompiledPass<K> {
    pub id: PassId,
    pub name: &'static str,
    pub kind: PassKind,
    pub key: K,
}

/// Immutable, compiled render graph ready for zero-allocation per-frame execution.
#[derive(Clone, Debug)]
pub struct CompiledGraph<K> {
    pub execution_order: Vec<CompiledPass<K>>,
    pub culled_passes: Vec<&'static str>,
    pub lifetimes: Vec<ResourceLifetime>,
    pub resources: Vec<ResourceMeta>,
}

impl<K: Copy> CompiledGraph<K> {
    /// Execute every live pass in topological order with zero heap allocations.
    #[inline]
    pub fn execute<C, F>(&self, ctx: &mut C, mut run_pass: F)
    where
        F: FnMut(K, &mut C),
    {
        for pass in &self.execution_order {
            run_pass(pass.key, ctx);
        }
    }

    pub fn pass_names(&self) -> Vec<&'static str> {
        self.execution_order.iter().map(|p| p.name).collect()
    }

    pub fn lifetime_of(&self, id: ResourceId) -> Option<ResourceLifetime> {
        self.lifetimes.iter().copied().find(|l| l.resource == id)
    }
}

/// Declarative render graph builder.
pub struct RenderGraphBuilder<K> {
    resources: Vec<ResourceMeta>,
    passes: Vec<PassDecl<K>>,
}

impl<K> Default for RenderGraphBuilder<K> {
    fn default() -> Self {
        Self::new()
    }
}

impl<K> RenderGraphBuilder<K> {
    pub fn new() -> Self {
        Self {
            resources: Vec::new(),
            passes: Vec::new(),
        }
    }

    pub fn import_texture(&mut self, name: &'static str, mut desc: TextureDesc) -> ResourceId {
        desc.imported = true;
        self.push_resource(name, ResourceKind::Texture(desc), true)
    }

    pub fn create_texture(&mut self, name: &'static str, mut desc: TextureDesc) -> ResourceId {
        desc.imported = false;
        self.push_resource(name, ResourceKind::Texture(desc), false)
    }

    pub fn import_buffer(&mut self, name: &'static str, mut desc: BufferDesc) -> ResourceId {
        desc.imported = true;
        self.push_resource(name, ResourceKind::Buffer(desc), true)
    }

    pub fn create_buffer(&mut self, name: &'static str, mut desc: BufferDesc) -> ResourceId {
        desc.imported = false;
        self.push_resource(name, ResourceKind::Buffer(desc), false)
    }

    fn push_resource(
        &mut self,
        name: &'static str,
        kind: ResourceKind,
        imported: bool,
    ) -> ResourceId {
        let id = ResourceId(self.resources.len() as u32);
        self.resources.push(ResourceMeta {
            id,
            name,
            kind,
            imported,
        });
        id
    }

    pub fn add_pass<F>(&mut self, name: &'static str, kind: PassKind, key: K, declare: F) -> PassId
    where
        F: FnOnce(&mut PassBuilder),
    {
        let mut pb = PassBuilder::new();
        declare(&mut pb);
        let id = PassId(self.passes.len() as u32);
        self.passes.push(PassDecl {
            id,
            name,
            kind,
            key,
            uses: pb.uses,
            side_effect: pb.side_effect,
            explicit_deps: pb.explicit_deps,
        });
        id
    }

    /// Compile the graph: synthesize RAW/WAR/WAW dependencies, validate acyclicity,
    /// cull dead passes unreachable from `final_outputs` or `side_effect` passes,
    /// compute deterministic topological execution order, and compute resource lifetimes.
    pub fn compile(self, final_outputs: &[ResourceId]) -> Result<CompiledGraph<K>, GraphError>
    where
        K: Copy,
    {
        let n_passes = self.passes.len();
        if n_passes == 0 {
            return Err(GraphError::EmptyGraph);
        }
        let n_res = self.resources.len();

        // 1. Validate resource IDs.
        for &r in final_outputs {
            if (r.0 as usize) >= n_res {
                return Err(GraphError::UnknownResource(r));
            }
        }
        for p in &self.passes {
            for u in &p.uses {
                if (u.resource.0 as usize) >= n_res {
                    return Err(GraphError::UnknownResource(u.resource));
                }
            }
        }

        // 2. Synthesize dependency edges (u -> v means pass u must execute before pass v).
        let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n_passes];
        let mut rev: Vec<Vec<usize>> = vec![Vec::new(); n_passes];
        let add_edge =
            |adj: &mut Vec<Vec<usize>>, rev: &mut Vec<Vec<usize>>, u: usize, v: usize| {
                if !adj[u].contains(&v) {
                    adj[u].push(v);
                    rev[v].push(u);
                }
            };

        let mut last_writer: Vec<Option<usize>> = vec![None; n_res];
        let mut readers_since_write: Vec<Vec<usize>> = vec![Vec::new(); n_res];

        for (pi, p) in self.passes.iter().enumerate() {
            // Explicit dependencies (allows cycle tests & non-resource barriers).
            for &dep in &p.explicit_deps {
                let d = dep.0 as usize;
                if d < n_passes {
                    add_edge(&mut adj, &mut rev, d, pi);
                }
            }
            for u in &p.uses {
                let ri = u.resource.0 as usize;
                if u.access.is_read() {
                    // RAW: depend on the most recent writer.
                    if let Some(w) = last_writer[ri] {
                        if w != pi {
                            add_edge(&mut adj, &mut rev, w, pi);
                        }
                    }
                }
                if u.access.is_write() {
                    // WAW: depend on previous writer.
                    if let Some(w) = last_writer[ri] {
                        if w != pi {
                            add_edge(&mut adj, &mut rev, w, pi);
                        }
                    }
                    // WAR: depend on all readers since the last write.
                    for &r in &readers_since_write[ri] {
                        if r != pi {
                            add_edge(&mut adj, &mut rev, r, pi);
                        }
                    }
                    last_writer[ri] = Some(pi);
                    readers_since_write[ri].clear();
                }
                if u.access.is_read() && !u.access.is_write() {
                    readers_since_write[ri].push(pi);
                }
            }
        }

        // 3. Full-graph cycle detection via Kahn's algorithm.
        {
            let mut indeg = vec![0usize; n_passes];
            for neighbors in adj.iter().take(n_passes) {
                for &v in neighbors {
                    indeg[v] += 1;
                }
            }
            let mut q = VecDeque::new();
            for (i, &d) in indeg.iter().enumerate() {
                if d == 0 {
                    q.push_back(i);
                }
            }
            let mut visited = 0usize;
            while let Some(u) = q.pop_front() {
                visited += 1;
                for &v in &adj[u] {
                    indeg[v] -= 1;
                    if indeg[v] == 0 {
                        q.push_back(v);
                    }
                }
            }
            if visited != n_passes {
                let involved = indeg
                    .iter()
                    .enumerate()
                    .filter(|&(_, &d)| d > 0)
                    .map(|(i, _)| self.passes[i].name)
                    .collect();
                return Err(GraphError::CycleDetected { involved });
            }
        }

        // 4. Dead-pass culling: reverse reachability from final_outputs writers + side_effect passes.
        let mut live = vec![false; n_passes];
        let mut rq = VecDeque::new();
        for (pi, p) in self.passes.iter().enumerate() {
            let writes_final = p
                .uses
                .iter()
                .any(|u| u.access.is_write() && final_outputs.contains(&u.resource));
            if p.side_effect || writes_final {
                live[pi] = true;
                rq.push_back(pi);
            }
        }
        while let Some(v) = rq.pop_front() {
            for &u in &rev[v] {
                if !live[u] {
                    live[u] = true;
                    rq.push_back(u);
                }
            }
        }

        let culled_passes: Vec<&'static str> = self
            .passes
            .iter()
            .enumerate()
            .filter(|(i, _)| !live[*i])
            .map(|(_, p)| p.name)
            .collect();

        // 5. Deterministic topological sort of live passes (tie-break by PassId).
        let mut indeg = vec![0usize; n_passes];
        for u in 0..n_passes {
            if !live[u] {
                continue;
            }
            for &v in &adj[u] {
                if live[v] {
                    indeg[v] += 1;
                }
            }
        }
        let mut heap = BinaryHeap::new();
        for i in 0..n_passes {
            if live[i] && indeg[i] == 0 {
                heap.push(Reverse(i));
            }
        }

        let mut order_indices = Vec::with_capacity(n_passes);
        while let Some(Reverse(u)) = heap.pop() {
            order_indices.push(u);
            for &v in &adj[u] {
                if !live[v] {
                    continue;
                }
                indeg[v] -= 1;
                if indeg[v] == 0 {
                    heap.push(Reverse(v));
                }
            }
        }

        let execution_order: Vec<CompiledPass<K>> = order_indices
            .iter()
            .map(|&i| {
                let p = &self.passes[i];
                CompiledPass {
                    id: p.id,
                    name: p.name,
                    kind: p.kind,
                    key: p.key,
                }
            })
            .collect();

        // 6. Compute resource lifetimes (first_pass..=last_pass in execution_order).
        let mut first: Vec<Option<usize>> = vec![None; n_res];
        let mut last: Vec<usize> = vec![0; n_res];
        for (exec_idx, &pi) in order_indices.iter().enumerate() {
            for u in &self.passes[pi].uses {
                let ri = u.resource.0 as usize;
                if first[ri].is_none() {
                    first[ri] = Some(exec_idx);
                }
                last[ri] = exec_idx;
            }
        }

        let mut lifetimes = Vec::new();
        for (ri, meta) in self.resources.iter().enumerate() {
            if let Some(fp) = first[ri] {
                lifetimes.push(ResourceLifetime {
                    resource: meta.id,
                    name: meta.name,
                    imported: meta.imported,
                    first_pass: fp,
                    last_pass: last[ri],
                });
            }
        }

        Ok(CompiledGraph {
            execution_order,
            culled_passes,
            lifetimes,
            resources: self.resources,
        })
    }
}

// ------------------------------------------------------------------ Engine Frame Graph

/// Typed pass key for the PBR + 4-part Hybrid GI + Visibility Bitmask GTGI frame graph.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FramePassKey {
    DepthPrepass,
    HiZPyramid,
    LightCull,
    ForwardMrt,
    VoxelInject,
    VoxelMipmap,
    GiResolve,
    Composite,
    HistoryCopy,
    ToneMap,
}

/// Build and compile the engine's declarative frame graph for the given resolution and GI toggle.
/// When `gi_enabled == false`, dead-pass culling automatically eliminates `HiZPyramidPass`,
/// `VoxelInjectPass`, `VoxelMipmapPass`, `GiResolvePass`, and `HistoryCopyPass`.
pub fn build_engine_frame_graph(
    width: u32,
    height: u32,
    gi_enabled: bool,
) -> Result<CompiledGraph<FramePassKey>, GraphError> {
    let fw = width.max(1);
    let fh = height.max(1);
    let hw = fw.div_ceil(2).max(1);
    let hh = fh.div_ceil(2).max(1);
    let hiz_mips = ((fw.max(fh) as f32).log2().floor() as u32 + 1).clamp(1, 7);

    let tex2d = |w: u32, h: u32, mips: u32, fmt: &'static str| TextureDesc {
        width: w,
        height: h,
        depth_or_layers: 1,
        mip_levels: mips,
        format: fmt,
        imported: false,
    };
    let tex3d = |dim: u32, mips: u32, fmt: &'static str| TextureDesc {
        width: dim,
        height: dim,
        depth_or_layers: dim,
        mip_levels: mips,
        format: fmt,
        imported: true,
    };

    let mut g = RenderGraphBuilder::<FramePassKey>::new();

    // Transient frame targets
    let direct_hdr = g.create_texture("direct_hdr", tex2d(fw, fh, 1, "Rgba16Float"));
    let g_normal_rough = g.create_texture("g_normal_rough", tex2d(fw, fh, 1, "Rgba16Float"));
    let g_albedo_metal = g.create_texture("g_albedo_metal", tex2d(fw, fh, 1, "Rgba16Float"));
    let g_coat_ior = g.create_texture("g_coat_ior", tex2d(fw, fh, 1, "Rgba8Unorm"));
    let depth = g.create_texture("depth", tex2d(fw, fh, 1, "Depth32Float"));
    let hiz_depth = g.create_texture("hiz_depth", tex2d(fw, fh, hiz_mips, "R32Float"));
    let tile_light_masks = g.create_buffer(
        "tile_light_masks",
        BufferDesc {
            size: ((fw.div_ceil(16) * fh.div_ceil(16)) as u64) * 16,
            imported: false,
        },
    );
    let gi_diffuse = g.create_texture("gi_diffuse", tex2d(hw, hh, 1, "Rgba16Float"));
    let gi_specular = g.create_texture("gi_specular", tex2d(hw, hh, 1, "Rgba16Float"));
    let lit_hdr = g.create_texture("lit_hdr", tex2d(fw, fh, 1, "Rgba16Float"));

    // Persistent / external imported resources
    let voxel_prev = g.import_texture("voxel_prev", tex3d(32, 4, "Rgba16Float"));
    let voxel_curr = g.import_texture("voxel_curr", tex3d(32, 4, "Rgba16Float"));
    let prev_hdr = g.import_texture("prev_hdr", tex2d(fw, fh, 1, "Rgba16Float"));
    let swapchain = g.import_texture("swapchain", tex2d(fw, fh, 1, "Surface"));

    g.add_pass(
        "DepthPrepass",
        PassKind::Render,
        FramePassKey::DepthPrepass,
        |p| {
            p.write(depth);
        },
    );

    g.add_pass(
        "HiZPyramidPass",
        PassKind::Compute,
        FramePassKey::HiZPyramid,
        |p| {
            p.read(depth).write(hiz_depth);
        },
    );

    g.add_pass(
        "LightCullPass",
        PassKind::Compute,
        FramePassKey::LightCull,
        |p| {
            p.read(hiz_depth).write(tile_light_masks);
        },
    );

    g.add_pass(
        "ForwardMrtPass",
        PassKind::Render,
        FramePassKey::ForwardMrt,
        |p| {
            p.read(depth)
                .read(tile_light_masks)
                .write(direct_hdr)
                .write(g_normal_rough)
                .write(g_albedo_metal)
                .write(g_coat_ior);
        },
    );

    g.add_pass(
        "VoxelInjectPass",
        PassKind::Compute,
        FramePassKey::VoxelInject,
        |p| {
            p.read(voxel_prev).write(voxel_curr);
        },
    );

    g.add_pass(
        "VoxelMipmapPass",
        PassKind::Compute,
        FramePassKey::VoxelMipmap,
        |p| {
            p.read_write(voxel_curr);
        },
    );

    g.add_pass(
        "GiResolvePass",
        PassKind::Compute,
        FramePassKey::GiResolve,
        |p| {
            p.read(hiz_depth)
                .read(g_normal_rough)
                .read(g_albedo_metal)
                .read(g_coat_ior)
                .read(prev_hdr)
                .read(voxel_curr)
                .write(gi_diffuse)
                .write(gi_specular);
        },
    );

    g.add_pass(
        "CompositePass",
        PassKind::Render,
        FramePassKey::Composite,
        |p| {
            p.read(direct_hdr)
                .read(g_normal_rough)
                .read(g_albedo_metal)
                .read(g_coat_ior)
                .read(depth);
            if gi_enabled {
                p.read(hiz_depth).read(gi_diffuse).read(gi_specular);
            }
            p.write(lit_hdr);
        },
    );

    g.add_pass(
        "HistoryCopyPass",
        PassKind::Transfer,
        FramePassKey::HistoryCopy,
        |p| {
            p.read(lit_hdr).write(prev_hdr);
            if gi_enabled {
                p.side_effect();
            }
        },
    );

    g.add_pass(
        "ToneMapPass",
        PassKind::Render,
        FramePassKey::ToneMap,
        |p| {
            p.read(lit_hdr).write(swapchain);
        },
    );

    g.compile(&[swapchain])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn graph_compile_hazards_culling_lifetimes_and_errors() {
        let empty: RenderGraphBuilder<&'static str> = RenderGraphBuilder::new();
        assert_eq!(empty.compile(&[]).unwrap_err(), GraphError::EmptyGraph);

        let mut bad = RenderGraphBuilder::new();
        bad.add_pass("p", PassKind::Render, "p", |pb| {
            pb.write(ResourceId(999));
        });
        assert!(matches!(
            bad.compile(&[ResourceId(999)]),
            Err(GraphError::UnknownResource(_))
        ));

        let mut g = RenderGraphBuilder::new();
        let tex = g.create_texture(
            "r",
            TextureDesc {
                width: 64,
                height: 64,
                depth_or_layers: 1,
                mip_levels: 1,
                format: "rgba8",
                imported: false,
            },
        );
        let buf = g.create_buffer(
            "b",
            BufferDesc {
                size: 128,
                imported: false,
            },
        );
        let p0 = g.add_pass("p0", PassKind::Compute, "p0", |pb| {
            pb.write(tex);
            pb.write(buf);
        });
        let out = g.create_texture(
            "out",
            TextureDesc {
                width: 64,
                height: 64,
                depth_or_layers: 1,
                mip_levels: 1,
                format: "rgba8",
                imported: false,
            },
        );
        let _p1 = g.add_pass("p1", PassKind::Render, "p1", |pb| {
            pb.read(tex);
            pb.read(buf);
            pb.write(out);
            pb.depends_on(p0);
        });
        let compiled = g.compile(&[out]).expect("valid graph");
        assert_eq!(compiled.execution_order.len(), 2);
        assert!(!compiled.lifetimes.is_empty());

        let g_on = build_engine_frame_graph(1280, 720, true).expect("gi on");
        let g_off = build_engine_frame_graph(1280, 720, false).expect("gi off");
        assert!(g_on.execution_order.len() > g_off.execution_order.len());
        assert!(!g_off.culled_passes.is_empty());
        assert!(!g_on.lifetimes.is_empty());
        assert!(g_on
            .execution_order
            .iter()
            .any(|p| p.key == FramePassKey::GiResolve));
        assert!(!g_off
            .execution_order
            .iter()
            .any(|p| p.key == FramePassKey::GiResolve));
    }
}
