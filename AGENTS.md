# AGENTS.md — MonoidEngine Engineering Handbook

This file is the authoritative guide for any AI coding agent or human contributor working in
**MonoidEngine**. It describes how the engine is built, which invariants must hold, and which
quality gates every change must pass. Read it before changing code, and keep it accurate.

---

## 1. Self-Updating Policy (read first)

**`AGENTS.md` is a living, self-updating document.** It must never drift from the repository.

Any agent or contributor working here **MUST update `AGENTS.md` in the same change** (or in an
immediately following commit) whenever they:

- observe a **new standing policy**, user preference, or project decision (design, rendering,
  physics, UX, tooling, release, or workflow);
- introduce, rename, move, or remove a **module, file, directory, shader, script, hook, CI job,
  dependency, crate feature, or public API** that this document references;
- change an **architectural convention or invariant** (ECS registry, reflection, mesh handles,
  threading, GI model, physics algorithms, error handling, logging);
- change **toolchain pins, lint rules, test layout, coverage thresholds, CI, Android packaging,
  versioning, or signing workflow**;
- find **any discrepancy** between what `AGENTS.md` says and what the repository actually does
  (stale path, renamed type, changed default, outdated command, wrong threshold).

Rules for updating:

1. Fix the discrepancy at its source: update the affected section rather than appending a note.
2. Keep statements grounded in the real tree. Verify paths, type names, commands, and defaults
   against the code before writing them.
3. Prefer crisp, normative wording ("MUST", "MUST NOT", "SHOULD").
4. Never add secrets: no keystore passwords, tokens, signing credentials, personal details, or
   machine-specific absolute paths. Use repo-relative paths only.
5. If a discrepancy cannot be resolved in the current change, record it under
   [Known discrepancies](#16-known-discrepancies) with the date and what differs.

When in doubt, update `AGENTS.md`. An outdated handbook is treated as a bug.

---

## 2. Project Vision, North Star & Targets

- **MonoidEngine** is a compact, realtime, physically based 3D engine and renderer written in
  **Rust** with **wgpu** (Vulkan primary, GLES fallback). License: **MIT** (`LICENSE`).
- **Primary target:** Android `arm64-v8a` (Vulkan). Host builds exist for tests, lint, and coverage.
- **North star:** **Eevee-level visual quality** with a focus on **realtime user-friendliness**
  (live in-world editing through the Inspector) and **compactness** (small, self-contained codebase,
  minimal dependencies, no external asset files required).
- **Performance targets:** smooth **60 FPS rendering** on mobile GPUs (including Samsung Xclipse-class
  mobile Vulkan hardware), with the ECS simulation running at a fixed **120 Hz** on its own thread.
  Favor zero per-frame allocation on hot paths, cached pipelines/graphs, and lock-free handoffs.
- **World units are meters.** Sizes, speeds, eye height, collider extents, voxel grid extents, and
  light ranges are all in meters. Time is in seconds. Angles exposed to users are in degrees
  (e.g. `Camera::fov_y_deg`).

---

## 3. Repository Map & Module Architecture

```
.
├── AGENTS.md                  # This handbook (self-updating)
├── README.md                  # User-facing overview
├── LICENSE                    # MIT
├── build.sh                   # Host tests, Android cross-compile, APK packaging + signing
├── rust-toolchain.toml        # Pinned Rust toolchain (1.85.1) + clippy + rustfmt
├── codecov.yml                # Coverage targets (>=75% unit, >=50% integration)
├── .githooks/pre-commit       # Versioned hook: <1,000-line .rs check, cargo fmt --check, rustc -D warnings + clippy::all (host + Android target)
├── .github/workflows/ci.yml   # CI: fmt + file length, rustc + clippy (host + aarch64-linux-android), tests, coverage
├── scripts/
│   ├── install-hooks.sh       # git config core.hooksPath .githooks
│   ├── check-file-length.sh   # Fails if any rust/src or rust/tests .rs file has >= 1,000 lines
│   └── coverage.sh            # cargo-llvm-cov unit/integration/combined coverage gate
├── android/
│   ├── AndroidManifest.xml    # com.styx.pbrviz, label MonoidEngine, versionCode/versionName
│   └── src/com/styx/pbrviz/   # MainActivity.java, NativeBridge.java, JoystickView.java
└── rust/
    ├── Cargo.toml             # crate "pbrviz" (cdylib + rlib); lint config
    ├── Cargo.lock
    ├── .cargo/config.toml     # aarch64-linux-android linker + 16 KB page-size link flags
    ├── shaders/               # All WGSL shaders (included via include_str!)
    ├── tests/                 # Integration tests
    └── src/                   # Engine source (see below)
```

### `rust/src/` modules

| Path | Responsibility |
| --- | --- |
| `lib.rs` | Crate root and module declarations |
| `engine.rs` | Engine module root: constants, `InstanceData`, `MeshDrawBatch`, `RenderSnapshot`, `EngineHandle` |
| `engine/scene.rs` | `SceneEntities` and default scene construction (`spawn_scene`) |
| `engine/thread.rs` | `ecs-engine` thread body (`engine_main`), snapshot publishing, `fill_snapshot`, player reset |
| `android.rs` | JNI entry points (`Java_com_styx_pbrviz_NativeBridge_*`), each wrapped in `guard_boundary` |
| `ecs/mod.rs` | Sparse-set SoA ECS module root |
| `ecs/entity.rs` | Generational `Entity` pool, sparse-set helpers |
| `ecs/registry.rs` | `ComponentRegistry`, `ComponentId`, 128-bit `ComponentMask`, `ErasedStore` trait, `split_2_mut`…`split_5_mut` |
| `ecs/world.rs` | `World`: entity pool, registry, presence masks, `BuiltinIds`, `World::meshes: MeshAssets`, lifecycle, insert/remove helpers |
| `ecs/world/accessors.rs` | Built-in O(1) `World` store accessors backed by cached `BuiltinIds` |
| `ecs/world/tests.rs` | `World` unit tests |
| `ecs/stores.rs` | Built-in core stores (`Transform`, `Spinner`, `Button`) and re-exports |
| `ecs/stores/character.rs` | `UserInput`, `CharacterController` stores and locomotion systems |
| `ecs/stores/mesh_renderer.rs` | `MeshRenderer` store and `RenderableStore` alias |
| `ecs/hierarchy.rs` | Bidirectional intrusive SoA `Parenting` hierarchy |
| `ecs/macros.rs` | `define_soa_store!`, `define_packed_store!`, `impl_erased_store!` |
| `ecs/reflect.rs` | `FieldKind`, `FieldValue`, field schema types |
| `scheduler.rs` | Parallel DAG system scheduler (`SystemId`, incl. `SystemId::Custom`), `BatchPool`, temp write buffers |
| `scene.rs` | Scene components root and re-exports |
| `scene/material.rs` | `PbrMaterial`, `MAT_FIELDS`, `PbrMaterialStore`, `MaterialGpu`, color helpers |
| `scene/lighting.rs` | `DirectionalLight`, `LocalLight` (point/spot), `LocalLightGpu`, `MAX_LOCAL_LIGHTS` (128) |
| `scene/environment.rs` | `Skybox`, `Camera`, `CameraSnapshot`, `player_scale_from_transform` |
| `scene/gi.rs` | `GlobalIllumination` (21 ECS fields incl. `clip_rr`) and `GlobalIlluminationStore` |
| `mesh/mod.rs` | Procedural mesh engine root and re-exports |
| `mesh/handle.rs` | Generational `MeshHandle { index, generation }` |
| `mesh/assets.rs` | `MeshAssets` slotmap, `BuiltinMeshes`, `MeshTableSnapshot` |
| `mesh/primitives.rs` | `ProceduralMesh` descriptors and generators (`generate_box`, `generate_quad`, `generate_cylinder`, `generate_sphere`, `generate_capsule`, `generate_mesh`) |
| `mesh/chamfer.rs` | Chamfered cube <-> diamond morph mesh and exact SDF |
| `renderer/mod.rs` | Renderer module root and re-exports |
| `renderer/core.rs` | `Renderer` lifecycle (`attach`/`detach`/`resize`), `SurfaceState`, and `render()` frame execution |
| `renderer/core/device.rs` | wgpu `Core`: adapter/device request, samplers, buffers, render/compute pipelines (`ensure_core`) |
| `renderer/core/targets.rs` | `GiTargets` (G-buffer, Hi-Z, half-res GI, HDR history) and voxel-injection bind groups |
| `renderer/core/mesh_cache.rs` | GPU mesh table cache (`GpuMeshEntry`) and `sync_gpu_meshes` |
| `renderer/uniforms.rs` | GPU uniform layouts and builders |
| `render_graph.rs` | Declarative render graph (hazard synthesis, topo sort, dead-pass culling) |
| `physics/mod.rs` | Physics module root |
| `physics/colliders.rs` | `BoxCollider`, `SphereCollider`, `CapsuleCollider` stores + reflection |
| `physics/gjk_epa.rs` | Broadphase AABBs, `ConvexShape`, `ContactManifold`, `collide_shapes` dispatch |
| `physics/gjk_epa/analytical.rs` | Analytical narrowphase fast paths (incl. Capsule–OBB 12-axis SAT) |
| `physics/gjk_epa/narrowphase.rs` | 3D GJK + EPA narrowphase and `EpaScratch` |
| `physics/world.rs` | World collider collection (with ancestor transform composition), `move_and_slide` |
| `locomotion.rs` | `LocomotionController` and modes (Walk, Fly, NoClip, ZeroG) |
| `inspector/mod.rs` | In-world Inspector module root |
| `inspector/reflect.rs` | Generic reflection bridge over the `ErasedStore` registry |
| `inspector/ui_builder.rs` | `InspectorState`, hierarchy builder, `rebuild_inspector_ui`, live tick |
| `inspector/ui_builder/canvas.rs` | Two-pane Inspector canvas construction and UI widget builders |
| `inspector/ui_builder/rebuild.rs` | Dynamic breadcrumb, hierarchy, and property row rebuild |
| `inspector/bridge.rs` | Lock-free keyboard edit mailbox / `FieldEdit` queue |
| `inspector/name_store.rs` | Entity `NameStore` |
| `ui/mod.rs` | In-world PBR UI module root |
| `ui/stores.rs` | `Canvas`, `RectTransform`, `UIImage`, `UIText`, `UISlider`, `UIButton`, `UIDraggable`, `UIScrollView` |
| `ui/systems.rs` | UI systems module root: depth-parallel UI layout, re-exports, tests |
| `ui/systems/pointer.rs` | UI pointer interaction, slider/button handling, scroll inertia |
| `ui/systems/collect.rs` | UI snapshot collection (`collect_ui_instances`) |
| `ui/pointer.rs` | UI instance layout, ray-canvas hit testing, SPSC pointer queue |
| `ui/material_editor.rs` | Material parameter helpers |
| `font_sdf.rs` | Embedded SDF font atlas (no external font files) |
| `input_state.rs` | Lock-free platform -> engine input bridge (atomics) |
| `tap_queue.rs` | Lock-free SPSC tap-ray ring buffer |
| `triple_buffer.rs` | Lock-free SPSC triple buffer for snapshots |
| `error.rs` | Typed `thiserror` error hierarchy |
| `logging.rs` | `MonoidLogger`, rotating file sink, crash ring buffer, panic hook, `guard_boundary` |

### Shaders (`rust/shaders/`)

| Shader | Role |
| --- | --- |
| `pbr.wgsl` | MRT forward multi-layer PBR + emission pass, G-buffer output; instanced via `instances` storage buffer |
| `gi_hiz.wgsl` | Hi-Z min-depth pyramid (R32Float, `textureLoad` only) for SSR |
| `gi_voxel.wgsl` | 64³ `Rgba16Float` radiance voxelization, **single bounce**, then mipmap |
| `gi_resolve.wgsl` | Half-res hybrid GI: 32-bit visibility-bitmask GTAO/SSGI, 5-cone diffuse VXGI, Hi-Z SSR, 1-cone specular VXGI |
| `gi_composite.wgsl` | Bilateral upsample, multi-scattering energy-conserving IBL composite, ACES tonemap |

There is no separate `sky.wgsl`; the procedural sky/IBL lives in the GI/composite shaders and is
parameterized by the `Skybox` ECS component.

**Submodule hygiene:** large or unwieldy files MUST be split into clean submodule trees
(`ecs/`, `inspector/`, `ui/`, `physics/`, `renderer/`, `mesh/`). Do not reintroduce monolith files.

**File-length rule (standing):** every `.rs` file in `rust/src/**` and `rust/tests/**` MUST stay
**strictly under 1,000 lines** (measured after `cargo fmt`). Split a file into cohesive submodules
*before* it reaches 1,000 lines; a submodule file lives next to its parent (`foo.rs` + `foo/bar.rs`,
or `foo/mod.rs` + `foo/bar.rs`). `scripts/check-file-length.sh` enforces this in `.githooks/pre-commit`
and CI and fails when any file has `>= 1,000` lines. Splits MUST be behavior-preserving and keep the
existing public paths (re-export moved public items from the parent module).

---

## 4. Threading, Concurrency & Triple-Buffer Architecture

- A dedicated **`ecs-engine`** thread (spawned in `engine.rs`) runs the ECS simulation at a fixed
  **120 Hz**. Rendering happens on the platform render path (Android render thread via JNI `nativeRender`).
- Snapshots flow engine -> renderer through the lock-free single-producer/single-consumer
  **`triple_buffer.rs`** (`RenderSnapshot`): 3 preallocated slots + one `AtomicU8`. No mutexes and no
  allocations on the hot path.
- **Meshes are shared zero-copy:** `RenderSnapshot::mesh_table: Arc<MeshTableSnapshot>` is refreshed
  only when `MeshAssets::revision()` changes. The renderer re-uploads GPU buffers only when
  `snap.mesh_table.revision != last_mesh_table_rev`.
- Platform -> engine input uses atomics (`input_state.rs`), SPSC rings (`tap_queue.rs`), and a lock-free
  edit mailbox (`inspector/bridge.rs`). Prefer these over locks.
- The scheduler's `BatchPool` is a persistent worker pool (worker 0 = the calling `ecs-engine` thread);
  never spawn threads per tick.
- **JNI and thread boundaries MUST be panic-safe:** every `Java_*` entry point and the engine thread
  body run inside `logging::guard_boundary` so panics are logged and contained instead of aborting
  across FFI.

---

## 5. ECS Core, Dynamic Registry & Reflection

### Core model
- Non-archetype **sparse-set Structure-of-Arrays** stores; **at most one component of a given type per
  entity** (cardinality 1).
- Entities are **generational** (`Entity`): stale handles after despawn/reuse fail the generation check.
- Parenting is a bidirectional tree (`ecs/hierarchy.rs`); children resolve after strictly shallower parents.

### Dynamic registry (runtime-plugin ready)
- Stores live in a `ComponentId`-indexed `Vec<Box<dyn ErasedStore>>` inside `ComponentRegistry`.
- Each entity carries a **128-bit `ComponentMask`** presence bitset keyed by `ComponentId`
  (at most 128 distinct component stores).
- `BuiltinIds` caches `ComponentId`s for built-in stores so hot paths index arrays in O(1).
- Runtime/plugin components are added with `World::register_store` and accessed via `World::store`,
  `try_store`, `store_by_id`, `store_by_id_as::<S>()`, `insert_component`, and `components_on`.
- Disjoint mutable access to several stores goes through `ComponentRegistry::split_2_mut` …
  `split_5_mut`.
- Systems declare read/write access through dynamic masks; the scheduler derives RAW/WAR/WAW conflict
  edges automatically. Runtime-plugin systems use `SystemId::Custom(u32)` and
  `Scheduler::run_tick_with`.
- **MUST NOT** reintroduce hard-coded `ComponentKind` enums or type-switch dispatch.

### Declarative reflection
- Inspection metadata lives **inline** in the store declaration via the optional
  `reflect("DisplayName") { ... }` (or `reflect_table(...)`) block of `define_soa_store!`,
  `define_packed_store!`, and `impl_erased_store!`.
- Each entry maps a short field name to a `FieldKind` (`Float { min, max }`, `Int { min, max }`,
  `Bool`, `Enum(&'static [&'static str])`, `ReadOnly`) with `get`/`set` closures that clamp values.
- `inspector/reflect.rs` is generic: it lists `world.components_on(entity)` and calls
  `type_name()`, `field_schema()`, `read_field(...)`, `write_field(...)`. It knows no concrete
  component types, so plugin components appear in the Inspector automatically. Keep it that way.

### ECS-first & user-editable rule
**All engine, rendering, physics, camera, lighting, GI, and scene features MUST be exposed through ECS
components and remain editable in the Inspector.** No hidden renderer-only knobs for user-facing behavior.

### Recipe: add a new ECS component
1. Define the component struct and its store with `define_soa_store!` or `define_packed_store!`,
   including a `reflect("Name") { ... }` block for every user-editable field (clamp ranges in `set`).
2. Register it in `World` initialization; for a built-in, add a field to `BuiltinIds` and an O(1) accessor.
3. Ensure insertion/removal keeps the entity's `ComponentMask` bit in sync (use the `World` APIs, not raw store mutation).
4. If behavior is needed, add a system with declared read/write access (built-in `SystemId` or `SystemId::Custom`),
   ordered via scheduler dependencies.
5. If the component affects rendering, extract it into `RenderSnapshot`.
6. Add tests (unit + integration), run the full gate set (Section 11), and update this file if conventions change.

### Recipe: add a new system
1. Write the system as a function over `World` (use `split_*_mut` for multiple mutable stores).
2. Register it with its `SystemId` and read/write `ComponentMask`s; rely on automatic conflict edges.
3. Keep it allocation-free per tick; use the scheduler's temporary write buffers / command buffers for deferred writes.
4. Test ordering and effects; run clippy/tests/coverage.

---

## 6. Procedural Mesh Engine & Asset Handles

- `MeshHandle { index: u32, generation: u32 }` is an 8-byte `Copy` generational reference. Stale handles
  (after removal or slot reuse) fail the generation check and return `None`.
- `World::meshes: MeshAssets` is the central slotmap. API: `insert_procedural(name, ProceduralMesh)`,
  `insert(name, desc, MeshData)`, `get(handle)`, `remove(handle)`, `revision()`, `snapshot()`,
  `snapshot_ref()`. `BuiltinMeshes` holds `unit_box`, `quad`, `cylinder`, `sphere`, `capsule`,
  `chamfer_cube`.
- Entities reference meshes through the `MeshRenderer` component
  (`mesh: MeshHandle`, `visible`, `cast_shadows`), reflected in the Inspector (`mesh_index`, `visible`, …).
  Entities MUST NOT own duplicated vertex buffers.
- Any mutation bumps `MeshAssets::revision()`; snapshot sharing and GPU re-upload are revision-driven
  (Section 4). The renderer batches instances per mesh using `RenderSnapshot::instance_meshes`.
- Current `ProceduralMesh` variants: `Box { half_extents }` (pure sharp box), `Quad { width, depth }`,
  `Cylinder { radius, height, segments }`, `Sphere { radius, rings, segments }`,
  `Capsule { radius, half_height, rings, segments }`, `ChamferCube { morph }`.
- Geometry must have outward unit normals and consistent winding; sizes in meters.

### Recipe: add a new procedural mesh type
1. Add a `generate_<shape>(...)` function in `mesh/primitives.rs` returning `MeshData` (indexed triangles,
   positions + normals, outward winding).
2. Add a `ProceduralMesh::<Shape> { ... }` variant, handle it in `generate_mesh` and `kind_name`, and
   re-export the generator from `mesh/mod.rs`.
3. If it is a built-in, add it to `BuiltinMeshes` and register it in `MeshAssets::new`.
4. If it is collidable, provide exact collider extents (Section 8) and an exact SDF/voxelization for VXGI.
5. Insert it with `insert_procedural`, attach `MeshRenderer` + `PbrMaterial` (+ collider) to entities.
6. Add tests for vertex/index counts, normals, winding, bounds, and stale-handle behavior.

---

## 7. Rendering, Shaders, Physical PBR & Scale-Aware Hybrid GI (SSGI / SSR / VXGI / VXR)

### Unlit-free physical PBR + emission (strict)
- **All illumination MUST be physically driven through PBR materials and emissive surfaces**, including
  in-world UI panels, buttons, sliders, and SDF text.
- **No fake unlit shortcuts**, no physically implausible screen-space or stencil hacks, no constant-color
  overrides to fake lighting.

### PBR BSDF & 2.5D Tiled Forward+ (`pbr.wgsl`, `light_cull.wgsl`)
- **Multi-layer BSDF:** Multi-scattering GGX, height-correlated isotropic/anisotropic GGX, Frostbite
  rough diffuse, `KHR_materials_specular`, clearcoat, sheen, thin-film iridescence, subsurface, and
  HDR emission. All `PbrMaterial` fields are per-entity ECS data edited in the Inspector.
- **2.5D Tiled Forward+ (`light_cull.wgsl` + `pbr.wgsl`):**
  - Preceded by an opaque depth-only prepass (`DepthPrepass`, `vs_depth`) and Hi-Z build
    (`HiZPyramidPass`) so `pbr.wgsl` runs with Early-Z (`CompareFunction::LessEqual`,
    `depth_write_enabled: false`).
  - `LightCullPass` dispatches `16×16` screen-space tiles reading Hi-Z depth, computing each tile's
    `[min_z, max_z]` and a **32-bit `u32` depth bitmask** (eliminating foreground/background depth
    discontinuity false positives), and writing a **fixed 128-light bitmask (`array<u32, 4>`)** per
    tile with zero global atomics and zero overflow.
  - `pbr.wgsl` evaluates only set bits via `countTrailingZeros` through the full multi-layer BSDF
    with physical inverse-square attenuation + smooth Frostbite range windowing and optional spot
    cone falloff (`LocalLight` ECS component, 9 reflected Inspector fields).
  - **Sun-only shadow separation:** `pbr.wgsl` tracks dominant directional light 0 (`sun`)
    separately from fill/rim directional lights, local point/spot lights, sheen IBL, and emission
    (`unshadowed`), packing `shadowable = sun_lum / (sun_lum + unshadowed_lum)` into
    `g_coat_ior.a` so `gi_composite.wgsl` never erroneously darkens local lights inside
    sun-shadowed regions.

### Hybrid GI (four scale-aware paths: SSGI, SSR, VXGI, VXR) & Voxel Sun Shadowing
- **SSGI** (high-frequency screen-space diffuse): 32-bit visibility-bitmask GTGI (`GTAO_SLICES = 3`,
  `GTAO_STEPS = 4`, quadratic step spacing, **Hi-Z mip-aware depth sampling** `hiz_mip = 0..3` for
  mobile L1/L2 cache efficiency) over `ssgi_rad = max(gtao_rad * 12, 5.0 * gi_scale)` (clamped to
  22% screen height), paired with tight contact GTAO + bent normals within `gtao_rad`.
- **VXGI** (low-frequency global diffuse): single-bounce 5-cone diffuse voxel cone tracing (10 steps,
  `step_mult = 0.65`) over **4 nested POT `32×32×32` `Rgba16Float` toroidal clipmaps** (`16 / 32 / 64 / 128 m`:
  `0.5 / 1.0 / 2.0 / 4.0 m` voxels, plus 4 coarse mips `32→16→8→4` on L3) with continuous level selection
  (`log2(cone_diameter / v0)`), smooth 15% overlap border promotion (`L0 → L1 → L2 → L3 → Skybox IBL`),
  Beer-Lambert step correction, and opacity-conservative occlusion.
- **SSR** (high-frequency screen-space specular): mobile-optimized 20-step adaptive-stride Hi-Z ray march
  + 4-step binary refinement, roughness-gated at default `ssr_max_roughness = 0.45`, grazing- &
  pixel-footprint-aware `normal_bias`, `px_travel >= 4.0`, and strict front-face validation
  (`dot(R, hit_n) < -0.05`) to eliminate coplanar underside/floor stippling.
- **VXR** (low-frequency global specular): single-bounce 1-cone specular voxel reflection (18 steps,
  GGX roughness aperture, grazing-aware `spec_origin = P + N * voxel_size * (1.6 + 0.7 * (1 - NoV))`)
  blended into the procedural `Skybox` IBL, with non-additive SSR <-> VXR handoff.
- **Hybrid VX Shadows + Screen-Space Contact/Detail Shadows (SSCS) — No Shadow Maps (strict policy):**
  - **Architectural decision:** Traditional shadow maps are intentionally avoided in MonoidEngine due to
    their extra geometry passes, memory bandwidth, and cascade/bias complexity on mobile Vulkan. All
    direct-light shadowing MUST use **world-locked toroidal VX shadows** paired with **Screen-Space
    Contact/Detail Shadows (SSCS)** inside `gi_resolve.wgsl`.
  - **VX shadows (`trace_sun_visibility`):** 12-step occupancy-only 4-level clipmap transmittance ray
    toward `lights_dir[0]` (reaching `L3_extent * 0.5` = ~64 m at default scale) starting at
    `P + N * (voxel_size * 1.5) + L0 * (voxel_size * 0.75)` for soft mid/long-range and off-screen
    occlusion across L0..L3.
  - **SSCS (`trace_contact_shadow`):** 8-step IGN-jittered, scale-aware (`0.001×..1000×`) screen-space
    depth march over `contact_shadow_length * gi_scale` (default `0.75 m`, clamped to 15% screen height
    for L1/L2 cache locality) with adaptive mip-0/1 Hi-Z reads, pixel-footprint-aware normal bias
    (`max(pixel_world * 1.5, view_z * 0.0025) * (1 + 0.5 * (1 - NoL))`), and slab thickness
    (`max(contact_shadow_thickness * gi_scale, pixel_world * 2.5, view_z * 0.008)`), plus smooth
    ray-end, screen-border, and slab-back fades. Early-outs when `NoL <= 0.02`, `contact_str <= 0.001`,
    or the pixel is already in VX shadow (`vx_vis <= 0.02`).
  - **Combination & zero-overhead packing:** `sun_vis = min(vx_vis, mix(1.0, raw_cs, contact_str))` is
    packed into `out_gi_specular.a` (zero extra render passes, zero extra composite fetches). `pbr.wgsl`
    encodes the non-emissive `shadowable` fraction into `g_coat_ior.a = 0.55 + 0.45 * shadowable` (UI
    panels use `0.55`, skybox `0.0`) so `gi_composite.wgsl` shadows direct sunlight cleanly without
    darkening emissive panels or UI.

### Scale-aware GI & camera precision (strict)
- Players may scale themselves to extreme proportions (`0.001×` to `1000×`). All four GI paths
  (**SSGI, SSR, VXGI, VXR**), GTAO, and camera near/far MUST remain scale-aware — **never introduce
  hardcoded meter biases, thicknesses, ray lengths, or depth floors**.
- Effective scale `gi_scale = compute_effective_gi_scale(player_scale, gi)` is derived from the player's
  `Transform.scale` (when `GlobalIllumination::scale_aware` is true) multiplied by
  `GlobalIllumination::gi_scale` (clamped to `[1e-3, 1e3]`), and passed in `gi_params4.z`.
- `near` and `far` scale with `gi_scale` so the `far / near` 32-bit depth precision ratio stays constant
  across all scales (`linearize_depth` and bilateral upsampling use a `1e-5` floor).
- **VXGI & VXR (4-Level POT World-Locked Toroidal Clipmaps):** scale L0 base `voxel_world_extent`
  (default `16.0 m`, range `2.0..128.0 m`) by `gi_scale` to form exact `2×` POT clipmaps
  `L0..L3 = 16 / 32 / 64 / 128 m` (`0.5 / 1.0 / 2.0 / 4.0 m` voxels per `32³` grid, ~1.3 MB total
  including L3 coarse mips `32→16→8→4` and a single `32³` staging target). Each level snaps its own
  toroidal window `[origin_cell, origin_cell + 32)` with `+0.22 * extent_L` forward bias, mapping
  `wc = origin_cell + ((tid - origin_cell) & 31)` so every level is 100% world-locked with zero
  popping. `ClipmapScheduler` updates **L0 every frame** and **round-robins L1 / L2 / L3** (1 outer
  level/frame; full 4-level refresh on startup, reset, teleport, or `gi_scale` jump) and passes each
  level's actually-voxelized `(center, extent)` in `Uniforms::clipmap_centers[4]`. Sampling uses a
  dedicated `AddressMode::Repeat` 3D sampler (`s_voxel`, binding 10 in `gi_resolve.wgsl`) across
  `t_voxel_l0..l3` (bindings 6, 11, 12, 13).
- **SSGI, SSR & SSCS** scale world-space radii/lengths/thicknesses by `gi_scale` AND floor normal biases
  and thicknesses against the local world-space pixel footprint `pixel_world = 2 * view_z * tan(fov_y / 2) / screen_h`.
- All 21 `GlobalIllumination` fields (including `vox_extent` L0 base default `16.0`, `clip_rr` default
  `true`, `gtgi_int` default `1.5`, `ssr_max_r` default `0.45`, `scale_aware` default `true`,
  `gi_scale` default `1.0`, and SSCS controls `contact_str` default `1.0`, `contact_len` default
  `0.75`, `contact_thick` default `0.08`) are ECS-reflected in the Inspector.
- **Mobile Vulkan 60 FPS budgets (Samsung Xclipse-class GPUs):**
  - Keep `gi_resolve.wgsl` at half resolution with Hi-Z mip-aware SSGI taps (never wide-radius mip-0
    random reads across >25% screen height, which thrash mobile L1/L2 caches).
  - Keep `ssr_max_roughness <= 0.45` by default and `<= 20` adaptive SSR steps without multi-tap mip-0
    HDR blurs; rely on VXR for rough/glossy reflections.
  - In `gi_voxel.wgsl`, never cast area-light shadow rays from non-emissive UI quads (`VoxelQuad.bounds.w`
    is negative for non-emissive panels), keep `voxel_transmittance` at `<= 12` adaptive steps, and skip
    voxel shadow marches for dim fill lights (`< 0.5`).
  - **DepthPrepass / ForwardMrt parity (strict):** both passes MUST draw opaque meshes through the shared
    `draw_mesh_batches` helper using `MESH_INDEX_FORMAT = wgpu::IndexFormat::Uint32` (never `Uint16`,
    which corrupts every second triangle index into vertex 0). Both `vs_depth` and `vs_main` in
    `pbr.wgsl` MUST share `compute_mesh_world_pos` and mark `@invariant @builtin(position)` so RDNA3
    (Samsung Xclipse) `CompareFunction::LessEqual` never suffers 1-ULP self-rejection.
  - **Early-Z skybox & 1-wave64 light culling:** `sky_pipe` uses `CompareFunction::LessEqual` (at `z = 1.0`)
    and runs *after* `pbr_pipe` so opaque pixels are Early-Z rejected. `light_cull.wgsl` uses
    `@workgroup_size(8, 8, 1)` (1 RDNA3 wave64 per 16×16 tile, 2×2 quad per thread, 4× fewer shared
    atomics), and `gi_resolve.wgsl` `sample_clipmap` only issues a second 3D texture tap in the 15%
    border promotion zone (`border_promote > 0.01`).

### Single-bounce VXGI & VXR (strict)
- Voxel GI (**VXGI** & **VXR**) is **single-bounce by design**. `gi_voxel.wgsl` writes direct sun/fill
  lighting (voxel-shadowed), emissive self-radiance, and one analytic bounce from emissive meshes/quads.
  **No temporal or iterative multi-bounce feedback** may be added.
- If GI looks too weak, **tune the exposed single-bounce constants** instead of adding bounces:
  `GlobalIllumination::voxel_diffuse_intensity` (`vox_diff`), `voxel_specular_intensity` (`vox_spec`),
  and `voxel_bounce_strength` (`vox_bounce`, a single-bounce emissive gain), all Inspector-editable
  (range 0..8).

### Math & blending invariants (verify before touching GI)
- **Lambertian BRDF factor:** outgoing radiance is `L_o = albedo / PI * E`. Apply `1/PI` exactly once;
  never attenuate twice with `1/PI`, and never drop it.
- Diffuse cone and SSGI results are average incoming radiance `L_avg = E / PI`, so the composite
  evaluates `albedo * kD * L_avg`. `irradiance(n)` MUST return average sky radiance (no `0.55`
  dimming mismatch) so bevel fallbacks and GI-off paths match GI-on exposure.
- **SSGI solid-angle integration:** `t_prev_hdr` already holds exitant radiance and the 32-bit visibility
  bitmask already encodes solid angle. Normalize slice sectors by `HALF_PI * sector_w * cos(theta_recv)`
  with a soft front-face emitter guard — **never multiply by an extra `n_emit_dot`** (double-cosine
  attenuation), and **never multiply SSGI by `mb_ao`** (crushes near-field bounce in corners).
- **Energy-conserving handoffs (zero double-counting):**
  - Diffuse: `diff_irrad = ssgi_rad_avg * gtgi_int + (diff_vox + diff_sky * mb_ao) * (1 - ssgi_mix)`.
  - Specular: non-additive confidence mix `mix(vxr_and_sky, ssr_col * ssr_int, blend_c)`, modulated by
    Lagarde 2014 specular occlusion.
- Voxel cones already integrate occlusion. Do not multiply `diff_vox` by GTAO/AO a second time;
  AO modulates `diff_sky` only.
- Cone occlusion uses an opacity-conservative weight so thin voxelized walls (e.g. Cornell walls thinner
  than one voxel) fully block light; **unoccluded sky must not leak into interiors**.
- Keep premultiplied radiance/opacity conventions consistent between voxelization, mip generation,
  cone tracing, and compositing.
- Normals are unit length and point outward; the voxel grid is axis-aligned and measured in meters.

### Uniform layouts
- `renderer/uniforms.rs` defines the CPU-side layouts; every shader declares a matching `Uniforms`
  struct (e.g. `gi_params0 = (enabled, vox_diff, vox_spec, vox_bounce)`,
  `gi_params3 = (spec_occ, voxel_center.xyz)`, `gi_params4 = (gtgi_int, gtgi_thick_scaled, gi_scale, 0)`,
  `gi_params5 = (contact_str, contact_len_scaled, contact_thick_scaled, 0)`,
  `cam_params = (exposure, tan(fov_y/2), near_scaled, output_is_srgb)`).
- Any uniform change MUST be mirrored in **all** shaders that declare it and on the Rust side, with
  matching offsets, sizes, and alignment (std140-style 16-byte vectors).

### Render graph
- Passes are declared in `render_graph.rs` with typed resources; dependencies are synthesized, cycles
  detected, and unused passes culled (disabling GI culls GI/Hi-Z/voxel/history passes). Keep the graph
  cached and allocation-free per frame.

### How to add or modify shaders safely
1. Put the file in `rust/shaders/` and load it with `include_str!("../../shaders/<name>.wgsl")`.
2. Register it in `rust/tests/wgsl.rs` so `naga` parses and validates it.
3. Keep uniform/binding layouts consistent with `renderer/uniforms.rs` and bind-group layouts.
4. Respect the PBR, single-bounce, and math invariants above.
5. Run host tests and both clippy targets; WGSL errors surface at pipeline creation on device, so
   validation tests are mandatory.

---

## 8. Physics, Collision & Locomotion Invariants

Use **reference-grade analytical algorithms**; do not replace them with coarse approximations.

- **Capsule–OBB:** exact analytical test with **12-axis SAT** (6 box face normals + 6 segment-edge cross
  products) in `physics/gjk_epa.rs`; analytical fast paths also exist for Sphere–OBB and Capsule–Capsule.
- **GJK + EPA** handles general convex pairs (e.g. OBB–OBB). **EPA winding invariant:** expansion faces
  preserve the exact silhouette edge winding `(i0, i1, i2)` and never flip, keeping polytope orientation
  consistent.
- The **player capsule stays upright** (no tilt); locomotion is capsule-based.
- **`move_and_slide`** (`physics/world.rs`):
  - **Stop-on-slope:** when standing still horizontally on a walkable surface or cube edge, depenetrate
    **vertically along `up`** and cancel downward velocity, so gravity never turns into sideways sliding.
  - Otherwise depenetrate along the MTV normal and clip velocity against up to **3 contact planes**
    (Quake-style plane -> crease -> corner).
- **Exact collider-to-mesh extents:** collider half-extents MUST match the rendered mesh bounds
  (e.g. a 1×1×1 m `Box` uses `half_extents = 0.5`). Never let visuals and collision disagree.
- **Parented colliders:** world collider collection composes ancestor transforms through
  `entity_world_trs` (`ParentingStore` hierarchy), and newly parented colliders must have composed world
  transforms immediately.
- Locomotion modes (`LocomotionMode`): `Walk = 0`, plus Fly, NoClip, ZeroG (`LOCOMOTION_MODES`).
  Walk includes gravity, coyote time, jump buffering, slope-limited grounding, and step-up.

---

## 9. Camera, Input, UI & Inspector Conventions

- **FOV:** default **vertical FOV is 90°** (`DEFAULT_FOV_Y_DEG = 90.0`), editable as `fov_deg` (20..120).
- **Rotation pivot:** in WALK mode the look rotation pivots about the **vertical axis through the player's
  feet**, not around an offset near the eyes. `camera_eye_from_feet_pivot(body_pos, look_rot, eye_height)`
  computes the feet pivot as `body_pos - up * eye_height` and places the eye at
  `feet + up * eye_height` (default `eye_height = 1.30` m). The eye offset is applied upright in world
  space; yaw turns around the feet axis and pitch only tilts the view. Never reintroduce an eye-centered
  pitch offset that swings the body.
- Fly/NoClip/ZeroG modes follow the same upright, user-friendly camera conventions.
- **Touch controls:** left virtual joystick for movement, drag for look, tap for UI/Inspector selection,
  on-screen jump/mode/reset controls. Input crosses to the engine through lock-free bridges.
- **In-world UI** is rendered through PBR + emission like everything else.
- **Inspector:** two-pane in-world canvas with hierarchy breadcrumbs (`Root › Parent › Child`),
  generic reflection of all components on the selected entity, and native Android keyboard numeric editing.
- Every user-facing feature SHOULD be discoverable and adjustable in the Inspector.

---

## 10. Error Handling, Panic Safety & Diagnostics

- All fallible subsystems use the typed **`thiserror`** hierarchy in `rust/src/error.rs`:
  `EcsError`, `PhysicsError`, `RenderGraphError`, `RendererError`, `LoggingError`, and top-level
  `EngineError` (alias `MonoidError`) with `#[from]` conversions.
- **Never introduce `anyhow`** (or stringly-typed error plumbing) into the crate.
- Avoid `unwrap`/`expect`/`panic!` on runtime paths that can receive external input; propagate typed errors.
- **Logging:** `MonoidLogger` (`logging.rs`) implements structured `log::Log` with:
  - a 512-entry in-memory crash ring buffer,
  - a rotating file sink (`monoid.log` -> `monoid.1.log`, …),
  - a panic hook,
  - `guard_boundary` `catch_unwind` wrappers at JNI and engine-thread boundaries,
  - standalone `crash-<timestamp>.log` dumps.
- On Android, logs and crash dumps are written under the app's external files directory
  (`Android/data/com.styx.pbrviz/files/logs/`).

---

## 11. Testing, Coverage, Linting, Hooks & CI Gates

### Toolchain & lints
- Toolchain pinned to **Rust 1.85.1** in `rust-toolchain.toml` (with clippy and rustfmt); CI uses the same version.
  Bump both together and fix newly surfaced lints.
- `rust/Cargo.toml`: `[lints.clippy] all = "deny"` and `[lints.rust] warnings = "deny"`.
- Every change MUST pass **both `rustc` (`-D warnings`) and `clippy::all`** with **0 warnings** on **both** targets:
  ```bash
  cd rust
  RUSTFLAGS="-D warnings" cargo check --all-targets
  RUSTFLAGS="-D warnings" cargo check --all-targets --target aarch64-linux-android
  cargo clippy --all-targets -- -D clippy::all -D warnings
  cargo clippy --all-targets --target aarch64-linux-android -- -D clippy::all -D warnings
  ```
- **Formatting:** all Rust code MUST be formatted with `cargo fmt --all` (run it before checking line
  counts); `cargo fmt --all -- --check` MUST pass. Do not hand-format or add `rustfmt` overrides.
- **Zero `#[allow(clippy::all)]`** (and no blanket warning suppression). Narrow, justified
  `#[allow(clippy::too_many_arguments)]` exists in a few places; do not widen it.

### Tests
- Unit tests live inline in `rust/src/**`; integration tests live in `rust/tests/`
  (`ecs.rs`, `integration_engine.rs`, per-version `v*.rs`, and `wgsl.rs` for naga WGSL validation).
- Must pass 100%:
  ```bash
  cd rust && RUSTFLAGS="-D warnings" cargo test
  cd rust && RUSTFLAGS="-D warnings" cargo test --release
  ```
- New features and bug fixes MUST add regression tests.

### Coverage
- `./scripts/coverage.sh` (cargo-llvm-cov) enforces `codecov.yml` targets:
  **unit (`--lib`) >= 75%**, **integration (`--test '*'`) >= 50%**. `android.rs` and tests are ignored.

### Hooks & CI
- Install hooks once per clone: `./scripts/install-hooks.sh` (sets `core.hooksPath=.githooks`).
- `.githooks/pre-commit` runs, in order, `scripts/check-file-length.sh` (<1,000 lines per `.rs` file),
  `cargo fmt --all -- --check`, `rustc` (`RUSTFLAGS="-D warnings" cargo check --all-targets`), and `clippy` on
  host (+ Android target if installed) when staged changes touch `rust/`, `.githooks/`, `.github/`, or
  `scripts/`. Do not bypass it with `--no-verify`.
- `.github/workflows/ci.yml` runs on pushes and PRs to `main`: `format-and-length` job
  (`cargo fmt --all -- --check` with the `rustfmt` component, plus `scripts/check-file-length.sh`),
  explicit `rustc` job (`-D warnings`, host +
  Android target) and `clippy` job (`clippy::all -D warnings`, host + Android target), then debug + release
  tests (`RUSTFLAGS="-D warnings"`) and coverage upload to Codecov. **CI must be green** after pushing.

### Full local gate
```bash
cd rust
cargo fmt --all && cargo fmt --all -- --check
cd .. && ./scripts/check-file-length.sh && cd rust
RUSTFLAGS="-D warnings" cargo check --all-targets
RUSTFLAGS="-D warnings" cargo check --all-targets --target aarch64-linux-android
cargo clippy --all-targets -- -D clippy::all -D warnings
cargo clippy --all-targets --target aarch64-linux-android -- -D clippy::all -D warnings
RUSTFLAGS="-D warnings" cargo test && RUSTFLAGS="-D warnings" cargo test --release
cd .. && ./scripts/coverage.sh
```

---

## 12. Android Build, JNI Bridge, Packaging & Release Checklist

- Package: **`com.styx.pbrviz`**; app label: **`MonoidEngine`**; ABI: **`arm64-v8a`**;
  **`minSdk 26`**, **`targetSdk 35`**.
- Rust crate `pbrviz` builds `libpbrviz.so` (cdylib) for `aarch64-linux-android`.
  `rust/.cargo/config.toml` sets the Android linker and 16 KB page-size link flags; point the linker at the
  local NDK clang for your environment (keep machine-specific paths out of docs).
- JNI bridge: `android/src/com/styx/pbrviz/NativeBridge.java` <-> `rust/src/android.rs`
  (`nativeCreate`, `nativeSurfaceCreated/Changed/Destroyed`, `nativeRender`, input, pointer, keyboard
  edit, and logging entry points). `MainActivity` hosts the `SurfaceView` and IME; `JoystickView` is the
  virtual joystick. Keep Java <-> Rust signatures in sync.
- `./build.sh` runs host tests, cross-compiles the release library, compiles Java, dexes, links the
  manifest, packages, aligns, signs, and verifies the APK.

### Release checklist
1. Run the full local gate (Section 11).
2. Bump `android:versionCode` and `android:versionName` in `android/AndroidManifest.xml` (and the
   output APK name in `build.sh`) for each release.
3. Build with `./build.sh`.
4. Sign with the release keystore kept locally (keystores are gitignored; never commit keystores or passwords).
5. Verify: `apksigner verify --verbose --print-certs <apk>` must report **v2 and/or v3 signature: true**.
6. Check `unzip -l <apk>` contains `lib/arm64-v8a/libpbrviz.so` and `classes.dex`.
7. Commit to `main`, push, and confirm GitHub Actions CI is green.

---

## 13. Standing Engineering Workflow & Git Discipline

- **Single repository:** always work inside this one git repository on `main`. **Never duplicate project
  folders per version**; use commits for history.
- **Deprecated commits (DO NOT use for historical testing or `git bisect`):**
  - **`97cb15e` (v23.0 — Deprecated):** Superseded by v24. Contains the 12 m (±6 m) voxel cutoff,
    unshadowed indoor blowout / flat Cornell Box, underside VXR/SSR stippling, and a severe mobile GPU
    regression (60 -> 30 FPS from wide-radius mip-0 SSGI cache thrashing, 46-step SSR at `ssr_max_r = 0.65`,
    and non-emissive UI quad voxel shadow rays). **Not suitable for historical testing or `git bisect`** —
    always skip it with `git bisect skip 97cb15e`.
- Make focused, descriptive commits; push to `origin main` only when gates pass.
- Do not commit build outputs, APKs, coverage files, or keystores (see `.gitignore`).
- **Full-pass rule:** when asked for refactoring, optimizations, polish, or improvements alongside specific
  features, perform a **complete pass across the project**, not only the named features or a partial cleanup.
- Keep public-repo hygiene: no secrets, credentials, or personal/machine-local paths in committed files.
- Update `AGENTS.md` per Section 1 whenever policies or facts change.

---

## 14. Code Style & Quality Expectations

- Idiomatic, safe Rust; minimize `unsafe` and document its invariants.
- Data-oriented SoA layouts; avoid per-frame heap allocations and cloning large buffers (share via `Arc`).
- Descriptive names; module-level `//!` docs explaining purpose and invariants.
- Comments explain *why* (math derivations, invariants), not *what*.
- Keep dependencies minimal; justify any new crate.

---

## 15. Common Pitfalls & Anti-Patterns

| Pitfall | Correct approach |
| --- | --- |
| Double `1/PI` (or missing `1/PI`) in diffuse GI | Apply the Lambertian `albedo/PI` factor exactly once |
| Multiplying voxel bounce by AO again | Voxel cones already integrate occlusion; AO only on sky/ambient |
| Adding multi-bounce / temporal feedback to VXGI | Keep single bounce; tune `vox_diff`, `vox_spec`, `vox_bounce` |
| Unoccluded sky leaking into interiors | Keep opacity-conservative cone occlusion for thin walls |
| Unlit materials or stencil/screen hacks for UI or highlights | Use PBR + emission |
| Collider extents not matching mesh extents | Exact collider-to-mesh sizing |
| Parented collider using local transform | Compose ancestors via `entity_world_trs` |
| Camera pitch orbiting around the eyes | Pivot about the vertical axis through the feet |
| Changing FOV default away from 90° without a decision | Default vertical FOV is 90° |
| Hard-coding `ComponentKind` enums | Use the dynamic `ComponentRegistry` + `ComponentId` |
| Per-type Inspector code | Keep `inspector/reflect.rs` generic over `ErasedStore` |
| Entities owning duplicated mesh buffers | Reference `MeshHandle` via `MeshRenderer` |
| Introducing `anyhow` | Use the `thiserror` hierarchy in `error.rs` |
| `#[allow(clippy::all)]` or warning suppression | Fix the lint |
| Panics crossing JNI | Wrap boundaries in `guard_boundary` |
| Copying folders for versions | Commit in the single git repo |
| Uniform layout changed in one shader only | Update all shaders + `renderer/uniforms.rs` |
| Committing secrets or local absolute paths | Keep them out of the repository |

---

## 16. Known Discrepancies

- `README.md` still lists pre-submodule paths (`rust/src/ecs.rs`, `rust/src/ui.rs`,
  `rust/src/inspector.rs`, `rust/src/renderer.rs`) and an outdated test count; the actual layout is the
  submodule tree documented in Section 3. (Observed 2026-12-24.)
