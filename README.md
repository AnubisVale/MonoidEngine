# MonoidEngine

A compact, unlit-free, physically based real-time 3D game engine and Android renderer written in Rust and `wgpu` (Vulkan / GLES), targeting Blender Eevee-class real-time visual quality with a data-oriented ECS and live in-world editing.

## Design Goals

- **Unlit-free physically based rendering:** Every surface in the scene—including in-world UI panels, buttons, scrollbars, and SDF text—is shaded through the same PBR + emission pipeline with no unlit or stencil-hack shortcuts.
- **Data-oriented, editable ECS:** Everything in the scene (materials, lights, skybox, camera, global illumination, transforms, parenting, and UI widgets) is stored in explicit non-archetype sparse-set Structure-of-Arrays (SoA) components and exposed live in the in-world Inspector.
- **Compact & self-contained:** ~10.7k lines across Rust, WGSL, and a thin Android JNI host (`rust/src/` + `android/`).

## Key Features

### Multi-Layer Physically Based BSDF (`rust/shaders/pbr.wgsl`)
- Energy-conserving multi-scattering GGX (Turquin direct + Fdez-Agüera indirect) and Frostbite rough diffuse
- Height-correlated isotropic and anisotropic GGX microfacet specular
- `KHR_materials_specular` (`ior`, `specular_weight`, `specular_tint`)
- Physical clearcoat (`clearcoat`, `clearcoat_roughness`, `clearcoat_ior`, Kelemen visibility)
- Estevez-Kulla Charlie microfiber sheen (`sheen_color`, `sheen_roughness`)
- Belcour-Barla Airy thin-film iridescence (`iridescence`, `iridescence_ior`, `iridescence_thickness_nm`)
- Subsurface wrap/back-scattering (`subsurface`, `subsurface_color`) and HDR emission
- All 30 `PbrMaterial` fields exposed per-entity in the ECS and Inspector

### 4-Part Hybrid Real-Time Global Illumination
- **High-frequency diffuse GI & AO:** 32-bit Visibility Bitmask SSGI / GTGI (`gi_resolve.wgsl`) with bent normals and near-field color bleed from previous-frame HDR
- **Low-frequency diffuse GI:** 5-cone Voxel Cone Tracing over a ping-pong `64³` `Rgba16Float` 3D radiance volume with 6 mip levels and Beer-Lambert opacity (`gi_voxel.wgsl`)
- **High-frequency specular GI:** Linear-Z Hi-Z Screen-Space Reflections (`gi_hiz.wgsl`, `gi_resolve.wgsl`) with 36 progressive IGN-jittered steps, 6-iteration mip-0 binary search, and backface/skybox rejection
- **Low-frequency specular GI & IBL fallback:** 1-cone specular VXGI blended smoothly into the procedural `Skybox` environment (`gi_composite.wgsl`), with normal-aware bilateral upsampling and ACES tonemapping

### Declarative Render Graph (`rust/src/render_graph.rs`)
- Typed transient/imported resource handles, automatic RAW/WAR/WAW hazard synthesis, Kahn topological sort with cycle detection, and reverse-BFS dead-pass culling (toggling GI off automatically culls all GI/Hi-Z/voxel/history passes)
- Cached per `(gi_enabled, width, height)` with zero per-frame allocations

### Non-Archetype Sparse-Set SoA ECS & Parallel Scheduler (`rust/src/ecs.rs`, `rust/src/scheduler.rs`)
- Runs off the UI thread at 120 Hz and publishes lock-free triple-buffered `RenderSnapshot`s (`triple_buffer.rs`)
- Declarative `define_soa_store!` / `define_packed_store!` macros for sparse-set component stores
- Parallel DAG task scheduler with single fan-out and temporary write buffers
- Bidirectional tree `Parenting` hierarchy, free-fly `CharacterController`, 3D raycast `Button` morphing, and explicit scene components (`Skybox`, `DirectionalLight`, `Camera`, `GlobalIllumination`, `PbrMaterial`)

### In-World PBR UI & Live ECS Inspector (`rust/src/ui.rs`, `rust/src/inspector.rs`, `rust/src/font_sdf.rs`)
- Composable sparse-set UI components: `Canvas`, `RectTransform` (with true 2D `clips_children` culling), `UIImage`, `UIText` (runtime SDF font atlas), `UISlider`, `UIButton`, `UIDraggable` (3D ray-plane canvas dragging), and `UIScrollView` (smooth touch/ray scrolling with inertia and tap-vs-drag disambiguation)
- Live two-pane in-world ECS Inspector with breadcrumb Focus-In / Focus-Out hierarchy navigation (`Root › Parent › Child`), real-time component reflection, and native Android keyboard numeric editing

## Repository Layout

| Path | Description |
| --- | --- |
| `rust/src/ecs.rs` | Non-archetype sparse-set SoA ECS, entity allocator, parenting, and store macros |
| `rust/src/scheduler.rs` | Parallel DAG system scheduler and worker pool |
| `rust/src/scene.rs` | Explicit scene components (`PbrMaterial`, `DirectionalLight`, `Skybox`, `Camera`, `GlobalIllumination`) |
| `rust/src/engine.rs` | Dedicated ECS simulation thread, scene setup, and snapshot extraction |
| `rust/src/ui.rs` | In-world PBR UI layout, pointer raycasting, `UIDraggable`, `UIScrollView`, and 2D viewport clipping |
| `rust/src/inspector.rs` | Static component reflection and live in-world Inspector with breadcrumb navigation |
| `rust/src/render_graph.rs` | Declarative render graph with dependency synthesis and dead-pass culling |
| `rust/src/renderer.rs` | `wgpu` renderer and GPU pass builders |
| `rust/shaders/*.wgsl` | WGSL shaders (`pbr`, `gi_hiz`, `gi_voxel`, `gi_resolve`, `gi_composite`) |
| `rust/tests/` | Host unit/integration test suite (72 tests, including `naga` WGSL validation) |
| `android/` | Thin Android `SurfaceView` + JNI + virtual joystick + IME bridge |
| `build.sh` | Cross-compiles `aarch64-linux-android` Rust library and packages/signs the APK |
| `.githooks/pre-commit` | Versioned git hook that runs `clippy::all` with `-D warnings` before each commit |
| `scripts/install-hooks.sh` | One-command setup that points git at `.githooks/` |
| `scripts/coverage.sh` | Measures unit/integration coverage with `cargo-llvm-cov` and enforces the thresholds |
| `.github/workflows/ci.yml` | GitHub Actions CI: clippy lint job, tests, and Codecov coverage |

## Building & Testing

### Host Test Suite (including WGSL validation)
```bash
cd rust
cargo test
cargo test --release
```

### Android APK (`arm64-v8a`)
Requires Rust with the `aarch64-linux-android` target, Android SDK (`android-35` + build-tools), Android NDK, and OpenJDK:
```bash
./build.sh
```

## License

MIT — see [LICENSE](LICENSE).

## Testing, Coverage & Diagnostics

MonoidEngine enforces Codecov coverage gates via `cargo-llvm-cov` (configured in `codecov.yml` and `.github/workflows/ci.yml`):
- **Unit tests (`--lib`):** target **≥ 75%** line coverage
- **Integration tests (`--test '*'`):** target **≥ 50%** line coverage

Run the full local test & coverage verification suite:

```bash
cd rust && RUSTFLAGS="-D warnings" cargo test && cargo test --release
./scripts/coverage.sh
```

### Error Handling & Crash Logging
- All subsystems expose typed `thiserror` errors in `rust/src/error.rs` (`EcsError`, `PhysicsError`, `RenderGraphError`, `RendererError`, `LoggingError`, `EngineError` / `MonoidError`) with zero `anyhow` usage.
- `rust/src/logging.rs` provides a structured `log::Log` implementation with a 512-entry in-memory crash ring buffer, rotating file sink (`monoid.log`), panic hook, `guard_boundary` `catch_unwind` wrappers at JNI and engine-thread boundaries, and standalone `crash-<timestamp>.log` dumps.
- On Android, logs and crash dumps are written automatically to `Android/data/com.styx.pbrviz/files/logs/`.

### Linting (`clippy::all`) & Git Hooks
`clippy::all` is enforced as errors. `rust/Cargo.toml` sets `[lints.clippy] all = "deny"` and `[lints.rust] warnings = "deny"`, so even a plain `cargo clippy` fails on any `clippy::all` lint or compiler warning.

```bash
# One-time setup on a fresh clone: enable the versioned pre-commit hook
./scripts/install-hooks.sh          # same as: git config core.hooksPath .githooks
rustup component add clippy         # if clippy is not installed yet

# Manual lint (host + Android target)
cd rust
cargo clippy --all-targets -- -D clippy::all -D warnings
cargo clippy --all-targets --target aarch64-linux-android -- -D clippy::all -D warnings
```

- **Pre-commit hook** (`.githooks/pre-commit`): when staged changes touch `rust/`, `.githooks/`, `.github/`, or `scripts/install-hooks.sh`, it runs `cargo clippy --all-targets -- -D clippy::all -D warnings` (plus the `aarch64-linux-android` target when installed) and blocks the commit if anything is flagged.
- **CI** (`.github/workflows/ci.yml`): a `clippy` job installs clippy and runs the same checks on host and `aarch64-linux-android` before the test & coverage job, on every push and pull request to `main`.
- **Pinned toolchain** (`rust-toolchain.toml`, Rust 1.85.1): `clippy::all` gains new lints in newer Rust releases, so the toolchain is pinned to keep local hooks and CI deterministic. Newer Clippy releases (e.g. 1.100) flag additional patterns, some of whose fixes (`is_multiple_of`, `io::Error::other`) need Rust ≥ 1.87. Bump the pin in `rust-toolchain.toml` and `.github/workflows/ci.yml` together and fix any newly flagged lints.
