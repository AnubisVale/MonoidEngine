//! Parallel execution engine for the sparse-set ECS.
//!
//! * `BatchPool`: persistent worker pool (worker 0 = the calling ecs-engine thread). Jobs are fanned out in
//!   cache-line-aligned batches claimed through an atomic index; no per-tick thread spawning or allocation.
//! * `Scheduler`: systems as DAG nodes with read/write component masks. Conflict edges (RAW/WAR/WAW) are
//!   computed automatically, transitively reduced, and topologically sorted. Execution is single-fan-out:
//!   one node at a time, each fanned out across the pool (zero cross-system race surface).
//! * `TempWriteBuffers<T>` / `CommandBuffers`: opt-in, cache-line-aligned per-worker output buffers flushed
//!   deterministically at the end of a node.
use crate::ecs::{
    button_morph_system, button_raycast_system, character_controller_system_ex,
    input_ingest_system, spinner_system, transform_matrix_system, BuiltinIds, ButtonStore,
    CharacterControllerStore, Entity, ParentingStore, SpinnerStore, TransformStore, UserInputStore,
    World,
};
use crate::input_state::InputFrame;
use crate::locomotion::locomotion_system;
use crate::locomotion::LocomotionControllerStore;
use crate::tap_queue::Ray;
use crate::ui::{ui_layout_system, ui_pointer_system, PointerEvent};
use crate::ui::{CanvasStore, RectTransformStore, UIScrollViewStore};
use std::cell::UnsafeCell;
use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Condvar, Mutex};
use std::thread::JoinHandle;

pub const PARALLEL_THRESHOLD: usize = 256;
/// Entities per batch (multiple of 16 = cache-line aligned for f32 / Vec3A columns).
pub const BATCH_SIZE: usize = 64;

// ------------------------------------------------------------------ BatchPool

struct Job {
    data: *const (),
    trampoline: fn(*const (), usize, Range<usize>),
    next_idx: AtomicUsize,
    total_len: usize,
    batch_size: usize,
    /// background workers that still must observe & finish this job
    remaining_workers: AtomicUsize,
}
// SAFETY: the job (and the closure it points to) lives on the caller's stack until every worker has
// finished it, which the caller waits for before returning.
unsafe impl Send for Job {}
unsafe impl Sync for Job {}

struct Shared {
    job: UnsafeCell<Option<*const Job>>,
    lock: Mutex<()>,
    cv: Condvar,
    job_epoch: AtomicU64,
    shutdown: AtomicBool,
}
unsafe impl Send for Shared {}
unsafe impl Sync for Shared {}

fn trampoline<F: Fn(usize, Range<usize>) + Sync>(
    data: *const (),
    worker: usize,
    range: Range<usize>,
) {
    // SAFETY: data points to the live closure `F` for the duration of the job.
    let f = unsafe { &*(data as *const F) };
    f(worker, range);
}

pub struct BatchPool {
    shared: std::sync::Arc<Shared>,
    workers: Vec<JoinHandle<()>>,
    num_workers: usize,
}

impl BatchPool {
    pub fn new() -> Self {
        let n = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .clamp(2, 8);
        Self::with_workers(n)
    }
    pub fn with_workers(n: usize) -> Self {
        let n = n.max(1);
        let shared = std::sync::Arc::new(Shared {
            job: UnsafeCell::new(None),
            lock: Mutex::new(()),
            cv: Condvar::new(),
            job_epoch: AtomicU64::new(0),
            shutdown: AtomicBool::new(false),
        });
        let mut workers = Vec::new();
        for id in 1..n {
            let s = shared.clone();
            workers.push(
                std::thread::Builder::new()
                    .name(format!("ecs-worker-{id}"))
                    .spawn(move || worker_loop(s, id))
                    .expect("spawn ecs worker"),
            );
        }
        BatchPool {
            shared,
            workers,
            num_workers: n,
        }
    }
    pub fn num_workers(&self) -> usize {
        self.num_workers
    }

    /// Run `f(worker_id, range)` over `0..total_len` in batches. Small jobs run inline on worker 0.
    pub fn parallel_for_batches<F: Fn(usize, Range<usize>) + Sync>(
        &self,
        total_len: usize,
        batch_size: usize,
        f: &F,
    ) {
        if total_len == 0 {
            return;
        }
        let batch_size = batch_size.max(1);
        if total_len <= batch_size || total_len < PARALLEL_THRESHOLD || self.num_workers == 1 {
            f(0, 0..total_len);
            return;
        }
        let job = Job {
            data: f as *const F as *const (),
            trampoline: trampoline::<F>,
            next_idx: AtomicUsize::new(0),
            total_len,
            batch_size,
            remaining_workers: AtomicUsize::new(self.num_workers - 1),
        };
        {
            let _g = self.shared.lock.lock().unwrap_or_else(|p| p.into_inner());
            unsafe {
                *self.shared.job.get() = Some(&job as *const Job);
            }
            self.shared.job_epoch.fetch_add(1, Ordering::Release);
            self.shared.cv.notify_all();
        }
        // worker 0 participates in the same claiming loop
        run_job(&job, 0);
        // wait until every background worker has observed and finished this job
        while job.remaining_workers.load(Ordering::Acquire) != 0 {
            std::hint::spin_loop();
        }
        {
            let _g = self.shared.lock.lock().unwrap_or_else(|p| p.into_inner());
            unsafe {
                *self.shared.job.get() = None;
            }
        }
    }

    pub fn shutdown(&mut self) {
        {
            let _g = self.shared.lock.lock().unwrap_or_else(|p| p.into_inner());
            self.shared.shutdown.store(true, Ordering::Release);
            self.shared.cv.notify_all();
        }
        for w in self.workers.drain(..) {
            let _ = w.join();
        }
    }
}

impl Default for BatchPool {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for BatchPool {
    fn drop(&mut self) {
        self.shutdown();
    }
}

fn run_job(job: &Job, worker: usize) {
    loop {
        let start = job.next_idx.fetch_add(job.batch_size, Ordering::Relaxed);
        if start >= job.total_len {
            break;
        }
        let end = (start + job.batch_size).min(job.total_len);
        (job.trampoline)(job.data, worker, start..end);
    }
}

fn worker_loop(s: std::sync::Arc<Shared>, id: usize) {
    let mut seen_epoch = 0u64;
    loop {
        let job_ptr: *const Job;
        {
            let mut g = s.lock.lock().unwrap_or_else(|p| p.into_inner());
            loop {
                if s.shutdown.load(Ordering::Acquire) {
                    return;
                }
                let e = s.job_epoch.load(Ordering::Acquire);
                if e != seen_epoch {
                    seen_epoch = e;
                    break;
                }
                g = s.cv.wait(g).unwrap_or_else(|p| p.into_inner());
            }
            job_ptr = unsafe { *s.job.get() }.unwrap_or(std::ptr::null());
        }
        if job_ptr.is_null() {
            continue;
        }
        // SAFETY: caller keeps the job alive until remaining_workers reaches 0.
        let job = unsafe { &*job_ptr };
        run_job(job, id);
        job.remaining_workers.fetch_sub(1, Ordering::AcqRel);
    }
}

// ------------------------------------------------------------------ Temp writes / commands

#[repr(align(64))]
pub struct AlignedSlot<T> {
    pub items: Vec<T>,
}

pub struct TempWriteBuffers<T> {
    slots: Vec<UnsafeCell<AlignedSlot<T>>>,
}
unsafe impl<T: Send> Send for TempWriteBuffers<T> {}
unsafe impl<T: Send> Sync for TempWriteBuffers<T> {}

impl<T> TempWriteBuffers<T> {
    pub fn new(num_workers: usize) -> Self {
        TempWriteBuffers {
            slots: (0..num_workers.max(1))
                .map(|_| UnsafeCell::new(AlignedSlot { items: Vec::new() }))
                .collect(),
        }
    }
    pub fn num_slots(&self) -> usize {
        self.slots.len()
    }
    /// Lock-free and atomic-free: during a fan-out each worker only ever touches its own slot.
    /// `worker_id` must be < num_slots (debug-asserted; out-of-range ids are ignored in release).
    pub fn push_for_worker(&self, worker_id: usize, item: T) {
        debug_assert!(worker_id < self.slots.len(), "worker_id out of range");
        if worker_id >= self.slots.len() {
            return;
        }
        // SAFETY: exclusive per-worker access during the fan-out.
        unsafe {
            (*self.slots[worker_id].get()).items.push(item);
        }
    }
    /// Drain all slots in deterministic worker order; Vec capacities are kept (no realloc next tick).
    pub fn flush(&mut self, mut apply: impl FnMut(T)) {
        for s in &mut self.slots {
            for item in s.get_mut().items.drain(..) {
                apply(item);
            }
        }
    }
    pub fn pending(&self) -> usize {
        self.slots
            .iter()
            .map(|s| unsafe { (*s.get()).items.len() })
            .sum()
    }
    pub fn capacities(&self) -> Vec<usize> {
        self.slots
            .iter()
            .map(|s| unsafe { (*s.get()).items.capacity() })
            .collect()
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum EcsCommand {
    Despawn(Entity),
    SetMorphTarget { entity: Entity, toggled: u8 },
    SetParent { child: Entity, parent: Entity },
    DetachParent(Entity),
}

pub struct CommandBuffers {
    pub inner: TempWriteBuffers<EcsCommand>,
}

impl CommandBuffers {
    pub fn new(num_workers: usize) -> Self {
        CommandBuffers {
            inner: TempWriteBuffers::new(num_workers),
        }
    }
    pub fn push_for_worker(&self, worker_id: usize, cmd: EcsCommand) {
        self.inner.push_for_worker(worker_id, cmd);
    }
    /// Apply queued commands to the world in deterministic worker order.
    pub fn flush(&mut self, world: &mut World) {
        self.inner.flush(|cmd| match cmd {
            EcsCommand::Despawn(e) => {
                world.despawn(e);
            }
            EcsCommand::SetMorphTarget { entity, toggled } => {
                if let Some(d) = world.buttons().dense_of(entity) {
                    world.buttons_mut().toggled[d] = toggled & 1;
                }
            }
            EcsCommand::SetParent { child, parent } => {
                let _ = world.set_parent(child, parent);
            }
            EcsCommand::DetachParent(e) => {
                world.detach_parent(e);
            }
        });
    }
}

// ------------------------------------------------------------------ Scheduler

pub use crate::ecs::ComponentMask;

impl ComponentMask {
    pub const TRANSFORM: ComponentMask = ComponentMask::from_id(BuiltinIds::DEFAULT.transform);
    pub const SPINNER: ComponentMask = ComponentMask::from_id(BuiltinIds::DEFAULT.spinner);
    pub const BUTTON: ComponentMask = ComponentMask::from_id(BuiltinIds::DEFAULT.button);
    pub const USER_INPUT: ComponentMask = ComponentMask::from_id(BuiltinIds::DEFAULT.user_input);
    pub const CHARACTER_CONTROLLER: ComponentMask =
        ComponentMask::from_id(BuiltinIds::DEFAULT.character_controller);
    pub const MESH_RENDERER: ComponentMask =
        ComponentMask::from_id(BuiltinIds::DEFAULT.mesh_renderer);
    pub const RENDERABLE: ComponentMask = Self::MESH_RENDERER;
    pub const PARENTING: ComponentMask = ComponentMask::from_id(BuiltinIds::DEFAULT.parenting);
    pub const UI: ComponentMask = BuiltinIds::DEFAULT.ui_mask();
    pub const PHYSICS: ComponentMask = BuiltinIds::DEFAULT.collider_mask();
    pub const LOCOMOTION: ComponentMask =
        ComponentMask::from_id(BuiltinIds::DEFAULT.locomotion_controller);
}

#[derive(Clone, Copy, Debug)]
pub struct SystemAccess {
    pub reads: ComponentMask,
    pub writes: ComponentMask,
    pub uses_temp_writes: bool,
}
impl SystemAccess {
    pub const fn new(reads: ComponentMask, writes: ComponentMask) -> Self {
        SystemAccess {
            reads,
            writes,
            uses_temp_writes: false,
        }
    }
    pub const fn with_temp_writes(mut self) -> Self {
        self.uses_temp_writes = true;
        self
    }
}

#[derive(Clone, Debug)]
pub struct SystemNode {
    pub name: &'static str,
    pub access: SystemAccess,
    pub deps: Vec<usize>,       // nodes that must run before this one
    pub dependents: Vec<usize>, // nodes that run after this one
}

/// True if running A then B could conflict (RAW, WAR or WAW).
pub fn conflicts(a: &SystemAccess, b: &SystemAccess) -> bool {
    a.writes.intersects(b.reads.union(b.writes))
        || b.writes.intersects(a.reads)
        || a.writes.intersects(ComponentMask::STRUCTURAL)
        || b.writes.intersects(ComponentMask::STRUCTURAL)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SystemId {
    InputIngest,
    CharacterController,
    Locomotion,
    Spinner,
    ButtonRaycast,
    ButtonMorph,
    UiLayout,
    TransformMatrix,
    FlushCommands,
    /// Runtime-plugin custom system dispatched via `Scheduler::run_tick_with`.
    Custom(u32),
}

#[derive(Clone, Debug)]
pub struct Scheduler {
    pub nodes: Vec<SystemNode>,
    pub ids: Vec<SystemId>,
    pub exec_order: Vec<usize>,
}

impl Scheduler {
    /// Build from (id, name, access) in registration order. Registration order breaks ties, and edges always
    /// point from the earlier-registered to the later-registered conflicting node.
    pub fn build(specs: Vec<(SystemId, &'static str, SystemAccess)>) -> Result<Scheduler, String> {
        let n = specs.len();
        let mut nodes: Vec<SystemNode> = specs
            .iter()
            .map(|(_, name, access)| SystemNode {
                name,
                access: *access,
                deps: vec![],
                dependents: vec![],
            })
            .collect();
        let ids: Vec<SystemId> = specs.iter().map(|s| s.0).collect();
        let mut edge = vec![vec![false; n]; n];
        for a in 0..n {
            for b in (a + 1)..n {
                if conflicts(&nodes[a].access, &nodes[b].access) {
                    edge[a][b] = true;
                }
            }
        }
        // transitive reduction: drop a->b if a path a->...->b of length >= 2 exists
        let reach = |edge: &Vec<Vec<bool>>, from: usize, to: usize, skip_direct: bool| -> bool {
            let mut stack = vec![from];
            let mut seen = vec![false; n];
            while let Some(u) = stack.pop() {
                for (v, was_seen) in seen.iter_mut().enumerate() {
                    if !edge[u][v] {
                        continue;
                    }
                    if skip_direct && u == from && v == to {
                        continue;
                    }
                    if v == to {
                        return true;
                    }
                    if !*was_seen {
                        *was_seen = true;
                        stack.push(v);
                    }
                }
            }
            false
        };
        let orig = edge.clone();
        for a in 0..n {
            for b in 0..n {
                if orig[a][b] && reach(&orig, a, b, true) {
                    edge[a][b] = false;
                }
            }
        }
        for a in 0..n {
            for b in 0..n {
                if edge[a][b] {
                    nodes[a].dependents.push(b);
                    nodes[b].deps.push(a);
                }
            }
        }
        // Kahn with registration-order tie-break
        let mut indeg: Vec<usize> = nodes.iter().map(|x| x.deps.len()).collect();
        let mut order = Vec::with_capacity(n);
        let mut done = vec![false; n];
        for _ in 0..n {
            let next = (0..n).find(|&i| !done[i] && indeg[i] == 0);
            let i = match next {
                Some(i) => i,
                None => return Err("cycle in system DAG".into()),
            };
            done[i] = true;
            order.push(i);
            for &d in &nodes[i].dependents {
                indeg[d] -= 1;
            }
        }
        Ok(Scheduler {
            nodes,
            ids,
            exec_order: order,
        })
    }

    /// The engine's default system graph keyed by `BuiltinIds::DEFAULT` `ComponentId`s.
    pub fn engine_default() -> Scheduler {
        Self::engine_default_for(BuiltinIds::DEFAULT)
    }

    /// Build the engine's default system graph for a specific `BuiltinIds` table.
    pub fn engine_default_for(b: BuiltinIds) -> Scheduler {
        let m = ComponentMask::from_id;
        let ui = b.ui_mask();
        let phys = b.collider_mask();
        Scheduler::build(vec![
            (
                SystemId::InputIngest,
                "input_ingest",
                SystemAccess::new(ComponentMask::EMPTY, m(b.user_input)),
            ),
            (
                SystemId::CharacterController,
                "character_controller",
                SystemAccess::new(
                    m(b.user_input),
                    m(b.character_controller) | m(b.user_input) | m(b.transform),
                ),
            ),
            (
                SystemId::Locomotion,
                "locomotion",
                SystemAccess::new(
                    m(b.user_input) | phys | m(b.parenting),
                    m(b.locomotion_controller)
                        | m(b.user_input)
                        | m(b.transform)
                        | m(b.character_controller),
                ),
            ),
            (
                SystemId::Spinner,
                "spinner",
                SystemAccess::new(m(b.spinner), m(b.transform)),
            ),
            (
                SystemId::ButtonRaycast,
                "button_raycast",
                SystemAccess::new(m(b.transform), m(b.button)),
            ),
            (
                SystemId::ButtonMorph,
                "button_morph",
                SystemAccess::new(ComponentMask::EMPTY, m(b.button)),
            ),
            (
                SystemId::UiLayout,
                "ui_layout",
                SystemAccess::new(m(b.parenting) | ui, ui | m(b.transform)),
            ),
            (
                SystemId::TransformMatrix,
                "transform_matrix",
                SystemAccess::new(m(b.transform) | m(b.parenting), m(b.transform)),
            ),
            (
                SystemId::FlushCommands,
                "flush_commands",
                SystemAccess::new(ComponentMask::EMPTY, ComponentMask::STRUCTURAL)
                    .with_temp_writes(),
            ),
        ])
        .expect("engine DAG is acyclic")
    }

    pub fn order_names(&self) -> Vec<&'static str> {
        self.exec_order
            .iter()
            .map(|&i| self.nodes[i].name)
            .collect()
    }

    /// Single-fan-out execution: nodes run one at a time in topological order, each fanned out on the pool.
    pub fn run_tick(&self, world: &mut World, pool: &BatchPool, ctx: &mut TickContext) {
        self.run_tick_with(world, pool, ctx, &mut |_, _, _, _| {});
    }

    /// Execute one tick, dispatching any `SystemId::Custom(id)` plugin nodes to `custom_runner`.
    pub fn run_tick_with<F>(
        &self,
        world: &mut World,
        pool: &BatchPool,
        ctx: &mut TickContext,
        custom_runner: &mut F,
    ) where
        F: FnMut(u32, &mut World, &BatchPool, &mut TickContext),
    {
        let b = world.builtins;
        for &i in &self.exec_order {
            match self.ids[i] {
                SystemId::InputIngest => input_ingest_system(&ctx.input, world.inputs_mut()),
                SystemId::CharacterController => {
                    let (ctrl, inp, tr, loco) = world.registry.split_4_mut::<
                        CharacterControllerStore,
                        UserInputStore,
                        TransformStore,
                        LocomotionControllerStore,
                    >(b.character_controller, b.user_input, b.transform, b.locomotion_controller);
                    character_controller_system_ex(ctx.dt, pool, ctrl, inp, tr, Some(loco));
                }
                SystemId::Locomotion => locomotion_system(ctx.dt, world),
                SystemId::Spinner => {
                    let (sp, tr) = world
                        .registry
                        .split_2_mut::<SpinnerStore, TransformStore>(b.spinner, b.transform);
                    spinner_system(ctx.dt, pool, sp, tr);
                }
                SystemId::ButtonRaycast => {
                    if !ctx.rays.is_empty() {
                        let (bt, tr) = world
                            .registry
                            .split_2_mut::<ButtonStore, TransformStore>(b.button, b.transform);
                        ctx.button_hits += button_raycast_system(ctx.rays, bt, tr);
                    }
                }
                SystemId::ButtonMorph => button_morph_system(ctx.dt, pool, world.buttons_mut()),
                SystemId::UiLayout => {
                    if !ctx.pointer_events.is_empty() {
                        ui_pointer_system(ctx.pointer_events, world);
                    }
                    crate::ui::ui_scroll_inertia_system(ctx.dt, world);
                    crate::inspector::inspector_tick_system(world);
                    let (tr, par, canv, rects, scrolls) = world.registry.split_5_mut::<
                        TransformStore,
                        ParentingStore,
                        CanvasStore,
                        RectTransformStore,
                        UIScrollViewStore,
                    >(b.transform, b.parenting, b.canvas, b.rect_transform, b.ui_scroll_view);
                    ui_layout_system(pool, tr, par, canv, rects, scrolls);
                }
                SystemId::TransformMatrix => {
                    let (tr, par) = world
                        .registry
                        .split_2_mut::<TransformStore, ParentingStore>(b.transform, b.parenting);
                    transform_matrix_system(pool, tr, par);
                }
                SystemId::FlushCommands => ctx.commands.flush(world),
                SystemId::Custom(id) => custom_runner(id, world, pool, ctx),
            }
        }
    }
}

impl TickContext {
    pub fn new(num_workers: usize) -> TickContext {
        TickContext {
            dt: 0.0,
            input: InputFrame::default(),
            rays: &[],
            pointer_events: &[],
            commands: CommandBuffers::new(num_workers),
            button_hits: 0,
        }
    }
}

pub struct TickContext {
    pub dt: f32,
    pub input: InputFrame,
    pub rays: &'static [Ray],
    pub pointer_events: &'static [PointerEvent],
    pub commands: CommandBuffers,
    pub button_hits: u32,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ecs::{Transform, World};
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn batch_pool_executes_small_and_large_workloads() {
        let mut pool = BatchPool::new();
        assert!(pool.num_workers() >= 1);

        let small_sum = AtomicUsize::new(0);
        pool.parallel_for_batches(100, BATCH_SIZE, &|_wid, range| {
            for i in range {
                small_sum.fetch_add(i, Ordering::Relaxed);
            }
        });
        assert_eq!(small_sum.load(Ordering::Relaxed), 4950);

        let large_sum = AtomicUsize::new(0);
        let n = PARALLEL_THRESHOLD * 3;
        pool.parallel_for_batches(n, BATCH_SIZE, &|_wid, range| {
            for i in range {
                large_sum.fetch_add(i, Ordering::Relaxed);
            }
        });
        assert_eq!(large_sum.load(Ordering::Relaxed), n * (n - 1) / 2);

        pool.parallel_for_batches(0, BATCH_SIZE, &|_, _| panic!("should not run for count=0"));
        pool.shutdown();
    }

    #[test]
    fn temp_write_buffers_and_command_buffers() {
        let mut twb: TempWriteBuffers<u32> = TempWriteBuffers::new(4);
        assert_eq!(twb.num_slots(), 4);
        twb.push_for_worker(0, 10);
        twb.push_for_worker(2, 20);
        twb.push_for_worker(2, 30);
        assert_eq!(twb.pending(), 3);
        let mut collected = Vec::new();
        twb.flush(|v| collected.push(v));
        assert_eq!(collected, vec![10, 20, 30]);
        assert_eq!(twb.pending(), 0);
        assert_eq!(twb.capacities().len(), 4);

        let mut world = World::default();
        let e = world.spawn();
        world.insert_transform(e, Transform::default());
        let mut cmds = CommandBuffers::new(2);
        cmds.push_for_worker(0, EcsCommand::Despawn(e));
        cmds.flush(&mut world);
        assert!(!world.entities.is_alive(e));
    }

    #[test]
    fn scheduler_conflict_detection_and_default_dag() {
        let a = SystemAccess {
            reads: ComponentMask::TRANSFORM,
            writes: ComponentMask::SPINNER,
            uses_temp_writes: false,
        };
        let b = SystemAccess {
            reads: ComponentMask::SPINNER,
            writes: ComponentMask::BUTTON,
            uses_temp_writes: false,
        };
        let c = SystemAccess {
            reads: ComponentMask::TRANSFORM,
            writes: ComponentMask::UI,
            uses_temp_writes: false,
        };
        assert!(conflicts(&a, &b));
        assert!(!conflicts(&a, &c));

        let sched = Scheduler::engine_default();
        let names = sched.order_names();
        assert!(names.len() >= 8);
        assert!(names.contains(&"locomotion"));
        assert!(names.contains(&"transforms") || names.iter().any(|n| n.contains("transform")));
        let _ctx = TickContext::new(2);
    }
}
