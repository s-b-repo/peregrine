//! Per-lane telemetry and adaptive scheduling substrate.
//!
//! The 3-lane MoE executor ([`crate::concurrent::moe_forward_concurrent`]) runs
//! I/O, CPU compute, and GPU compute concurrently. This module tracks per-lane
//! wall time and exposes it as [`LaneTimings`]; the [`BubbleTuner`] maintains an
//! EWMA and reports a bias signal when one lane starts dominating (a pipeline
//! bubble). [`LaneBalancer`] turns that signal into a per-expert placement
//! recommendation.
//!
//! Everything here is correctness-neutral — timings only reorder or offload
//! work; per-expert numerics are unchanged. The one exception mirrors
//! [`LaneBalancer::choose`]'s own caveat: the deterministic row split
//! ([`plan_row_split`], `COLI_SPLIT_FRAC`) moves whole rows between the int4
//! CPU lane and the resident GPU lane, so with a GPU tier present and a
//! non-zero fraction the affected rows' low-order bits follow the lane that
//! computed them. The split is a pure function of the routing table and the
//! configured fraction — never of measured timing — so a given configuration
//! still reproduces itself exactly, and with no GPU tier every fraction
//! degrades to the historical all-CPU output.

use std::sync::atomic::{AtomicU64, Ordering};

/// One forward's per-lane wall time, microseconds. Populated by the executor
/// after each layer's reduce and reset between forwards.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LaneTimings {
    pub io_us: u64,
    pub cpu_us: u64,
    pub gpu_us: u64,
    pub reduce_us: u64,
    /// Expert-slab bytes the CPU lane processed this forward (weight + scale
    /// regions of every streamed expert). With `cpu_us` this yields the
    /// effective CPU-lane bandwidth the memory-bandwidth governor watches.
    pub cpu_bytes: u64,
    /// **Wall** time inside the concurrent MoE lane, summed over the forward's
    /// layers. The other fields are summed over *threads*, so on their own they
    /// cannot say whether a lane was saturated or idle: `io_us` of 17 s could be
    /// four rings busy for 4.3 s or one ring busy for 17 s. Against this, they
    /// can — `io_us / (rings × lane_wall_us)` is the I/O lane's duty cycle, and
    /// `lane_wall_us` against the forward's own wall clock is how much of a token
    /// is even spent in the MoE lane rather than in attention and the router.
    pub lane_wall_us: u64,
    /// Time I/O threads spent **acquiring the warm-cache mutex** (probe and
    /// insert), summed over threads like `io_us`. This is the evidence counter
    /// for cache-lock contention: the lock is taken per expert by every ring,
    /// and once the cache runs full each miss-insert also pays an O(residents)
    /// victim scan inside it. Decides whether a sharded cache is warranted —
    /// per the measurement discipline, contention gets a number before it gets
    /// a fix.
    pub cache_wait_us: u64,
}

/// Atomic accumulator so several scoped threads can bump without a lock. The
/// executor calls [`Self::add_io`] / `add_cpu` / `add_gpu` / `add_reduce` and,
/// at the end of the forward, [`Self::snapshot_and_reset`] to hand the summed
/// timings to the tuner.
pub struct LaneTimingsAccum {
    io_us: AtomicU64,
    cpu_us: AtomicU64,
    gpu_us: AtomicU64,
    reduce_us: AtomicU64,
    cpu_bytes: AtomicU64,
    lane_wall_us: AtomicU64,
    cache_wait_us: AtomicU64,
}

impl Default for LaneTimingsAccum {
    fn default() -> LaneTimingsAccum {
        LaneTimingsAccum {
            io_us: AtomicU64::new(0),
            cpu_us: AtomicU64::new(0),
            gpu_us: AtomicU64::new(0),
            reduce_us: AtomicU64::new(0),
            cpu_bytes: AtomicU64::new(0),
            lane_wall_us: AtomicU64::new(0),
            cache_wait_us: AtomicU64::new(0),
        }
    }
}

impl LaneTimingsAccum {
    pub fn new() -> LaneTimingsAccum {
        LaneTimingsAccum::default()
    }

    pub fn add_io(&self, us: u64) {
        self.io_us.fetch_add(us, Ordering::Relaxed);
    }

    pub fn add_cpu(&self, us: u64) {
        self.cpu_us.fetch_add(us, Ordering::Relaxed);
    }

    pub fn add_gpu(&self, us: u64) {
        self.gpu_us.fetch_add(us, Ordering::Relaxed);
    }

    pub fn add_reduce(&self, us: u64) {
        self.reduce_us.fetch_add(us, Ordering::Relaxed);
    }

    /// Count expert-slab bytes the CPU lane consumed (bandwidth substrate).
    pub fn add_cpu_bytes(&self, bytes: u64) {
        self.cpu_bytes.fetch_add(bytes, Ordering::Relaxed);
    }

    /// Wall time of one concurrent-MoE call. The denominator that turns the
    /// thread-summed lane counters into duty cycles.
    pub fn add_lane_wall(&self, us: u64) {
        self.lane_wall_us.fetch_add(us, Ordering::Relaxed);
    }

    /// Time an I/O thread spent acquiring the warm-cache mutex (see
    /// [`LaneTimings::cache_wait_us`]).
    pub fn add_cache_wait(&self, us: u64) {
        self.cache_wait_us.fetch_add(us, Ordering::Relaxed);
    }

    /// Take the current sums and reset the accumulator. Called once per forward.
    pub fn snapshot_and_reset(&self) -> LaneTimings {
        LaneTimings {
            io_us: self.io_us.swap(0, Ordering::Relaxed),
            cpu_us: self.cpu_us.swap(0, Ordering::Relaxed),
            gpu_us: self.gpu_us.swap(0, Ordering::Relaxed),
            reduce_us: self.reduce_us.swap(0, Ordering::Relaxed),
            cpu_bytes: self.cpu_bytes.swap(0, Ordering::Relaxed),
            lane_wall_us: self.lane_wall_us.swap(0, Ordering::Relaxed),
            cache_wait_us: self.cache_wait_us.swap(0, Ordering::Relaxed),
        }
    }

    /// Non-destructive peek. Useful for `/metrics` scrapes.
    pub fn snapshot(&self) -> LaneTimings {
        LaneTimings {
            io_us: self.io_us.load(Ordering::Relaxed),
            cpu_us: self.cpu_us.load(Ordering::Relaxed),
            gpu_us: self.gpu_us.load(Ordering::Relaxed),
            reduce_us: self.reduce_us.load(Ordering::Relaxed),
            cpu_bytes: self.cpu_bytes.load(Ordering::Relaxed),
            lane_wall_us: self.lane_wall_us.load(Ordering::Relaxed),
            cache_wait_us: self.cache_wait_us.load(Ordering::Relaxed),
        }
    }
}

/// Which lane is currently the pipeline bottleneck. `None` when balanced within
/// the tuner's tolerance (default: no lane exceeds `1.5 × max_of_others`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Bias {
    #[default]
    Balanced,
    TowardIo,
    TowardCpu,
    TowardGpu,
}

/// EWMA + hysteresis tuner over [`LaneTimings`]. Reports a [`Bias`] once the
/// slow lane has consistently dominated for `k_consecutive` forwards. Purely
/// advisory; consumers decide whether to act on the signal.
pub struct BubbleTuner {
    ewma_io: f32,
    ewma_cpu: f32,
    ewma_gpu: f32,
    alpha: f32,
    dominance: f32,
    k_consecutive: u32,
    // Which lane has dominated recently, and for how many consecutive forwards.
    streak_kind: Bias,
    streak: u32,
    current: Bias,
    /// Forwards since the published bias was last (re)confirmed by a completed
    /// streak. Lets a stale bias expire back to `Balanced`.
    since_publish: u32,
}

impl BubbleTuner {
    /// `alpha`: EWMA weight (0.0–1.0, higher = more reactive).
    /// `dominance`: multiplier by which the top lane must exceed the max of the
    /// other two to be considered dominant (e.g. 1.5).
    /// `k_consecutive`: forwards a dominance must persist before the tuner
    /// publishes the bias (hysteresis against one-off spikes).
    pub fn new(alpha: f32, dominance: f32, k_consecutive: u32) -> BubbleTuner {
        BubbleTuner {
            ewma_io: 0.0,
            ewma_cpu: 0.0,
            ewma_gpu: 0.0,
            alpha: alpha.clamp(0.0, 1.0),
            dominance: dominance.max(1.0),
            k_consecutive: k_consecutive.max(1),
            streak_kind: Bias::Balanced,
            streak: 0,
            current: Bias::Balanced,
            since_publish: 0,
        }
    }

    /// Fold a new forward's timings into the EWMA and update the bias.
    pub fn observe(&mut self, t: LaneTimings) -> Bias {
        let a = self.alpha;
        self.ewma_io = (1.0 - a) * self.ewma_io + a * t.io_us as f32;
        self.ewma_cpu = (1.0 - a) * self.ewma_cpu + a * t.cpu_us as f32;
        self.ewma_gpu = (1.0 - a) * self.ewma_gpu + a * t.gpu_us as f32;
        let (io, cpu, gpu) = (self.ewma_io, self.ewma_cpu, self.ewma_gpu);
        // pick the max lane and the max-of-others
        let (mx, others) = if io >= cpu && io >= gpu {
            (io, cpu.max(gpu))
        } else if cpu >= gpu {
            (cpu, io.max(gpu))
        } else {
            (gpu, io.max(cpu))
        };
        // `others == 0` with real work on the winning lane is *maximal* dominance,
        // not "balanced": on a CPU-only box (gpu always 0) served entirely from
        // the warm cache (io 0), the guard against dividing by zero was
        // suppressing the strongest signal the tuner can see.
        let dominates = if others > 0.0 {
            mx / others >= self.dominance
        } else {
            mx > 0.0
        };
        let dominant = if dominates {
            if mx == io {
                Bias::TowardIo
            } else if mx == cpu {
                Bias::TowardCpu
            } else {
                Bias::TowardGpu
            }
        } else {
            Bias::Balanced
        };
        // hysteresis: publish the dominance only after k consecutive forwards agree
        if dominant == self.streak_kind {
            self.streak = self.streak.saturating_add(1);
        } else {
            self.streak_kind = dominant;
            self.streak = 1;
        }
        if self.streak >= self.k_consecutive {
            self.current = self.streak_kind;
            self.since_publish = 0;
        } else {
            // A published bias must be able to expire. Under a noisy workload the
            // dominant lane alternates, so no streak ever completes and whatever
            // was published — possibly from a single spike thousands of forwards
            // ago — stayed in force forever.
            self.since_publish = self.since_publish.saturating_add(1);
            if self.current != Bias::Balanced
                && self.since_publish >= self.k_consecutive.saturating_mul(4)
            {
                self.current = Bias::Balanced;
                self.since_publish = 0;
            }
        }
        self.current
    }

    /// Last published bias.
    pub fn bias(&self) -> Bias {
        self.current
    }

    /// Current EWMA snapshot (used for /metrics).
    pub fn ewma_snapshot(&self) -> LaneTimings {
        LaneTimings {
            io_us: self.ewma_io as u64,
            cpu_us: self.ewma_cpu as u64,
            gpu_us: self.ewma_gpu as u64,
            reduce_us: 0,
            cpu_bytes: 0,
            lane_wall_us: 0,
            cache_wait_us: 0,
        }
    }
}

/// Per-expert placement recommendation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Placement {
    /// Prefer the CPU + streaming lane.
    Cpu,
    /// Prefer the GPU lane (already resident, no upload needed).
    Gpu,
    /// Prefer the GPU lane with an on-demand upload for this forward (spill).
    ///
    /// **Not executable mid-forward today — every consumer resolves this to
    /// [`Self::Cpu`] via [`resolve_placement`].** The blocker is structural, not
    /// a missing branch, verified against the current types:
    ///
    /// 1. Uploading mutates residency. `GpuTier::reheat` takes `&mut self`
    ///    (`crate::gpu`), and the tier's `experts` / `owner` / `precision` /
    ///    `pinned` maps are plain `HashMap`/`HashSet` fields — there is no
    ///    interior synchronization around them. The tier's only `Mutex` is the
    ///    WMMA tuner, which exists because `compute(&self)` needs it; it guards
    ///    tile selection, not residency.
    /// 2. A forward only ever holds the tier by shared reference:
    ///    `ForwardCtx.gpu` is `Option<&GpuTier>`
    ///    ([`crate::concurrent::ForwardCtx`]), `moe_forward_concurrent` takes
    ///    `&ForwardCtx`, and the model forward reaches the tier through
    ///    `gpu.as_ref()` on a `&self` receiver. Even the single-threaded
    ///    partitioning sought before the lane threads spawn can only reach a
    ///    `&GpuTier` through the context, never a `&mut`. Obtaining one would
    ///    require redesigning the tier behind `Arc<Mutex<GpuTier>>` (or
    ///    splitting residency behind its own lock) across `gpu.rs`,
    ///    `model.rs` and `ForwardCtx` — a full-forward borrow redesign, not a
    ///    lane-local wiring change, and deliberately not done here.
    /// 3. A spill also pushes ~19–151 MB across PCIe per expert, so even with
    ///    the borrow it belongs behind the `COLI_PCIE_BUDGET_MB` budget.
    ///
    /// The supported path is the deferred one, which is already wired: the
    /// verdict is recorded in `ForwardCtx::spill`, the expert computes on the
    /// CPU lane this forward, and `Model::reheat` drains the log *between*
    /// forwards, boosting those `(layer, expert)` pairs in the heat snapshot so
    /// the next residency generation uploads them. Spill payoff therefore
    /// arrives next generation instead of this token.
    ///
    /// Engine-idle GPU warming is a different feature and stays unimplemented
    /// on purpose: the measurement recorded in `docs/todo.md` §6 (speculative
    /// work driven from `Model::idle_maintenance`) was +6.9% bytes streamed
    /// for no wall-clock movement, so idle cycles must not be spent uploading
    /// speculative experts as a spill substitute either. Kept as a distinct
    /// variant, and matched exhaustively at the call site, so wiring a real
    /// spill is a compile error to ignore rather than a silent fall-through.
    GpuSpill,
}

/// Resolve a [`Placement`] recommendation to the placement actually executable
/// **this forward**. Pure and total.
///
/// Identity for [`Placement::Gpu`] and [`Placement::Cpu`]. For
/// [`Placement::GpuSpill`] this is the single consumption point that makes the
/// verdict a no-op identical to CPU placement today: a mid-forward upload
/// cannot be performed from a forward holding `&GpuTier` (see the
/// [`Placement::GpuSpill`] doc for the exact types/lifetimes involved), so the
/// expert streams on the CPU lane this forward and the spill is deferred to
/// the next residency generation via the `ForwardCtx::spill` log. If that
/// borrow structure is ever redesigned, this function is the one place the
/// spill arm changes — and its tests will name the change.
pub fn resolve_placement(placement: Placement) -> Placement {
    match placement {
        Placement::Gpu => Placement::Gpu,
        Placement::Cpu | Placement::GpuSpill => Placement::Cpu,
    }
}

/// How one expert's routed rows partition between the CPU and GPU lanes under
/// the deterministic split policy (`COLI_SPLIT_FRAC`).
///
/// `cpu_rows + gpu_rows` is the expert's total routed-row count. The CPU half
/// is always the **prefix** of the expert's row list (ascending batch
/// position, the order the router already emits) and the GPU half the suffix,
/// so the partition is a function of the routing table and the configured
/// fraction only — never of wall-clock timing, lane arrival order, or
/// measured lane speeds. The consumer (`concurrent.rs`) assigns the halves
/// consecutive batch-union positions, CPU first, keeping the reduce
/// position-keyed by construction.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RowSplit {
    /// Rows assigned to the CPU (streamed) lane.
    pub cpu_rows: usize,
    /// Rows assigned to the GPU-resident lane.
    pub gpu_rows: usize,
}

impl RowSplit {
    /// Total routed rows the split accounts for.
    pub fn total(&self) -> usize {
        self.cpu_rows + self.gpu_rows
    }

    /// Every row goes to the CPU lane (the historical streamed shape).
    pub fn is_whole_cpu(&self) -> bool {
        self.gpu_rows == 0
    }

    /// Every row goes to the GPU lane (the historical resident shape).
    pub fn is_whole_gpu(&self) -> bool {
        self.cpu_rows == 0
    }

    /// Both lanes carry a non-empty share of this expert's rows.
    pub fn is_split(&self) -> bool {
        self.cpu_rows > 0 && self.gpu_rows > 0
    }
}

/// Clamp a split fraction into `[0, 1]`. `NaN` and non-positive values
/// (including `-inf`) are `0.0` — the historical whole-expert routing;
/// values at or above `1.0` (including `+inf`) are `1.0`.
pub fn clamp_split_frac(frac: f32) -> f32 {
    if frac.is_nan() || frac <= 0.0 {
        0.0
    } else if frac >= 1.0 {
        1.0
    } else {
        frac
    }
}

/// Parse a `COLI_SPLIT_FRAC` value. Pure: `None`, unparseable, and `NaN`
/// inputs yield `0.0` (today's whole-expert routing, bit-identical); anything
/// parseable is clamped to `[0, 1]` by [`clamp_split_frac`].
pub fn parse_split_frac(raw: Option<&str>) -> f32 {
    match raw {
        None => 0.0,
        Some(s) => s.trim().parse::<f32>().map(clamp_split_frac).unwrap_or(0.0),
    }
}

/// The configured CPU share of each GPU-resident expert's rows
/// (`COLI_SPLIT_FRAC`, default `0.0` = whole-expert routing). Read from the
/// environment on each call so a forward resolves it once (see
/// `concurrent.rs`) rather than latching a process-global copy that tests
/// forwarding through the same process could not vary.
pub fn split_frac_from_env() -> f32 {
    parse_split_frac(std::env::var("COLI_SPLIT_FRAC").ok().as_deref())
}

/// Plan the deterministic row split for one expert with `n_rows` routed rows.
///
/// CPU rows = `round(frac × n_rows)` (round half away from zero), clamped to
/// `n_rows`; the rest go to the GPU. Boundary behaviour, pinned by tests:
///
/// - `frac = 0` → whole GPU (`cpu_rows = 0`), the historical resident shape;
/// - `frac = 1` → whole CPU (`gpu_rows = 0`), the historical streamed shape;
/// - a single row at `frac = 0.5` rounds to the CPU half, so it is whole-CPU
///   rather than split (a one-row expert has no interior split point);
/// - `gpu_available = false` → whole CPU for **any** fraction: with no GPU
///   tier (or a non-resident expert) the split degrades to all-CPU, which is
///   what makes outputs bit-identical to the unsplit path on CPU-only runs;
/// - `n_rows = 0` → empty on both lanes.
pub fn plan_row_split(n_rows: usize, frac: f32, gpu_available: bool) -> RowSplit {
    if n_rows == 0 {
        return RowSplit {
            cpu_rows: 0,
            gpu_rows: 0,
        };
    }
    if !gpu_available {
        return RowSplit {
            cpu_rows: n_rows,
            gpu_rows: 0,
        };
    }
    // f64 intermediate: `frac` is an f32 widened exactly, so the product's
    // rounding is `f64::round`'s (half away from zero), independent of any
    // f32 multiplication rounding at large row counts.
    let cpu_rows = ((clamp_split_frac(frac) as f64) * (n_rows as f64)).round() as usize;
    let cpu_rows = cpu_rows.min(n_rows);
    RowSplit {
        cpu_rows,
        gpu_rows: n_rows - cpu_rows,
    }
}

/// Turn a bias signal into per-expert placement. Simple policy:
/// - CPU-bound + expert is hot enough → upgrade to a GPU spill (frees the CPU
///   lane for cold experts).
/// - GPU-bound + expert is cold → downgrade a resident expert to stream.
/// - Otherwise: honor the residency (Gpu if resident, Cpu if streamed).
pub struct LaneBalancer {
    bias: Bias,
    /// Minimum heat score for a non-resident expert to be worth spilling to GPU.
    spill_threshold: u32,
    /// Deterministic CPU share of each GPU-resident expert's rows
    /// (`COLI_SPLIT_FRAC`), captured at construction. `Model::build_balancer`
    /// constructs a fresh balancer per forward, so the captured value is
    /// per-forward current in production — the same freshness
    /// [`lane_balance_enabled`] already relies on. `0.0` (the default)
    /// reproduces whole-expert routing exactly.
    split_frac: f32,
}

impl LaneBalancer {
    pub fn new(bias: Bias, spill_threshold: u32) -> LaneBalancer {
        LaneBalancer {
            bias,
            spill_threshold,
            split_frac: split_frac_from_env(),
        }
    }

    /// Override the configured split fraction (clamped to `[0, 1]`), for
    /// embedders and tests that set the policy programmatically instead of
    /// through `COLI_SPLIT_FRAC`.
    pub fn with_split_frac(mut self, frac: f32) -> LaneBalancer {
        self.split_frac = clamp_split_frac(frac);
        self
    }

    /// The configured deterministic CPU row share for resident experts.
    pub fn split_frac(&self) -> f32 {
        self.split_frac
    }

    /// Plan the row split for one expert under this balancer's configured
    /// fraction. Only a GPU-**resident** expert can split — its GPU half
    /// computes from VRAM while its CPU half streams — so a non-resident
    /// expert (including every expert when there is no GPU tier) degrades to
    /// whole-CPU for any configured fraction.
    ///
    /// Callers must apply this only where [`Self::choose`] already routed the
    /// expert to the GPU lane: a balancer downgrade to CPU (cold resident
    /// under GPU pressure) or a deferred [`Placement::GpuSpill`] both execute
    /// whole-CPU this forward, split or not.
    pub fn row_split(&self, gpu_resident: bool, n_rows: usize) -> RowSplit {
        plan_row_split(n_rows, self.split_frac, gpu_resident)
    }

    /// Decide where to compute `expert` given whether it is GPU-resident and its
    /// routing heat.
    ///
    /// Output-affecting, not correctness-neutral: a GPU-resident expert computes
    /// in f32 while the CPU lane computes int4, so moving an expert between lanes
    /// shifts low-order bits (see the numerics note in [`crate::gpu`]). The result
    /// stays deterministic because the placement is a function of the residency
    /// set and the heat table, and the reduce is position-keyed — but it is not
    /// bit-identical to a different placement.
    pub fn choose(&self, gpu_resident: bool, heat: u32) -> Placement {
        match self.bias {
            Bias::TowardCpu if !gpu_resident && heat >= self.spill_threshold => Placement::GpuSpill,
            // Only the *coldest* residents move: an unconditional downgrade sent
            // every VRAM-resident expert to the streaming lane the moment the GPU
            // was transiently slowest, which collapsed GPU utilization, flipped
            // the bias back, and oscillated with a latency cliff every few
            // forwards. The doc for this arm always said "cold".
            Bias::TowardGpu if gpu_resident && heat < self.spill_threshold => Placement::Cpu,
            _ => {
                if gpu_resident {
                    Placement::Gpu
                } else {
                    Placement::Cpu
                }
            }
        }
    }
}

/// Whether adaptive CPU/GPU balance is enabled (`COLI_LANE_BALANCE=1`).
pub fn lane_balance_enabled() -> bool {
    matches!(
        std::env::var("COLI_LANE_BALANCE").as_deref(),
        Ok("1") | Ok("true")
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accum_swap_resets_to_zero() {
        let a = LaneTimingsAccum::new();
        a.add_io(1000);
        a.add_cpu(500);
        a.add_gpu(300);
        a.add_reduce(50);
        let s = a.snapshot_and_reset();
        assert_eq!(
            s,
            LaneTimings {
                io_us: 1000,
                cpu_us: 500,
                gpu_us: 300,
                reduce_us: 50,
                cpu_bytes: 0,
                lane_wall_us: 0,
                cache_wait_us: 0
            }
        );
        let z = a.snapshot();
        assert_eq!(z, LaneTimings::default(), "reset zeros the accumulator");
    }

    #[test]
    fn tuner_reports_cpu_bias_after_k_consecutive() {
        let mut t = BubbleTuner::new(0.5, 1.5, 3);
        for _ in 0..4 {
            t.observe(LaneTimings {
                io_us: 200,
                cpu_us: 1000,
                gpu_us: 100,
                reduce_us: 0,
                cpu_bytes: 0,
                ..Default::default()
            });
        }
        assert_eq!(t.bias(), Bias::TowardCpu);
    }

    #[test]
    fn tuner_stays_balanced_under_noise() {
        let mut t = BubbleTuner::new(0.3, 1.5, 3);
        // alternating dominance never gets k_consecutive → stays balanced
        for i in 0..10u32 {
            let big = 1000 + i as u64;
            let obs = if i.is_multiple_of(2) {
                LaneTimings {
                    io_us: big,
                    cpu_us: 500,
                    gpu_us: 500,
                    reduce_us: 0,
                    cpu_bytes: 0,
                    ..Default::default()
                }
            } else {
                LaneTimings {
                    io_us: 500,
                    cpu_us: big,
                    gpu_us: 500,
                    reduce_us: 0,
                    cpu_bytes: 0,
                    ..Default::default()
                }
            };
            t.observe(obs);
        }
        assert_eq!(t.bias(), Bias::Balanced);
    }

    #[test]
    fn balancer_upgrades_hot_expert_when_cpu_bound() {
        let b = LaneBalancer::new(Bias::TowardCpu, 10);
        // The policy still *recommends* a spill for a hot non-resident expert.
        // Note the scheduler currently resolves this to the CPU lane — there is no
        // mid-forward upload path — so this asserts the recommendation, not an
        // observable placement. See `Placement::GpuSpill`.
        assert_eq!(b.choose(false, 20), Placement::GpuSpill);
        assert_eq!(
            b.choose(false, 5),
            Placement::Cpu,
            "cold expert stays on CPU"
        );
        assert_eq!(
            b.choose(true, 20),
            Placement::Gpu,
            "already-resident just runs on GPU"
        );
    }

    #[test]
    fn balancer_downgrades_cold_resident_when_gpu_bound() {
        // "Cold" is the whole point: when the GPU lane is the bottleneck, only
        // residents below the spill threshold move to the streaming lane. The
        // arm used to ignore heat entirely, so *every* VRAM resident was
        // downgraded on a transient GPU spike — GPU utilization collapsed, the
        // bias flipped back, and the two states oscillated.
        let b = LaneBalancer::new(Bias::TowardGpu, 10);
        assert_eq!(
            b.choose(true, 3),
            Placement::Cpu,
            "cold resident streams instead"
        );
        assert_eq!(
            b.choose(true, 20),
            Placement::Gpu,
            "hot resident keeps its VRAM slot"
        );
        assert_eq!(
            b.choose(false, 20),
            Placement::Cpu,
            "non-resident is unaffected"
        );
    }

    #[test]
    fn published_bias_expires_back_to_balanced() {
        // A bias published from a burst must not stay in force forever when the
        // workload turns noisy and no streak ever completes again.
        let mut t = BubbleTuner::new(0.5, 1.5, 2);
        let cpu_heavy = LaneTimings {
            io_us: 1,
            cpu_us: 1000,
            gpu_us: 1,
            reduce_us: 0,
            cpu_bytes: 0,
            ..Default::default()
        };
        for _ in 0..4 {
            t.observe(cpu_heavy);
        }
        assert_eq!(
            t.bias(),
            Bias::TowardCpu,
            "a sustained burst publishes a bias"
        );
        // Now alternate so no lane ever wins k in a row.
        let io_heavy = LaneTimings {
            io_us: 1000,
            cpu_us: 1,
            gpu_us: 1,
            reduce_us: 0,
            cpu_bytes: 0,
            ..Default::default()
        };
        let mut saw_balanced = false;
        for i in 0..32 {
            t.observe(if i % 2 == 0 { io_heavy } else { cpu_heavy });
            if t.bias() == Bias::Balanced {
                saw_balanced = true;
                break;
            }
        }
        assert!(saw_balanced, "a stale bias must expire back to Balanced");
    }

    #[test]
    fn idle_sibling_lanes_still_show_dominance() {
        // CPU-only box (gpu always 0) served entirely from the warm cache (io 0):
        // the divide-by-zero guard used to report Balanced even though the CPU
        // lane was 100% of the time.
        let mut t = BubbleTuner::new(1.0, 1.5, 1);
        let only_cpu = LaneTimings {
            io_us: 0,
            cpu_us: 500,
            gpu_us: 0,
            reduce_us: 0,
            cpu_bytes: 0,
            ..Default::default()
        };
        assert_eq!(t.observe(only_cpu), Bias::TowardCpu);
        // All lanes idle is genuinely balanced.
        let mut t2 = BubbleTuner::new(1.0, 1.5, 1);
        let idle = LaneTimings {
            io_us: 0,
            cpu_us: 0,
            gpu_us: 0,
            reduce_us: 0,
            cpu_bytes: 0,
            ..Default::default()
        };
        assert_eq!(t2.observe(idle), Bias::Balanced);
    }

    #[test]
    fn parse_split_frac_defaults_and_clamps() {
        // Unset / unparseable / NaN all mean "today's whole-expert routing".
        assert_eq!(parse_split_frac(None), 0.0);
        assert_eq!(parse_split_frac(Some("")), 0.0);
        assert_eq!(parse_split_frac(Some("abc")), 0.0);
        assert_eq!(parse_split_frac(Some("NaN")), 0.0);
        assert_eq!(parse_split_frac(Some("0")), 0.0);
        // In-range values pass through (whitespace tolerated, as env values
        // picked up from shells routinely carry it).
        assert_eq!(parse_split_frac(Some("0.25")), 0.25);
        assert_eq!(parse_split_frac(Some(" 0.5 ")), 0.5);
        assert_eq!(parse_split_frac(Some("1")), 1.0);
        // Out-of-range clamps; infinities clamp the same way.
        assert_eq!(parse_split_frac(Some("-1")), 0.0);
        assert_eq!(parse_split_frac(Some("-0.5")), 0.0);
        assert_eq!(parse_split_frac(Some("2")), 1.0);
        assert_eq!(parse_split_frac(Some("inf")), 1.0);
        assert_eq!(parse_split_frac(Some("-inf")), 0.0);
    }

    #[test]
    fn clamp_split_frac_handles_nan_and_infinities() {
        assert_eq!(clamp_split_frac(f32::NAN), 0.0);
        assert_eq!(clamp_split_frac(f32::NEG_INFINITY), 0.0);
        assert_eq!(clamp_split_frac(-0.25), 0.0);
        assert_eq!(clamp_split_frac(0.0), 0.0);
        assert_eq!(clamp_split_frac(0.3), 0.3);
        assert_eq!(clamp_split_frac(1.0), 1.0);
        assert_eq!(clamp_split_frac(1.5), 1.0);
        assert_eq!(clamp_split_frac(f32::INFINITY), 1.0);
        // -0.0 must not survive as a distinct bit pattern for fraction 0.
        assert_eq!(clamp_split_frac(-0.0).to_bits(), 0.0f32.to_bits());
    }

    #[test]
    fn plan_row_split_boundaries() {
        let cases: [(usize, f32, bool, RowSplit); 14] = [
            // No rows: empty on both lanes whatever the policy.
            (
                0,
                0.5,
                true,
                RowSplit {
                    cpu_rows: 0,
                    gpu_rows: 0,
                },
            ),
            (
                0,
                1.0,
                false,
                RowSplit {
                    cpu_rows: 0,
                    gpu_rows: 0,
                },
            ),
            // frac = 0 is the historical whole-GPU resident shape.
            (
                4,
                0.0,
                true,
                RowSplit {
                    cpu_rows: 0,
                    gpu_rows: 4,
                },
            ),
            (
                1,
                0.0,
                true,
                RowSplit {
                    cpu_rows: 0,
                    gpu_rows: 1,
                },
            ),
            // frac = 1 is the historical whole-CPU streamed shape.
            (
                4,
                1.0,
                true,
                RowSplit {
                    cpu_rows: 4,
                    gpu_rows: 0,
                },
            ),
            (
                1,
                1.0,
                true,
                RowSplit {
                    cpu_rows: 1,
                    gpu_rows: 0,
                },
            ),
            // Single row: 0.5 rounds half away from zero to the CPU half, so
            // a one-row expert is whole-CPU, never "split"; just below the
            // half it stays whole-GPU.
            (
                1,
                0.5,
                true,
                RowSplit {
                    cpu_rows: 1,
                    gpu_rows: 0,
                },
            ),
            (
                1,
                0.49,
                true,
                RowSplit {
                    cpu_rows: 0,
                    gpu_rows: 1,
                },
            ),
            // Interior splits: round(frac * n) CPU rows, the rest GPU.
            (
                4,
                0.5,
                true,
                RowSplit {
                    cpu_rows: 2,
                    gpu_rows: 2,
                },
            ),
            (
                3,
                0.5,
                true,
                RowSplit {
                    cpu_rows: 2,
                    gpu_rows: 1,
                },
            ),
            (
                8,
                0.25,
                true,
                RowSplit {
                    cpu_rows: 2,
                    gpu_rows: 6,
                },
            ),
            // Out-of-range fractions clamp before planning.
            (
                4,
                2.0,
                true,
                RowSplit {
                    cpu_rows: 4,
                    gpu_rows: 0,
                },
            ),
            (
                4,
                f32::NAN,
                true,
                RowSplit {
                    cpu_rows: 0,
                    gpu_rows: 4,
                },
            ),
            // No GPU available: any fraction degrades to all-CPU.
            (
                4,
                0.0,
                false,
                RowSplit {
                    cpu_rows: 4,
                    gpu_rows: 0,
                },
            ),
        ];
        assert_eq!(cases.len(), 14);
        for (n, frac, gpu, want) in cases {
            assert_eq!(
                plan_row_split(n, frac, gpu),
                want,
                "n={n} frac={frac} gpu_available={gpu}"
            );
        }
        // Even frac = 1 with no GPU is the same all-CPU shape, and a split
        // helper predicate agrees with the boundary shapes.
        assert_eq!(
            plan_row_split(4, 1.0, false),
            RowSplit {
                cpu_rows: 4,
                gpu_rows: 0
            }
        );
        assert!(plan_row_split(4, 0.5, true).is_split());
        assert!(plan_row_split(4, 0.0, true).is_whole_gpu());
        assert!(plan_row_split(4, 1.0, true).is_whole_cpu());
        assert_eq!(plan_row_split(4, 0.5, true).total(), 4);
    }

    #[test]
    fn plan_row_split_invariants_hold_across_fractions() {
        // Every (n, frac) conserves rows, stays in range, and is monotone in
        // the fraction — the properties the position-keyed reduce relies on
        // (two consecutive positions, prefix/suffix rows, never a row twice).
        let fracs = [0.0f32, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0];
        for n in 0..17usize {
            let mut prev_cpu = 0usize;
            for &frac in &fracs {
                let s = plan_row_split(n, frac, true);
                assert_eq!(s.total(), n, "row conservation at n={n} frac={frac}");
                assert!(s.cpu_rows <= n && s.gpu_rows <= n);
                assert!(s.cpu_rows >= prev_cpu, "monotone CPU share at n={n}");
                prev_cpu = s.cpu_rows;
            }
            // Deterministic: same inputs, same plan, every call.
            assert_eq!(plan_row_split(n, 0.5, true), plan_row_split(n, 0.5, true));
        }
    }

    #[test]
    fn balancer_row_split_uses_configured_frac_and_degrades_without_residency() {
        let b = LaneBalancer::new(Bias::Balanced, 10).with_split_frac(0.5);
        assert_eq!(b.split_frac(), 0.5);
        assert_eq!(
            b.row_split(true, 4),
            RowSplit {
                cpu_rows: 2,
                gpu_rows: 2
            },
            "resident expert splits under the configured fraction"
        );
        assert_eq!(
            b.row_split(false, 4),
            RowSplit {
                cpu_rows: 4,
                gpu_rows: 0
            },
            "non-resident expert degrades to whole-CPU at any fraction"
        );
        // Programmatic overrides clamp exactly like the env parser.
        let b = LaneBalancer::new(Bias::Balanced, 10).with_split_frac(7.0);
        assert_eq!(b.split_frac(), 1.0);
        assert_eq!(
            b.row_split(true, 4),
            RowSplit {
                cpu_rows: 4,
                gpu_rows: 0
            }
        );
        let b = LaneBalancer::new(Bias::Balanced, 10).with_split_frac(f32::NAN);
        assert_eq!(b.split_frac(), 0.0);
        assert_eq!(
            b.row_split(true, 4),
            RowSplit {
                cpu_rows: 0,
                gpu_rows: 4
            }
        );
        // The choice policy itself is untouched by the split fraction: the
        // split is applied by the caller only on the GPU-routed arm.
        assert_eq!(
            LaneBalancer::new(Bias::TowardCpu, 10)
                .with_split_frac(0.5)
                .choose(false, 20),
            Placement::GpuSpill
        );
    }

    #[test]
    fn resolve_placement_executes_spill_as_cpu_today() {
        // The consumption point: GpuSpill is a no-op identical to CPU
        // placement until the mid-forward `&mut GpuTier` blocker (see
        // `Placement::GpuSpill`) is removed by a deliberate redesign.
        assert_eq!(resolve_placement(Placement::GpuSpill), Placement::Cpu);
        assert_eq!(resolve_placement(Placement::Gpu), Placement::Gpu);
        assert_eq!(resolve_placement(Placement::Cpu), Placement::Cpu);
        // Composition with the balancer: the hot non-resident expert it most
        // wants to spill still executes on the CPU lane this forward (and is
        // deferred to the next residency generation by the caller's spill
        // log, not uploaded here).
        let b = LaneBalancer::new(Bias::TowardCpu, 10);
        assert_eq!(resolve_placement(b.choose(false, 20)), Placement::Cpu);
        assert_eq!(resolve_placement(b.choose(true, 20)), Placement::Gpu);
    }
}
