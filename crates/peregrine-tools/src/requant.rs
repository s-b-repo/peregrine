//! Requantize an existing container to a different on-disk precision.
//!
//! `docs/todo.md` §13's conclusion is that the remaining throughput lever is reading
//! *fewer or smaller* experts: cross-token expert locality measures 0.6%, and
//! nine adaptive I/O knobs together measured 1.004× with byte-identical disk
//! reads. Two of that section's items — int2 expert storage and heat-tiered
//! precision — were blocked on nothing but a producer. int2 has been fully
//! consumable since M1 (detector, kernels, dequantizer, CUDA decode) and had
//! never been written by anything.
//!
//! At GLM-5.2 shapes int2 halves the dominant payload: 18.92 → 9.48 MB per
//! expert, 11.35 → 5.69 GB per token, 363 → 182 GB of working set.
//!
//! **This changes token values.** Requantizing is lossy by construction, so
//! unlike every knob in the engine it cannot be gated by bit-identity — measure
//! a converted container with `Model::prediction_flip_rate` against its source
//! before relying on it.
//!
//! Output carries a `__metadata__` provenance stamp (scheme, include filter,
//! source dir) so "which scheme is this container?" is answerable from the
//! artifact rather than from whoever ran the command. Deliberately **absent**
//! until it can be measured: a `flip_rate` key — stamping an unmeasured one
//! would be worse than none.
//!
//! Not yet built, and not claimed as built: an `--ablate` mode ranking schemes
//! on a small model before anyone spends hours on a large one. It needs
//! `Model::prediction_flip_rate`, which lives in `peregrine-model`; wiring that
//! in would drag the whole inference stack into a batch tool that deliberately
//! links `peregrine-core` alone, so it belongs in the engine binary instead.
//!
//! **Memory: peak is roughly `shard_bytes` plus one dense tensor.** An earlier
//! version of this comment claimed "peak RAM is a row, not a checkpoint", which
//! was wrong in two ways — [`requantize`] materialises a whole `[o, i]` f32 to
//! quantize from, and [`ShardWriter`] buffers finished pieces until the shard
//! budget is reached, because safetensors puts its header before the payload and
//! the offsets must be known first. At the 5 GB default that is 5 GB resident.
//! **Lower `--shard-bytes` on a small machine**; the output is a directory of
//! shards either way, so shard size is a memory knob, not a format choice.

use peregrine_core::config::Cfg;
use peregrine_core::pack::{
    quant_i2, quant_i2_g64, quant_i3_g64, quant_i4, quant_i4_grouped, quant_i8, QtView,
};
use peregrine_core::qt::{QtFmt, QtInfo};
use peregrine_core::safetensors::SafeTensors;
use peregrine_core::{Context, Error};
use std::path::{Path, PathBuf};

/// Target precision for the tensors a plan selects.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Target {
    Int8,
    Int4,
    Int4Grouped(usize),
    Int2,
    /// colibrì's fmt 5: int3 with a scale per 64 values, 3.5 bits/weight.
    Int3G64,
    /// Affine int2 with a scale *and* zero-point per 64 values — 2.06
    /// bits/weight. Prefer this over [`Target::Int2`]: per-row int2's `amax / 1`
    /// convention leaves one of its four levels unreachable, so it is
    /// effectively ternary, and its scales are per row rather than per group.
    Int2G64,
}

impl Target {
    pub fn parse(s: &str) -> Option<Target> {
        match s {
            "int8" => Some(Target::Int8),
            "int4" => Some(Target::Int4),
            "int2" => Some(Target::Int2),
            "int3-g64" => Some(Target::Int3G64),
            "int2-g64" => Some(Target::Int2G64),
            _ => s
                .strip_prefix("int4-g")
                .and_then(|g| g.parse::<usize>().ok())
                .filter(|g| *g > 0 && g.is_multiple_of(16))
                .map(Target::Int4Grouped),
        }
    }

    pub fn label(&self) -> String {
        match self {
            Target::Int8 => "int8".into(),
            Target::Int4 => "int4".into(),
            Target::Int2 => "int2".into(),
            Target::Int3G64 => "int3-g64".into(),
            Target::Int2G64 => "int2-g64".into(),
            Target::Int4Grouped(g) => format!("int4-g{g}"),
        }
    }

    /// Packed payload bytes for a `[o, i]` weight in this format.
    pub fn payload_bytes(&self, o: usize, i: usize) -> usize {
        match self {
            Target::Int8 => o * i,
            Target::Int4 | Target::Int4Grouped(_) => o * i.div_ceil(2),
            Target::Int2 => o * i.div_ceil(4),
            Target::Int3G64 => {
                o * i.div_ceil(peregrine_core::pack::I3_GROUP)
                    * peregrine_core::pack::I3_GROUP_BYTES
            }
            Target::Int2G64 => {
                o * i.div_ceil(peregrine_core::pack::I2G_GROUP)
                    * peregrine_core::pack::I2G_GROUP_BYTES
            }
        }
    }

    /// Number of f32 scales for a `[o, i]` weight in this format.
    pub fn scale_count(&self, o: usize, i: usize) -> usize {
        match self {
            Target::Int4Grouped(g) => o * i.div_ceil(*g),
            Target::Int3G64 => o * i.div_ceil(peregrine_core::pack::I3_GROUP),
            // Two f32 per group: scale and zero-point, interleaved.
            Target::Int2G64 => {
                o * i.div_ceil(peregrine_core::pack::I2G_GROUP)
                    * peregrine_core::pack::I2G_SCALES_PER_GROUP
            }
            _ => o,
        }
    }

    pub fn quantize(&self, w: &[f32], o: usize, i: usize) -> (Vec<u8>, Vec<f32>) {
        match self {
            Target::Int8 => quant_i8(w, o, i),
            Target::Int4 => quant_i4(w, o, i),
            Target::Int2 => quant_i2(w, o, i),
            Target::Int3G64 => quant_i3_g64(w, o, i),
            Target::Int2G64 => quant_i2_g64(w, o, i),
            Target::Int4Grouped(g) => quant_i4_grouped(w, o, i, *g),
        }
    }

    /// The container format this target writes, so a caller can build the
    /// [`QtView`] that reads it back.
    pub fn fmt(&self) -> QtFmt {
        match self {
            Target::Int8 => QtFmt::Int8,
            Target::Int4 => QtFmt::Int4,
            Target::Int2 => QtFmt::Int2,
            Target::Int3G64 => QtFmt::Int3G64,
            Target::Int2G64 => QtFmt::Int2G64,
            Target::Int4Grouped(_) => QtFmt::Int4Grouped,
        }
    }

    /// Group size the format's `.qs` is indexed by — `0` where scales are
    /// per row, matching [`QtInfo::gs`]'s convention.
    pub fn group_size(&self) -> usize {
        match self {
            Target::Int4Grouped(g) => *g,
            Target::Int3G64 => peregrine_core::pack::I3_GROUP,
            Target::Int2G64 => peregrine_core::pack::I2G_GROUP,
            _ => 0,
        }
    }

    /// Quantize and immediately dequantize — what the engine would actually
    /// read back for a weight stored in this format.
    ///
    /// Exists for **measurement**, not conversion: a rate–distortion sweep has
    /// to score the error a format introduces without writing a container per
    /// point of the sweep. Round-tripping through the same `quant_*` producer
    /// and the same [`QtView`] consumer the loader uses is the only way the
    /// number transfers — an independently written "simulated" quantizer would
    /// be measuring itself.
    pub fn roundtrip(&self, w: &[f32], o: usize, i: usize) -> Vec<f32> {
        let (q, scale) = self.quantize(w, o, i);
        let view = QtView {
            fmt: self.fmt(),
            o,
            i,
            gs: self.group_size(),
            q: &q,
            scale: &scale,
        };
        let mut out = vec![0f32; o * i];
        let mut row = vec![0f32; i];
        for r in 0..o {
            // `roundtrip` dequantizes its own `quantize` output, so a failure
            // here is a producer/consumer disagreement, not bad input — it
            // cannot be propagated (this API returns the matrix), so report
            // it where an operator can see it instead of zeroing silently.
            if let Err(e) = view.try_dequant_row_into(r, &mut row) {
                peregrine_core::note_advisory_err("requant roundtrip dequant", &e);
            }
            if let Some(dst) = out.get_mut(r * i..(r + 1) * i) {
                dst.copy_from_slice(&row);
            }
        }
        out
    }
}

/// Per-expert precision chosen from measured routing heat.
///
/// **The trade is not the obvious one.** Tiering saves *disk* in proportion to
/// expert **count**, but saves *per-token bytes* in proportion to routing
/// **frequency** — and frequency is exactly what makes an expert hot. Keeping
/// the hottest 25% at int4 costs 11.84 MB/expert/token under uniform routing
/// (−37%), but 15.14 MB (−20%) if that quarter carries 60% of routings. Skew
/// buys accuracy and costs bytes.
///
/// So **measure the skew before building a tiered checkpoint**. With the 0.6%
/// cross-token locality this engine measures, near-uniform is plausible — in
/// which case tiering degenerates to "int2 everything with an accuracy hedge",
/// which is a reasonable product but should be described honestly.
#[derive(Debug, Clone)]
pub struct HeatTier {
    /// Fraction of experts (per layer, by heat rank) kept at `hot`.
    pub hot_frac: f64,
    pub hot: Target,
    pub cold: Target,
    /// `heat[layer * n_experts + expert]`, as persisted in `route_stats.json`.
    pub heat: Vec<u32>,
    pub n_experts: usize,
}

impl HeatTier {
    /// Load heat from a `route_stats.json` beside the model.
    ///
    /// Deliberately no fingerprint check here: the caller already has the config
    /// this container was built for, and the array length is validated against
    /// it, which is the property that matters (a wrong-length array would
    /// misalign every layer).
    pub fn from_route_stats(
        dir: &Path,
        n_layers: usize,
        n_experts: usize,
    ) -> Result<Vec<u32>, Error> {
        let path = dir.join("route_stats.json");
        let bytes = std::fs::read(&path).ctx(|| format!("read {}", path.display()))?;
        let v: serde_json::Value = serde_json::from_slice(&bytes)
            .map_err(|e| Error::Format(format!("route_stats.json: {e}")))?;
        let arr = v
            .get("heat")
            .and_then(|h| h.as_array())
            .ok_or_else(|| Error::Format("route_stats.json has no `heat` array".into()))?;
        let mut heat: Vec<u32> = arr
            .iter()
            .filter_map(|x| x.as_u64().map(|n| n as u32))
            .collect();
        let want = n_layers * n_experts;
        // The producer is one row longer than the consumer wants. `HeatTable` is
        // built `n_layers + 1` rows (`model.rs`) because the MTP head sits at
        // layer index `n_layers` and routes a full set of experts — a 2026-08-09
        // fix for that head never accumulating heat. The extra row is real data,
        // but it is not a layer this container requantizes, so drop it.
        //
        // Demanding an exact `n_layers * n_experts` made the two permanently
        // irreconcilable: at GLM-5.2 shapes the table is 79 x 256 = 20 224 and
        // this asked for 78 x 256 = 19 968, so `--tier-hot-frac` refused every
        // heat file the engine could produce, however the run was done.
        if heat.len() == want + n_experts {
            heat.truncate(want);
        }
        if heat.len() != want {
            return Err(Error::Format(format!(
                "route_stats.json heat is {} entries, expected {want} (n_layers {n_layers} x \
                 n_experts {n_experts}, or one row more for the MTP head) — a mismatched trace \
                 would misalign every layer",
                heat.len(),
            )));
        }
        Ok(heat)
    }

    /// Target for one expert, by heat rank within its own layer.
    fn target_for(&self, layer: usize, expert: usize) -> Target {
        let base = layer * self.n_experts;
        let Some(row) = self.heat.get(base..base + self.n_experts) else {
            return self.cold;
        };
        let mine = row.get(expert).copied().unwrap_or(0);
        // Rank by "how many are strictly hotter"; ties fall to the cold side, so
        // an all-zero (untraced) layer tiers entirely cold rather than
        // arbitrarily promoting the low-numbered experts.
        let hotter = row.iter().filter(|&&h| h > mine).count();
        let keep = ((self.n_experts as f64) * self.hot_frac).round() as usize;
        if mine > 0 && hotter < keep {
            self.hot
        } else {
            self.cold
        }
    }

    /// Bytes-per-token ratio against an all-`cold` checkpoint, given this heat
    /// distribution — the number that says whether tiering is worth it.
    pub fn weighted_ratio(&self, o: usize, i: usize) -> f64 {
        let (mut hot_w, mut total_w) = (0f64, 0f64);
        for (idx, &h) in self.heat.iter().enumerate() {
            let (layer, expert) = (idx / self.n_experts, idx % self.n_experts);
            let w = h as f64;
            total_w += w;
            if matches!(self.target_for(layer, expert), t if t == self.hot) {
                hot_w += w;
            }
        }
        if total_w == 0.0 {
            return 1.0;
        }
        let (hb, cb) = (
            self.hot.payload_bytes(o, i) as f64,
            self.cold.payload_bytes(o, i) as f64,
        );
        let share = hot_w / total_w;
        (share * hb + (1.0 - share) * cb) / cb
    }
}

/// Precision policy for the `.down_proj` expert projection, separate from
/// gate/up.
///
/// The evidenced low-bit recipes for this model class (ds4/DwarfStar's shipped
/// 2-bit containers) are *asymmetric*: gate/up take the harder quantization,
/// down keeps more precision — down's output feeds the residual stream
/// directly, where gate/up error is first laundered through the SwiGLU
/// nonlinearity. Uniform int3-g64 here measured flip_rate 0.514 (docs/todo.md §13);
/// this knob exists to test the asymmetric point on that ladder.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DownPolicy {
    /// Same scheme as gate/up (`Plan::target` / the tier) — the historical
    /// behavior, and the fingerprint-compatible default.
    Same,
    /// Pass `.down_proj.weight` through byte-identical. The GLM-5.2 source is
    /// already int4, so "keep" costs no conversion work and no quality — it
    /// just forgoes ~⅓ of the expert-byte saving.
    Keep,
    /// Requantize down to its own scheme.
    Target(Target),
}

impl DownPolicy {
    pub fn parse(s: &str) -> Option<DownPolicy> {
        match s {
            "same" => Some(DownPolicy::Same),
            "keep" => Some(DownPolicy::Keep),
            _ => Target::parse(s).map(DownPolicy::Target),
        }
    }

    pub fn label(&self) -> String {
        match self {
            DownPolicy::Same => "same".into(),
            DownPolicy::Keep => "keep".into(),
            DownPolicy::Target(t) => t.label(),
        }
    }
}

/// Per-layer channel-importance vectors for calibrated rounding (ideas #7,
/// 2026-08-15): `layers[l]` is the mean `|x|` per hidden channel at layer
/// `l`'s MoE input, empty for dense layers, indexed like `HeatTable` (the MTP
/// row last). Pooled per layer, not per expert — every expert in a layer sees
/// the same pre-gating hidden distribution, which sidesteps the ~16
/// samples/expert/layer a 512-position trace would give per-expert statistics.
#[derive(Debug, Clone)]
pub struct CalibWeights {
    pub layers: Vec<Vec<f32>>,
    /// FNV-1a-64 of the sidecar bytes. Part of the conversion's identity: two
    /// containers rounded under different calibrations differ everywhere the
    /// scale search moved, so mixing them in one directory is exactly the
    /// interleaving failure the resume fingerprint exists to prevent.
    pub fp: u64,
}

/// FNV-1a-64 over the sidecar bytes for [`CalibWeights::fp`] — an identity
/// tag, not cryptography. Inline because the dependency posture says eight
/// lines beat a shared crate.
fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01B3);
    }
    h
}

/// Load a calibration sidecar (`{"version":1, "stat":"mean_abs", "hidden":H,
/// "positions":N, "layers":[[H floats]|[] ...]}`, written by the capture pass
/// next to `route_stats.json`). Refuses rather than coerces: a wrong-width
/// vector zipped against a weight row would weight the wrong channels — the
/// one failure mode calibration must not have.
pub fn load_calib(path: &Path) -> Result<CalibWeights, Error> {
    let bytes = std::fs::read(path).ctx(|| format!("read {}", path.display()))?;
    let fp = fnv1a64(&bytes);
    let v: serde_json::Value = serde_json::from_slice(&bytes)
        .map_err(|e| Error::Format(format!("{}: {e}", path.display())))?;
    if v.get("version").and_then(|n| n.as_u64()) != Some(1) {
        return Err(Error::Format(format!(
            "{}: unsupported calibration version",
            path.display()
        )));
    }
    if v.get("stat").and_then(|s| s.as_str()) != Some("mean_abs") {
        return Err(Error::Format(format!(
            "{}: unknown stat (this build reads mean_abs)",
            path.display()
        )));
    }
    let hidden = v.get("hidden").and_then(|n| n.as_u64()).unwrap_or(0) as usize;
    let arr = v
        .get("layers")
        .and_then(|l| l.as_array())
        .ok_or_else(|| Error::Format(format!("{}: no `layers` array", path.display())))?;
    let mut layers = Vec::with_capacity(arr.len());
    for (l, entry) in arr.iter().enumerate() {
        let row = entry.as_array().ok_or_else(|| {
            Error::Format(format!("{}: layer {l} is not an array", path.display()))
        })?;
        if !row.is_empty() && row.len() != hidden {
            return Err(Error::Format(format!(
                "{}: layer {l} has {} channels, header says hidden={hidden} — a mis-sized \
                 vector would weight the wrong channels",
                path.display(),
                row.len()
            )));
        }
        let vals: Vec<f32> = row
            .iter()
            .filter_map(|x| x.as_f64())
            .map(|x| x as f32)
            .collect();
        if vals.len() != row.len() {
            return Err(Error::Format(format!(
                "{}: layer {l} has non-numeric entries",
                path.display()
            )));
        }
        layers.push(vals);
    }
    if layers.iter().all(|l| l.is_empty()) {
        return Err(Error::Format(format!(
            "{}: every layer is empty — nothing to calibrate with",
            path.display()
        )));
    }
    Ok(CalibWeights { layers, fp })
}

/// What to convert and how.
#[derive(Debug, Clone)]
pub struct Plan {
    pub target: Target,
    /// Optional heat-tiered precision; when set it overrides `target` per expert.
    pub tier: Option<HeatTier>,
    /// Only tensors whose name contains this substring are requantized.
    /// Defaults to `.mlp.experts.` — the routed experts are 97% of the bytes,
    /// and colibrì's own ablation found that leaving the head and dense path at
    /// their original precision recovers accuracy for essentially no bytes.
    pub include: String,
    /// Roll to a new output shard once it reaches this many bytes.
    pub shard_bytes: u64,
    /// Precision policy for `.down_proj.weight`, separate from gate/up.
    pub down: DownPolicy,
    /// Pass the last N expert-bearing layer indices through untouched. The
    /// window counts the MTP head row at index `n_layers` (same convention as
    /// `HeatTable`), so `keep_last_layers=6` on GLM-5.2 keeps layers 73–78
    /// including the experts that draft every speculative token.
    pub keep_last_layers: usize,
    /// Precision for the **MTP head's** own expert pool (layer index
    /// `n_layers`), independent of everything else. `None` = no override.
    ///
    /// That layer is the one int8 rung left in a GLM-5.2 container —
    /// 37,748,736 bytes per expert against 18,874,368 at int4 — and it is read
    /// once per *draft step*, at `s_n = 1`, with no batch-union amortization.
    /// Halving it halves the draft path's bytes.
    ///
    /// **It needs no flip-rate gate, which is unique on this ladder.** Every
    /// other precision change here alters served tokens and has to be measured
    /// against `FLIP_MAX`. A draft is accepted only where it equals the verify
    /// forward's own argmax, so a coarser draft head can move the acceptance
    /// rate and cannot move a token. The gate is still worth running — as an
    /// *assertion* that it reads 0.000, which is what proves the override
    /// landed on the head layer and nowhere else.
    pub mtp_target: Option<Target>,
    /// Importance-weighted rounding (`--calib`). int3-g64 only; applies where
    /// the tensor's input width matches the layer's stats vector — gate/up
    /// (input = hidden) yes, down (input = moe_inter) no, dense layers no.
    /// Same bytes on disk, different rounding objective.
    pub calib: Option<CalibWeights>,
}

impl Default for Plan {
    fn default() -> Plan {
        Plan {
            target: Target::Int2,
            tier: None,
            include: ".mlp.experts.".into(),
            shard_bytes: 5_000_000_000,
            down: DownPolicy::Same,
            keep_last_layers: 0,
            mtp_target: None,
            calib: None,
        }
    }
}

/// One tensor's contribution to an output shard: its header entry plus the bytes
/// to stream. Held one at a time — never a whole shard.
struct Piece {
    name: String,
    dtype: &'static str,
    shape: Vec<i64>,
    bytes: Vec<u8>,
}

/// Name of the resume manifest written beside the output shards.
const PROGRESS_FILE: &str = ".requant-progress.json";

/// Identity of a conversion, so a resumed run cannot silently mix schemes.
///
/// colibrì's converter learned this the hard way and guards it the same way
/// (`convert_fp8_to_int4.py:350`): re-running with different flags over a
/// half-finished directory interleaves two bit-widths in one container, which
/// then loads without complaint and computes garbage.
fn params_fingerprint(plan: &Plan) -> String {
    let mut s = format!(
        "target={} include={} shard_bytes={}",
        plan.target.label(),
        plan.include,
        plan.shard_bytes
    );
    // Appended only when non-default, so directories written before these knobs
    // existed still match their recorded spelling and remain resumable.
    if plan.down != DownPolicy::Same {
        s.push_str(&format!(" down={}", plan.down.label()));
    }
    if let Some(t) = plan.mtp_target {
        s.push_str(&format!(" mtp_target={}", t.label()));
    }
    if plan.keep_last_layers > 0 {
        s.push_str(&format!(" keep_last_layers={}", plan.keep_last_layers));
    }
    if let Some(c) = &plan.calib {
        s.push_str(&format!(" calib={:016x}", c.fp));
    }
    s
}

/// How far a previous run got. Recorded only at shard boundaries, because a
/// shard is the unit that is atomically complete — it is fsynced and renamed
/// into place, so one that exists is whole.
#[derive(Debug, Clone, Copy, Default)]
struct Progress {
    tensors_done: usize,
    shards: usize,
}

fn read_progress(dir: &Path, plan: &Plan) -> Result<Progress, Error> {
    let path = dir.join(PROGRESS_FILE);
    let bytes = match std::fs::read(&path) {
        Ok(b) => b,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Progress::default()),
        Err(e) => return Err(Error::Io(e)),
    };
    let v: serde_json::Value = serde_json::from_slice(&bytes)
        .map_err(|e| Error::Format(format!("{PROGRESS_FILE}: {e}")))?;
    let want = params_fingerprint(plan);
    let got = v.get("params").and_then(|p| p.as_str()).unwrap_or("");
    if got != want {
        return Err(Error::Format(format!(
            "{} records an unfinished conversion with different settings:\n  \
             existing: {got}\n  requested: {want}\n\
             Resuming would interleave two schemes in one container, which loads without \
             complaint and computes garbage. Finish that run with its original settings, or \
             delete the output directory and start over.",
            dir.join(PROGRESS_FILE).display()
        )));
    }
    Ok(Progress {
        tensors_done: v.get("tensors_done").and_then(|n| n.as_u64()).unwrap_or(0) as usize,
        shards: v.get("shards").and_then(|n| n.as_u64()).unwrap_or(0) as usize,
    })
}

fn write_progress(dir: &Path, plan: &Plan, p: Progress) -> Result<(), Error> {
    let v = serde_json::json!({
        "version": 1,
        "params": params_fingerprint(plan),
        "tensors_done": p.tensors_done,
        "shards": p.shards,
    });
    let bytes =
        serde_json::to_vec_pretty(&v).map_err(|e| Error::Format(format!("progress: {e}")))?;
    peregrine_core::durable::write_atomic(&dir.join(PROGRESS_FILE), &bytes)
}

/// Accumulates pieces and writes them as safetensors shards.
///
/// safetensors puts its header first, so sizes must be known before any payload
/// is written. Pieces are therefore buffered per shard and flushed when the
/// shard's byte budget is reached — bounded by `shard_bytes`, not by the
/// checkpoint. Each shard is fsynced then atomically renamed, so a shard that
/// exists is complete; [`requantize`] records progress at those boundaries and
/// skips them on a re-run.
pub struct ShardWriter {
    dir: PathBuf,
    prefix: String,
    shard_bytes: u64,
    pending: Vec<Piece>,
    pending_bytes: u64,
    /// Next shard number to write. Set past prior shards when resuming.
    index: usize,
    /// `__metadata__` entries stamped into every shard header. Each shard is
    /// self-describing, so a stray one is still identifiable.
    meta: Vec<(String, String)>,
    /// Optional per-tensor alignment padding (0 or 1 = compact default).
    align: u64,
    pub written: Vec<PathBuf>,
}

impl ShardWriter {
    pub fn new(dir: &Path, prefix: &str, shard_bytes: u64) -> ShardWriter {
        ShardWriter {
            dir: dir.to_path_buf(),
            prefix: prefix.to_string(),
            shard_bytes: shard_bytes.max(1),
            pending: Vec::new(),
            pending_bytes: 0,
            index: 0,
            meta: Vec::new(),
            align: 0,
            written: Vec::new(),
        }
    }

    /// Opt in to tensor start-offset alignment padding (e.g.
    /// [`crate::stwrite::TENSOR_ALIGN_4K`]). Zero (the default) writes tensors
    /// back-to-back with no padding.
    pub fn with_align(mut self, align: u64) -> ShardWriter {
        self.align = align;
        self
    }

    /// Stamp provenance into every shard this writer produces.
    ///
    /// A requantized container changes token values by existing, so "which
    /// scheme is this?" must be answerable from the artifact rather than from
    /// whoever ran the command. `SafeTensors::open` skips `__metadata__`, so
    /// this is additive and older readers are unaffected.
    pub fn with_metadata(mut self, meta: Vec<(String, String)>) -> ShardWriter {
        self.meta = meta;
        self
    }

    /// Shard file this index would produce — also the resume probe.
    pub fn shard_path(&self, index: usize) -> PathBuf {
        self.dir
            .join(format!("{}-{index:05}.safetensors", self.prefix))
    }

    pub fn push(
        &mut self,
        name: &str,
        dtype: &'static str,
        shape: Vec<i64>,
        bytes: Vec<u8>,
    ) -> Result<(), Error> {
        self.push_no_flush(name, dtype, shape, bytes);
        self.flush_if_full()
    }

    /// Stage one piece without rolling the shard so a multi-tensor expert run
    /// (weights + scales in `EXPERT_REGION_ORDER`) stays intact inside one file.
    pub(crate) fn push_no_flush(
        &mut self,
        name: &str,
        dtype: &'static str,
        shape: Vec<i64>,
        bytes: Vec<u8>,
    ) {
        self.pending_bytes += bytes.len() as u64;
        self.pending.push(Piece {
            name: name.to_string(),
            dtype,
            shape,
            bytes,
        });
    }

    pub(crate) fn flush_if_full(&mut self) -> Result<(), Error> {
        if self.pending_bytes >= self.shard_bytes {
            self.flush()?;
        }
        Ok(())
    }

    /// Write the buffered pieces as one shard. A no-op when nothing is pending,
    /// so calling it at the end is always safe.
    ///
    /// Header construction and the fsync-then-rename commit live in
    /// [`crate::stwrite`] (shared with `peregrine-reshard`); this writer's own
    /// job is only the buffering and the shard-budget roll.
    pub fn flush(&mut self) -> Result<(), Error> {
        if self.pending.is_empty() {
            return Ok(());
        }
        let path = self.shard_path(self.index);
        let pieces: Vec<crate::stwrite::PieceMeta> = self
            .pending
            .iter()
            .map(|p| crate::stwrite::PieceMeta {
                name: p.name.clone(),
                dtype: p.dtype.to_string(),
                shape: p.shape.clone(),
                nbytes: p.bytes.len() as u64,
                extra: Vec::new(),
            })
            .collect();
        let pending = &self.pending;
        crate::stwrite::write_streaming_aligned(&path, &self.meta, &pieces, self.align, |i, w| {
            w.write_all(&pending[i].bytes)
                .ctx(|| format!("write payload for '{}'", pending[i].name))
        })?;
        self.written.push(path);
        self.pending.clear();
        self.pending_bytes = 0;
        self.index += 1;
        Ok(())
    }
}

/// What a conversion did, for the caller to report.
#[derive(Debug, Default, Clone)]
pub struct Report {
    pub tensors_total: usize,
    pub tensors_requantized: usize,
    /// Of those, how many rounded under the calibration weights (`--calib`).
    /// Zero either means no calibration or that nothing matched its widths —
    /// the operator line prints it so a silently inert sidecar is visible.
    pub tensors_calibrated: usize,
    pub bytes_in: u64,
    pub bytes_out: u64,
    pub shards: usize,
    pub skipped_unsupported: Vec<String>,
    /// Model-directory sidecars copied alongside the shards. Without at least
    /// `config.json` the output is not loadable.
    pub sidecars: Vec<String>,
}

impl Report {
    pub fn ratio(&self) -> f64 {
        if self.bytes_in == 0 {
            return 1.0;
        }
        self.bytes_out as f64 / self.bytes_in as f64
    }
}

/// Predict a conversion's output size from headers alone — no payload is read
/// and nothing is written.
///
/// Worth having because the alternative is discovering the answer several hours
/// and a few hundred gigabytes into a run: the GLM-5.2 container is 349 GB in
/// and ~182 GB out, and both have to fit at once. The sizes are exactly derivable
/// from the target format and the logical `[O, I]`, which is what
/// [`Target::payload_bytes`] and [`Target::scale_count`] compute.
pub fn plan_sizes(indir: &Path, plan: &Plan) -> Result<Report, Error> {
    let cfg = Cfg::load(indir)?;
    let st = SafeTensors::open(indir)?;
    let mut rep = Report::default();
    for t in st.tensors() {
        rep.tensors_total += 1;
        let nbytes = st.uncompressed_nbytes(&t.name).unwrap_or(0).max(0) as u64;
        rep.bytes_in += nbytes;
        if t.name.ends_with(".qs") {
            continue;
        }
        // Mirror `requantize`'s per-tensor choice exactly by asking the one
        // shared `plan_target`. The predecessor of that function was inlined
        // here and in the converter separately, and the two drifted: a tier
        // overrides the uniform target per expert, and sizing every expert at
        // `plan.target` ignored that. `--dry-run --tier-hot-frac` therefore
        // reported the all-cold size whatever the fraction — identical output
        // for every `--tier-hot-frac`, and a "plan for N GB of free space"
        // line that under-states a tiered run by the whole difference between
        // hot and cold for the experts kept hot.
        match (t.name.contains(&plan.include), expert_dims(&t.name, &cfg)) {
            (true, Some((o, i))) => match plan_target(plan, &t.name, &cfg) {
                Some(target) => {
                    rep.tensors_requantized += 1;
                    // Same calibration predicate as the converter, so the
                    // dry-run's calibrated count is the run's, exactly.
                    if let (Some(cal), Target::Int3G64) = (&plan.calib, target) {
                        let matched = expert_coords(&t.name)
                            .and_then(|(layer, _)| cal.layers.get(layer))
                            .is_some_and(|cw| cw.len() == i);
                        if matched {
                            rep.tensors_calibrated += 1;
                        }
                    }
                    rep.bytes_out +=
                        (target.payload_bytes(o, i) + target.scale_count(o, i) * 4) as u64;
                }
                None => {
                    rep.bytes_out += nbytes;
                    let qs = format!("{}.qs", t.name);
                    rep.bytes_out += st.uncompressed_nbytes(&qs).unwrap_or(0).max(0) as u64;
                }
            },
            _ => {
                rep.bytes_out += nbytes;
                let qs = format!("{}.qs", t.name);
                rep.bytes_out += st.uncompressed_nbytes(&qs).unwrap_or(0).max(0) as u64;
            }
        }
    }
    rep.shards = (rep.bytes_out / plan.shard_bytes.max(1) + 1) as usize;
    Ok(rep)
}

/// Requantize every tensor in `indir` matching `plan.include`, copying the rest
/// through unchanged, into `outdir`.
pub fn requantize(indir: &Path, outdir: &Path, plan: &Plan) -> Result<Report, Error> {
    let cfg = Cfg::load(indir)?;
    let st = SafeTensors::open(indir)?;
    check_writable(plan, &cfg)?;
    std::fs::create_dir_all(outdir).ctx(|| format!("create {}", outdir.display()))?;

    // Resume. A shard is fsynced then atomically renamed, so one that exists is
    // complete; the manifest records how many input tensors those shards cover.
    // Without this a re-run restarted from shard 0 while the previous run's
    // higher-numbered shards survived, leaving the same tensor name in two files
    // — which `SafeTensors::open` rejects outright, so an interrupted conversion
    // produced a directory that could not be opened at all.
    let resume = read_progress(outdir, plan)?;
    if resume.tensors_done > 0 {
        eprintln!(
            "peregrine-requantize: resuming — {} tensors already written across {} shard(s)",
            resume.tensors_done, resume.shards
        );
    }
    let mut scheme = match &plan.tier {
        Some(t) => format!(
            "heat-tiered hot={} cold={} hot_frac={}",
            t.hot.label(),
            t.cold.label(),
            t.hot_frac
        ),
        None => plan.target.label(),
    };
    if plan.down != DownPolicy::Same {
        scheme.push_str(&format!(" down={}", plan.down.label()));
    }
    if let Some(t) = plan.mtp_target {
        scheme.push_str(&format!(" mtp_target={}", t.label()));
    }
    if plan.keep_last_layers > 0 {
        scheme.push_str(&format!(" keep_last_layers={}", plan.keep_last_layers));
    }
    if let Some(c) = &plan.calib {
        scheme.push_str(&format!(" calib={:016x}", c.fp));
    }
    let mut w = ShardWriter::new(outdir, "out", plan.shard_bytes).with_metadata(vec![
        ("peregrine.requantize.scheme".into(), scheme),
        ("peregrine.requantize.include".into(), plan.include.clone()),
        (
            "peregrine.requantize.source".into(),
            indir.display().to_string(),
        ),
        // Deliberately absent until measured: a `flip_rate` key. Stamping an
        // unmeasured one would be worse than none.
    ]);
    w.index = resume.shards;
    let mut rep = Report::default();
    struct MetaEntry {
        name: String,
        shape: Vec<i64>,
        dtype: String,
        coords: Option<(usize, usize)>,
        sort_key: (u8, usize, usize, usize, String, usize),
    }
    // Keep non-experts in source order first, and group each routed expert's
    // tensors in EXPERT_REGION_ORDER so weights form one abutting run and their
    // .qs scales form another.
    let mut meta: Vec<MetaEntry> = st
        .tensors()
        .iter()
        .enumerate()
        .map(|(orig_idx, t)| {
            let coords = expert_coords(&t.name);
            let sort_key = match coords {
                None => (0u8, 0usize, 0usize, 0usize, String::new(), orig_idx),
                Some((l, e)) => {
                    let (rank, suffix) = crate::stwrite::expert_region_rank(&t.name);
                    (1u8, l, e, rank, suffix.to_string(), orig_idx)
                }
            };
            MetaEntry {
                name: t.name.clone(),
                shape: t.shape.clone(),
                dtype: format!("{:?}", t.dtype).to_uppercase(),
                coords,
                sort_key,
            }
        })
        .collect();
    meta.sort_by(|a, b| a.sort_key.cmp(&b.sort_key));

    // Mark the last non-`.qs` tensor of each `(layer, expert)` so an expert's
    // six pieces emit together in EXPERT_REGION_ORDER without splitting across
    // a shard boundary or checkpointing progress mid-expert.
    let flush_after: Vec<bool> = (0..meta.len())
        .map(|idx| match meta[idx].coords {
            None => false,
            Some(coords) if !meta[idx].name.ends_with(".qs") => {
                let next_same = meta[idx + 1..]
                    .iter()
                    .find(|m| !m.name.ends_with(".qs"))
                    .is_some_and(|m| m.coords == Some(coords));
                !next_same
            }
            Some(_) => false,
        })
        .collect();

    let mut pending_weights: Vec<Piece> = Vec::new();
    let mut pending_scales: Vec<Piece> = Vec::new();
    let mut shards_seen = 0usize;
    for (idx, entry) in meta.iter().enumerate() {
        let name = entry.name.as_str();
        let shape = &entry.shape;
        let dtype = entry.dtype.as_str();
        rep.tensors_total += 1;
        if idx < resume.tensors_done {
            continue;
        }
        let nbytes = st.uncompressed_nbytes(name).unwrap_or(0).max(0) as usize;
        rep.bytes_in += nbytes as u64;

        // Scales travel with their weight; a `.qs` sibling is emitted by the arm
        // that rewrites its weight, never copied on its own.
        if name.ends_with(".qs") {
            continue;
        }
        let selected = name.contains(&plan.include);
        // The header's `shape` is the *packed* byte shape (`[rows, bytes_per_row]`),
        // not logical `[O, I]` — and logical `I` cannot be recovered from the
        // payload alone, since the same bytes are a valid int8, int4 or int2
        // weight of different widths. The engine resolves this from `config.json`
        // and so must this: guessing is how a container gets silently misdecoded.
        let two_d = expert_dims(name, &cfg);

        // The tier/down/keep-last choice lives in `plan_target`, shared with
        // `plan_sizes` so the forecast and the run cannot disagree. `None`
        // (a kept tensor) falls through to the byte-identical pass-through arm
        // below, `.qs` sibling included.
        let target = match (selected, two_d) {
            (true, Some(_)) => plan_target(plan, name, &cfg),
            _ => None,
        };
        let mut requant_pair: Option<(Piece, Piece)> = None;
        if let (Some(target), Some((o, i))) = (target, two_d) {
            let info = QtInfo::detect(&st, name, o as i64, i as i64);
            match QtView::row_bytes(info.fmt, i) {
                Some(rb) => {
                    let mut q = vec![0u8; o * rb];
                    st.read_raw(name, &mut q)?;
                    let mut scale = vec![0f32; info.scale_count as usize];
                    st.read_f32(&format!("{name}.qs"), &mut scale)?;
                    let view = QtView {
                        fmt: info.fmt,
                        o,
                        i,
                        gs: info.gs as usize,
                        q: &q,
                        scale: &scale,
                    };

                    // Dequantize row-by-row into a reusable scratch: peak RAM is
                    // one row plus the two packed copies, never a dense [o, i].
                    let mut dense = vec![0f32; o * i];
                    for r in 0..o {
                        view.try_dequant_row_into(r, &mut dense[r * i..(r + 1) * i])?;
                    }
                    // Calibrated rounding applies only where the layer has a
                    // stats vector of the tensor's input width: gate/up (input
                    // = hidden) qualify, down (input = moe_inter) and dense
                    // layers fall through to the data-free path. Same bytes on
                    // disk either way — only the rounding objective differs.
                    let calib_row = match (&plan.calib, target) {
                        (Some(cal), Target::Int3G64) => entry
                            .coords
                            .and_then(|(layer, _)| cal.layers.get(layer))
                            .filter(|cw| cw.len() == i),
                        _ => None,
                    };
                    let (nq, nsc) = match calib_row {
                        Some(cw) => {
                            rep.tensors_calibrated += 1;
                            peregrine_core::pack::quant_i3_g64_weighted(&dense, o, i, cw)
                        }
                        None => target.quantize(&dense, o, i),
                    };
                    rep.bytes_out += (nq.len() + nsc.len() * 4) as u64;
                    rep.tensors_requantized += 1;
                    let out_rb = (nq.len() / o.max(1)) as i64;
                    let mut sc_bytes = Vec::with_capacity(nsc.len() * 4);
                    for v in &nsc {
                        sc_bytes.extend_from_slice(&v.to_le_bytes());
                    }
                    requant_pair = Some((
                        Piece {
                            name: name.to_string(),
                            dtype: "U8",
                            shape: vec![o as i64, out_rb],
                            bytes: nq,
                        },
                        Piece {
                            name: format!("{name}.qs"),
                            dtype: "F32",
                            shape: vec![nsc.len() as i64],
                            bytes: sc_bytes,
                        },
                    ));
                }
                None => {
                    // F32/Unknown: no packed row form to decode. Copy through and
                    // say so rather than guessing at the bytes.
                    rep.skipped_unsupported.push(name.to_string());
                }
            }
        }

        let (weight_piece, scale_piece) = match requant_pair {
            Some((wp, sp)) => (wp, Some(sp)),
            None => {
                // Pass-through: byte-identical copy, including this tensor's
                // `.qs` if it has one, so untouched weights survive the rewrite
                // exactly.
                let mut raw = vec![0u8; nbytes];
                st.read_raw(name, &mut raw)?;
                rep.bytes_out += raw.len() as u64;
                let wp = Piece {
                    name: name.to_string(),
                    dtype: static_dtype(dtype),
                    shape: shape.clone(),
                    bytes: raw,
                };
                let qs = format!("{name}.qs");
                let sp = match st.find(&qs) {
                    Some(qs_info) => {
                        let n = qs_info.uncompressed_nbytes.max(0) as usize;
                        let qs_shape = qs_info.shape.clone();
                        // Keep the *source* dtype. Hardcoding "F32" over a BF16
                        // scale tensor declares 4n bytes for a 2n-byte payload,
                        // and `SafeTensors::open` then rejects the entire output
                        // directory — from a tensor this tool only copied.
                        let qs_dtype = static_dtype(&format!("{:?}", qs_info.dtype).to_uppercase());
                        let mut raw = vec![0u8; n];
                        st.read_raw(&qs, &mut raw)?;
                        rep.bytes_out += raw.len() as u64;
                        Some(Piece {
                            name: qs,
                            dtype: qs_dtype,
                            shape: qs_shape,
                            bytes: raw,
                        })
                    }
                    None => None,
                };
                (wp, sp)
            }
        };

        if entry.coords.is_some() {
            pending_weights.push(weight_piece);
            if let Some(sp) = scale_piece {
                pending_scales.push(sp);
            }
            if flush_after[idx] {
                for p in pending_weights.drain(..) {
                    w.push_no_flush(&p.name, p.dtype, p.shape, p.bytes);
                }
                for p in pending_scales.drain(..) {
                    w.push_no_flush(&p.name, p.dtype, p.shape, p.bytes);
                }
                w.flush_if_full()?;
            }
        } else {
            w.push_no_flush(
                &weight_piece.name,
                weight_piece.dtype,
                weight_piece.shape,
                weight_piece.bytes,
            );
            if let Some(sp) = scale_piece {
                w.push_no_flush(&sp.name, sp.dtype, sp.shape, sp.bytes);
            }
            w.flush_if_full()?;
        }

        // Record only at shard boundaries: a shard is the unit that is atomically
        // complete, so `tensors_done` is exactly what the shards on disk cover.
        // Both the requantized arm and the pass-through arm reach this check.
        if w.written.len() != shards_seen {
            shards_seen = w.written.len();
            write_progress(
                outdir,
                plan,
                Progress {
                    tensors_done: idx + 1,
                    shards: w.index,
                },
            )?;
        }
    }
    for p in pending_weights.drain(..) {
        w.push_no_flush(&p.name, p.dtype, p.shape, p.bytes);
    }
    for p in pending_scales.drain(..) {
        w.push_no_flush(&p.name, p.dtype, p.shape, p.bytes);
    }
    w.flush()?;
    write_progress(
        outdir,
        plan,
        Progress {
            tensors_done: meta.len(),
            shards: w.index,
        },
    )?;

    // A directory of shards is not a model. `Cfg::load` needs `config.json`, and
    // serving needs `tokenizer.json`; without them the output cannot be loaded at
    // all, and hand-copying a *mismatched* config silently decodes every expert
    // wrong, since `expert_dims` resolves logical [O, I] from it.
    for side in [
        "config.json",
        "tokenizer.json",
        "generation_config.json",
        "tokenizer_config.json",
    ] {
        let src = indir.join(side);
        if src.exists() {
            std::fs::copy(&src, outdir.join(side)).ctx(|| format!("copy {side}"))?;
            rep.sidecars.push(side.to_string());
        }
    }
    rep.shards = w.index;
    Ok(rep)
}

/// Refuse a plan that would write a container the loader cannot detect back.
///
/// int2-g64 needs **at least two 64-value groups** per row to be distinguishable:
/// at one group its `(bytes, scales)` pair collides with grouped int4, and
/// `QtInfo::detect` would resolve the result as some other format and decode
/// garbage that loads without complaint. That is the exact failure the
/// detector's "deliberately not assume int2" comment exists to avoid, so the
/// converter must not manufacture it.
///
/// Checked once against the config's expert dims rather than per tensor: every
/// routed projection shares those two widths, so one check covers the run and an
/// operator learns before the hours are spent, not after.
fn check_writable(plan: &Plan, cfg: &Cfg) -> Result<(), Error> {
    // Calibrated rounding exists only for int3-g64, and a tier would route
    // some experts around it silently. Refuse up front rather than write a
    // container that is only partially the thing its scheme stamp claims.
    if plan.calib.is_some() && (plan.target != Target::Int3G64 || plan.tier.is_some()) {
        return Err(Error::Format(
            "--calib is implemented for --target int3-g64 only (and not with --tier-hot-frac): \
             a calibrated container must be calibrated wherever the target applies, or the \
             scheme stamp lies"
                .into(),
        ));
    }
    let down = match plan.down {
        DownPolicy::Target(t) => Some(t),
        _ => None,
    };
    let targets = [
        Some(plan.target),
        down,
        plan.tier.as_ref().map(|t| t.hot),
        plan.tier.as_ref().map(|t| t.cold),
    ];
    if !targets.iter().flatten().any(|t| *t == Target::Int2G64) {
        return Ok(());
    }
    // gate/up are [moe_inter, hidden] and down is [hidden, moe_inter], so the
    // narrowest input width across the three is `min(hidden, moe_inter)`.
    let narrowest = (cfg.hidden as usize).min(cfg.moe_inter as usize);
    let groups = narrowest.div_ceil(peregrine_core::pack::I2G_GROUP);
    if groups < 2 {
        return Err(Error::Format(format!(
            "int2-g64 needs at least two {}-value groups per row, but this model's narrowest \
             expert projection is {narrowest} wide ({groups} group). A single-group container \
             is indistinguishable from grouped int4 on disk and would load as the wrong format. \
             Use int3-g64 or int4-g{} instead.",
            peregrine_core::pack::I2G_GROUP,
            peregrine_core::pack::I2G_GROUP,
        )));
    }
    Ok(())
}

/// The per-tensor precision decision, shared by [`plan_sizes`] and
/// [`requantize`]: `None` means pass the tensor through byte-identical,
/// `Some(t)` means requantize to `t`. Only called for tensors that matched the
/// include filter *and* resolved expert dims.
///
/// One function on purpose. The `--dry-run --tier-hot-frac` bug (see the
/// comment in `plan_sizes`) came from the sizing and converting paths encoding
/// this choice separately and drifting; every future policy goes here or it
/// will eventually repeat that failure.
///
/// Precedence, most specific first:
/// 0. `mtp_target` — the MTP head's expert pool, named explicitly, beats a
///    window that merely happens to cover it. It also beats `down`, because an
///    override aimed at one layer is a statement about that whole layer.
/// 1. `keep_last_layers` — the tail of the stack passes through untouched. The
///    slot count is `n_layers + 1` because the MTP head sits at layer index
///    `n_layers` and routes a full set of experts (the `HeatTable` convention);
///    a window that forgot to count it would slide off the MTP experts that
///    draft every speculative token.
/// 2. `down` — `.down_proj.weight` follows its own policy (the asymmetric
///    recipe: see [`DownPolicy`]).
/// 3. The heat tier, then the uniform target — unchanged historical behavior.
fn plan_target(plan: &Plan, name: &str, cfg: &Cfg) -> Option<Target> {
    if let Some(t) = plan.mtp_target {
        if let Some((layer, _)) = expert_coords(name) {
            if layer == cfg.n_layers as usize {
                return Some(t);
            }
        }
    }
    if plan.keep_last_layers > 0 {
        if let Some((layer, _)) = expert_coords(name) {
            let slots = cfg.n_layers as usize + 1;
            if layer >= slots.saturating_sub(plan.keep_last_layers) {
                return None;
            }
        }
    }
    if name.ends_with(".down_proj.weight") {
        match plan.down {
            DownPolicy::Keep => return None,
            DownPolicy::Target(t) => return Some(t),
            DownPolicy::Same => {}
        }
    }
    Some(match (&plan.tier, expert_coords(name)) {
        (Some(t), Some((layer, expert))) => t.target_for(layer, expert),
        _ => plan.target,
    })
}

/// Logical `[O, I]` of a routed-expert projection, from the config — the only
/// place those dims exist. `None` for anything that is not one of the three
/// expert projections, which is then copied through untouched.
fn expert_dims(name: &str, cfg: &Cfg) -> Option<(usize, usize)> {
    if !name.contains(".mlp.experts.") {
        return None;
    }
    let (h, m) = (cfg.hidden as usize, cfg.moe_inter as usize);
    if h == 0 || m == 0 {
        return None;
    }
    match name {
        n if n.ends_with(".gate_proj.weight") || n.ends_with(".up_proj.weight") => Some((m, h)),
        n if n.ends_with(".down_proj.weight") => Some((h, m)),
        _ => None,
    }
}

/// `(layer, expert)` from a routed-expert tensor name, e.g.
/// `model.layers.7.mlp.experts.42.gate_proj.weight` -> `(7, 42)`.
///
/// Public because `peregrine-reshard` must classify tensors with *exactly* the
/// same parse the engine's `ExpertIndex` uses — two implementations of "is this
/// a routed expert?" would eventually disagree on some name and misplace it.
/// Note `.mlp.shared_experts.` does not contain the `.mlp.experts.` needle, so
/// shared experts stay trunk here just as they are skipped there.
pub fn expert_coords(name: &str) -> Option<(usize, usize)> {
    let layer = name
        .split("model.layers.")
        .nth(1)?
        .split('.')
        .next()?
        .parse()
        .ok()?;
    let expert = name
        .split(".mlp.experts.")
        .nth(1)?
        .split('.')
        .next()?
        .parse()
        .ok()?;
    Some((layer, expert))
}

/// safetensors dtype tags the writer emits. Anything unrecognized is carried as
/// `U8`, which is how packed payloads are already stored.
fn static_dtype(d: &str) -> &'static str {
    match d {
        "F32" => "F32",
        "F16" => "F16",
        "BF16" => "BF16",
        "I8" => "I8",
        _ => "U8",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture_dirs(tag: &str) -> Result<(PathBuf, PathBuf), Error> {
        let dir = std::env::temp_dir().join(format!("peregrine_rq_{}_{}", std::process::id(), tag));
        let out = dir.with_extension("out");
        for d in [&dir, &out] {
            if let Err(e) = std::fs::remove_dir_all(d) {
                assert_eq!(e.kind(), std::io::ErrorKind::NotFound, "stale fixture: {e}");
            }
        }
        Ok((dir, out))
    }

    #[test]
    fn target_parsing_accepts_the_documented_schemes() {
        assert_eq!(Target::parse("int2"), Some(Target::Int2));
        assert_eq!(Target::parse("int4"), Some(Target::Int4));
        assert_eq!(Target::parse("int8"), Some(Target::Int8));
        assert_eq!(Target::parse("int4-g64"), Some(Target::Int4Grouped(64)));
        assert_eq!(
            Target::parse("int4-g63"),
            None,
            "group size must be a multiple of 16"
        );
        assert_eq!(Target::parse("int3-g64"), Some(Target::Int3G64));
        assert_eq!(
            Target::parse("int3"),
            None,
            "the group size is part of the format name"
        );
        assert_eq!(Target::parse("nonsense"), None);
    }

    #[test]
    fn int2_is_half_of_int4_and_a_quarter_of_int8() {
        let (o, i) = (2048usize, 6144usize);
        assert_eq!(Target::Int4.payload_bytes(o, i), o * i / 2);
        assert_eq!(Target::Int2.payload_bytes(o, i), o * i / 4);
        assert_eq!(Target::Int8.payload_bytes(o, i), o * i);
        // The headline: an expert projection at GLM-5.2 shapes.
        assert_eq!(Target::Int4.payload_bytes(o, i), 6_291_456);
        assert_eq!(Target::Int2.payload_bytes(o, i), 3_145_728);
    }

    #[test]
    fn grouped_scales_are_per_group_per_row() {
        assert_eq!(Target::Int4Grouped(64).scale_count(8, 128), 8 * 2);
        assert_eq!(Target::Int4.scale_count(8, 128), 8);
    }

    #[test]
    fn expert_dims_come_from_the_config_not_the_header() -> Result<(), Error> {
        // The header's `shape` is the packed byte shape, and logical `I` cannot
        // be recovered from a payload (the same bytes are a valid int8, int4 or
        // int2 weight of different widths). Getting this wrong silently decodes
        // half a row — which is exactly what the first draft did.
        let cfg = Cfg::from_json(&serde_json::json!({
            "hidden_size": 6144, "num_hidden_layers": 4, "num_attention_heads": 8,
            "n_routed_experts": 8, "num_experts_per_tok": 2, "moe_intermediate_size": 2048,
            "intermediate_size": 4096, "first_k_dense_replace": 1, "n_shared_experts": 1,
            "vocab_size": 256, "q_lora_rank": 64, "kv_lora_rank": 32,
            "qk_nope_head_dim": 24, "qk_rope_head_dim": 8, "v_head_dim": 32,
            "n_group": 1, "topk_group": 1, "norm_topk_prob": true,
            "routed_scaling_factor": 2.5, "rms_norm_eps": 1e-5, "eos_token_id": [1],
            "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0}
        }))?;
        let p = "model.layers.4.mlp.experts.7.";
        assert_eq!(
            expert_dims(&format!("{p}gate_proj.weight"), &cfg),
            Some((2048, 6144))
        );
        assert_eq!(
            expert_dims(&format!("{p}up_proj.weight"), &cfg),
            Some((2048, 6144))
        );
        assert_eq!(
            expert_dims(&format!("{p}down_proj.weight"), &cfg),
            Some((6144, 2048))
        );
        assert_eq!(
            expert_dims("model.layers.4.self_attn.o_proj.weight", &cfg),
            None,
            "not an expert"
        );
        assert_eq!(
            expert_dims("model.layers.4.mlp.shared_experts.up_proj.weight", &cfg),
            None
        );
        Ok(())
    }

    #[test]
    fn writer_round_trips_pieces_into_readable_shards() -> Result<(), Error> {
        // The writer builds its own safetensors header, so a mis-sized offset
        // would corrupt every following tensor. Read the shard back with the
        // engine's own reader rather than trusting the bytes we just wrote.
        let dir = std::env::temp_dir().join(format!("peregrine_requant_w_{}", std::process::id()));
        if let Err(e) = std::fs::remove_dir_all(&dir) {
            assert_eq!(
                e.kind(),
                std::io::ErrorKind::NotFound,
                "stale fixture must be removable: {e}"
            );
        }
        let mut w = ShardWriter::new(&dir, "out", 1 << 30);
        let a: Vec<u8> = (0..=255u8).collect();
        let b: Vec<u8> = (0..64u8).map(|v| v.wrapping_mul(7)).collect();
        w.push("alpha", "U8", vec![16, 16], a.clone())?;
        w.push("beta", "U8", vec![8, 8], b.clone())?;
        w.flush()?;
        assert_eq!(w.written.len(), 1, "both pieces fit one shard");

        let st = SafeTensors::open(&dir)?;
        let mut got_a = vec![0u8; a.len()];
        st.read_raw("alpha", &mut got_a)?;
        let mut got_b = vec![0u8; b.len()];
        st.read_raw("beta", &mut got_b)?;
        assert_eq!(got_a, a, "first tensor round-trips");
        assert_eq!(got_b, b, "second tensor round-trips at its offset");
        std::fs::remove_dir_all(&dir)?;
        Ok(())
    }

    fn tier_fixture(hot_frac: f64) -> HeatTier {
        // 3 layers x 4 experts, decaying heat: 100, 75, 50, 25 per layer.
        let n_experts = 4;
        let heat: Vec<u32> = (0..3).flat_map(|_| (0..4).map(|e| 100 - e * 25)).collect();
        HeatTier {
            hot_frac,
            hot: Target::Int4,
            cold: Target::Int2,
            heat,
            n_experts,
        }
    }

    #[test]
    fn heat_tiering_promotes_by_rank_within_a_layer() {
        let t = tier_fixture(0.25); // keep 1 of 4
        assert_eq!(
            t.target_for(0, 0),
            Target::Int4,
            "hottest expert kept at int4"
        );
        for e in 1..4 {
            assert_eq!(
                t.target_for(0, e),
                Target::Int2,
                "expert {e} is not in the hot quarter"
            );
        }
        // Ranking is per layer, not global — layer 2's hottest is also promoted.
        assert_eq!(t.target_for(2, 0), Target::Int4);
    }

    #[test]
    fn an_untraced_layer_tiers_entirely_cold() {
        // All-zero heat means "no evidence", and promoting on no evidence would
        // silently keep whichever experts happen to sort first. Ties go cold.
        let mut t = tier_fixture(0.5);
        t.heat = vec![0; 12];
        for e in 0..4 {
            assert_eq!(
                t.target_for(0, e),
                Target::Int2,
                "expert {e} has no heat to justify int4"
            );
        }
    }

    #[test]
    fn weighted_ratio_measures_routing_mass_not_expert_count() {
        // The trade that is easy to get backwards: tiering saves disk by expert
        // *count* but per-token bytes by routing *frequency*. Here the hot 25%
        // carries 40% of the mass (100 of 250), so keeping it at int4 costs far
        // more than "a quarter of the experts" suggests.
        let t = tier_fixture(0.25);
        let (o, i) = (2048usize, 6144usize);
        let ratio = t.weighted_ratio(o, i);
        assert!(
            ratio > 1.3 && ratio < 1.5,
            "expected ~1.4x an all-int2 checkpoint, got {ratio}"
        );
        // Sanity: promoting nothing is exactly the cold checkpoint.
        assert!((tier_fixture(0.0).weighted_ratio(o, i) - 1.0).abs() < 1e-9);
    }

    #[test]
    fn output_is_a_loadable_model_directory() -> Result<(), Error> {
        // Shards alone are not a model: `Cfg::load` needs `config.json`. Before
        // this, every converted container had to be hand-completed with a `cp`,
        // and copying a *mismatched* config silently decodes every expert wrong
        // because `expert_dims` resolves logical [O, I] from it.
        let (dir, out) = fixture_dirs("loadable")?;
        peregrine_model::testkit::build_tiny_model(&dir)?;
        let rep = requantize(&dir, &out, &Plan::default())?;
        assert!(
            rep.sidecars.iter().any(|s| s == "config.json"),
            "config.json must travel with the shards"
        );
        assert!(out.join("config.json").exists(), "and actually be there");
        peregrine_core::config::Cfg::load(&out)?; // the check that used to fail
        std::fs::remove_dir_all(&dir)?;
        std::fs::remove_dir_all(&out)?;
        Ok(())
    }

    #[test]
    fn an_interrupted_run_resumes_and_a_changed_scheme_is_refused() -> Result<(), Error> {
        // Re-running used to restart at shard 0 while the previous run's higher
        // shards survived, putting one tensor name in two files — which
        // `SafeTensors::open` rejects, so an interrupted conversion produced a
        // directory that could not be opened at all.
        let (dir, out) = fixture_dirs("resume")?;
        peregrine_model::testkit::build_tiny_model(&dir)?;
        let plan = Plan {
            shard_bytes: 4000,
            ..Plan::default()
        };

        let first = requantize(&dir, &out, &plan)?;
        assert!(first.shards > 1, "small budget must roll several shards");
        assert!(first.tensors_requantized > 0, "first run does the work");

        let again = requantize(&dir, &out, &plan)?;
        assert_eq!(
            again.tensors_requantized, 0,
            "a completed run re-does nothing"
        );
        assert_eq!(again.shards, first.shards, "and adds no shards");
        // The decisive check: the directory is still openable, i.e. no tensor
        // name landed in two shards.
        let st = SafeTensors::open(&out)?;
        assert!(
            !st.tensors().is_empty(),
            "output remains readable after a re-run"
        );

        // A different scheme over the same directory must be refused, not merged.
        let other = Plan {
            target: Target::Int8,
            ..plan.clone()
        };
        let verdict = requantize(&dir, &out, &other);
        assert!(
            verdict.is_err(),
            "changing the scheme mid-directory must not proceed"
        );
        if let Err(e) = verdict {
            let msg = format!("{e}");
            assert!(
                msg.contains("different settings"),
                "explains what clashed: {msg}"
            );
        }

        // The asymmetric knobs are part of the identity too: mixing a
        // `--down keep` continuation into a default-plan directory would
        // interleave two recipes just as surely as a changed --target.
        let asym = Plan {
            down: DownPolicy::Keep,
            ..plan.clone()
        };
        assert!(
            requantize(&dir, &out, &asym).is_err(),
            "changing --down mid-directory must not proceed"
        );
        let tail = Plan {
            keep_last_layers: 1,
            ..plan.clone()
        };
        assert!(
            requantize(&dir, &out, &tail).is_err(),
            "changing --keep-last-layers mid-directory must not proceed"
        );
        std::fs::remove_dir_all(&dir)?;
        std::fs::remove_dir_all(&out)?;
        Ok(())
    }

    #[test]
    fn dry_run_sizes_agree_with_what_the_converter_writes() -> Result<(), Error> {
        // A size plan is only useful if it is the same number the run produces —
        // otherwise it is a guess dressed as a forecast. Build a small container,
        // predict it, convert it, compare. (On the real GLM-5.2 shard both paths
        // report 2.69 GB -> 1.35 GB, 426 tensors.)
        let dir =
            std::env::temp_dir().join(format!("peregrine_requant_dry_{}", std::process::id()));
        let out = dir.with_extension("out");
        for d in [&dir, &out] {
            if let Err(e) = std::fs::remove_dir_all(d) {
                assert_eq!(e.kind(), std::io::ErrorKind::NotFound, "stale fixture: {e}");
            }
        }
        peregrine_model::testkit::build_tiny_model(&dir)?;
        let plan = Plan {
            target: Target::Int2,
            ..Plan::default()
        };
        let predicted = plan_sizes(&dir, &plan)?;
        let actual = requantize(&dir, &out, &plan)?;
        assert_eq!(
            predicted.tensors_total, actual.tensors_total,
            "tensor count"
        );
        assert_eq!(
            predicted.tensors_requantized, actual.tensors_requantized,
            "requantized count"
        );
        assert_eq!(predicted.bytes_in, actual.bytes_in, "input bytes");
        assert_eq!(
            predicted.bytes_out, actual.bytes_out,
            "predicted output bytes must be exact"
        );
        std::fs::remove_dir_all(&dir)?;
        std::fs::remove_dir_all(&out)?;
        Ok(())
    }

    #[test]
    fn mtp_target_hits_the_head_layer_and_beats_the_keep_window() -> Result<(), Error> {
        // The MTP head's expert pool is the one int8 rung left in a GLM-5.2
        // container, it is read once per *draft step* at `s_n = 1` with no
        // batch-union amortization, and — alone on this ladder — recoding it
        // needs no flip gate, because a draft survives only where it equals the
        // verify pass's own argmax.
        //
        // So it gets an override, and the override has to be *specific*: a
        // `--keep-last-layers` window that happens to cover the head must not
        // silently win, or the flag would look applied and do nothing.
        let (dir, out) = fixture_dirs("mtptarget")?;
        peregrine_model::testkit::build_tiny_model(&dir)?;
        let cfg = Cfg::load(&dir)?;
        let head = cfg.n_layers as usize;
        let name = |l: usize| format!("model.layers.{l}.mlp.experts.0.gate_proj.weight");

        // Head layer takes the override; an ordinary expert layer does not.
        let plan = Plan {
            target: Target::Int4,
            mtp_target: Some(Target::Int2),
            ..Plan::default()
        };
        assert_eq!(
            plan_target(&plan, &name(head), &cfg),
            Some(Target::Int2),
            "the head layer takes --mtp-target"
        );
        assert_eq!(
            plan_target(&plan, &name(1), &cfg),
            Some(Target::Int4),
            "an ordinary layer keeps --target"
        );

        // …even when the keep window covers it, and even under --down keep,
        // both of which would otherwise claim that layer.
        let covered = Plan {
            keep_last_layers: 2,
            down: DownPolicy::Keep,
            mtp_target: Some(Target::Int2),
            ..plan.clone()
        };
        assert_eq!(
            plan_target(&covered, &name(head), &cfg),
            Some(Target::Int2),
            "an override naming one layer must beat a window that merely covers it"
        );
        let down = format!("model.layers.{head}.mlp.experts.0.down_proj.weight");
        assert_eq!(
            plan_target(&covered, &down, &cfg),
            Some(Target::Int2),
            "the override covers all three projections"
        );
        // Without the override the window still wins, as it always did.
        let windowed = Plan {
            keep_last_layers: 2,
            mtp_target: None,
            ..plan.clone()
        };
        assert_eq!(
            plan_target(&windowed, &name(head), &cfg),
            None,
            "no override: the keep window is unchanged"
        );

        // And it actually converts: the head layer shrinks, layer 1 does not.
        let rep = requantize(
            &dir,
            &out,
            &Plan {
                target: Target::Int4,
                mtp_target: Some(Target::Int2),
                ..Plan::default()
            },
        )?;
        assert!(rep.tensors_requantized > 0);
        let (src, dst) = (SafeTensors::open(&dir)?, SafeTensors::open(&out)?);
        let sz = |st: &SafeTensors, n: &str| st.uncompressed_nbytes(n).unwrap_or(0).max(0) as usize;
        assert!(
            sz(&dst, &name(head)) < sz(&src, &name(head)),
            "the head layer's experts must actually shrink under --mtp-target int2"
        );
        std::fs::remove_dir_all(&dir)?;
        std::fs::remove_dir_all(&out)?;
        Ok(())
    }

    #[test]
    fn keep_last_layers_passes_the_tail_through_byte_identically() -> Result<(), Error> {
        // The tiny model carries experts on layers 1..=3 (0 is dense, 3 is the
        // MTP head row). The window counts `n_layers + 1 = 4` slots, so N=2
        // keeps layers 2 and 3 — crucially *including* the MTP row, whose
        // experts draft every speculative token; a window that forgot to count
        // it would keep layers 1–2 instead and quantize the drafts' experts.
        let (dir, out) = fixture_dirs("keeplast")?;
        peregrine_model::testkit::build_tiny_model(&dir)?;
        let plan = Plan {
            target: Target::Int2,
            keep_last_layers: 2,
            ..Plan::default()
        };
        let rep = requantize(&dir, &out, &plan)?;
        assert!(rep.tensors_requantized > 0, "layer 1 must still convert");

        let src = SafeTensors::open(&dir)?;
        let dst = SafeTensors::open(&out)?;
        let mut kept = 0usize;
        for t in src.tensors() {
            let Some((layer, _)) = expert_coords(&t.name) else {
                continue;
            };
            let n = src.uncompressed_nbytes(&t.name).unwrap_or(0).max(0) as usize;
            let m = dst.uncompressed_nbytes(&t.name).unwrap_or(0).max(0) as usize;
            if layer >= 2 {
                assert_eq!(
                    n, m,
                    "{}: kept layer changed size, so it was rewritten",
                    t.name
                );
                let mut a = vec![0u8; n];
                let mut b = vec![0u8; m];
                src.read_raw(&t.name, &mut a)?;
                dst.read_raw(&t.name, &mut b)?;
                assert_eq!(a, b, "{}: kept layer must survive byte-for-byte", t.name);
                kept += 1;
            } else if t.name.ends_with(".weight") {
                // int4 -> int2 halves the payload; the `.qs` siblings keep
                // their per-row size either way, so only weights are compared.
                assert!(m < n, "{}: converted layer must have shrunk", t.name);
            }
        }
        assert!(
            kept > 0,
            "fixture must actually have tail-layer experts to protect"
        );
        std::fs::remove_dir_all(&dir)?;
        std::fs::remove_dir_all(&out)?;
        Ok(())
    }

    #[test]
    fn down_keep_leaves_down_proj_untouched_while_gate_up_shrink() -> Result<(), Error> {
        let (dir, out) = fixture_dirs("downkeep")?;
        peregrine_model::testkit::build_tiny_model(&dir)?;
        let plan = Plan {
            target: Target::Int2,
            down: DownPolicy::Keep,
            ..Plan::default()
        };
        let rep = requantize(&dir, &out, &plan)?;

        let src = SafeTensors::open(&dir)?;
        let dst = SafeTensors::open(&out)?;
        let (mut kept_down, mut shrunk) = (0usize, 0usize);
        for t in src.tensors() {
            if expert_coords(&t.name).is_none() {
                continue;
            }
            let n = src.uncompressed_nbytes(&t.name).unwrap_or(0).max(0) as usize;
            let m = dst.uncompressed_nbytes(&t.name).unwrap_or(0).max(0) as usize;
            if t.name.contains(".down_proj.") {
                assert_eq!(n, m, "{}: down must not change size", t.name);
                let mut a = vec![0u8; n];
                let mut b = vec![0u8; m];
                src.read_raw(&t.name, &mut a)?;
                dst.read_raw(&t.name, &mut b)?;
                assert_eq!(a, b, "{}: down must survive byte-for-byte", t.name);
                kept_down += 1;
            } else if t.name.ends_with(".weight") {
                assert!(m < n, "{}: gate/up must shrink at int2", t.name);
                shrunk += 1;
            }
        }
        assert!(
            kept_down > 0 && shrunk > 0,
            "fixture must exercise both arms"
        );
        // The report reflects the split: only gate/up count as requantized.
        assert_eq!(
            rep.tensors_requantized, shrunk,
            "kept down_proj must not be counted as requantized"
        );
        std::fs::remove_dir_all(&dir)?;
        std::fs::remove_dir_all(&out)?;
        Ok(())
    }

    #[test]
    fn dry_run_sizes_stay_exact_for_the_asymmetric_plan() -> Result<(), Error> {
        // `plan_sizes` and `requantize` consult one shared `plan_target`; this
        // pins that the down/keep-last variants cannot drift between forecast
        // and run the way the tier arm once did.
        let (dir, out) = fixture_dirs("dryasym")?;
        peregrine_model::testkit::build_tiny_model(&dir)?;
        let plan = Plan {
            target: Target::Int2,
            down: DownPolicy::Keep,
            keep_last_layers: 2,
            ..Plan::default()
        };
        let predicted = plan_sizes(&dir, &plan)?;
        let actual = requantize(&dir, &out, &plan)?;
        assert_eq!(
            predicted.tensors_requantized, actual.tensors_requantized,
            "requantized count"
        );
        assert_eq!(
            predicted.bytes_out, actual.bytes_out,
            "asymmetric prediction must be exact"
        );
        std::fs::remove_dir_all(&dir)?;
        std::fs::remove_dir_all(&out)?;
        Ok(())
    }

    /// Calibration weights for the tiny model: dense layer 0 empty, layers
    /// 1..=3 with one overwhelmingly salient channel — extreme on purpose, so
    /// the scale search provably moves on 16-wide ragged groups.
    fn tiny_calib(fp: u64) -> CalibWeights {
        let skew: Vec<f32> = (0..16).map(|k| if k == 0 { 1e6 } else { 1e-3 }).collect();
        CalibWeights {
            layers: vec![Vec::new(), skew.clone(), skew.clone(), skew],
            fp,
        }
    }

    #[test]
    fn calibrated_rounding_moves_gate_up_only_and_the_dry_run_stays_exact() -> Result<(), Error> {
        let (dir, out_plain) = fixture_dirs("calib_plain")?;
        let out_cal = dir.with_extension("calout");
        if let Err(e) = std::fs::remove_dir_all(&out_cal) {
            assert_eq!(e.kind(), std::io::ErrorKind::NotFound, "stale fixture: {e}");
        }
        peregrine_model::testkit::build_tiny_model(&dir)?;

        let plain = Plan {
            target: Target::Int3G64,
            ..Plan::default()
        };
        let cal = Plan {
            target: Target::Int3G64,
            calib: Some(tiny_calib(7)),
            ..Plan::default()
        };
        let rep_plain = requantize(&dir, &out_plain, &plain)?;
        let rep_cal = requantize(&dir, &out_cal, &cal)?;

        // Same bytes, same tensor set — only the rounding objective differed.
        assert_eq!(
            rep_plain.bytes_out, rep_cal.bytes_out,
            "the format must not change size"
        );
        assert_eq!(rep_plain.tensors_requantized, rep_cal.tensors_requantized);
        assert_eq!(rep_plain.tensors_calibrated, 0);
        // gate/up on expert layers 1..=3: 3 layers × 4 experts × 2 projections.
        assert_eq!(
            rep_cal.tensors_calibrated, 24,
            "every gate/up got the weights, nothing else"
        );

        // The forecast counts calibrated tensors with the converter's own
        // predicate — drift here is the tier bug all over again.
        let predicted = plan_sizes(&dir, &cal)?;
        assert_eq!(predicted.tensors_calibrated, rep_cal.tensors_calibrated);
        assert_eq!(predicted.bytes_out, rep_cal.bytes_out);

        let a = SafeTensors::open(&out_plain)?;
        let b = SafeTensors::open(&out_cal)?;
        let (mut down_same, mut gate_up_moved) = (0usize, 0usize);
        for t in a.tensors() {
            if expert_coords(&t.name).is_none() || !t.name.ends_with(".weight") {
                continue;
            }
            let n = a.uncompressed_nbytes(&t.name).unwrap_or(0).max(0) as usize;
            let mut xa = vec![0u8; n];
            let mut xb = vec![0u8; n];
            a.read_raw(&t.name, &mut xa)?;
            b.read_raw(&t.name, &mut xb)?;
            if t.name.contains(".down_proj.") {
                // down's input width is moe_inter (8) ≠ hidden (16): the
                // sidecar must not apply, so bytes match the data-free run.
                assert_eq!(xa, xb, "{}: down must stay data-free under --calib", t.name);
                down_same += 1;
            } else if xa != xb {
                gate_up_moved += 1;
            }
        }
        assert!(
            down_same > 0,
            "fixture must have down_proj tensors to protect"
        );
        assert!(
            gate_up_moved > 0,
            "an extreme salient channel must move at least one gate/up rounding"
        );
        std::fs::remove_dir_all(&dir)?;
        std::fs::remove_dir_all(&out_plain)?;
        std::fs::remove_dir_all(&out_cal)?;
        Ok(())
    }

    #[test]
    fn calib_refuses_wrong_targets_and_a_changed_calibration_refuses_resume() -> Result<(), Error> {
        let (dir, out) = fixture_dirs("calib_refuse")?;
        peregrine_model::testkit::build_tiny_model(&dir)?;

        // Not int3-g64 → loud plan-time error, not a silently uncalibrated run.
        let wrong = Plan {
            target: Target::Int2,
            calib: Some(tiny_calib(1)),
            ..Plan::default()
        };
        let msg = match requantize(&dir, &out, &wrong) {
            Err(e) => e.to_string(),
            Ok(_) => String::new(),
        };
        assert!(msg.contains("int3-g64 only"), "got: {msg}");

        // A finished calibrated run must refuse a re-run under different
        // calibration bytes — same interleaving hazard as a changed --target.
        let cal_a = Plan {
            target: Target::Int3G64,
            calib: Some(tiny_calib(1)),
            ..Plan::default()
        };
        requantize(&dir, &out, &cal_a)?;
        let cal_b = Plan {
            target: Target::Int3G64,
            calib: Some(tiny_calib(2)),
            ..Plan::default()
        };
        assert!(
            requantize(&dir, &out, &cal_b).is_err(),
            "a different calibration must not proceed"
        );
        let uncal = Plan {
            target: Target::Int3G64,
            ..Plan::default()
        };
        assert!(
            requantize(&dir, &out, &uncal).is_err(),
            "dropping --calib must not proceed either"
        );
        std::fs::remove_dir_all(&dir)?;
        std::fs::remove_dir_all(&out)?;
        Ok(())
    }

    #[test]
    fn a_captured_sidecar_feeds_the_converter_end_to_end() -> Result<(), Error> {
        // The full #7 pipeline on the tiny model: capture → sidecar →
        // load_calib → calibrated conversion. The MTP row comes back empty
        // from capture (it never drafts), so only the two real expert layers
        // calibrate: 2 layers × 4 experts × gate+up = 16 tensors.
        let (dir, out) = fixture_dirs("calib_e2e")?;
        peregrine_model::testkit::build_tiny_model(&dir)?;
        let sidecar = dir.join("calib_channels.json");
        {
            let mut m = peregrine_model::Model::load(&dir)?;
            m.enable_calib_capture(sidecar.clone());
            m.teacher_forcing(&[1, 5, 9, 2, 7, 3])?;
            m.write_calib_sidecar()?;
        }
        let cal = load_calib(&sidecar)?;
        assert_eq!(cal.layers.len(), 4, "3 layers + the MTP row");
        assert!(cal.layers[0].is_empty() && cal.layers[3].is_empty());
        assert_eq!(cal.layers[1].len(), 16);

        let plan = Plan {
            target: Target::Int3G64,
            calib: Some(cal),
            ..Plan::default()
        };
        let predicted = plan_sizes(&dir, &plan)?;
        let rep = requantize(&dir, &out, &plan)?;
        assert_eq!(
            rep.tensors_calibrated, 16,
            "layers 1–2 calibrate; dense and MTP fall back"
        );
        assert_eq!(
            predicted.tensors_calibrated, rep.tensors_calibrated,
            "forecast matches the run"
        );
        peregrine_core::config::Cfg::load(&out)?;
        std::fs::remove_dir_all(&dir)?;
        std::fs::remove_dir_all(&out)?;
        Ok(())
    }

    #[test]
    fn load_calib_accepts_the_sidecar_shape_and_refuses_mis_sized_layers() -> Result<(), Error> {
        let dir =
            std::env::temp_dir().join(format!("peregrine_rq_calibjson_{}", std::process::id()));
        if let Err(e) = std::fs::remove_dir_all(&dir) {
            assert_eq!(e.kind(), std::io::ErrorKind::NotFound, "stale fixture: {e}");
        }
        std::fs::create_dir_all(&dir)?;
        let p = dir.join("calib_channels.json");

        std::fs::write(
            &p,
            r#"{"version":1,"stat":"mean_abs","hidden":4,"positions":128,"layers":[[],[0.5,1.5,2.0,0.25],[1.0,1.0,1.0,1.0]]}"#,
        )?;
        let c = load_calib(&p)?;
        assert_eq!(c.layers.len(), 3);
        assert!(c.layers[0].is_empty() && c.layers[1].len() == 4);
        assert_ne!(
            c.fp, 0,
            "the sidecar bytes fingerprint the conversion identity"
        );

        std::fs::write(
            &p,
            r#"{"version":2,"stat":"mean_abs","hidden":4,"layers":[[1,1,1,1]]}"#,
        )?;
        assert!(load_calib(&p).is_err(), "unknown version must be refused");
        std::fs::write(
            &p,
            r#"{"version":1,"stat":"mean_abs","hidden":4,"layers":[[1,1]]}"#,
        )?;
        assert!(
            load_calib(&p).is_err(),
            "a mis-sized layer would weight the wrong channels"
        );
        std::fs::write(
            &p,
            r#"{"version":1,"stat":"mean_abs","hidden":4,"layers":[[],[]]}"#,
        )?;
        assert!(
            load_calib(&p).is_err(),
            "an all-empty sidecar calibrates nothing"
        );
        std::fs::remove_dir_all(&dir)?;
        Ok(())
    }

    #[test]
    fn the_router_is_never_requantized_whatever_include_says() -> Result<(), Error> {
        // **Contract, not an accident.** The evidenced 2-bit recipe for this
        // model class leaves the router (`mlp.gate`) at full precision, and that
        // is separately valuable from preserving output values: the router
        // decides *which experts are selected*, so quantizing it would silently
        // invalidate `route_stats.json`, `schedule.json`, the transition
        // automaton and the VRAM heat knapsack all at once — artifacts that
        // would keep loading and keep being wrong.
        //
        // Today the router survives because `expert_dims` requires both
        // `.mlp.experts.` and a projection suffix. That is a guarantee worth
        // pinning: a future `include` widened to `.mlp.` must not quietly start
        // rewriting it.
        let dir =
            std::env::temp_dir().join(format!("peregrine_requant_router_{}", std::process::id()));
        let out = dir.with_extension("out");
        for d in [&dir, &out] {
            if let Err(e) = std::fs::remove_dir_all(d) {
                assert_eq!(e.kind(), std::io::ErrorKind::NotFound, "stale fixture: {e}");
            }
        }
        peregrine_model::testkit::build_tiny_model(&dir)?;
        let src = SafeTensors::open(&dir)?;
        let routers: Vec<String> = src
            .tensors()
            .iter()
            .map(|t| t.name.clone())
            .filter(|n| n.contains(".mlp.gate"))
            .collect();
        assert!(
            !routers.is_empty(),
            "fixture must actually contain a router to protect"
        );

        // Deliberately hostile filter: `.mlp.` matches the router by substring.
        let plan = Plan {
            target: Target::Int2,
            include: ".mlp.".into(),
            ..Plan::default()
        };
        requantize(&dir, &out, &plan)?;

        let dst = SafeTensors::open(&out)?;
        for name in &routers {
            let mut a = vec![0u8; src.uncompressed_nbytes(name).unwrap_or(0).max(0) as usize];
            let mut b = vec![0u8; dst.uncompressed_nbytes(name).unwrap_or(0).max(0) as usize];
            assert_eq!(
                a.len(),
                b.len(),
                "{name}: size changed, so it was rewritten"
            );
            src.read_raw(name, &mut a)?;
            dst.read_raw(name, &mut b)?;
            assert_eq!(a, b, "{name}: router bytes must survive byte-for-byte");
        }
        std::fs::remove_dir_all(&dir)?;
        std::fs::remove_dir_all(&out)?;
        Ok(())
    }

    #[test]
    fn int2_g64_size_arithmetic_matches_what_the_producer_emits() {
        // `plan_sizes` predicts free-space requirements from `payload_bytes` and
        // `scale_count` alone, never by quantizing. If either drifts from
        // `quant_i2_g64` the forecast is wrong in exactly the situation it
        // exists for — an operator checking whether a multi-hour run will fit.
        // The tiny fixture is one group wide, so this checks the arithmetic
        // directly at a realistic width instead.
        for (o, i) in [(8usize, 128usize), (4, 192), (3, 100), (5, 1536)] {
            let w: Vec<f32> = (0..o * i).map(|k| (k % 23) as f32 * 0.1 - 1.0).collect();
            let (q, sc) = peregrine_core::pack::quant_i2_g64(&w, o, i);
            assert_eq!(
                q.len(),
                Target::Int2G64.payload_bytes(o, i),
                "payload bytes for [{o},{i}]"
            );
            assert_eq!(
                sc.len(),
                Target::Int2G64.scale_count(o, i),
                "scale count for [{o},{i}]"
            );
        }
        // And it must be the cheapest scheme on offer at GLM-5.2 expert widths,
        // scales included — the whole reason to add it.
        let (o, i) = (1536usize, 5120usize);
        let bytes = |t: Target| t.payload_bytes(o, i) + t.scale_count(o, i) * 4;
        assert!(
            bytes(Target::Int2G64) < bytes(Target::Int3G64),
            "int2-g64 must beat int3-g64"
        );
        assert!(
            bytes(Target::Int3G64) < bytes(Target::Int4),
            "int3-g64 must beat int4"
        );
        // **3.0 bits/weight, not 2.** The two f32 per group are 8 bytes per 64
        // values — a full extra bit/weight on top of the 2-bit payload. Pinned
        // here because "2-bit" describes the payload and the container is 50%
        // larger than that name suggests; an f16 scale pair would reach ~2.5.
        let bpw = 8.0 * bytes(Target::Int2G64) as f64 / (o * i) as f64;
        assert!(
            (2.9..3.1).contains(&bpw),
            "expected ~3.0 bits/weight, got {bpw:.3}"
        );
        // The saving against int4 is therefore ~25%, not the ~50% the payload
        // width alone implies — the same "count the scales" correction int3-g64
        // documents (12.7%, not 25%).
        let cut = 1.0 - bytes(Target::Int2G64) as f64 / bytes(Target::Int4) as f64;
        assert!(
            (0.20..0.30).contains(&cut),
            "expected ~25% smaller than int4, got {:.1}%",
            100.0 * cut
        );
    }

    #[test]
    fn int2_g64_refuses_a_model_too_narrow_to_encode_unambiguously() -> Result<(), Error> {
        // The worst outcome for a converter is a container that writes cleanly
        // and *loads as the wrong format*. int2-g64 at one group per row is
        // byte-and-scale-identical to grouped int4, so on a narrow model the
        // run must fail up front rather than produce something that decodes
        // garbage without complaint. The tiny fixture is 16 wide — one group.
        let dir =
            std::env::temp_dir().join(format!("peregrine_requant_i2g_{}", std::process::id()));
        let out = dir.with_extension("out");
        for d in [&dir, &out] {
            if let Err(e) = std::fs::remove_dir_all(d) {
                assert_eq!(e.kind(), std::io::ErrorKind::NotFound, "stale fixture: {e}");
            }
        }
        peregrine_model::testkit::build_tiny_model(&dir)?;
        let plan = Plan {
            target: Target::Int2G64,
            ..Plan::default()
        };
        let msg = match requantize(&dir, &out, &plan) {
            Err(e) => e.to_string(),
            Ok(_) => String::new(),
        };
        assert!(
            !msg.is_empty(),
            "a single-group int2-g64 run must refuse, not write an undetectable container"
        );
        assert!(
            msg.contains("two"),
            "the error must say what the requirement is: {msg}"
        );
        assert!(
            msg.contains("int3-g64"),
            "…and point at a format that does work: {msg}"
        );

        // Every other target still converts the same fixture, so the guard is
        // specific to the format that needs it rather than a blanket refusal.
        let ok = Plan {
            target: Target::Int3G64,
            ..Plan::default()
        };
        let predicted = plan_sizes(&dir, &ok)?;
        let actual = requantize(&dir, &out, &ok)?;
        assert_eq!(
            predicted.bytes_out, actual.bytes_out,
            "int3-g64 prediction must be exact"
        );
        std::fs::remove_dir_all(&dir)?;
        std::fs::remove_dir_all(&out)?;
        Ok(())
    }

    #[test]
    fn the_shard_budget_rolls_files() -> Result<(), Error> {
        let dir = std::env::temp_dir().join(format!("peregrine_requant_r_{}", std::process::id()));
        if let Err(e) = std::fs::remove_dir_all(&dir) {
            assert_eq!(
                e.kind(),
                std::io::ErrorKind::NotFound,
                "stale fixture must be removable: {e}"
            );
        }
        let mut w = ShardWriter::new(&dir, "out", 1024);
        for k in 0..4 {
            w.push(&format!("t{k}"), "U8", vec![512], vec![k as u8; 512])?;
        }
        w.flush()?;
        assert_eq!(w.written.len(), 2, "4 x 512 B at a 1 KiB budget = 2 shards");
        // Every shard must be independently readable, and no `.part` may survive.
        let st = SafeTensors::open(&dir)?;
        assert_eq!(
            st.tensors().len(),
            4,
            "all four tensors visible across shards"
        );
        let leftovers = std::fs::read_dir(&dir)?
            .filter_map(|e| e.ok())
            .filter(|e| e.path().extension().is_some_and(|x| x == "part"))
            .count();
        assert_eq!(leftovers, 0, "no uncommitted .part files");
        std::fs::remove_dir_all(&dir)?;
        Ok(())
    }

    #[test]
    fn requantize_checkpoints_progress_on_requantized_shards_and_emits_expert_region_order(
    ) -> Result<(), Error> {
        // Regression test for requant.rs:929: previously the requantized arm
        // ended with `continue;`, skipping `write_progress` so runs whose
        // shards contained only `.mlp.experts.` tensors never checkpointed.
        let (dir, out) = fixture_dirs("midresume")?;
        let clean = dir.with_extension("clean");
        if let Err(e) = std::fs::remove_dir_all(&clean) {
            assert_eq!(e.kind(), std::io::ErrorKind::NotFound, "cleanup: {e}");
        }
        let cfg_json = serde_json::json!({
            "hidden_size": 32, "num_hidden_layers": 1, "num_attention_heads": 4,
            "n_routed_experts": 2, "num_experts_per_tok": 1, "moe_intermediate_size": 16,
            "intermediate_size": 32, "first_k_dense_replace": 0, "n_shared_experts": 0,
            "vocab_size": 32, "q_lora_rank": 16, "kv_lora_rank": 16,
            "qk_nope_head_dim": 4, "qk_rope_head_dim": 4, "v_head_dim": 8,
            "n_group": 1, "topk_group": 1, "norm_topk_prob": true,
            "routed_scaling_factor": 1.0, "rms_norm_eps": 1e-5, "eos_token_id": [1],
            "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0}
        });
        let make_expert = |e: usize, corrupt_qs: bool| -> Vec<peregrine_core::pack::Blob> {
            use peregrine_core::pack::Blob;
            let mut blobs = Vec::new();
            for (proj, o, i) in [
                ("down_proj", 32usize, 16usize),
                ("gate_proj", 16usize, 32usize),
                ("up_proj", 16usize, 32usize),
            ] {
                let name = format!("model.layers.0.mlp.experts.{e}.{proj}.weight");
                let q = vec![0x22u8; o * (i / 2)];
                let qs: Vec<u8> = (0..o).flat_map(|_| 1.0f32.to_le_bytes()).collect();
                blobs.push(Blob::new(name.clone(), "U8", vec![o as i64, (i / 2) as i64], q));
                let mut sb = Blob::new(format!("{name}.qs"), "F32", vec![o as i64], qs);
                if corrupt_qs && proj == "down_proj" {
                    // Valid header so SafeTensors::open succeeds; fails when read_f32 runs.
                    sb = Blob::new(
                        format!("{name}.qs"),
                        "F32",
                        vec![o as i64],
                        vec![0xFFu8; o * 4],
                    );
                    sb.compression = peregrine_core::Compression::Zstd;
                }
                blobs.push(sb);
            }
            blobs
        };
        std::fs::create_dir_all(&dir)?;
        std::fs::write(dir.join("config.json"), serde_json::to_vec(&cfg_json)?)?;
        let mut corrupt_blobs = make_expert(0, false);
        corrupt_blobs.extend(make_expert(1, true));
        // Write manually so corrupt_qs bytes are not overwritten by valid zstd.
        {
            let mut header = serde_json::Map::new();
            let mut data = Vec::new();
            let mut cursor = 0u64;
            for b in &corrupt_blobs {
                let start = cursor;
                let end = start + b.bytes.len() as u64;
                let mut entry = serde_json::Map::new();
                entry.insert("dtype".into(), serde_json::json!(b.dtype));
                entry.insert("shape".into(), serde_json::json!(b.shape));
                entry.insert("data_offsets".into(), serde_json::json!([start, end]));
                if matches!(b.compression, peregrine_core::Compression::Zstd) {
                    entry.insert("compression".into(), serde_json::json!("zstd"));
                    entry.insert(
                        "uncompressed_nbytes".into(),
                        serde_json::json!(b.bytes.len()),
                    );
                }
                header.insert(b.name.clone(), serde_json::Value::Object(entry));
                data.extend_from_slice(&b.bytes);
                cursor = end;
            }
            let hdr = serde_json::to_vec(&serde_json::Value::Object(header))?;
            let mut buf = Vec::with_capacity(8 + hdr.len() + data.len());
            buf.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
            buf.extend_from_slice(&hdr);
            buf.extend_from_slice(&data);
            std::fs::write(dir.join("model.safetensors"), buf)?;
        }

        let plan = Plan {
            target: Target::Int4,
            shard_bytes: 1,
            ..Plan::default()
        };
        let err = requantize(&dir, &out, &plan);
        assert!(err.is_err(), "corrupt second expert must abort mid-run");
        let prog = read_progress(&out, &plan)?;
        assert!(
            prog.shards >= 1 && prog.tensors_done >= 1,
            "requantized shard must checkpoint progress before abort: {prog:?}"
        );

        // Now resume from the clean source: must finish without duplicate tensors
        // and lay out every expert in EXPERT_REGION_ORDER.
        std::fs::create_dir_all(&clean)?;
        std::fs::write(clean.join("config.json"), serde_json::to_vec(&cfg_json)?)?;
        let mut clean_blobs = make_expert(0, false);
        clean_blobs.extend(make_expert(1, false));
        peregrine_core::pack::write_safetensors(&clean, &clean_blobs)?;
        let resumed = requantize(&clean, &out, &plan)?;
        assert_eq!(resumed.shards, 2, "resumed run finishes in 2 shards");
        let st = SafeTensors::open(&out)?;
        for e in 0..2usize {
            let prefix = format!("model.layers.0.mlp.experts.{e}.");
            let mut prev_end: Option<(usize, u64)> = None;
            for suffix in crate::stwrite::EXPERT_REGION_ORDER {
                let t = st
                    .find(&format!("{prefix}{suffix}"))
                    .ok_or_else(|| Error::Format(format!("{prefix}{suffix} missing")))?;
                if let Some((fidx, end)) = prev_end {
                    assert_eq!(t.file_idx, fidx, "{prefix}{suffix} same shard");
                    assert_eq!(t.off, end, "{prefix}{suffix} abutting EXPERT_REGION_ORDER");
                }
                prev_end = Some((t.file_idx, t.off + t.nbytes as u64));
            }
        }
        std::fs::remove_dir_all(&dir)?;
        std::fs::remove_dir_all(&clean)?;
        std::fs::remove_dir_all(&out)?;
        Ok(())
    }

    #[test]
    fn shard_writer_with_4k_align_aligns_every_tensor() -> Result<(), Error> {
        let dir =
            std::env::temp_dir().join(format!("peregrine_requant_a4k_{}", std::process::id()));
        if let Err(e) = std::fs::remove_dir_all(&dir) {
            assert_eq!(e.kind(), std::io::ErrorKind::NotFound, "cleanup: {e}");
        }
        let mut w = ShardWriter::new(&dir, "out", 1 << 30)
            .with_align(crate::stwrite::TENSOR_ALIGN_4K);
        let a: Vec<u8> = (0..17u8).collect();
        let b: Vec<u8> = (0..99u8).map(|v| v.wrapping_mul(3)).collect();
        w.push("a", "U8", vec![17], a.clone())?;
        w.push("b", "U8", vec![99], b.clone())?;
        w.flush()?;
        let st = SafeTensors::open(&dir)?;
        for (name, want) in [("a", &a), ("b", &b)] {
            let info = st
                .find(name)
                .ok_or_else(|| Error::Format(format!("{name} missing")))?;
            assert_eq!(info.off % crate::stwrite::TENSOR_ALIGN_4K, 0);
            let mut got = vec![0u8; want.len()];
            st.read_raw(name, &mut got)?;
            assert_eq!(&got, want);
        }
        std::fs::remove_dir_all(&dir)?;
        Ok(())
    }
}
