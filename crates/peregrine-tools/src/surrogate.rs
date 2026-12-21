//! Resident per-expert surrogate for pre-read novelty prediction — the
//! offline harness for the criterion `|(I − P_S) · g_i · E_i(x)|`.
//!
//! # Why this module exists
//!
//! Residual-space expert elimination scores a candidate expert by its
//! *projected* output novelty: how much of `g_i·E_i(x)` lies outside the
//! span `S` of the already-selected experts' outputs. Evaluated exactly,
//! that score needs `E_i(x)` — which needs the expert's ~18.9 MB of
//! weights read and dequantized. As stated it saves nothing at runtime; it
//! is an offline pruning pass wearing a scheduler's clothes.
//!
//! The missing half is a **tiny resident surrogate per expert** — sized so
//! every expert's sketch stays resident simultaneously — that predicts
//! the novelty score *before* the full weights are issued. This module is
//! the harness that decides whether that idea is worth wiring, in the
//! shape `skipbound` and `basisfit` established: measure first, report
//! the baseline beside the number, and let the verdict refuse.
//!
//! # The sketch
//!
//! Each projection of the expert (`gate`, `up`, `down`) is replaced by a
//! randomized range-finder low-rank factorization `Ŵ = U·diag(σ)·Vᵀ` at a
//! fixed rank (deterministic oversampling + two power iterations, then a
//! Jacobi eigensolve of the small Gram matrix). The sketched expert
//! output `Ê(x) = Ŵ_down·(silu(Ŵ_gate·x) ⊙ Ŵ_up·x)` is computable from
//! the sketches alone — never touching the full weights — which is the
//! entire point. The asserted SwiGLU clamp (`Mlp::limit` on the Glm5Next
//! shape) is **not** modelled by the sketch, and the activations here are
//! synthetic (deterministic LCG), not captured hidden states. Both are
//! stated on the report rather than hidden.
//!
//! # The protocol and the bar
//!
//! Per activation `x`: gate scores select a committed set `S` (top
//! `selected` by gate weight); every remaining candidate is scored three
//! ways — exact novelty, surrogate novelty (selected span also built
//! from sketched outputs, so the surrogate path never sees an exact
//! output), and the **gate-only baseline** `g_i` itself. Ranking
//! correlation is computed **within each activation's candidate set**
//! and averaged over sets — the comparison a runtime skip actually
//! makes, and `skipbound`'s within-position precedent. (Pooling across
//! activations instead would mostly rank gate magnitudes between
//! positions, which no skip decision ever compares.) The bar is set
//! by `peregrine-skipbound`'s finding that a weight-norm bound added
//! 0.12 points over the gate weight alone: a surrogate has to beat
//! **the gate**, not zero. So the report always prints the gate-only
//! Spearman correlation and false-negative rate beside the surrogate's,
//! and the verdict is a refusal when the surrogate does not beat the
//! gate on correlation, on false negatives at the stated thresholds, or
//! when its resident bytes exceed the bytes its predicted skips save.
//!
//! A false negative here — predicting "novelty negligible, skip" for an
//! expert whose exact novelty was material — is a **flip-rate cost**, not
//! a byte saving, and is reported as a rate at each threshold exactly
//! like the byte columns.
//!
//! # What this does not do
//!
//! It does not touch the read path. Whether the read path should be
//! touched is what this measures, on synthetic experts/activations by
//! default and on one container layer (dequantized) when given a model
//! directory. The real-checkpoint run — captured hidden states, the
//! production sketch cost at GLM-5.2 widths, and a flip-rate gate on
//! whatever the harness endorses — is still owed.

use std::collections::BTreeSet;

use peregrine_core::config::Cfg;
use peregrine_core::pack::QtView;
use peregrine_core::qt::QtInfo;
use peregrine_core::safetensors::SafeTensors;
use peregrine_core::Error;

/// Relative-novelty thresholds the report is cut at. A candidate whose
/// (relative) novelty falls below the threshold is predicted skippable.
/// 1% is the conservative end; 10% is where a false negative starts to
/// hurt. Parallel to the vec fields of [`Report`].
pub const THRESHOLDS: [f64; 3] = [0.01, 0.05, 0.10];

/// Index into [`THRESHOLDS`] the headline verdict is decided at.
pub const PRIMARY_THRESHOLD: usize = 1;

/// Deterministic PRNG (xorshift64* over a splitmix-style scramble) — no
/// clock, no rand dependency, identical streams on every platform.
#[derive(Clone, Copy)]
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Rng {
        Rng(seed ^ 0x9E37_79B9_7F4A_7C15 | 1)
    }

    fn next_u64(&mut self) -> u64 {
        let mut z = self.0;
        z ^= z << 13;
        z ^= z >> 7;
        z ^= z << 17;
        self.0 = z;
        z.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    /// Uniform in `[0, 1)`.
    fn unit(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 / (1u64 << 24) as f32
    }

    /// Approximate standard normal (sum of 4 uniforms, recentered). The
    /// harness needs deterministic structure, not Gaussian fidelity.
    fn normal(&mut self) -> f32 {
        (self.unit() + self.unit() + self.unit() + self.unit() - 2.0) * 1.224_744_9
    }
}

fn siluf(v: f32) -> f32 {
    v / (1.0 + (-v).exp())
}

/// One expert's dequantized weights: `gate`/`up` are `[inter, hidden]`,
/// `down` is `[hidden, inter]`, all row-major. In container mode these
/// are dequantized exactly as the loader sees them; in synthetic mode
/// they are generated. `full_bytes` is what reading this expert costs:
/// on-disk packed bytes + scales for a container expert, f32 weight
/// bytes for a synthetic one — always labelled by the caller.
#[derive(Clone, Debug)]
pub struct ExpertWeights {
    pub hidden: usize,
    pub inter: usize,
    pub gate: Vec<f32>,
    pub up: Vec<f32>,
    pub down: Vec<f32>,
    pub full_bytes: u64,
}

fn matvec(w: &[f32], o: usize, i: usize, x: &[f32]) -> Vec<f32> {
    let mut y = vec![0f32; o];
    for r in 0..o {
        let row = &w[r * i..(r + 1) * i];
        y[r] = row.iter().zip(x).map(|(&a, &b)| a * b).sum();
    }
    y
}

impl ExpertWeights {
    /// Exact SwiGLU output `down·(silu(gate·x) ⊙ up·x)`.
    pub fn apply(&self, x: &[f32]) -> Vec<f32> {
        let g = matvec(&self.gate, self.inter, self.hidden, x);
        let u = matvec(&self.up, self.inter, self.hidden, x);
        let mut h = vec![0f32; self.inter];
        for j in 0..self.inter {
            h[j] = siluf(g[j]) * u[j];
        }
        matvec(&self.down, self.hidden, self.inter, &h)
    }

    pub fn f32_bytes(&self) -> u64 {
        ((2 * self.inter * self.hidden + self.hidden * self.inter) * size_of::<f32>()) as u64
    }
}

/// Low-rank factors `Ŵ = U·diag(s)·Vᵀ`: `u` is `[o, r]`, `vt` is `[r, i]`.
#[derive(Clone, Debug)]
pub struct Factors {
    pub o: usize,
    pub i: usize,
    pub u: Vec<f32>,
    pub s: Vec<f32>,
    pub vt: Vec<f32>,
}

impl Factors {
    pub fn rank(&self) -> usize {
        self.s.len()
    }

    pub fn apply(&self, x: &[f32]) -> Vec<f32> {
        let r = self.rank();
        let mut t = vec![0f32; r];
        for j in 0..r {
            let row = &self.vt[j * self.i..(j + 1) * self.i];
            t[j] = self.s[j] * row.iter().zip(x).map(|(&a, &b)| a * b).sum::<f32>();
        }
        let mut y = vec![0f32; self.o];
        for j in 0..r {
            for row in 0..self.o {
                y[row] += self.u[row * r + j] * t[j];
            }
        }
        y
    }

    /// Resident bytes charged for these factors: `U`, `σ` and `Vᵀ` in
    /// f32 — exactly what a resident implementation would store.
    pub fn bytes(&self) -> u64 {
        let floats = self.o * self.rank() + self.rank() + self.rank() * self.i;
        (floats * size_of::<f32>()) as u64
    }
}

/// The resident surrogate for one expert: a low-rank factor triple, one
/// per projection, so `Ê(x)` needs no full weight.
#[derive(Clone, Debug)]
pub struct Sketch {
    pub gate: Factors,
    pub up: Factors,
    pub down: Factors,
}

impl Sketch {
    pub fn apply(&self, x: &[f32], inter: usize) -> Vec<f32> {
        let g = self.gate.apply(x);
        let u = self.up.apply(x);
        let mut h = vec![0f32; inter];
        for j in 0..inter.min(g.len()).min(u.len()) {
            h[j] = siluf(g[j]) * u[j];
        }
        self.down.apply(&h)
    }

    /// Total resident bytes for this expert's sketch.
    pub fn bytes(&self) -> u64 {
        self.gate.bytes() + self.up.bytes() + self.down.bytes()
    }
}

/// Modified Gram-Schmidt over the columns of `m` (`[rows, cols]` row-major),
/// returning an orthonormal `[rows, cols]` basis matrix. Columns that
/// collapse are zeroed, deterministically.
fn orthonormal_columns(m: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut q = vec![0f32; rows * cols];
    for c in 0..cols {
        let mut col: Vec<f32> = (0..rows).map(|r| m[r * cols + c]).collect();
        for prev in 0..c {
            let dot: f32 = (0..rows).map(|r| q[r * cols + prev] * col[r]).sum();
            if dot != 0.0 {
                for r in 0..rows {
                    col[r] -= dot * q[r * cols + prev];
                }
            }
        }
        let norm = col.iter().map(|v| v * v).sum::<f32>().sqrt();
        if norm > 1e-12 {
            for r in 0..rows {
                q[r * cols + c] = col[r] / norm;
            }
        }
    }
    q
}

/// Cyclic Jacobi eigensolve of a symmetric `[n, n]` matrix (f64). Returns
/// eigenvalues with their eigenvectors as columns, sorted descending.
fn jacobi_eigh(a_in: &[f64], n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut a = a_in.to_vec();
    let mut v = vec![0f64; n * n];
    for d in 0..n {
        v[d * n + d] = 1.0;
    }
    for _sweep in 0..100 {
        let mut off = 0.0f64;
        for p in 0..n {
            for q in (p + 1)..n {
                off += a[p * n + q] * a[p * n + q];
            }
        }
        if off.sqrt() < 1e-12 {
            break;
        }
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = a[p * n + q];
                if apq.abs() < 1e-15 {
                    continue;
                }
                let app = a[p * n + p];
                let aqq = a[q * n + q];
                let theta = 0.5 * (aqq - app) / apq;
                let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                for k in 0..n {
                    let akp = a[k * n + p];
                    let akq = a[k * n + q];
                    a[k * n + p] = c * akp - s * akq;
                    a[k * n + q] = s * akp + c * akq;
                }
                for k in 0..n {
                    let apk = a[p * n + k];
                    let aqk = a[q * n + k];
                    a[p * n + k] = c * apk - s * aqk;
                    a[q * n + k] = s * apk + c * aqk;
                }
                for k in 0..n {
                    let vkp = v[k * n + p];
                    let vkq = v[k * n + q];
                    v[k * n + p] = c * vkp - s * vkq;
                    v[k * n + q] = s * vkp + c * vkq;
                }
            }
        }
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&x, &y| {
        a[y * n + y]
            .partial_cmp(&a[x * n + x])
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let vals: Vec<f64> = order.iter().map(|&j| a[j * n + j]).collect();
    let mut vecs = vec![0f64; n * n];
    for (new_j, &old_j) in order.iter().enumerate() {
        for row in 0..n {
            vecs[row * n + new_j] = v[row * n + old_j];
        }
    }
    (vals, vecs)
}

/// Modified Gram-Schmidt over the columns of an `[rows, cols]` f64 matrix.
fn orthonormal_columns_f64(m: &[f64], rows: usize, cols: usize) -> Vec<f64> {
    let mut q = vec![0f64; rows * cols];
    for c in 0..cols {
        let mut col: Vec<f64> = (0..rows).map(|r| m[r * cols + c]).collect();
        for prev in 0..c {
            let dot: f64 = (0..rows).map(|r| q[r * cols + prev] * col[r]).sum();
            if dot != 0.0 {
                for r in 0..rows {
                    col[r] -= dot * q[r * cols + prev];
                }
            }
        }
        let norm = col.iter().map(|v| v * v).sum::<f64>().sqrt();
        if norm > 1e-12 {
            for r in 0..rows {
                q[r * cols + c] = col[r] / norm;
            }
        }
    }
    q
}

/// Randomized range-finder low-rank factors of `w` (`[o, i]`) at the
/// requested `rank`, from a deterministic `seed`.
///
/// Oversample by 4 and run two power iterations (each re-orthonormalized)
/// so small singular directions are not the ones a single sketch pass
/// would lose. The sketch arithmetic runs in f64 and only the stored
/// factors are f32: in f32 the tail directions power iteration is meant
/// to keep are crushed below epsilon relative to the dominant one —
/// measured, that reads as a ~0.9 relative output error on exactly the
/// low-rank matrices the sketch exists for. The kept rank is the
/// requested rank capped by the sketch width and by numerically nonzero
/// singular values — and the byte charge always reflects the factors
/// actually stored.
pub fn low_rank_factors(w: &[f32], o: usize, i: usize, rank: usize, seed: u64) -> Factors {
    if o == 0 || i == 0 || rank == 0 {
        return Factors {
            o,
            i,
            u: Vec::new(),
            s: Vec::new(),
            vt: Vec::new(),
        };
    }
    let width = (rank + 4).min(o).min(i);
    let mut rng = Rng::new(seed);
    let wf: Vec<f64> = w.iter().map(|&v| f64::from(v)).collect();
    // Ω [i, width]
    let omega: Vec<f64> = (0..i * width).map(|_| f64::from(rng.normal())).collect();
    let multiply = |mat: &[f64], mo: usize, mi: usize, rhs: &[f64], cols: usize| -> Vec<f64> {
        let mut out = vec![0f64; mo * cols];
        for r in 0..mo {
            for c in 0..cols {
                let mut acc = 0f64;
                for k in 0..mi {
                    acc += mat[r * mi + k] * rhs[k * cols + c];
                }
                out[r * cols + c] = acc;
            }
        }
        out
    };
    let transpose = |mat: &[f64], rows: usize, cols: usize| -> Vec<f64> {
        let mut out = vec![0f64; rows * cols];
        for r in 0..rows {
            for c in 0..cols {
                out[c * rows + r] = mat[r * cols + c];
            }
        }
        out
    };
    let wt = transpose(&wf, o, i);
    let mut y = multiply(&wf, o, i, &omega, width);
    for _ in 0..2 {
        let q = orthonormal_columns_f64(&y, o, width);
        let z = multiply(&wt, i, o, &q, width);
        let q2 = orthonormal_columns_f64(&z, i, width);
        y = multiply(&wf, o, i, &q2, width);
    }
    let q = orthonormal_columns_f64(&y, o, width);
    // B = Qᵀ W  [width, i]
    let b = multiply(&transpose(&q, o, width), width, o, &wf, i);
    // Gram G = B Bᵀ  [width, width]
    let mut gram = vec![0f64; width * width];
    for r in 0..width {
        for c in 0..width {
            let mut acc = 0f64;
            for k in 0..i {
                acc += b[r * i + k] * b[c * i + k];
            }
            gram[r * width + c] = acc;
        }
    }
    let (vals, vecs) = jacobi_eigh(&gram, width);
    let sigma0 = vals.first().copied().unwrap_or(0.0).max(0.0).sqrt();
    let kept = vals
        .iter()
        .take(rank.min(width))
        .filter(|&&lam| lam.max(0.0).sqrt() > 1e-9 * sigma0 && sigma0 > 0.0)
        .count();
    // U = Q · V_kept  [o, kept]; Vt_j = (V_jᵀ B) / σ_j
    let mut u = vec![0f32; o * kept];
    let mut s = vec![0f32; kept];
    let mut vt = vec![0f32; kept * i];
    for j in 0..kept {
        let sigma = vals[j].max(0.0).sqrt();
        s[j] = sigma as f32;
        for r in 0..o {
            let mut acc = 0f64;
            for k in 0..width {
                acc += q[r * width + k] * vecs[k * width + j];
            }
            u[r * kept + j] = acc as f32;
        }
        if sigma > 0.0 {
            for c in 0..i {
                let mut acc = 0f64;
                for k in 0..width {
                    acc += vecs[k * width + j] * b[k * i + c];
                }
                vt[j * i + c] = (acc / sigma) as f32;
            }
        }
    }
    Factors { o, i, u, s, vt }
}

/// Build the resident sketch for one expert from its weights. Seeds are
/// derived per projection so three identical matrices do not share a
/// sketch draw.
pub fn build_sketch(w: &ExpertWeights, rank: usize, seed: u64) -> Sketch {
    Sketch {
        gate: low_rank_factors(&w.gate, w.inter, w.hidden, rank, seed ^ 0x67_61_74_65),
        up: low_rank_factors(&w.up, w.inter, w.hidden, rank, seed ^ 0x75_70_01),
        down: low_rank_factors(&w.down, w.hidden, w.inter, rank, seed ^ 0x64_6F_77_6E),
    }
}

/// Orthonormal basis of the span of `vectors` (Gram-Schmidt with a
/// relative dependence tolerance). Returns basis vectors in input order.
fn span_basis(vectors: &[Vec<f32>]) -> Vec<Vec<f32>> {
    let mut basis: Vec<Vec<f32>> = Vec::new();
    for v in vectors {
        let orig = v.iter().map(|x| x * x).sum::<f32>().sqrt();
        if orig <= 0.0 || !orig.is_finite() {
            continue;
        }
        let mut r = v.clone();
        for q in &basis {
            let dot: f32 = q.iter().zip(&r).map(|(&a, &b)| a * b).sum();
            for (x, &qv) in r.iter_mut().zip(q) {
                *x -= dot * qv;
            }
        }
        let n = r.iter().map(|x| x * x).sum::<f32>().sqrt();
        if n > 1e-6 * orig && n.is_finite() {
            for x in &mut r {
                *x /= n;
            }
            basis.push(r);
        }
    }
    basis
}

fn residual_norm(y: &[f32], basis: &[Vec<f32>]) -> f32 {
    let mut r: Vec<f32> = y.to_vec();
    for q in basis {
        let dot: f32 = q.iter().zip(&r).map(|(&a, &b)| a * b).sum();
        for (x, &qv) in r.iter_mut().zip(q) {
            *x -= dot * qv;
        }
    }
    r.iter().map(|x| x * x).sum::<f32>().sqrt()
}

/// Spearman rank correlation: Pearson on tie-averaged ranks. A constant
/// input has no ranking to correlate and returns 0.0.
pub fn spearman(a: &[f64], b: &[f64]) -> f64 {
    fn ranks(v: &[f64]) -> Vec<f64> {
        let mut idx: Vec<usize> = (0..v.len()).collect();
        idx.sort_by(|&x, &y| {
            v[x].partial_cmp(&v[y])
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(x.cmp(&y))
        });
        let mut out = vec![0f64; v.len()];
        let mut i = 0;
        while i < idx.len() {
            let mut j = i;
            while j + 1 < idx.len() && v[idx[j + 1]] == v[idx[i]] {
                j += 1;
            }
            let avg = (i + j) as f64 / 2.0 + 1.0;
            for k in i..=j {
                out[idx[k]] = avg;
            }
            i = j + 1;
        }
        out
    }
    if a.len() != b.len() || a.len() < 3 {
        return 0.0;
    }
    let (ra, rb) = (ranks(a), ranks(b));
    let n = a.len() as f64;
    let ma = ra.iter().sum::<f64>() / n;
    let mb = rb.iter().sum::<f64>() / n;
    let (mut sab, mut saa, mut sbb) = (0f64, 0f64, 0f64);
    for k in 0..a.len() {
        let (da, db) = (ra[k] - ma, rb[k] - mb);
        sab += da * db;
        saa += da * da;
        sbb += db * db;
    }
    if saa <= 0.0 || sbb <= 0.0 {
        0.0
    } else {
        sab / (saa.sqrt() * sbb.sqrt())
    }
}

/// The harness result. Every surrogate figure is printed beside the
/// gate-only baseline that figure must beat — a surrogate number without
/// its baseline is the failure mode `skipbound` exists to avoid.
#[derive(Clone, Debug)]
pub struct Report {
    /// Candidate (activation, expert) pairs scored.
    pub pairs: usize,
    pub spearman_surrogate: f64,
    pub spearman_gate: f64,
    /// Per-threshold false-negative rates, parallel to [`THRESHOLDS`]:
    /// of the pairs whose exact relative novelty was material (≥ τ of
    /// their set's max), the share the predictor called skippable.
    pub fnr_surrogate: Vec<f64>,
    pub fnr_gate: Vec<f64>,
    /// Share of pairs the surrogate predicts skippable, per threshold.
    pub skip_frac_surrogate: Vec<f64>,
    /// The same share for the gate-only rule. Needed to tell a real
    /// gate operating point from a vacuous one (a gate that never skips
    /// has FNR 0 without having predicted anything).
    pub skip_frac_gate: Vec<f64>,
    /// Resident bytes: every expert's sketch, charged once — the sum
    /// that must stay resident simultaneously to be usable at all.
    pub resident_bytes: u64,
    /// Gross bytes the surrogate's predicted skips would avoid, per
    /// threshold, over the measured activations (read once each in this
    /// offline accounting; a runtime would pay this per token).
    pub bytes_skipped: Vec<u64>,
}

impl Report {
    pub fn net_bytes(&self, k: usize) -> i64 {
        let skipped = self.bytes_skipped.get(k).copied().unwrap_or(0) as i64;
        skipped - self.resident_bytes as i64
    }

    /// The verdict this measurement exists to produce. Refusal — not
    /// silence — when the surrogate fails to beat the gate on
    /// correlation or false negatives, or when its resident footprint
    /// exceeds what its skips save.
    pub fn verdict(&self) -> String {
        let mut s = format!(
            "{} candidate (activation, expert) pairs scored\n\
             rank correlation with exact novelty (Spearman):\n  surrogate        {:+.3}\n  gate only        {:+.3}\n",
            self.pairs, self.spearman_surrogate, self.spearman_gate
        );
        s.push_str(&format!(
            "{:>10} {:>14} {:>14} {:>14} {:>16}\n",
            "thresh", "FNR surr", "FNR gate", "skips surr", "bytes skipped-net"
        ));
        for (k, t) in THRESHOLDS.iter().enumerate() {
            s.push_str(&format!(
                "{:>9.0}% {:>13.2}% {:>13.2}% {:>13.2}% {:>10} {:>8}\n",
                t * 100.0,
                self.fnr_surrogate.get(k).copied().unwrap_or(0.0) * 100.0,
                self.fnr_gate.get(k).copied().unwrap_or(0.0) * 100.0,
                self.skip_frac_surrogate.get(k).copied().unwrap_or(0.0) * 100.0,
                self.bytes_skipped.get(k).copied().unwrap_or(0),
                self.net_bytes(k)
            ));
        }
        s.push_str(&format!(
            "resident sketch bytes (all experts, charged once): {}\n",
            self.resident_bytes
        ));
        let p = PRIMARY_THRESHOLD;
        if self.pairs == 0 {
            s.push_str(
                "\nVERDICT: REFUSED — no candidate pairs were scored (selected set \
                 covered every expert, or no activations). Nothing was measured; \
                 do not wire anything on this evidence.",
            );
            return s;
        }
        if self.spearman_surrogate <= self.spearman_gate {
            s.push_str(
                "\nVERDICT: REFUSED — the surrogate does not beat the gate-only \
                 baseline on ranking exact novelty. Whatever it predicts, the \
                 gate weight already says for free; size that instead of \
                 building a resident sketch. Do not wire this.",
            );
            return s;
        }
        let (fs, fg) = (
            self.fnr_surrogate.get(p).copied().unwrap_or(0.0),
            self.fnr_gate.get(p).copied().unwrap_or(0.0),
        );
        // The false-negative leg, with its vacuity guard: a gate that
        // never skips at this threshold has FNR 0 without operating, and
        // comparing against it would refuse every surrogate that skips
        // anything (the bytes leg below is what judges the saving). So
        // the comparative form only fires when the gate actually skips
        // at this threshold — and the absolute form fires when the
        // surrogate drops at least half the experts that matter, which
        // no byte saving in this budget excuses.
        let (sk_s, sk_g) = (
            self.skip_frac_surrogate.get(p).copied().unwrap_or(0.0),
            self.skip_frac_gate.get(p).copied().unwrap_or(0.0),
        );
        if fs >= 0.5 || (sk_g > 0.0 && fs >= fg && sk_s >= sk_g) {
            s.push_str(&format!(
                "\nVERDICT: REFUSED — at the {:.0}% threshold the surrogate's \
                 false-negative rate ({:.2}%) does not beat the gate's ({:.2}%) \
                 at a comparable skip share (surrogate {:.1}%, gate {:.1}%). \
                 Skipping on it would drop experts that matter at least as \
                 often as the free gate rule. Do not wire this.",
                THRESHOLDS[p] * 100.0,
                fs * 100.0,
                fg * 100.0,
                sk_s * 100.0,
                sk_g * 100.0
            ));
            return s;
        }
        if self.net_bytes(p) <= 0 {
            s.push_str(
                "\nVERDICT: REFUSED — the resident sketches cost more bytes than \
                 the reads the surrogate's predicted skips avoid at the headline \
                 threshold. A surrogate whose footprint exceeds the reads it \
                 skips is a loss charged in the same budget it claims to save. \
                 Do not wire this.",
            );
            return s;
        }
        // The gate leg of the claim is only meaningful when the gate
        // actually skips at this threshold; a gate that skips nothing has a
        // vacuous 0% FNR, which is not a bar beaten.
        let fnr_claim = if sk_g > 0.0 {
            ", false-negative rate at a comparable skip share"
        } else {
            " (the gate skips nothing at this threshold, so its 0% \
             false-negative rate is vacuous, not a bar beaten)"
        };
        s.push_str(&if self.spearman_surrogate < 0.5 {
            format!(
                "\nVERDICT: WARNING — marginal. The surrogate beats the gate on \
                 correlation{fnr_claim} and bytes, but its ranking \
                 correlation is below 0.5, so most of what it calls novelty is \
                 noise. Tighten the sketch (more rank, activation-aware fit) and \
                 re-measure before wiring anything."
            )
        } else {
            format!(
                "\nVERDICT: worth pursuing offline. The surrogate beats the gate-only \
                 baseline on ranking correlation{fnr_claim} and net \
                 bytes. Next step is still not the read path: confirm on captured \
                 hidden states and gate the flip rate on a real checkpoint, since \
                 these activations are synthetic."
            )
        });
        s
    }
}

/// Score every candidate expert of every activation.
pub fn evaluate(
    weights: &[ExpertWeights],
    sketches: &[Sketch],
    router: &[f32],
    activations: &[Vec<f32>],
    selected: usize,
) -> Result<Report, Error> {
    let e_n = weights.len();
    let hidden = weights.first().map(|w| w.hidden).unwrap_or(0);
    let resident_bytes: u64 = sketches.iter().map(Sketch::bytes).sum();
    if sketches.len() != e_n || e_n == 0 || hidden == 0 {
        return Err(Error::Format(format!(
            "surrogate evaluate: {} experts but {} sketches",
            e_n,
            sketches.len()
        )));
    }
    // (exact novelty, surrogate novelty, gate, expert index, set-relative triples filled later)
    struct Scored {
        exact: f64,
        surr: f64,
        gate: f64,
        expert: usize,
        exact_rel: f64,
        surr_rel: f64,
        gate_rel: f64,
    }
    let mut scored: Vec<Scored> = Vec::new();
    // Within-set ranking accumulators (see module docs): each
    // activation's candidate set contributes one Spearman per predictor,
    // averaged over sets at the end.
    let (mut sp_s_sum, mut sp_g_sum, mut sp_n) = (0f64, 0f64, 0usize);
    for x in activations {
        // Gate scores + softmax.
        let mut logits = vec![0f32; e_n];
        for e in 0..e_n {
            let row = &router[e * hidden..(e + 1) * hidden];
            logits[e] = row.iter().zip(x).map(|(&a, &b)| a * b).sum();
        }
        let max_logit = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut g = vec![0f32; e_n];
        let mut denom = 0f32;
        for e in 0..e_n {
            g[e] = (logits[e] - max_logit).exp();
            denom += g[e];
        }
        if denom <= 0.0 || !denom.is_finite() {
            continue;
        }
        for v in &mut g {
            *v /= denom;
        }
        let mut order: Vec<usize> = (0..e_n).collect();
        order.sort_by(|&a, &b| {
            g[b].partial_cmp(&g[a])
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(a.cmp(&b))
        });
        let n_selected = selected.min(e_n.saturating_sub(1));
        let chosen: BTreeSet<usize> = order.iter().take(n_selected).copied().collect();
        let candidates: Vec<usize> = order.iter().skip(n_selected).copied().collect();
        if candidates.is_empty() {
            continue;
        }
        let exact_basis = span_basis(
            &chosen
                .iter()
                .map(|&e| weights[e].apply(x))
                .collect::<Vec<_>>(),
        );
        let surr_basis = span_basis(
            &chosen
                .iter()
                .map(|&e| sketches[e].apply(x, weights[e].inter))
                .collect::<Vec<_>>(),
        );
        let mut set: Vec<Scored> = Vec::with_capacity(candidates.len());
        for &e in &candidates {
            let y = weights[e].apply(x);
            let yhat = sketches[e].apply(x, weights[e].inter);
            set.push(Scored {
                exact: f64::from(g[e]) * f64::from(residual_norm(&y, &exact_basis)),
                surr: f64::from(g[e]) * f64::from(residual_norm(&yhat, &surr_basis)),
                gate: f64::from(g[e]),
                expert: e,
                exact_rel: 0.0,
                surr_rel: 0.0,
                gate_rel: 0.0,
            });
        }
        let (mx, ms, mg) = (
            set.iter().map(|s| s.exact).fold(0f64, f64::max),
            set.iter().map(|s| s.surr).fold(0f64, f64::max),
            set.iter().map(|s| s.gate).fold(0f64, f64::max),
        );
        if mx <= 0.0 || !mx.is_finite() {
            continue;
        }
        for s in &mut set {
            s.exact_rel = s.exact / mx;
            s.surr_rel = if ms > 0.0 { s.surr / ms } else { 0.0 };
            s.gate_rel = if mg > 0.0 { s.gate / mg } else { 0.0 };
        }
        if set.len() >= 3 {
            let (mut ev, mut sv, mut gv) = (Vec::new(), Vec::new(), Vec::new());
            for s in &set {
                ev.push(s.exact);
                sv.push(s.surr);
                gv.push(s.gate);
            }
            sp_s_sum += spearman(&ev, &sv);
            sp_g_sum += spearman(&ev, &gv);
            sp_n += 1;
        }
        scored.extend(set);
    }

    let pairs = scored.len();
    let (mean_s, mean_g) = if sp_n > 0 {
        (sp_s_sum / sp_n as f64, sp_g_sum / sp_n as f64)
    } else {
        (0.0, 0.0)
    };
    let mut fnr_s = vec![0f64; THRESHOLDS.len()];
    let mut fnr_g = vec![0f64; THRESHOLDS.len()];
    let mut skip_frac = vec![0f64; THRESHOLDS.len()];
    let mut skip_frac_gate = vec![0f64; THRESHOLDS.len()];
    let mut bytes_skipped = vec![0u64; THRESHOLDS.len()];
    for (k, t) in THRESHOLDS.iter().enumerate() {
        let material = scored.iter().filter(|s| s.exact_rel >= *t).count();
        let missed_s = scored
            .iter()
            .filter(|s| s.exact_rel >= *t && s.surr_rel < *t)
            .count();
        let missed_g = scored
            .iter()
            .filter(|s| s.exact_rel >= *t && s.gate_rel < *t)
            .count();
        if material > 0 {
            fnr_s[k] = missed_s as f64 / material as f64;
            fnr_g[k] = missed_g as f64 / material as f64;
        }
        for s in &scored {
            if s.surr_rel < *t {
                if let (Some(f), Some(b)) = (skip_frac.get_mut(k), bytes_skipped.get_mut(k)) {
                    *f += 1.0;
                    *b += weights[s.expert].full_bytes;
                }
            }
            if s.gate_rel < *t {
                if let Some(f) = skip_frac_gate.get_mut(k) {
                    *f += 1.0;
                }
            }
        }
        if pairs > 0 {
            if let Some(f) = skip_frac.get_mut(k) {
                *f /= pairs as f64;
            }
            if let Some(f) = skip_frac_gate.get_mut(k) {
                *f /= pairs as f64;
            }
        }
    }
    Ok(Report {
        pairs,
        spearman_surrogate: mean_s,
        spearman_gate: mean_g,
        fnr_surrogate: fnr_s,
        fnr_gate: fnr_g,
        skip_frac_surrogate: skip_frac,
        skip_frac_gate,
        resident_bytes,
        bytes_skipped,
    })
}

fn rand_mat(rng: &mut Rng, o: usize, i: usize, scale: f32) -> Vec<f32> {
    let s = scale / (i as f32).sqrt();
    (0..o * i).map(|_| rng.normal() * s).collect()
}

fn combine(a: &[f32], wa: f32, b: &[f32], wb: f32) -> Vec<f32> {
    a.iter().zip(b).map(|(&x, &y)| wa * x + wb * y).collect()
}

/// Synthetic experts and router, deterministically seeded.
///
/// `structured` builds the redundancy the criterion exists to exploit,
/// in the form the surrogate thesis actually claims: the experts are
/// (approximately) low-rank. Every projection is built at rank ≤ 8 —
/// `gate_e`/`up_e` as products of per-expert factors around shared
/// common factors, `down_e = U·R_e` with `U` orthonormal — and the
/// down-projections are clustered by dominant output direction: a
/// candidate from a cluster a selected expert already speaks for has
/// near-zero novelty, one from an untouched cluster has full novelty.
/// That is geometry a gate weight cannot see. The structured router is
/// deliberately near-uniform over candidates (small scale): that is the
/// regime where a sketch could add anything at all, and the fixture
/// says so rather than smuggling the win in through gate spread. If a
/// real router's gate magnitudes already rank novelty this well, the
/// harness's refusal is the correct output. Unstructured experts share
/// nothing, which is the control shape. Entries are fan-in scaled so
/// SwiGLU activations stay O(1).
pub fn synthetic_experts(
    seed: u64,
    e_n: usize,
    hidden: usize,
    inter: usize,
    structured: bool,
) -> (Vec<ExpertWeights>, Vec<f32>) {
    let mut rng = Rng::new(seed);
    let subspace = 8usize.min(hidden).min(inter).max(1);
    // Shared low-rank factors for gate/up: gate_e = A_e·B_e with
    // A_e = 0.6·A_common + A_own, B_e = 0.6·B_common + B_own (rank ≤ subspace).
    let (ga_common, gb_common) = (
        rand_mat(&mut rng, inter, subspace, 0.7),
        rand_mat(&mut rng, subspace, hidden, 0.7),
    );
    let (ua_common, ub_common) = (
        rand_mat(&mut rng, inter, subspace, 0.7),
        rand_mat(&mut rng, subspace, hidden, 0.7),
    );
    let lowrank = |rng: &mut Rng, a_common: &[f32], b_common: &[f32]| -> Vec<f32> {
        let a = combine(a_common, 0.6, &rand_mat(rng, inter, subspace, 0.7), 1.0);
        let b = combine(b_common, 0.6, &rand_mat(rng, subspace, hidden, 0.7), 1.0);
        let mut out = vec![0f32; inter * hidden];
        for r in 0..inter {
            for c in 0..hidden {
                let mut acc = 0f32;
                for k in 0..subspace {
                    acc += a[r * subspace + k] * b[k * hidden + c];
                }
                out[r * hidden + c] = acc;
            }
        }
        out
    };
    let u_raw = rand_mat(&mut rng, hidden, subspace, 1.0);
    let u_common = orthonormal_columns(&u_raw, hidden, subspace);
    // Clustered output directions: experts sharing a cluster write
    // (almost) only along one shared direction of the subspace, so a
    // selected expert covers its whole cluster's novelty. That is the
    // redundancy a span-based criterion exploits and a gate cannot see.
    let clusters = (subspace / 2).max(1);
    let mut experts = Vec::with_capacity(e_n);
    for e_idx in 0..e_n {
        let (gate, up, down) = if structured {
            let cluster = e_idx % clusters;
            let mut r_e = vec![0f32; subspace * inter];
            for k in 0..subspace {
                let scale = if k == cluster { 1.1 } else { 0.03 };
                let row = rand_mat(&mut rng, 1, inter, scale);
                r_e[k * inter..(k + 1) * inter].copy_from_slice(&row);
            }
            let down = {
                let mut d = vec![0f32; hidden * inter];
                for row in 0..hidden {
                    for c in 0..inter {
                        let mut acc = 0f32;
                        for k in 0..subspace {
                            acc += u_common[row * subspace + k] * r_e[k * inter + c];
                        }
                        d[row * inter + c] = acc;
                    }
                }
                d
            };
            (
                lowrank(&mut rng, &ga_common, &gb_common),
                lowrank(&mut rng, &ua_common, &ub_common),
                down,
            )
        } else {
            (
                rand_mat(&mut rng, inter, hidden, 0.8),
                rand_mat(&mut rng, inter, hidden, 0.8),
                rand_mat(&mut rng, hidden, inter, 0.9),
            )
        };
        experts.push(ExpertWeights {
            hidden,
            inter,
            gate,
            up,
            down,
            full_bytes: ((2 * inter * hidden + hidden * inter) * size_of::<f32>()) as u64,
        });
    }
    let router_scale = if structured { 0.08 } else { 0.3 };
    let router: Vec<f32> = (0..e_n * hidden)
        .map(|_| rng.normal() * router_scale)
        .collect();
    (experts, router)
}

/// Synthetic activations, deterministically seeded. Structured draws
/// cluster around three base directions (domains the experts can be
/// differentially novel in); unstructured are pure noise.
pub fn synthetic_activations(
    seed: u64,
    n: usize,
    hidden: usize,
    structured: bool,
) -> Vec<Vec<f32>> {
    let mut rng = Rng::new(seed ^ 0xAC71_0AC7);
    let bases: Vec<Vec<f32>> = (0..3)
        .map(|_| (0..hidden).map(|_| rng.normal()).collect())
        .collect();
    (0..n)
        .map(|k| {
            if structured {
                let base = &bases[k % 3];
                base.iter()
                    .map(|&b| 1.5 * b + rng.normal() * 0.35)
                    .collect()
            } else {
                (0..hidden).map(|_| rng.normal() * 0.5).collect()
            }
        })
        .collect()
}

/// Dequantize one `[o, i]` quantized (or f32) tensor, row by row — the
/// `skipbound::frobenius` access pattern, except the rows are kept.
fn dequant_matrix(st: &SafeTensors, name: &str, o: usize, i: usize) -> Result<Vec<f32>, Error> {
    let info = QtInfo::detect(st, name, o as i64, i as i64);
    let Some(row_bytes) = QtView::row_bytes(info.fmt, i) else {
        let mut dense = vec![0f32; o * i];
        st.read_f32(name, &mut dense)?;
        return Ok(dense);
    };
    let mut q = vec![0u8; o * row_bytes];
    st.read_raw(name, &mut q)?;
    let mut scale = vec![0f32; info.scale_count.max(0) as usize];
    st.read_f32(&format!("{name}.qs"), &mut scale)?;
    let view = QtView {
        fmt: info.fmt,
        o,
        i,
        gs: info.gs as usize,
        q: &q,
        scale: &scale,
    };
    let mut out = vec![0f32; o * i];
    let mut row = vec![0f32; i];
    for r in 0..o {
        view.dequant_row_into(r, &mut row);
        out[r * i..(r + 1) * i].copy_from_slice(&row);
    }
    Ok(out)
}

fn tensor_bytes(st: &SafeTensors, name: &str) -> u64 {
    let main = st.uncompressed_nbytes(name).unwrap_or(0).max(0) as u64;
    let scales = st
        .uncompressed_nbytes(&format!("{name}.qs"))
        .unwrap_or(0)
        .max(0) as u64;
    main + scales
}

/// Load one sparse layer's experts (dequantized) plus its router from a
/// container: the first sparse layer, `model.layers.{first_dense}.*` —
/// the same single-layer slice `skipbound` measures over. A layer with
/// any incomplete expert is refused rather than compacted (see below).
/// `full_bytes` is the
/// on-disk packed size (payload + scales), the bytes a runtime skip
/// would actually avoid reading.
pub fn load_experts(
    indir: &std::path::Path,
) -> Result<(usize, Vec<ExpertWeights>, Vec<f32>), Error> {
    let cfg = Cfg::load(indir)?;
    let st = SafeTensors::open(indir)?;
    let layer = cfg.first_dense as usize;
    let (hidden, inter, e_n) = (
        cfg.hidden as usize,
        cfg.moe_inter as usize,
        cfg.n_experts as usize,
    );
    let have = |name: &str| st.tensors().iter().any(|t| t.name == name);
    let mut experts = Vec::new();
    for e in 0..e_n {
        let p = |s: &str| format!("model.layers.{layer}.mlp.experts.{e}.{s}");
        let (g, u, d) = (
            p("gate_proj.weight"),
            p("up_proj.weight"),
            p("down_proj.weight"),
        );
        if !(have(&g) && have(&u) && have(&d)) {
            continue;
        }
        let full_bytes = tensor_bytes(&st, &g) + tensor_bytes(&st, &u) + tensor_bytes(&st, &d);
        experts.push(ExpertWeights {
            hidden,
            inter,
            gate: dequant_matrix(&st, &g, inter, hidden)?,
            up: dequant_matrix(&st, &u, inter, hidden)?,
            down: dequant_matrix(&st, &d, hidden, inter)?,
            full_bytes,
        });
    }
    if experts.len() < 2 {
        return Err(Error::Format(format!(
            "{}: fewer than 2 routed experts found in layer {layer}",
            indir.display()
        )));
    }
    let router_name = format!("model.layers.{layer}.mlp.gate.weight");
    if !have(&router_name) {
        return Err(Error::Format(format!(
            "{}: router tensor '{router_name}' missing",
            indir.display()
        )));
    }
    let mut router = vec![0f32; e_n * hidden];
    st.read_f32(&router_name, &mut router)?;
    // evaluate() indexes router rows and experts by the same position,
    // so a layer with any incomplete expert cannot be aligned by
    // compaction — refuse it instead of misaligning every later row:
    if experts.len() != e_n {
        return Err(Error::Format(format!(
            "{}: layer {layer} has {} of {e_n} complete experts; \
             refusing to misalign router rows",
            indir.display(),
            experts.len()
        )));
    }
    Ok((layer, experts, router))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sketch_all(weights: &[ExpertWeights], rank: usize, seed: u64) -> Vec<Sketch> {
        weights
            .iter()
            .enumerate()
            .map(|(e, w)| build_sketch(w, rank, seed ^ (e as u64).wrapping_mul(0x100_0000_01B3)))
            .collect()
    }

    #[test]
    fn low_rank_factors_reconstruct_at_full_rank() {
        // The range finder must be a faithful factorization before any
        // novelty number built on it means anything: at full rank the
        // sketched matvec tracks the exact one.
        let mut rng = Rng::new(42);
        let (o, i) = (10usize, 6usize);
        let w: Vec<f32> = (0..o * i).map(|_| rng.normal()).collect();
        let x: Vec<f32> = (0..i).map(|_| rng.normal()).collect();
        let f = low_rank_factors(&w, o, i, i, 7);
        let exact = matvec(&w, o, i, &x);
        let approx = f.apply(&x);
        for (a, b) in exact.iter().zip(&approx) {
            assert!(
                (a - b).abs() < 1e-3 * (1.0 + a.abs()),
                "exact {a} approx {b}"
            );
        }
    }

    #[test]
    fn sketch_byte_accounting_is_the_factor_sizes_it_stores() {
        // Rank-2 factors of the tiny shapes: each projection charges
        // ((o+i)·r + r) floats. gate/up are [8,16], down is [16,8] —
        // all (24·2+2) = 50 floats = 200 bytes; three of them, 600.
        let w = ExpertWeights {
            hidden: 16,
            inter: 8,
            gate: vec![0.01; 8 * 16],
            up: vec![0.01; 8 * 16],
            down: vec![0.01; 16 * 8],
            full_bytes: 0,
        };
        let mut rng = Rng::new(3);
        // Constant matrices are rank-1; use noise so both ranks survive.
        let w = ExpertWeights {
            gate: (0..8 * 16).map(|_| rng.normal()).collect(),
            up: (0..8 * 16).map(|_| rng.normal()).collect(),
            down: (0..16 * 8).map(|_| rng.normal()).collect(),
            ..w
        };
        let s = build_sketch(&w, 2, 11);
        assert_eq!(s.gate.bytes(), 200);
        assert_eq!(s.up.bytes(), 200);
        assert_eq!(s.down.bytes(), 200);
        assert_eq!(s.bytes(), 600);
        assert_eq!(s.gate.rank(), 2);
        assert_eq!(w.f32_bytes(), ((2 * 8 * 16 + 16 * 8) * 4) as u64);
    }

    #[test]
    fn structured_synthetic_surrogate_beats_the_gate() -> Result<(), Error> {
        // The headline claim, on structured redundancy: shared down-
        // projection structure makes novelty a property of the remainder
        // after projecting out the selected span — invisible to the gate
        // weight, visible to a sketch that carries the output geometry.
        let (weights, router) = synthetic_experts(0x5EED, 8, 32, 16, true);
        let sketches = sketch_all(&weights, 8, 0x5EED);
        let acts = synthetic_activations(0xAC7, 48, 32, true);
        let rep = evaluate(&weights, &sketches, &router, &acts, 3)?;
        // Measured on this fixture (SYNTHETIC, seed 0x5EED): 240 pairs,
        // within-set Spearman surrogate 1.000 vs gate 0.158, FNR 0.0 at
        // every threshold, resident 37,632 B vs 116,736 B skipped at 5%
        // (net +79,104 B over the 48 activations). The sketch is exact
        // here because the fixture is rank-8 by construction — the
        // unstructured twin below is the control for that.
        assert!(rep.pairs > 0, "the fixture must score candidates");
        assert!(
            rep.spearman_surrogate > rep.spearman_gate + 0.05,
            "surrogate {:.3} must beat gate {:.3}",
            rep.spearman_surrogate,
            rep.spearman_gate
        );
        assert!(
            rep.spearman_surrogate > 0.5,
            "ranking must be real: {:.3}",
            rep.spearman_surrogate
        );
        // The false-negative leg as the verdict applies it: the
        // surrogate must not drop material experts at the vacuity-guard
        // rates (≥50% absolute, or ≥ the gate's at a comparable share
        // when the gate actually skips).
        let p = PRIMARY_THRESHOLD;
        let (fs, fg) = (rep.fnr_surrogate[p], rep.fnr_gate[p]);
        let (sk_s, sk_g) = (rep.skip_frac_surrogate[p], rep.skip_frac_gate[p]);
        assert!(
            fs < 0.5 && !(sk_g > 0.0 && fs >= fg && sk_s >= sk_g),
            "FNR leg must pass: fs={fs} fg={fg} sk_s={sk_s} sk_g={sk_g}"
        );
        assert!(
            rep.net_bytes(PRIMARY_THRESHOLD) > 0,
            "bytes must net positive: {:?}",
            rep.bytes_skipped
        );
        assert!(
            rep.verdict().contains("worth pursuing"),
            "{}",
            rep.verdict()
        );
        Ok(())
    }

    #[test]
    fn unstructured_control_is_refused() -> Result<(), Error> {
        // The control twin: experts sharing no structure, sketched at
        // the same rank. The harness must not endorse a surrogate here —
        // if it did, the structured win above would be measuring the
        // fixture, not the sketch. Which leg fires is data-dependent;
        // the refusal itself is the pin.
        let (weights, router) = synthetic_experts(0x5EED, 8, 32, 16, false);
        let sketches = sketch_all(&weights, 8, 0x5EED);
        let acts = synthetic_activations(0xAC7, 48, 32, false);
        let rep = evaluate(&weights, &sketches, &router, &acts, 3)?;
        // Measured (SYNTHETIC): the sketch still out-ranks the gate
        // (0.715 vs 0.546) but predicts zero skips at the 5% threshold —
        // unstructured outputs are near-orthogonal to a 3-expert span,
        // so no relative novelty is small — and the bytes leg refuses.
        assert!(rep.pairs > 0);
        assert!(
            rep.verdict().contains("REFUSED"),
            "unstructured experts must not be endorsed: {}",
            rep.verdict()
        );
        assert!(
            !rep.verdict().contains("worth pursuing"),
            "{}",
            rep.verdict()
        );
        Ok(())
    }

    #[test]
    fn the_gate_baseline_comparison_fires_on_all_three_failure_modes() -> Result<(), Error> {
        // Correlation failure: the surrogate does not beat the gate.
        let flat = Report {
            pairs: 1000,
            spearman_surrogate: 0.10,
            spearman_gate: 0.42,
            fnr_surrogate: vec![0.0, 0.0, 0.0],
            fnr_gate: vec![0.0, 0.0, 0.0],
            skip_frac_surrogate: vec![0.0, 0.0, 0.0],
            skip_frac_gate: vec![0.0, 0.0, 0.0],
            resident_bytes: 1_000,
            bytes_skipped: vec![10_000_000; 3],
        };
        let v = flat.verdict();
        assert!(v.contains("does not beat the gate"), "{v}");
        assert!(v.contains("REFUSED"), "{v}");
        assert!(!v.contains("worth pursuing"), "{v}");

        // False-negative failure: ranks better, but drops material
        // experts at least as often as the free gate rule.
        let fnr_fail = Report {
            spearman_surrogate: 0.9,
            spearman_gate: 0.1,
            fnr_surrogate: vec![0.0, 0.40, 0.0],
            fnr_gate: vec![0.0, 0.10, 0.0],
            skip_frac_surrogate: vec![0.0, 0.40, 0.0],
            skip_frac_gate: vec![0.0, 0.30, 0.0],
            ..flat.clone()
        };
        let v = fnr_fail.verdict();
        assert!(v.contains("false-negative rate"), "{v}");
        assert!(v.contains("REFUSED"), "{v}");

        // Byte failure: ranks better and errs less, but the resident
        // sketches cost more than the skips save.
        let bytes_fail = Report {
            spearman_surrogate: 0.9,
            spearman_gate: 0.1,
            fnr_surrogate: vec![0.0, 0.05, 0.0],
            fnr_gate: vec![0.0, 0.20, 0.0],
            resident_bytes: 50_000_000,
            bytes_skipped: vec![1_000; 3],
            ..flat.clone()
        };
        let v = bytes_fail.verdict();
        assert!(v.contains("resident sketches cost more bytes"), "{v}");
        assert!(v.contains("REFUSED"), "{v}");
        Ok(())
    }

    #[test]
    fn evaluate_is_deterministic_for_a_fixed_seed() -> Result<(), Error> {
        let (weights, router) = synthetic_experts(99, 6, 16, 8, true);
        let sketches = sketch_all(&weights, 3, 99);
        let acts = synthetic_activations(7, 16, 16, true);
        let a = evaluate(&weights, &sketches, &router, &acts, 2)?;
        let b = evaluate(&weights, &sketches, &router, &acts, 2)?;
        assert_eq!(
            a.spearman_surrogate.to_bits(),
            b.spearman_surrogate.to_bits()
        );
        assert_eq!(a.resident_bytes, b.resident_bytes);
        assert_eq!(a.bytes_skipped, b.bytes_skipped);
        // Resident charge is exactly the sum of the stored factors.
        let expect: u64 = sketches.iter().map(Sketch::bytes).sum();
        assert_eq!(a.resident_bytes, expect);
        Ok(())
    }

    #[test]
    fn a_container_layer_evaluates_end_to_end() -> Result<(), Error> {
        // The binary's container path on the synthetic tiny model: one
        // sparse layer dequantized, sketched, and scored on synthetic
        // activations (labelled as such in the report).
        let dir = std::env::temp_dir().join(format!("peregrine_surr_{}", std::process::id()));
        if let Err(e) = std::fs::remove_dir_all(&dir) {
            assert_eq!(e.kind(), std::io::ErrorKind::NotFound, "stale fixture: {e}");
        }
        peregrine_model::testkit::build_tiny_model(&dir)?;
        let (layer, weights, router) = load_experts(&dir)?;
        assert_eq!(
            weights.len(),
            4,
            "tiny model has 4 experts in layer {layer}"
        );
        let sketches = sketch_all(&weights, 4, 1234);
        let acts = synthetic_activations(5, 16, weights[0].hidden, true);
        let rep = evaluate(&weights, &sketches, &router, &acts, 1)?;
        assert!(
            rep.pairs > 0,
            "container experts must score: {:?}",
            rep.verdict()
        );
        assert!(rep.resident_bytes > 0);
        assert!(rep.verdict().contains("VERDICT"), "{}", rep.verdict());
        std::fs::remove_dir_all(&dir)?;
        Ok(())
    }
}
