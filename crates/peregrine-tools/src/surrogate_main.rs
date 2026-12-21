//! `peregrine-surrogate` — does a tiny resident per-expert sketch predict
//! projected output novelty `|(I − P_S)·g_i·E_i(x)|` well enough to beat
//! the gate weight alone, once its own resident bytes are charged?
//!
//! Offline harness only: it measures the surrogate against exact novelty
//! on synthetic experts/activations (`--synthetic`, the default shape) or
//! on one dequantized container layer with synthetic activations. It
//! writes a report and a verdict; it does **not** touch the read path,
//! because whether that is worth doing is exactly what this measures.

// The last first-party crate to adopt the panic-lint denials the other nine
// already carry. It qualified all along — zero unwrap/expect/panic in this
// crate's sources — so this is a ratchet, not a cleanup. Each binary target
// is its own crate root, so the attribute has to be repeated per target.
#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::path::PathBuf;

use peregrine_core::Error;
use peregrine_tools::surrogate::{
    build_sketch, evaluate, load_experts, synthetic_activations, synthetic_experts, Report,
    THRESHOLDS,
};

const USAGE: &str = "\
peregrine-surrogate <model-dir> [--rank R] [--samples N] [--selected K] [--seed S] [--out <report.json>]
peregrine-surrogate --synthetic [--experts E] [--hidden H] [--inter I] [--rank R] ...

Offline harness for a resident per-expert novelty surrogate. Builds a
low-rank sketch of every expert from its weights, predicts projected
output novelty |(I-P_S) g E(x)| from the sketches alone, and scores the
prediction against exact novelty — always beside the gate-only baseline,
which is the bar (peregrine-skipbound found its bound added 0.12 points
over the gate weight alone).

  --synthetic       synthetic structured experts (default sizes below);
                    no model directory needed or read
  --experts N       synthetic expert count (default 8)
  --hidden H        synthetic hidden width (default 32)
  --inter I         synthetic intermediate width (default 16)
  --rank R          sketch rank per projection (default 4)
  --samples N       activations to score (default 48)
  --selected K      top-K experts by gate form the committed span S;
                    the rest are candidates (default 2)
  --seed S          deterministic seed, decimal or 0x… (default 24301)
  --out <path>      also write the report as JSON

Container mode measures the first sparse layer's dequantized experts on
SYNTHETIC activations (no captured hidden states are consumed), and
charges full expert bytes at their on-disk packed size.

THE SKETCH

  E_hat(x) = W_down_hat silu(W_gate_hat x) . W_up_hat x,  W_hat = U diag(s) Vt

  predicted novelty = |g_i (I - P_S_hat) E_hat_i(x)|,  S built from sketched outputs

It does not model the Glm5Next SwiGLU clamp. Read the verdict before
writing any read-path code: a refusal is a successful run.
";

struct Args {
    indir: Option<PathBuf>,
    synthetic: bool,
    experts: usize,
    hidden: usize,
    inter: usize,
    rank: usize,
    samples: usize,
    selected: usize,
    seed: u64,
    out: Option<PathBuf>,
}

fn parse_usize(flag: &str, v: &str) -> Result<usize, Error> {
    v.trim()
        .parse::<usize>()
        .map_err(|e| Error::Format(format!("{flag}: bad count '{v}': {e}")))
}

fn parse_u64(flag: &str, v: &str) -> Result<u64, Error> {
    let t = v.trim();
    let parsed = if let Some(hex) = t.strip_prefix("0x").or_else(|| t.strip_prefix("0X")) {
        u64::from_str_radix(hex, 16)
    } else {
        t.parse::<u64>()
    };
    parsed.map_err(|e| Error::Format(format!("{flag}: bad seed '{v}': {e}")))
}

fn parse(argv: &[String]) -> Result<Args, Error> {
    let mut positional: Vec<PathBuf> = Vec::new();
    let mut a = Args {
        indir: None,
        synthetic: false,
        experts: 8,
        hidden: 32,
        inter: 16,
        rank: 4,
        samples: 48,
        selected: 2,
        seed: 24_301,
        out: None,
    };
    let mut it = argv.iter();
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--synthetic" => a.synthetic = true,
            "--experts" => {
                a.experts = parse_usize(
                    "--experts",
                    it.next()
                        .ok_or_else(|| Error::Format("--experts needs a value".into()))?,
                )?
            }
            "--hidden" => {
                a.hidden = parse_usize(
                    "--hidden",
                    it.next()
                        .ok_or_else(|| Error::Format("--hidden needs a value".into()))?,
                )?
            }
            "--inter" => {
                a.inter = parse_usize(
                    "--inter",
                    it.next()
                        .ok_or_else(|| Error::Format("--inter needs a value".into()))?,
                )?
            }
            "--rank" => {
                a.rank = parse_usize(
                    "--rank",
                    it.next()
                        .ok_or_else(|| Error::Format("--rank needs a value".into()))?,
                )?
            }
            "--samples" => {
                a.samples = parse_usize(
                    "--samples",
                    it.next()
                        .ok_or_else(|| Error::Format("--samples needs a value".into()))?,
                )?
            }
            "--selected" => {
                a.selected = parse_usize(
                    "--selected",
                    it.next()
                        .ok_or_else(|| Error::Format("--selected needs a value".into()))?,
                )?
            }
            "--seed" => {
                a.seed = parse_u64(
                    "--seed",
                    it.next()
                        .ok_or_else(|| Error::Format("--seed needs a value".into()))?,
                )?
            }
            "--out" => a.out = it.next().map(PathBuf::from),
            "-h" | "--help" => {
                print!("{USAGE}");
                std::process::exit(0);
            }
            s if s.starts_with("--") => {
                return Err(Error::Format(format!("unknown flag {s}\n\n{USAGE}")))
            }
            s => positional.push(PathBuf::from(s)),
        }
    }
    if a.synthetic && !positional.is_empty() {
        return Err(Error::Format(format!(
            "--synthetic takes no model directory (got '{}')\n\n{USAGE}",
            positional[0].display()
        )));
    }
    a.indir = positional.into_iter().next();
    if !a.synthetic && a.indir.is_none() {
        return Err(Error::Format(format!(
            "a model directory is required (or pass --synthetic)\n\n{USAGE}"
        )));
    }
    Ok(a)
}

fn sketches_for(
    weights: &[peregrine_tools::surrogate::ExpertWeights],
    rank: usize,
    seed: u64,
) -> Vec<peregrine_tools::surrogate::Sketch> {
    weights
        .iter()
        .enumerate()
        .map(|(e, w)| build_sketch(w, rank, seed ^ (e as u64).wrapping_mul(0x100_0000_01B3)))
        .collect()
}

fn report_json(rep: &Report, mode: &str, rank: usize, selected: usize) -> serde_json::Value {
    let rows: Vec<serde_json::Value> = THRESHOLDS
        .iter()
        .enumerate()
        .map(|(k, t)| {
            serde_json::json!({
                "threshold": t,
                "fnr_surrogate": rep.fnr_surrogate.get(k).copied().unwrap_or(0.0),
                "fnr_gate": rep.fnr_gate.get(k).copied().unwrap_or(0.0),
                "skip_frac_surrogate": rep.skip_frac_surrogate.get(k).copied().unwrap_or(0.0),
                "bytes_skipped": rep.bytes_skipped.get(k).copied().unwrap_or(0),
                "net_bytes": rep.net_bytes(k),
            })
        })
        .collect();
    serde_json::json!({
        "version": 1,
        "mode": mode,
        "rank": rank,
        "selected": selected,
        "pairs": rep.pairs,
        "spearman_surrogate": rep.spearman_surrogate,
        "spearman_gate": rep.spearman_gate,
        "resident_bytes": rep.resident_bytes,
        "thresholds": rows,
        "caveats": [
            "activations are synthetic (deterministic LCG), not captured hidden states",
            "the Glm5Next SwiGLU clamp is not modelled by the sketch",
            "offline harness: nothing here is wired into the read path",
        ],
    })
}

fn run() -> Result<(), Error> {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    if argv.is_empty() {
        print!("{USAGE}");
        return Ok(());
    }
    let args = parse(&argv)?;

    let (label, weights, router) = if args.synthetic {
        let (w, r) = synthetic_experts(args.seed, args.experts, args.hidden, args.inter, true);
        ("SYNTHETIC structured experts".to_string(), w, r)
    } else {
        let indir = args
            .indir
            .clone()
            .ok_or_else(|| Error::Format("a model directory is required".into()))?;
        let (layer, w, r) = load_experts(&indir)?;
        (
            format!("container layer {layer} (dequantized, synthetic activations)"),
            w,
            r,
        )
    };
    let hidden = weights.first().map(|w| w.hidden).unwrap_or(0);
    let sketches = sketches_for(&weights, args.rank, args.seed);
    let acts = synthetic_activations(args.seed ^ 0xAC7, args.samples, hidden, true);
    let rep = evaluate(&weights, &sketches, &router, &acts, args.selected)?;
    println!("peregrine-surrogate: {label}");
    println!("{}", rep.verdict());
    if let Some(out) = &args.out {
        let bytes = serde_json::to_vec_pretty(&report_json(&rep, &label, args.rank, args.selected))
            .map_err(|e| Error::Format(format!("serialize report: {e}")))?;
        peregrine_core::durable::write_atomic(out, &bytes)?;
        eprintln!("peregrine-surrogate: wrote {}", out.display());
    }
    Ok(())
}

fn main() {
    if let Err(e) = run() {
        eprintln!("peregrine-surrogate: {e}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn argv(s: &[&str]) -> Vec<String> {
        s.iter().map(|x| x.to_string()).collect()
    }

    #[test]
    fn a_model_directory_or_synthetic_is_required() {
        let err = match parse(&argv(&["--rank", "2"])) {
            Err(e) => e.to_string(),
            Ok(_) => String::new(),
        };
        assert!(err.contains("a model directory is required"), "got: {err}");
    }

    #[test]
    fn synthetic_needs_no_model_dir_and_refuses_one() -> Result<(), Error> {
        let a = parse(&argv(&["--synthetic", "--rank", "2"]))?;
        assert!(a.synthetic);
        assert!(a.indir.is_none());
        let err = match parse(&argv(&["--synthetic", "/m"])) {
            Err(e) => e.to_string(),
            Ok(_) => String::new(),
        };
        assert!(err.contains("takes no model directory"), "got: {err}");
        Ok(())
    }

    #[test]
    fn a_typod_flag_is_reported_rather_than_taken_as_the_model_path() {
        let err = match parse(&argv(&["/m", "--rnk", "2"])) {
            Err(e) => e.to_string(),
            Ok(_) => String::new(),
        };
        assert!(err.contains("unknown flag --rnk"), "got: {err}");
    }

    #[test]
    fn bad_numeric_flags_are_refused_not_defaulted() {
        let err = match parse(&argv(&["--synthetic", "--rank", "two"])) {
            Err(e) => e.to_string(),
            Ok(_) => String::new(),
        };
        assert!(err.contains("--rank"), "got: {err}");
        let err = match parse(&argv(&["--synthetic", "--rank"])) {
            Err(e) => e.to_string(),
            Ok(_) => String::new(),
        };
        assert!(err.contains("needs a value"), "got: {err}");
    }
}
