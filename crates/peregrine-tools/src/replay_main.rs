//! `peregrine-replay`: offline replay instruments over a weighted routing
//! trace — HOBBIT-style graded-fetch threshold curves and warm-cache
//! policy simulation (LRU / LFU / sweep / ghost-segmented). See
//! [`peregrine_tools::graded`] for what the numbers are and, just as
//! importantly, what they are not (upper bounds; quality is never
//! measured here).
//!
//! Usage: `peregrine-replay <trace.json> [--slots N]` for a real
//! `dump-routes --weights` trace, or `--synthetic [positions]` for a
//! deterministic synthetic trace when no checkpoint trace exists yet.
//! CPU-only, no model required.

#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use peregrine_core::Error;
use peregrine_tools::graded::{format_report, read_weighted_trace, synthetic_frames};
use std::path::PathBuf;

fn main() {
    if let Err(e) = run() {
        eprintln!("peregrine-replay: {e}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), Error> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut slots: usize = 227;
    let mut synthetic: Option<usize> = None;
    let mut trace: Option<PathBuf> = None;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--slots" => {
                i += 1;
                let v = args
                    .get(i)
                    .ok_or_else(|| Error::Format("--slots needs a value".to_string()))?;
                slots = v
                    .parse()
                    .map_err(|e| Error::Format(format!("--slots {v:?} is not a number: {e}")))?;
            }
            "--synthetic" => {
                // Optional position count follows; a following flag or the
                // end of args leaves the default.
                let n = args
                    .get(i + 1)
                    .and_then(|v| v.parse::<usize>().ok())
                    .unwrap_or(256);
                if args.get(i + 1).is_some_and(|v| v.parse::<usize>().is_ok()) {
                    i += 1;
                }
                synthetic = Some(n);
            }
            "-h" | "--help" | "help" => {
                println!(
                    "usage: peregrine-replay <trace.json> [--slots N]\n\
                     \x20      peregrine-replay --synthetic [positions] [--slots N]"
                );
                return Ok(());
            }
            other => {
                if trace.is_some() || synthetic.is_some() {
                    return Err(Error::Format(format!(
                        "unexpected argument {other:?} (one trace or --synthetic)"
                    )));
                }
                trace = Some(PathBuf::from(other));
            }
        }
        i += 1;
    }
    let frames = if let Some(n) = synthetic {
        synthetic_frames(n, 8, 256, 8, 42)
    } else if let Some(path) = &trace {
        let (_n_experts, frames) = read_weighted_trace(path)?;
        frames
    } else {
        return Err(Error::Format(
            "usage: peregrine-replay <trace.json> [--slots N] | --synthetic [positions]"
                .to_string(),
        ));
    };
    if frames.is_empty() {
        return Err(Error::Format("empty trace".to_string()));
    }
    print!("{}", format_report(&frames, slots));
    Ok(())
}
