//! `peregrine-import-step5` — import a StepFun Step5 Preview HF checkpoint
//! (FP8 main repo or BF16) into the peregrine int4 container format.
//! The tensor mapping and its rationale live in
//! [`peregrine_tools::step5_import`]; this binary is the CLI shell.

// The same panic-lint ratchet every binary target in this crate carries.
#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use peregrine_tools::step5_import::{convert_step5_shard, finalize_step5, import_step5};
use std::path::Path;

fn usage() -> u8 {
    eprintln!(
        "usage: peregrine-import-step5 <hf-checkpoint-dir> <outdir>\n\
         \n\
         Full import: convert every language shard (vision/MTP skipped),\n\
         write the peregrine config.json, copy tokenizer sidecars.\n\
         \n\
         usage: peregrine-import-step5 --shard <name> <hf-dir> <outdir>\n\
         \n\
         Shard mode (pipeline): convert ONE already-downloaded HF shard to\n\
         <outdir>/<name>; the caller downloads shard-by-shard\n\
         (scripts/download-step5-convert.sh) so peak disk stays bounded.\n\
         \n\
         usage: peregrine-import-step5 --config-only <hf-dir> <outdir>\n\
         \n\
         Finalize mode: converted config.json + tokenizer sidecars, and a\n\
         completeness check that every language shard was converted.\n\
         \n\
         Experts dequantize from FP8 block scales (or BF16) and requantize\n\
         to per-row int4; attention q/g pack per the loader contract;\n\
         unknown tensors fail the import by name."
    );
    2
}

fn main() -> std::process::ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut shard: Option<String> = None;
    let mut config_only = false;
    let mut positional: Vec<&str> = Vec::new();
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--config-only" => config_only = true,
            "--shard" => {
                i += 1;
                match args.get(i) {
                    Some(v) => shard = Some(v.clone()),
                    None => return usage().into(),
                }
            }
            "-h" | "--help" => return usage().into(),
            other => {
                if other.starts_with("--") {
                    eprintln!("peregrine-import-step5: unknown flag {other}");
                    return usage().into();
                }
                positional.push(other);
            }
        }
        i += 1;
    }
    if positional.len() != 2 {
        return usage().into();
    }
    let (indir, outdir) = (Path::new(positional[0]), Path::new(positional[1]));
    let run = match &shard {
        Some(name) => convert_step5_shard(indir, name, outdir),
        None if config_only => finalize_step5(indir, outdir),
        None => import_step5(indir, outdir),
    };
    match run {
        Ok(rep) => {
            println!(
                "import-step5: {} tensors in, {} out, {} shard(s), {:.2} GiB out, {} skipped by design{}",
                rep.tensors_in,
                rep.tensors_out,
                rep.shards,
                rep.bytes_out as f64 / 1e9,
                rep.skipped.len(),
                if rep.sidecars.is_empty() {
                    String::new()
                } else {
                    format!("; sidecars: {}", rep.sidecars.join(", "))
                }
            );
            0.into()
        }
        Err(e) => {
            eprintln!("peregrine-import-step5: {e}");
            1.into()
        }
    }
}
