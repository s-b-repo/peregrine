//! Build-script helper: capture source provenance as `cargo:rustc-env`
//! variables for `peregrine_core::build_info!()`.
//!
//! Included by binary crates' `build.rs` with
//! `#[path = "../peregrine-core/build_support/provenance.rs"] mod provenance;`
//! and therefore limited to `std` plus the self-contained SHA-256 module.
//!
//! Never fails the build: no git, no repository, a shallow export or an
//! unreadable file all degrade to `unknown`. Hermetic builds without `.git`
//! may pin the values with `PEREGRINE_BUILD_GIT_REV` and
//! `PEREGRINE_BUILD_GIT_DIRTY` in the environment.

#[path = "../src/sha256.rs"]
#[allow(dead_code)]
mod sha256;

use std::path::{Path, PathBuf};
use std::process::Command;

/// Source paths (relative to the repository root) whose state the digest
/// covers: everything that can change what the binary computes.
const SOURCE_PATHS: [&str; 4] = ["crates", "cuda", "Cargo.toml", "Cargo.lock"];

fn git(root: &Path, args: &[&str]) -> Option<Vec<u8>> {
    // `--no-optional-locks`: never refresh-and-rewrite the index as a side
    // effect, which would both race a concurrent git command and touch files
    // this script watches.
    let out = Command::new("git")
        .arg("--no-optional-locks")
        .arg("-C")
        .arg(root)
        .args(args)
        .output()
        .ok()?;
    if out.status.success() {
        Some(out.stdout)
    } else {
        None
    }
}

fn trimmed(bytes: Vec<u8>) -> String {
    String::from_utf8_lossy(&bytes).trim().to_string()
}

fn set(key: &str, value: &str) {
    // Newlines would end the directive; keep the value on one line.
    let clean: String = value
        .chars()
        .map(|c| if c == '\n' || c == '\r' { ' ' } else { c })
        .collect();
    println!("cargo:rustc-env={key}={clean}");
}

/// Emit every `PEREGRINE_BUILD_*` variable and the rerun triggers.
pub fn emit() {
    let manifest_dir =
        PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap_or_else(|_| ".".into()));
    println!("cargo:rerun-if-env-changed=PEREGRINE_BUILD_GIT_REV");
    println!("cargo:rerun-if-env-changed=PEREGRINE_BUILD_GIT_DIRTY");

    let root = git(&manifest_dir, &["rev-parse", "--show-toplevel"])
        .map(trimmed)
        .map(PathBuf::from);

    let mut rev = std::env::var("PEREGRINE_BUILD_GIT_REV")
        .ok()
        .filter(|s| !s.trim().is_empty());
    let mut dirty = std::env::var("PEREGRINE_BUILD_GIT_DIRTY")
        .ok()
        .filter(|s| !s.trim().is_empty());
    let mut diff_sha = String::from("unknown");
    let mut untracked_n = String::from("unknown");
    let mut untracked_sha = String::from("unknown");

    if let Some(root) = &root {
        // Re-run when HEAD moves (checkout, or a commit to the current branch)
        // or any source file changes. The index is deliberately not watched:
        // the digest compares the work tree with HEAD, so staging changes
        // nothing it reports.
        let git_dir = git(root, &["rev-parse", "--absolute-git-dir"])
            .map(trimmed)
            .map(PathBuf::from);
        let common = git(root, &["rev-parse", "--git-common-dir"])
            .map(trimmed)
            .map(PathBuf::from)
            .map(|p| if p.is_absolute() { p } else { root.join(p) });
        let mut git_watch = Vec::new();
        if let Some(d) = &git_dir {
            git_watch.push(d.join("HEAD"));
        }
        if let Some(c) = &common {
            git_watch.push(c.join("packed-refs"));
            if let Some(head_ref) = git(root, &["symbolic-ref", "-q", "HEAD"]).map(trimmed) {
                if !head_ref.is_empty() {
                    git_watch.push(c.join(head_ref));
                }
            }
        }
        for path in git_watch {
            if path.exists() {
                println!("cargo:rerun-if-changed={}", path.display());
            }
        }
        for p in SOURCE_PATHS {
            let path = root.join(p);
            if path.exists() {
                println!("cargo:rerun-if-changed={}", path.display());
            }
        }
        if rev.is_none() {
            rev = git(root, &["rev-parse", "HEAD"])
                .map(trimmed)
                .filter(|s| !s.is_empty());
        }
        let mut diff_args = vec!["diff", "--binary", "HEAD", "--"];
        diff_args.extend(SOURCE_PATHS);
        let diff = git(root, &diff_args);
        let mut ls_args = vec!["ls-files", "--others", "--exclude-standard", "-z", "--"];
        ls_args.extend(SOURCE_PATHS);
        let untracked = git(root, &ls_args);
        if let (Some(diff), Some(untracked)) = (diff, untracked) {
            diff_sha = sha256::sha256_hex(&diff);
            let mut files: Vec<String> = untracked
                .split(|&b| b == 0)
                .filter(|s| !s.is_empty())
                .map(|s| String::from_utf8_lossy(s).into_owned())
                .collect();
            files.sort();
            let mut h = sha256::Sha256::new();
            for f in &files {
                let bytes = std::fs::read(root.join(f)).unwrap_or_default();
                h.update(f.as_bytes());
                h.update(&[0]);
                h.update(bytes.len().to_string().as_bytes());
                h.update(&[0]);
                h.update(&bytes);
            }
            untracked_n = files.len().to_string();
            untracked_sha = h.finalize_hex();
            if dirty.is_none() {
                dirty = Some(
                    if diff.is_empty() && files.is_empty() {
                        "false"
                    } else {
                        "true"
                    }
                    .to_string(),
                );
            }
        }
    }

    let lock_sha = root
        .as_ref()
        .map(|r| r.join("Cargo.lock"))
        .or_else(|| Some(manifest_dir.join("../../Cargo.lock")))
        .and_then(|p| std::fs::read(p).ok())
        .map(|b| sha256::sha256_hex(&b))
        .unwrap_or_else(|| "unknown".into());

    let rustc_bin = std::env::var("RUSTC").unwrap_or_else(|_| "rustc".into());
    let rustc = Command::new(rustc_bin)
        .arg("-V")
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| trimmed(o.stdout))
        .unwrap_or_else(|| "unknown".into());

    let mut features: Vec<String> = std::env::vars()
        .filter_map(|(k, _)| {
            k.strip_prefix("CARGO_FEATURE_")
                .map(|f| f.to_ascii_lowercase())
        })
        .collect();
    features.sort();

    set(
        "PEREGRINE_BUILD_GIT_REV",
        rev.as_deref().unwrap_or("unknown"),
    );
    set(
        "PEREGRINE_BUILD_GIT_DIRTY",
        dirty.as_deref().unwrap_or("unknown"),
    );
    set("PEREGRINE_BUILD_DIFF_SHA256", &diff_sha);
    set("PEREGRINE_BUILD_UNTRACKED", &untracked_n);
    set("PEREGRINE_BUILD_UNTRACKED_SHA256", &untracked_sha);
    set("PEREGRINE_BUILD_LOCK_SHA256", &lock_sha);
    set("PEREGRINE_BUILD_RUSTC", &rustc);
    set(
        "PEREGRINE_BUILD_PROFILE",
        &std::env::var("PROFILE").unwrap_or_else(|_| "unknown".into()),
    );
    set(
        "PEREGRINE_BUILD_TARGET",
        &std::env::var("TARGET").unwrap_or_else(|_| "unknown".into()),
    );
    set("PEREGRINE_BUILD_FEATURES", &features.join(","));
    // CARGO_ENCODED_RUSTFLAGS separates flags with 0x1f.
    let flags = std::env::var("CARGO_ENCODED_RUSTFLAGS")
        .unwrap_or_default()
        .replace('\u{1f}', " ");
    set("PEREGRINE_BUILD_RUSTFLAGS", &flags);
}
