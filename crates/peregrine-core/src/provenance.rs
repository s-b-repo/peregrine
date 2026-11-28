//! Build provenance embedded in a binary.
//!
//! A binary hash proves identity but cannot say which patch produced the
//! binary. Binaries whose build script calls
//! `build_support/provenance.rs::emit()` get these compile-time variables, and
//! [`build_info!`](crate::build_info) collects them into a [`BuildInfo`] in
//! *that* crate (the `env!` calls expand at the use site, so each binary
//! reports its own build, not `peregrine-core`'s):
//!
//! | variable | meaning |
//! |---|---|
//! | `PEREGRINE_BUILD_GIT_REV` | `git rev-parse HEAD`, or `unknown` |
//! | `PEREGRINE_BUILD_GIT_DIRTY` | `true` / `false` / `unknown` |
//! | `PEREGRINE_BUILD_DIFF_SHA256` | sha256 of `git diff --binary HEAD -- crates cuda Cargo.toml Cargo.lock` |
//! | `PEREGRINE_BUILD_UNTRACKED` | untracked source files under those paths |
//! | `PEREGRINE_BUILD_UNTRACKED_SHA256` | sha256 over those files (path, NUL, length, NUL, bytes, sorted by path) |
//! | `PEREGRINE_BUILD_LOCK_SHA256` | sha256 of `Cargo.lock` |
//! | `PEREGRINE_BUILD_RUSTC` | `rustc -V` |
//! | `PEREGRINE_BUILD_PROFILE` / `_TARGET` / `_FEATURES` / `_RUSTFLAGS` | cargo's view of the build |
//!
//! Every value degrades to `unknown` (never a build failure) when git, the
//! repository or the compiler query is unavailable.

use serde_json::{json, Value};

/// Compile-time build facts of one binary.
#[derive(Clone, Copy, Debug)]
pub struct BuildInfo {
    pub package: &'static str,
    pub version: &'static str,
    pub git_rev: &'static str,
    pub git_dirty: &'static str,
    pub diff_sha256: &'static str,
    pub untracked: &'static str,
    pub untracked_sha256: &'static str,
    pub lock_sha256: &'static str,
    pub rustc: &'static str,
    pub profile: &'static str,
    pub target: &'static str,
    pub features: &'static str,
    pub rustflags: &'static str,
}

impl BuildInfo {
    /// `true`/`false` when known.
    pub fn dirty(&self) -> Option<bool> {
        match self.git_dirty {
            "true" => Some(true),
            "false" => Some(false),
            _ => None,
        }
    }

    fn opt(s: &'static str) -> Value {
        if s.is_empty() || s == "unknown" {
            Value::Null
        } else {
            json!(s)
        }
    }

    /// The full record, for `--build-info` and info endpoints.
    pub fn to_json(&self) -> Value {
        json!({
            "package": self.package,
            "version": self.version,
            "git_revision": Self::opt(self.git_rev),
            "git_dirty": self.dirty(),
            "source_diff_sha256": Self::opt(self.diff_sha256),
            "untracked_files": self.untracked.parse::<u64>().ok(),
            "untracked_sha256": Self::opt(self.untracked_sha256),
            "cargo_lock_sha256": Self::opt(self.lock_sha256),
            "rustc": Self::opt(self.rustc),
            "profile": Self::opt(self.profile),
            "target": Self::opt(self.target),
            "features": self.features.split(',').filter(|f| !f.is_empty()).collect::<Vec<_>>(),
            "rustflags": self.rustflags,
        })
    }

    /// The short form carried on per-response attribution.
    pub fn summary_json(&self) -> Value {
        json!({
            "package": self.package,
            "version": self.version,
            "git_revision": Self::opt(self.git_rev),
            "git_dirty": self.dirty(),
            "source_diff_sha256": Self::opt(self.diff_sha256),
        })
    }
}

/// Collect the calling crate's build provenance. The calling crate's build
/// script must run `provenance::emit()` (see the module docs).
#[macro_export]
macro_rules! build_info {
    () => {
        $crate::provenance::BuildInfo {
            package: env!("CARGO_PKG_NAME"),
            version: env!("CARGO_PKG_VERSION"),
            git_rev: env!("PEREGRINE_BUILD_GIT_REV"),
            git_dirty: env!("PEREGRINE_BUILD_GIT_DIRTY"),
            diff_sha256: env!("PEREGRINE_BUILD_DIFF_SHA256"),
            untracked: env!("PEREGRINE_BUILD_UNTRACKED"),
            untracked_sha256: env!("PEREGRINE_BUILD_UNTRACKED_SHA256"),
            lock_sha256: env!("PEREGRINE_BUILD_LOCK_SHA256"),
            rustc: env!("PEREGRINE_BUILD_RUSTC"),
            profile: env!("PEREGRINE_BUILD_PROFILE"),
            target: env!("PEREGRINE_BUILD_TARGET"),
            features: env!("PEREGRINE_BUILD_FEATURES"),
            rustflags: env!("PEREGRINE_BUILD_RUSTFLAGS"),
        }
    };
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(dirty: &'static str, rev: &'static str) -> BuildInfo {
        BuildInfo {
            package: "p",
            version: "0.1.0",
            git_rev: rev,
            git_dirty: dirty,
            diff_sha256: "unknown",
            untracked: "3",
            untracked_sha256: "",
            lock_sha256: "abc",
            rustc: "rustc 1.0",
            profile: "debug",
            target: "x86_64-unknown-linux-gnu",
            features: "cuda,",
            rustflags: "",
        }
    }

    #[test]
    fn unknown_values_become_null_rather_than_strings() {
        let v = sample("unknown", "unknown").to_json();
        assert!(v["git_revision"].is_null());
        assert!(v["git_dirty"].is_null());
        assert!(v["source_diff_sha256"].is_null());
        assert!(v["untracked_sha256"].is_null());
        assert_eq!(v["untracked_files"], json!(3));
        assert_eq!(v["features"], json!(["cuda"]));
    }

    #[test]
    fn a_dirty_tree_is_reported_as_dirty() {
        let b = sample("true", "deadbeef");
        assert_eq!(b.dirty(), Some(true));
        assert_eq!(b.summary_json()["git_revision"], json!("deadbeef"));
        assert_eq!(b.summary_json()["git_dirty"], json!(true));
        assert_eq!(sample("false", "x").dirty(), Some(false));
    }
}
