//! What exactly is being served: model identity and the opt-in serving
//! manifest.
//!
//! An incompatible route looks like bad weights from the outside: a different
//! checkpoint, tokenizer, quantization or context limit produces worse answers
//! with nothing in the response saying why. This module computes the served
//! model's identity from the files the loader resolves, and checks it against
//! a pinned manifest (`--serving-manifest`). A mismatch refuses to start and
//! lists **every** difference, not just the first.
//!
//! Without a manifest nothing here changes how the server starts; identity is
//! computed only when a feature asks for it, and weight files are hashed in
//! full only when the manifest pins their digests (a multi-gigabyte read).

use std::collections::BTreeMap;
use std::path::Path;

use peregrine_core::sha256::{sha256_file_hex, sha256_hex, Sha256};
use peregrine_core::{Cfg, Context, Error, SafeTensors};
use serde_json::{json, Value};

/// Schema tag of a serving manifest.
pub const MANIFEST_SCHEMA: &str = "peregrine.serving-manifest/v1";

/// One weight shard as resolved by the loader.
#[derive(Clone, Debug)]
pub struct ShardIdentity {
    /// Path relative to the model directory when inside it, else the file name.
    pub file: String,
    pub bytes: u64,
    /// Full-content digest; `None` unless weights were hashed.
    pub sha256: Option<String>,
}

/// The served model's identity.
#[derive(Clone, Debug)]
pub struct ModelIdentity {
    pub config_sha256: String,
    /// `None` when the directory has no `tokenizer.json`.
    pub tokenizer_sha256: Option<String>,
    pub shards: Vec<ShardIdentity>,
    /// Aggregate over every shard's `(file, bytes, sha256)`; `None` unless
    /// every shard was hashed.
    pub weights_sha256: Option<String>,
    /// Aggregate over every shard's `(file, bytes)`: cheap, catches a swapped
    /// or truncated shard of a different size, but not same-size edits.
    pub weights_stat_sha256: String,
    /// Tensor count per stored dtype — the quantization signature.
    pub dtypes: BTreeMap<String, u64>,
    pub n_tensors: usize,
    /// `max_position_embeddings` from `config.json` (or its `text_config`).
    pub context: Option<u64>,
    pub arch: String,
    /// `chatml` (Qwen family) or `glm` — which prompt markup the server builds.
    pub prompt_format: &'static str,
}

fn dtype_name(d: peregrine_core::Dtype) -> String {
    format!("{d:?}").to_ascii_uppercase()
}

/// The model's declared context window.
pub fn config_context(cfg: &Value) -> Option<u64> {
    cfg.get("max_position_embeddings")
        .and_then(Value::as_u64)
        .or_else(|| {
            cfg.get("text_config")
                .and_then(|t| t.get("max_position_embeddings"))
                .and_then(Value::as_u64)
        })
}

fn aggregate(lines: impl Iterator<Item = String>) -> String {
    let mut h = Sha256::new();
    for l in lines {
        h.update(l.as_bytes());
        h.update(b"\n");
    }
    h.finalize_hex()
}

/// How a shard is named in identities and manifests: its path relative to
/// the model directory when inside it, else its file name (shards resolved
/// through `model_paths.json` live elsewhere).
pub fn shard_name(dir: &Path, path: &Path) -> String {
    path.strip_prefix(dir)
        .ok()
        .map(|p| p.to_string_lossy().into_owned())
        .or_else(|| path.file_name().map(|n| n.to_string_lossy().into_owned()))
        .unwrap_or_else(|| path.display().to_string())
}

impl ModelIdentity {
    /// Compute the identity of the model directory `dir`, resolving shards
    /// exactly as the loader does (`model_paths.json` included). With
    /// `hash_weights`, every shard is read and hashed in full.
    pub fn compute(dir: &Path, hash_weights: bool) -> Result<ModelIdentity, Error> {
        let cfg_path = dir.join("config.json");
        let cfg_bytes = std::fs::read(&cfg_path).ctx(|| format!("read {}", cfg_path.display()))?;
        let cfg_json: Value = serde_json::from_slice(&cfg_bytes)?;
        let cfg = Cfg::from_json(&cfg_json)?;
        let tok_path = dir.join("tokenizer.json");
        let tokenizer_sha256 = match std::fs::read(&tok_path) {
            Ok(b) => Some(sha256_hex(&b)),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
            Err(e) => return Err(e).ctx(|| format!("read {}", tok_path.display())),
        };
        let st = SafeTensors::open(dir)?;
        let mut dtypes: BTreeMap<String, u64> = BTreeMap::new();
        for t in st.tensors() {
            *dtypes.entry(dtype_name(t.dtype)).or_insert(0) += 1;
        }
        let mut shards = Vec::new();
        for (path, file) in st.shards() {
            let bytes = file
                .metadata()
                .ctx(|| format!("stat {}", path.display()))?
                .len();
            let name = shard_name(dir, path);
            let sha256 = if hash_weights {
                let (hex, n) = sha256_file_hex(path).ctx(|| format!("hash {}", path.display()))?;
                if n != bytes {
                    return Err(Error::Format(format!(
                        "{} changed size while being hashed",
                        path.display()
                    )));
                }
                Some(hex)
            } else {
                None
            };
            shards.push(ShardIdentity {
                file: name,
                bytes,
                sha256,
            });
        }
        shards.sort_by(|a, b| a.file.cmp(&b.file));
        let weights_stat_sha256 =
            aggregate(shards.iter().map(|s| format!("{}\0{}", s.file, s.bytes)));
        let weights_sha256 = if !shards.is_empty() && shards.iter().all(|s| s.sha256.is_some()) {
            Some(aggregate(shards.iter().map(|s| {
                format!(
                    "{}\0{}\0{}",
                    s.file,
                    s.bytes,
                    s.sha256.as_deref().unwrap_or("")
                )
            })))
        } else {
            None
        };
        Ok(ModelIdentity {
            config_sha256: sha256_hex(&cfg_bytes),
            tokenizer_sha256,
            shards,
            weights_sha256,
            weights_stat_sha256,
            dtypes,
            n_tensors: st.tensors().len(),
            context: config_context(&cfg_json),
            arch: format!("{:?}", cfg.arch),
            prompt_format: if matches!(cfg.arch, peregrine_core::Arch::GlmMla) {
                "glm"
            } else {
                "chatml"
            },
        })
    }

    pub fn weight_bytes(&self) -> u64 {
        self.shards.iter().map(|s| s.bytes).sum()
    }

    /// How strongly the weights were identified.
    pub fn weights_mode(&self) -> &'static str {
        if self.weights_sha256.is_some() {
            "sha256"
        } else {
            "size"
        }
    }

    /// The record reported on `/info`, attribution and status files. Paths are
    /// deliberately left out: digests identify, paths only leak layout.
    pub fn to_json(&self, model_id: &str) -> Value {
        json!({
            "id": model_id,
            "config_sha256": self.config_sha256,
            "tokenizer_sha256": self.tokenizer_sha256,
            "weights_sha256": self.weights_sha256,
            "weights_stat_sha256": self.weights_stat_sha256,
            "weights_identified_by": self.weights_mode(),
            "shards": self.shards.len(),
            "weight_bytes": self.weight_bytes(),
            "tensors": self.n_tensors,
            "dtypes": self.dtypes,
            "context": self.context,
            "arch": self.arch,
            "prompt_format": self.prompt_format,
        })
    }

    /// A complete manifest pinning this identity (weights must be hashed).
    pub fn to_manifest(&self, model_id: &str, served: &Served) -> Result<Value, Error> {
        if self.weights_sha256.is_none() {
            return Err(Error::Format(
                "a serving manifest needs hashed weights".into(),
            ));
        }
        let weights: Vec<Value> = self
            .shards
            .iter()
            .map(|s| json!({"file": s.file, "bytes": s.bytes, "sha256": s.sha256}))
            .collect();
        Ok(json!({
            "schema": MANIFEST_SCHEMA,
            "model_id": model_id,
            "config_sha256": self.config_sha256,
            "tokenizer_sha256": self.tokenizer_sha256,
            "weights": weights,
            "weights_sha256": self.weights_sha256,
            "dtypes": self.dtypes,
            "context": self.context,
            "arch": self.arch,
            "prompt_format": self.prompt_format,
            "serving": {
                "max_prompt_tokens": served.max_prompt_tokens,
                "max_tokens": served.max_tokens,
                "kv_dtype": served.kv_dtype,
            },
        }))
    }
}

/// Serving-side settings a manifest may pin alongside the model.
#[derive(Clone, Debug)]
pub struct Served {
    pub model_id: String,
    pub max_prompt_tokens: usize,
    pub max_tokens: usize,
    pub kv_dtype: String,
}

/// A parsed manifest: its JSON and the SHA-256 of the file it came from.
pub struct Manifest {
    pub value: Value,
    pub sha256: String,
}

impl Manifest {
    pub fn load(path: &Path) -> Result<Manifest, Error> {
        let bytes =
            std::fs::read(path).ctx(|| format!("read serving manifest {}", path.display()))?;
        let value: Value = serde_json::from_slice(&bytes)
            .map_err(|e| Error::Format(format!("serving manifest {}: {e}", path.display())))?;
        let m = Manifest {
            value,
            sha256: sha256_hex(&bytes),
        };
        let problems = m.shape_problems();
        if !problems.is_empty() {
            return Err(Error::Format(format!(
                "serving manifest {} is not a usable {MANIFEST_SCHEMA} document:\n  - {}",
                path.display(),
                problems.join("\n  - ")
            )));
        }
        Ok(m)
    }

    /// Structural requirements. Identity fields are mandatory: a manifest
    /// that pins nothing would "verify" anything.
    fn shape_problems(&self) -> Vec<String> {
        let v = &self.value;
        let mut p = Vec::new();
        if v.get("schema").and_then(Value::as_str) != Some(MANIFEST_SCHEMA) {
            p.push(format!("`schema` must be \"{MANIFEST_SCHEMA}\""));
        }
        for key in ["config_sha256", "tokenizer_sha256"] {
            if !v.get(key).is_some_and(Value::is_string) {
                p.push(format!("`{key}` must be a sha256 hex string"));
            }
        }
        match v.get("weights").and_then(Value::as_array) {
            Some(ws) if !ws.is_empty() => {
                for (i, w) in ws.iter().enumerate() {
                    if !w.get("file").is_some_and(Value::is_string) {
                        p.push(format!("`weights[{i}].file` must be a string"));
                    }
                    if w.get("sha256").is_none() && w.get("bytes").is_none() {
                        p.push(format!(
                            "`weights[{i}]` must pin `sha256` or at least `bytes`"
                        ));
                    }
                }
            }
            _ => p.push("`weights` must be a non-empty array of {file, bytes, sha256}".into()),
        }
        if !v.get("dtypes").is_some_and(Value::is_object) {
            p.push("`dtypes` must map dtype name to tensor count".into());
        }
        if !v.get("context").is_some_and(|c| c.is_u64() || c.is_null()) {
            p.push("`context` must be the model's max_position_embeddings (or null if it declares none)".into());
        }
        p
    }

    /// Whether verification needs full weight digests.
    pub fn needs_weight_hashes(&self) -> bool {
        self.value
            .get("weights_sha256")
            .is_some_and(Value::is_string)
            || self
                .value
                .get("weights")
                .and_then(Value::as_array)
                .is_some_and(|ws| {
                    ws.iter()
                        .any(|w| w.get("sha256").is_some_and(Value::is_string))
                })
    }

    /// Every difference between the manifest and what is being served. Empty
    /// means verified.
    pub fn verify(&self, id: &ModelIdentity, served: &Served) -> Vec<String> {
        let v = &self.value;
        let mut out = Vec::new();
        let str_field = |key: &str| v.get(key).and_then(Value::as_str);
        if let Some(want) = str_field("model_id") {
            if want != served.model_id {
                out.push(format!(
                    "model id is \"{}\", manifest pins \"{want}\"",
                    served.model_id
                ));
            }
        }
        if let Some(want) = str_field("config_sha256") {
            if want != id.config_sha256 {
                out.push(format!(
                    "config.json sha256 is {}, manifest pins {want}",
                    id.config_sha256
                ));
            }
        }
        if let Some(want) = str_field("tokenizer_sha256") {
            match &id.tokenizer_sha256 {
                Some(have) if have == want => {}
                Some(have) => out.push(format!(
                    "tokenizer.json sha256 is {have}, manifest pins {want}"
                )),
                None => out.push(format!("tokenizer.json is missing, manifest pins {want}")),
            }
        }
        if let Some(ws) = v.get("weights").and_then(Value::as_array) {
            let pinned: BTreeMap<&str, &Value> = ws
                .iter()
                .filter_map(|w| Some((w.get("file")?.as_str()?, w)))
                .collect();
            for s in &id.shards {
                match pinned.get(s.file.as_str()) {
                    None => out.push(format!(
                        "weight shard {} is loaded but not in the manifest",
                        s.file
                    )),
                    Some(w) => {
                        if let Some(b) = w.get("bytes").and_then(Value::as_u64) {
                            if b != s.bytes {
                                out.push(format!(
                                    "weight shard {} is {} bytes, manifest pins {b}",
                                    s.file, s.bytes
                                ));
                            }
                        }
                        if let Some(want) = w.get("sha256").and_then(Value::as_str) {
                            match &s.sha256 {
                                Some(have) if have == want => {}
                                Some(have) => out.push(format!(
                                    "weight shard {} sha256 is {have}, manifest pins {want}",
                                    s.file
                                )),
                                None => out.push(format!("weight shard {} was not hashed", s.file)),
                            }
                        }
                    }
                }
            }
            for f in pinned.keys() {
                if !id.shards.iter().any(|s| s.file == *f) {
                    out.push(format!(
                        "manifest pins weight shard {f}, which the loader did not resolve"
                    ));
                }
            }
        }
        if let Some(want) = str_field("weights_sha256") {
            match &id.weights_sha256 {
                Some(have) if have == want => {}
                Some(have) => out.push(format!(
                    "aggregate weights sha256 is {have}, manifest pins {want}"
                )),
                None => out.push("aggregate weights sha256 was not computed".into()),
            }
        }
        if let Some(want) = v.get("dtypes").and_then(Value::as_object) {
            let want: BTreeMap<String, u64> = want
                .iter()
                .map(|(k, n)| (k.to_ascii_uppercase(), n.as_u64().unwrap_or(u64::MAX)))
                .collect();
            if want != id.dtypes {
                out.push(format!(
                    "dtype/quantization signature is {}, manifest pins {}",
                    json!(id.dtypes),
                    json!(want)
                ));
            }
        }
        if let Some(want) = v.get("context") {
            // `null` pins "the model declares no context"; a number pins it.
            if want.as_u64() != id.context {
                out.push(format!(
                    "model context is {}, manifest pins {want}",
                    json!(id.context)
                ));
            }
        }
        if let Some(want) = str_field("arch") {
            if want != id.arch {
                out.push(format!("architecture is {}, manifest pins {want}", id.arch));
            }
        }
        if let Some(want) = str_field("prompt_format") {
            if want != id.prompt_format {
                out.push(format!(
                    "prompt format is {}, manifest pins {want}",
                    id.prompt_format
                ));
            }
        }
        if let Some(s) = v.get("serving") {
            let num = |k: &str| s.get(k).and_then(Value::as_u64);
            if let Some(want) = num("max_prompt_tokens") {
                if want != served.max_prompt_tokens as u64 {
                    out.push(format!(
                        "--max-prompt-tokens is {}, manifest pins {want}",
                        served.max_prompt_tokens
                    ));
                }
            }
            if let Some(want) = num("max_tokens") {
                if want != served.max_tokens as u64 {
                    out.push(format!(
                        "--max-tokens is {}, manifest pins {want}",
                        served.max_tokens
                    ));
                }
            }
            if let Some(want) = s.get("kv_dtype").and_then(Value::as_str) {
                if !want.eq_ignore_ascii_case(&served.kv_dtype) {
                    out.push(format!(
                        "KV dtype (COLI_KV_DTYPE) is {}, manifest pins {want}",
                        served.kv_dtype
                    ));
                }
            }
        }
        out
    }
}

/// The refusal message for a failed verification.
pub fn mismatch_error(path: &Path, problems: &[String]) -> Error {
    Error::Format(format!(
        "serving manifest {} does not match the model being served; refusing to start \
         (an incompatible route looks like bad weights). {} difference(s):\n  - {}",
        path.display(),
        problems.len(),
        problems.join("\n  - ")
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny(tag: &str) -> Result<std::path::PathBuf, Error> {
        let d =
            std::env::temp_dir().join(format!("peregrine_identity_{}_{}", std::process::id(), tag));
        if d.exists() {
            std::fs::remove_dir_all(&d)?;
        }
        peregrine_model::testkit::build_tiny_model(&d)?;
        // A stand-in tokenizer file: identity only hashes its bytes.
        std::fs::write(d.join("tokenizer.json"), br#"{"model":{"type":"BPE"}}"#)?;
        Ok(d)
    }

    fn served() -> Served {
        Served {
            model_id: "tiny".into(),
            max_prompt_tokens: 8192,
            max_tokens: 1024,
            kv_dtype: "f32".into(),
        }
    }

    fn manifest_for(dir: &Path) -> Result<Manifest, Error> {
        let id = ModelIdentity::compute(dir, true)?;
        let value = id.to_manifest("tiny", &served())?;
        Ok(Manifest {
            sha256: sha256_hex(value.to_string().as_bytes()),
            value,
        })
    }

    #[test]
    fn a_matching_bundle_verifies_and_hashes_reproduce() -> Result<(), Error> {
        let d = tiny("match")?;
        let m = manifest_for(&d)?;
        assert!(m.shape_problems().is_empty(), "{:?}", m.shape_problems());
        assert!(m.needs_weight_hashes());
        let id = ModelIdentity::compute(&d, true)?;
        assert_eq!(m.verify(&id, &served()), Vec::<String>::new());
        // The digests are plain sha256 of the files, reproducible with sha256sum.
        let cfg = std::fs::read(d.join("config.json"))?;
        assert_eq!(id.config_sha256, sha256_hex(&cfg));
        let w = std::fs::read(d.join("model.safetensors"))?;
        assert_eq!(
            id.shards[0].sha256.as_deref(),
            Some(sha256_hex(&w).as_str())
        );
        assert_eq!(id.shards[0].file, "model.safetensors");
        assert!(
            id.dtypes.contains_key("U8") && id.dtypes.contains_key("F32"),
            "{:?}",
            id.dtypes
        );
        assert_eq!(id.prompt_format, "glm");
        std::fs::remove_dir_all(&d)?;
        Ok(())
    }

    #[test]
    fn every_mismatch_is_reported_not_just_the_first() -> Result<(), Error> {
        let d = tiny("mismatch")?;
        let m = manifest_for(&d)?;
        // A different checkpoint: same shapes, different weights (same size).
        let other =
            std::env::temp_dir().join(format!("peregrine_identity_{}_other", std::process::id()));
        if other.exists() {
            std::fs::remove_dir_all(&other)?;
        }
        peregrine_model::testkit::build_tiny_model_seeded(&other, 0xBAD)?;
        std::fs::copy(other.join("model.safetensors"), d.join("model.safetensors"))?;
        // A different tokenizer and a different declared context.
        std::fs::write(
            d.join("tokenizer.json"),
            br#"{"model":{"type":"WordPiece"}}"#,
        )?;
        let mut cfg: Value = serde_json::from_slice(&std::fs::read(d.join("config.json"))?)?;
        cfg["max_position_embeddings"] = json!(4096);
        std::fs::write(d.join("config.json"), serde_json::to_vec(&cfg)?)?;
        let id = ModelIdentity::compute(&d, true)?;
        let mut s = served();
        s.max_tokens = 64;
        s.kv_dtype = "f16".into();
        let problems = m.verify(&id, &s);
        let joined = problems.join("\n");
        for needle in [
            "config.json sha256",
            "tokenizer.json sha256",
            "weight shard model.safetensors sha256",
            "aggregate weights sha256",
            "model context is 4096",
            "--max-tokens is 64",
            "KV dtype",
        ] {
            assert!(joined.contains(needle), "missing {needle:?} in:\n{joined}");
        }
        // Size-only pins catch a truncated or swapped shard without hashing.
        let size_only = Manifest {
            value: json!({
                "schema": MANIFEST_SCHEMA, "config_sha256": id.config_sha256,
                "tokenizer_sha256": id.tokenizer_sha256, "context": 4096,
                "dtypes": id.dtypes, "weights": [{"file": "model.safetensors", "bytes": 1}],
            }),
            sha256: String::new(),
        };
        assert!(!size_only.needs_weight_hashes());
        let cheap = ModelIdentity::compute(&d, false)?;
        let p = size_only.verify(&cheap, &served());
        assert_eq!(p.len(), 1, "{p:?}");
        assert!(p[0].contains("bytes, manifest pins 1"), "{p:?}");
        std::fs::remove_dir_all(&d)?;
        std::fs::remove_dir_all(&other)?;
        Ok(())
    }

    #[test]
    fn an_extra_or_missing_shard_is_a_mismatch() -> Result<(), Error> {
        let d = tiny("shards")?;
        let id = ModelIdentity::compute(&d, false)?;
        let m = Manifest {
            value: json!({
                "schema": MANIFEST_SCHEMA, "config_sha256": id.config_sha256,
                "tokenizer_sha256": id.tokenizer_sha256, "context": null, "dtypes": id.dtypes,
                "weights": [{"file": "model-00002-of-00002.safetensors", "bytes": 10}],
            }),
            sha256: String::new(),
        };
        let p = m.verify(&id, &served()).join("\n");
        assert!(
            p.contains("model.safetensors is loaded but not in the manifest"),
            "{p}"
        );
        assert!(
            p.contains("pins weight shard model-00002-of-00002.safetensors"),
            "{p}"
        );
        std::fs::remove_dir_all(&d)?;
        Ok(())
    }

    #[test]
    fn a_manifest_that_pins_nothing_is_rejected_up_front() -> Result<(), Error> {
        let dir =
            std::env::temp_dir().join(format!("peregrine_identity_{}_shape", std::process::id()));
        std::fs::create_dir_all(&dir)?;
        let path = dir.join("m.json");
        std::fs::write(&path, br#"{"schema":"peregrine.serving-manifest/v1"}"#)?;
        let err = match Manifest::load(&path) {
            Err(e) => e.to_string(),
            Ok(_) => String::from("accepted"),
        };
        for needle in [
            "config_sha256",
            "tokenizer_sha256",
            "weights",
            "dtypes",
            "context",
        ] {
            assert!(err.contains(needle), "{needle} not flagged: {err}");
        }
        std::fs::write(&path, b"not json")?;
        assert!(Manifest::load(&path).is_err());
        std::fs::remove_dir_all(&dir)?;
        Ok(())
    }

    #[test]
    fn the_refusal_names_the_manifest_and_counts_differences() {
        let e = mismatch_error(Path::new("/m.json"), &["a".into(), "b".into()]).to_string();
        assert!(
            e.contains("/m.json")
                && e.contains("refusing to start")
                && e.contains("2 difference(s)"),
            "{e}"
        );
    }
}
