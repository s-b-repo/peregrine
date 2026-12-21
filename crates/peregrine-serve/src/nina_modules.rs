//! `--nina-modules STORE`: serve a Nina expert-module store (one shared base
//! plus one plug-in expert per language or security field) through the
//! OpenAI dialect.
//!
//! Model ids select the expert: `nina/auto` (or `nina`) lets the Unifur
//! classifier pick per request, `nina/<box>/<key>` (`nina/coding/rust`,
//! `nina/cybersecurity/web_security`) names it. A request may also carry the
//! extension fields `domain` (`box/key[,box/key...]` or `auto`) and
//! `domain_files` (file names the request is about, used as routing
//! evidence). Unknown fields are ignored by OpenAI-compatible servers, so a
//! plain client keeps working.
//!
//! Each request runs the Unifur decoder (`dblocks nina chat --modules STORE
//! --json`), which composes base + the selected expert(s) only, decodes, and
//! reports which store and expert served. The response carries that record
//! in a top-level `nina_modules` object (on a stream: in the closing chunk),
//! which OpenAI clients ignore. A decoder that reports a different
//! `manifest.json` digest than the one read at startup is refused: the store
//! changed under the server.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use axum::extract::{rejection::JsonRejection, DefaultBodyLimit, State};
use axum::http::StatusCode;
use axum::middleware;
use axum::response::sse::{Event, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use peregrine_core::module_store::Verify;
use peregrine_core::Error;
use peregrine_model::nina_stream::{NinaDecodeOptions, NinaModuleStreamer};
use serde::Deserialize;
use serde_json::{json, Value};
use tokio::process::Command;
use tokio::sync::Semaphore;

use crate::omni::{canonical_path, run_worker};
use crate::{bind, chunk_event, chunk_payload, http, seed, shutdown_signal, unix_seconds};
use crate::{ApiError, Args, ChatRequest, ModelCard, ModelList};

const MAX_INPUT_BYTES: usize = 16_384;
const MAX_BODY_BYTES: usize = 4 * MAX_INPUT_BYTES + 8192;
const MAX_MANIFEST_BYTES: u64 = 16 * 1024 * 1024;
const MAX_DOMAIN_FILES: usize = 8;
const MAX_DOMAIN_FILE_BYTES: usize = 512;
/// The decoder's own per-request generation ceiling (`nina chat`).
const DECODER_MAX_NEW: usize = 1024;
const DEADLINE: Duration = Duration::from_secs(115);
/// The model-id prefix of this mode.
pub(crate) const PREFIX: &str = "nina";

fn default_model() -> String {
    format!("{PREFIX}/auto")
}

/// Optional Subnext (`dcr`) unlimited persistent memory backend.
#[derive(Clone)]
pub(crate) struct SubnextBridge {
    store: PathBuf,
    dcr: PathBuf,
    budget: usize,
}

impl SubnextBridge {
    pub(crate) fn new(store: PathBuf, dcr: &Path, budget: usize) -> Result<Self, Error> {
        let dcr = canonical_path(dcr, "Subnext dcr binary")?;
        if budget == 0 {
            return Err(Error::Format(
                "--nina-subnext-budget must be positive".into(),
            ));
        }
        Ok(Self {
            store,
            dcr,
            budget,
        })
    }

    pub(crate) async fn plan(&self, query: &str) -> Result<String, Error> {
        if !self.store.exists() || query.trim().is_empty() {
            return Ok(String::new());
        }
        let mut cmd = Command::new(&self.dcr);
        cmd.arg("--store")
            .arg(&self.store)
            .arg("--budget")
            .arg(self.budget.to_string())
            .arg("--prefix-stable")
            .arg("--stickiness")
            .arg("0.15")
            .arg("plan")
            .arg(query)
            .kill_on_drop(true)
            .env_remove("PEREGRINE_API_KEY");
        let output = tokio::time::timeout(Duration::from_secs(30), run_worker(&mut cmd, None))
            .await
            .map_err(|e| Error::Format(format!("subnext plan timed out: {e}")))?
            .map_err(|e| Error::Format(format!("running subnext dcr plan: {e}")))?;
        if !output.status.success() {
            let err = String::from_utf8_lossy(&output.stderr);
            return Err(Error::Format(format!(
                "subnext dcr plan exited {}: {}",
                output.status,
                err.trim()
            )));
        }
        let planned = String::from_utf8_lossy(&output.stdout).trim().to_string();
        if !planned.contains("0 of 0 candidates") {
            return Ok(planned);
        }
        // Episodic fallback: `dcr context-read` lazily materializes matching
        // raw prose spans (e.g. "Remember that...") without polluting structured
        // claim nodes in `Namespace::Node`.
        let mut ev_cmd = Command::new(&self.dcr);
        ev_cmd
            .arg("--store")
            .arg(&self.store)
            .arg("--budget")
            .arg(self.budget.to_string())
            .arg("context-read")
            .kill_on_drop(true)
            .env_remove("PEREGRINE_API_KEY");
        let ev_out = tokio::time::timeout(
            Duration::from_secs(30),
            run_worker(&mut ev_cmd, Some(query.as_bytes())),
        )
        .await;
        let Ok(Ok(ev_output)) = ev_out else {
            return Ok(planned);
        };
        if !ev_output.status.success() {
            return Ok(planned);
        }
        let raw = String::from_utf8_lossy(&ev_output.stdout);
        Ok(format_episodic_evidence(&raw).unwrap_or(planned))
    }

    pub(crate) async fn ingest_turn(&self, user: &str, assistant: &str) -> Result<(), Error> {
        if user.trim().is_empty() || assistant.trim().is_empty() {
            return Ok(());
        }
        if let Some(parent) = self.store.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent).map_err(|e| {
                    Error::Format(format!(
                        "creating subnext store parent '{}': {e}",
                        parent.display()
                    ))
                })?;
            }
        }
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let tmp_dir = std::env::temp_dir().join(format!(
            "peregrine-subnext-turn-{}-{nonce}",
            std::process::id()
        ));
        std::fs::create_dir_all(&tmp_dir)
            .map_err(|e| Error::Format(format!("creating temp turn dir: {e}")))?;
        let turn_path = tmp_dir.join(format!("turn-{nonce}.txt"));
        // Avoid `user:` / `assistant:` prefixes — Subnext's fact extractor
        // treats leading `word:` tokens as mutable keys that supersede prior turns.
        let body = format!("{}\n\n{}\n", user.trim(), assistant.trim());
        std::fs::write(&turn_path, body)
            .map_err(|e| Error::Format(format!("writing temp turn file: {e}")))?;
        let mut cmd = Command::new(&self.dcr);
        cmd.arg("--store")
            .arg(&self.store)
            .arg("ingest")
            .arg(&turn_path)
            .kill_on_drop(true)
            .env_remove("PEREGRINE_API_KEY");
        let res = tokio::time::timeout(Duration::from_secs(60), run_worker(&mut cmd, None)).await;
        if let Err(e) = std::fs::remove_dir_all(&tmp_dir) {
            peregrine_io::note_advisory_err("subnext temp turn cleanup", &e);
        }
        let output = res
            .map_err(|e| Error::Format(format!("subnext ingest timed out: {e}")))?
            .map_err(|e| Error::Format(format!("running subnext dcr ingest: {e}")))?;
        if !output.status.success() {
            let err = String::from_utf8_lossy(&output.stderr);
            return Err(Error::Format(format!(
                "subnext dcr ingest exited {}: {}",
                output.status,
                err.trim()
            )));
        }
        Ok(())
    }
}

/// Optional execution engine configuration passed to [`NinaModules::load`].
#[derive(Clone, Copy)]
pub(crate) struct NinaEngineOptions<'a> {
    pub decoder: Option<&'a Path>,
    pub native: Option<NativeStreamOptions>,
}

/// Optional native off-disk streaming engine (`--nina-stream-native`).
#[derive(Clone, Copy)]
pub(crate) struct NativeStreamOptions {
    pub repetition_penalty: f32,
    pub no_repeat_ngram_size: usize,
    pub threads: usize,
}

/// The store and the decoder (or native layer-by-layer streamer) this server
/// hands requests to.
pub(crate) struct NinaModules {
    store: PathBuf,
    decoder: Option<PathBuf>,
    native: Option<Arc<NinaModuleStreamer>>,
    native_opts: Option<NativeStreamOptions>,
    root: PathBuf,
    threshold: Option<f64>,
    manifest_sha256: String,
    base_digest: String,
    /// Contract domain (`coding/js_ts`) -> expert digest.
    experts: BTreeMap<String, String>,
    /// Contract domain (`coding/js_ts`) -> `(group, key)` inside the store.
    module_keys: BTreeMap<String, (String, String)>,
    /// Registry spelling (`coding/jsts`) -> contract domain.
    aliases: BTreeMap<String, String>,
    context: usize,
    max_tokens: usize,
    permits: Semaphore,
    /// Durable conversation memory, when `--nina-sessions` names a directory.
    /// `None` is single-turn serving: the historical behaviour, and the only
    /// mode a store without a sessions directory runs in.
    sessions: Option<crate::session_memory::SessionMemory>,
    /// Unlimited relevance-ranked memory via Subnext (`dcr`), when
    /// `--nina-subnext-store` is configured.
    subnext: Option<SubnextBridge>,
}

/// What a request resolved to: the `--domain` the decoder receives.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Resolved {
    pub domain: String,
}

impl NinaModules {
    /// Read the store's `manifest.json` (bounded) and pin its sha256.
    pub(crate) fn load(
        store: &Path,
        engine: NinaEngineOptions<'_>,
        root: PathBuf,
        threshold: Option<f64>,
        max_tokens: usize,
        max_batch: usize,
        sessions: Option<crate::session_memory::SessionMemory>,
    ) -> Result<Self, Error> {
        let store = canonical_path(store, "Nina module store")?;
        let decoder = match engine.decoder {
            Some(path) => Some(canonical_path(path, "Nina decoder (dblocks)")?),
            None => None,
        };
        let native_opts = engine.native;
        if decoder.is_none() && native_opts.is_none() {
            return Err(Error::Format(
                "--nina-modules needs --nina-decoder or --nina-stream-native".into(),
            ));
        }
        if let Some(opts) = native_opts {
            if !opts.repetition_penalty.is_finite() || opts.repetition_penalty < 1.0 {
                return Err(Error::Format(format!(
                    "--nina-repetition-penalty must be finite and >= 1.0, got {}",
                    opts.repetition_penalty
                )));
            }
            if opts.threads == 0 {
                return Err(Error::Format(
                    "--nina-threads must be at least 1".into(),
                ));
            }
        }
        let native = match native_opts {
            Some(opts) => Some(Arc::new(NinaModuleStreamer::open(
                &store,
                Verify::Full,
                opts.threads,
            )?)),
            None => None,
        };
        if let Some(t) = threshold {
            if !t.is_finite() || !(0.0..=1.0).contains(&t) {
                return Err(Error::Format(format!(
                    "--nina-threshold must be in [0, 1], got {t}"
                )));
            }
        }
        let path = store.join("manifest.json");
        let meta = std::fs::metadata(&path).map_err(|e| {
            Error::Format(format!("Nina module manifest '{}': {e}", path.display()))
        })?;
        if meta.len() > MAX_MANIFEST_BYTES {
            return Err(Error::Format(format!(
                "{} exceeds {MAX_MANIFEST_BYTES} bytes",
                path.display()
            )));
        }
        let bytes = std::fs::read(&path)
            .map_err(|e| Error::Format(format!("reading '{}': {e}", path.display())))?;
        let manifest: Value = serde_json::from_slice(&bytes)
            .map_err(|e| Error::Format(format!("parsing '{}': {e}", path.display())))?;
        let base_digest = manifest["base_digest"]
            .as_str()
            .ok_or_else(|| Error::Format("module manifest has no base_digest".into()))?
            .to_string();
        let context = manifest["student_config"]["context"]
            .as_u64()
            .and_then(|c| usize::try_from(c).ok())
            .filter(|c| *c > 1)
            .ok_or_else(|| Error::Format("module manifest has no student_config.context".into()))?;
        let mut experts = BTreeMap::new();
        let mut module_keys = BTreeMap::new();
        let mut aliases = BTreeMap::new();
        for domain in manifest["domains"]
            .as_array()
            .map(Vec::as_slice)
            .unwrap_or(&[])
        {
            let group = domain["module"]["group"].as_str().unwrap_or("");
            let key = domain["module"]["key"].as_str().unwrap_or("");
            let contract = domain["contract_domain"].as_str().filter(|c| !c.is_empty());
            let contract = contract.map_or_else(|| format!("{group}/{key}"), str::to_string);
            let digest = domain["module_digest"].as_str().unwrap_or("").to_string();
            if !valid_domain_part(&contract) || digest.is_empty() {
                return Err(Error::Format(format!(
                    "module manifest lists an invalid expert {contract:?}"
                )));
            }
            aliases.insert(format!("{group}/{key}"), contract.clone());
            module_keys.insert(contract.clone(), (group.to_string(), key.to_string()));
            experts.insert(contract, digest);
        }
        std::fs::create_dir_all(&root).map_err(|e| {
            Error::Format(format!(
                "creating the Nina log root '{}': {e}",
                root.display()
            ))
        })?;
        Ok(Self {
            store,
            decoder,
            native,
            native_opts,
            root,
            threshold,
            manifest_sha256: peregrine_core::sha256::sha256_hex(&bytes),
            base_digest,
            experts,
            module_keys,
            aliases,
            context,
            max_tokens,
            permits: Semaphore::new(max_batch),
            sessions,
            subnext: None,
        })
    }

    pub(crate) fn with_subnext(mut self, subnext: Option<SubnextBridge>) -> Self {
        self.subnext = subnext;
        self
    }

    /// `/v1/models` ids: `nina/auto`, then one per stored expert.
    pub(crate) fn model_ids(&self) -> Vec<String> {
        std::iter::once(default_model())
            .chain(self.experts.keys().map(|d| format!("{PREFIX}/{d}")))
            .collect()
    }

    /// The stored expert a `box/key` names (contract or registry spelling).
    fn expert(&self, text: &str) -> Option<&str> {
        if let Some((name, _)) = self.experts.get_key_value(text) {
            return Some(name.as_str());
        }
        self.aliases.get(text).map(String::as_str)
    }

    /// Resolve the model id and the `domain` extension field into the
    /// decoder's `--domain`. An explicit model and a different explicit
    /// `domain` conflict; `auto` in either place defers to the other.
    pub(crate) fn resolve(&self, model: &str, domain: Option<&str>) -> Result<Resolved, ApiError> {
        let from_model = match model {
            PREFIX => None,
            _ => match model.strip_prefix("nina/") {
                Some("auto") => None,
                Some(rest) => Some(self.expert(rest).map(str::to_string).ok_or_else(|| {
                    ApiError::new(
                        StatusCode::NOT_FOUND,
                        "invalid_request_error",
                        format!(
                            "unknown Nina expert model {model:?}; this store serves {}",
                            self.model_ids().join(", ")
                        ),
                    )
                })?),
                None => {
                    return Err(ApiError::new(
                        StatusCode::NOT_FOUND,
                        "invalid_request_error",
                        format!(
                            "unknown model {model:?}; this server serves {}",
                            self.model_ids().join(", ")
                        ),
                    ))
                }
            },
        };
        let from_field = match domain.map(str::trim) {
            None | Some("") | Some("auto") => None,
            Some(list) => {
                let mut names = Vec::new();
                for part in list.split(',') {
                    let part = part.trim();
                    let name = self.expert(part).ok_or_else(|| {
                        ApiError::bad_request(format!(
                            "domain {part:?} is not an expert of this store (it holds {})",
                            self.experts.keys().cloned().collect::<Vec<_>>().join(", ")
                        ))
                    })?;
                    if !names.iter().any(|n: &String| n == name) {
                        names.push(name.to_string());
                    }
                }
                Some(names.join(","))
            }
        };
        let domain = match (from_model, from_field) {
            (Some(a), Some(b)) if a != b => {
                return Err(ApiError::bad_request(format!(
                    "model {model:?} names expert {a} but the domain field asks for {b}"
                )))
            }
            (Some(a), _) => a,
            (None, Some(b)) => b,
            (None, None) => "auto".to_string(),
        };
        Ok(Resolved { domain })
    }

    /// The decoder's argument vector for one request (no shell involved;
    /// every value is one argument, and free text uses `--flag=value`).
    pub(crate) fn decoder_args(
        &self,
        resolved: &Resolved,
        files: &[String],
        prompt: &str,
        limit: usize,
    ) -> Vec<String> {
        let mut args = vec![
            "nina".to_string(),
            "chat".to_string(),
            format!("--modules={}", self.store.display()),
            format!("--root={}", self.root.display()),
            "--json".to_string(),
            format!("--domain={}", resolved.domain),
            format!("--max-new-tokens={limit}"),
        ];
        if let Some(t) = self.threshold {
            args.push(format!("--route-threshold={t}"));
        }
        for file in files {
            args.push(format!("--domain-file={file}"));
        }
        args.push(format!("--prompt={prompt}"));
        args
    }

    /// Run the decoder and check its report against the pinned store.
    ///
    /// `history` is the session's bounded active context, injected ahead of
    /// the current prompt (empty for a first turn or a server with no sessions
    /// directory, which is the single-turn shape unchanged).
    async fn complete(
        &self,
        resolved: &Resolved,
        files: &[String],
        prompt: &str,
        requested: Option<usize>,
        history: &str,
    ) -> Result<Value, ApiError> {
        let full = if history.is_empty() {
            prompt.to_string()
        } else {
            format!("{history}\n{prompt}")
        };
        let limit = requested
            .unwrap_or(self.max_tokens)
            .min(self.max_tokens)
            .min(DECODER_MAX_NEW);
        // BOS + the whole prompt (history included) + the generated tokens
        // must fit the window. A session whose history no longer fits is a
        // 413 naming the assembled size, not a silently shortened context.
        if full.len() + 1 + limit > self.context {
            return Err(ApiError::new(
                StatusCode::PAYLOAD_TOO_LARGE,
                "invalid_request_error",
                format!(
                    "the prompt is {} bytes; with {limit} new tokens it needs {} of the store's {}-token window",
                    full.len(),
                    full.len() + 1 + limit,
                    self.context
                ),
            ));
        }
        let permit = self.permits.try_acquire().map_err(|error| {
            peregrine_io::note_advisory_err("Nina decoder admission", &error);
            ApiError::new(
                StatusCode::SERVICE_UNAVAILABLE,
                "overloaded_error",
                "all Nina decoders are busy",
            )
        })?;
        if let (Some(streamer), Some(native_opts)) = (self.native.clone(), self.native_opts) {
            let ctx_source = if self.subnext.is_some() && !history.is_empty() {
                "subnext"
            } else if !history.is_empty() {
                "session_memory"
            } else {
                "none (native stream)"
            };
            let ctx_bytes = history.len();
            drop(permit);
            return self
                .complete_native(
                    streamer,
                    native_opts,
                    resolved,
                    &full,
                    limit,
                    (ctx_source, ctx_bytes),
                )
                .await;
        }
        let decoder_bin = self.decoder.as_ref().ok_or_else(|| {
            ApiError::internal("Peregrine has neither --nina-stream-native nor --nina-decoder")
        })?;
        let mut decoder = Command::new(decoder_bin);
        decoder
            .args(self.decoder_args(resolved, files, &full, limit))
            .kill_on_drop(true)
            .env_remove("PEREGRINE_API_KEY");
        let output = tokio::time::timeout(DEADLINE, run_worker(&mut decoder, None))
            .await
            .map_err(|error| {
                peregrine_io::note_advisory_err("Nina decoder", &error);
                ApiError::new(
                    StatusCode::GATEWAY_TIMEOUT,
                    "timeout_error",
                    "Peregrine exceeded its inference deadline",
                )
            })?
            .map_err(|error| {
                eprintln!("peregrine-serve: Nina decoder: {error}");
                ApiError::internal("Peregrine could not start the Nina decoder")
            })?;
        drop(permit);
        if !output.status.success() {
            let detail: String = String::from_utf8_lossy(&output.stderr)
                .chars()
                .take(512)
                .collect();
            eprintln!(
                "peregrine-serve: Nina decoder exited {}: {}",
                output.status,
                detail.trim()
            );
            return Err(ApiError::internal("Peregrine's Nina decoder failed"));
        }
        self.check_report(&output.stdout)
    }

    async fn complete_native(
        &self,
        streamer: Arc<NinaModuleStreamer>,
        native_opts: NativeStreamOptions,
        resolved: &Resolved,
        full: &str,
        limit: usize,
        (ctx_source, ctx_bytes): (&str, usize),
    ) -> Result<Value, ApiError> {
        const BOS_TOKEN: u16 = 256;
        const EOS_TOKEN: u16 = 257;
        let (contract, selection_mode) = if resolved.domain == "auto" {
            if self.experts.contains_key("field/general") {
                ("field/general".to_string(), "native-default-general")
            } else if self.experts.len() == 1 {
                let only = self
                    .experts
                    .keys()
                    .next()
                    .cloned()
                    .ok_or_else(|| ApiError::internal("missing sole Nina expert"))?;
                (only, "native-sole-expert")
            } else {
                return Err(ApiError::bad_request(
                    "--nina-stream-native requires an explicit nina/<box>/<key> model when multiple experts are present without field/general",
                ));
            }
        } else if resolved.domain.contains(',') {
            return Err(ApiError::bad_request(
                "--nina-stream-native streams a single expert off disk per request; pass one domain",
            ));
        } else {
            (resolved.domain.clone(), "native-explicit")
        };
        let (group, key) = self.module_keys.get(&contract).cloned().ok_or_else(|| {
            ApiError::bad_request(format!("expert {contract:?} is not present in this store"))
        })?;
        let digest = self
            .experts
            .get(&contract)
            .cloned()
            .ok_or_else(|| ApiError::internal("missing pinned expert digest"))?;
        let mut prompt_tokens = Vec::with_capacity(full.len() + 1);
        prompt_tokens.push(BOS_TOKEN);
        for &b in full.as_bytes() {
            prompt_tokens.push(u16::from(b));
        }
        let prompt_len = prompt_tokens.len();
        let decode_opts = NinaDecodeOptions {
            max_new_tokens: limit,
            eos_token: Some(EOS_TOKEN),
            repetition_penalty: native_opts.repetition_penalty,
            repetition_window: 64,
            no_repeat_ngram_size: native_opts.no_repeat_ngram_size,
        };
        let permit = self.permits.try_acquire().map_err(|error| {
            peregrine_io::note_advisory_err("Nina native streamer admission", &error);
            ApiError::new(
                StatusCode::SERVICE_UNAVAILABLE,
                "overloaded_error",
                "all Nina decoders are busy",
            )
        })?;
        let task = tokio::task::spawn_blocking(move || {
            streamer.generate_tokens(&prompt_tokens, (&group, &key), &decode_opts)
        });
        let joined = tokio::time::timeout(DEADLINE, task)
            .await
            .map_err(|error| {
                peregrine_io::note_advisory_err("Nina native streamer", &error);
                ApiError::new(
                    StatusCode::GATEWAY_TIMEOUT,
                    "timeout_error",
                    "Peregrine exceeded its inference deadline",
                )
            })?
            .map_err(|error| {
                eprintln!("peregrine-serve: Nina native streamer join failed: {error}");
                ApiError::internal("Peregrine's native Nina streamer panicked")
            })?
            .map_err(|error| {
                eprintln!("peregrine-serve: Nina native streamer failed: {error}");
                ApiError::internal("Peregrine's native Nina streamer failed")
            })?;
        drop(permit);
        let (generated, stats) = joined;
        let finish = if generated.len() >= limit {
            "length"
        } else {
            "stop"
        };
        let answer_bytes: Vec<u8> = generated
            .iter()
            .filter_map(|&t| u8::try_from(t).ok())
            .collect();
        let answer = String::from_utf8_lossy(&answer_bytes).into_owned();
        let report = json!({
            "schema": "nina-chat/1",
            "answer": answer,
            "answer_tokens": generated.len(),
            "prompt_tokens": prompt_len,
            "finish": finish,
            "context": {
                "source": ctx_source,
                "hits": usize::from(ctx_bytes > 0),
                "bytes": ctx_bytes,
            },
            "served_by": {
                "manifest_sha256": self.manifest_sha256,
                "base_digest": self.base_digest,
                "experts": [{"contract_domain": contract, "module_digest": digest}],
                "selection": {"mode": selection_mode},
                "native_stream": {
                    "layers_streamed": stats.layers_streamed,
                    "peak_layer_bytes": stats.peak_layer_bytes,
                    "total_bytes_read": stats.total_bytes_read,
                    "verified_files": stats.verified_files,
                    "geom_stream_active": stats.geom_stream_active,
                    "geom_stream_executed": stats.geom_stream_executed,
                    "repetition_penalty": native_opts.repetition_penalty,
                    "no_repeat_ngram_size": native_opts.no_repeat_ngram_size,
                },
            },
        });
        self.check_report(report.to_string().as_bytes())
    }

    /// Parse the decoder's one JSON line and refuse a report from another
    /// store.
    pub(crate) fn check_report(&self, stdout: &[u8]) -> Result<Value, ApiError> {
        let report: Value = serde_json::from_slice(stdout)
            .map_err(|error| ApiError::internal(format!("invalid Nina decoder report: {error}")))?;
        if report["schema"] != "nina-chat/1"
            || !report["answer"].is_string()
            || !report["served_by"].is_object()
        {
            return Err(ApiError::internal(
                "the Nina decoder report is not nina-chat/1",
            ));
        }
        let served = &report["served_by"];
        if served["manifest_sha256"].as_str() != Some(self.manifest_sha256.as_str())
            || served["base_digest"].as_str() != Some(self.base_digest.as_str())
        {
            return Err(ApiError::internal(
                "the Nina module store changed since Peregrine started; restart Peregrine with its current store",
            ));
        }
        for expert in served["experts"]
            .as_array()
            .map(Vec::as_slice)
            .unwrap_or(&[])
        {
            let domain = expert["contract_domain"].as_str().unwrap_or("");
            if self.experts.get(domain).map(String::as_str) != expert["module_digest"].as_str() {
                return Err(ApiError::internal(format!(
                    "the Nina decoder served expert {domain:?} with a digest this server did not load"
                )));
            }
        }
        Ok(report)
    }

    fn info(&self) -> Value {
        json!({
            "object": "peregrine.info",
            "backend": "nina-modules",
            "models": self.model_ids(),
            "store": {
                "manifest_sha256": self.manifest_sha256,
                "base_digest": self.base_digest,
                "experts": self.experts,
                "context": self.context,
                "threshold": self.threshold,
            },
            "build": crate::build_info().to_json(),
            "resources": crate::envelope::process_resources_json(),
        })
    }
}

/// A domain id: `box/key`, lowercase letters, digits, `_` and `-`.
fn valid_domain_part(text: &str) -> bool {
    let mut parts = text.split('/');
    let ok = |p: Option<&str>| {
        p.is_some_and(|p| {
            !p.is_empty()
                && p.bytes()
                    .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b == b'_' || b == b'-')
        })
    };
    ok(parts.next()) && ok(parts.next()) && parts.next().is_none()
}

#[derive(Deserialize)]
struct Request {
    #[serde(default = "default_model")]
    model: String,
    /// Extension: `box/key[,box/key...]` or `auto`.
    #[serde(default)]
    domain: Option<String>,
    /// Extension: file names the request is about (routing evidence).
    #[serde(default)]
    domain_files: Vec<String>,
    /// Extension: the conversation this turn belongs to. Without one, a
    /// request is a single turn and nothing is persisted — the historical
    /// behaviour. With one, the session's bounded history is injected into
    /// the prompt and the turn is appended to it afterwards.
    #[serde(default)]
    session: Option<String>,
    #[serde(flatten)]
    chat: ChatRequest,
}

impl Request {
    /// The current prompt: an optional `system` message, the conversation's
    /// history as the client sent it, and one trailing `user` message.
    ///
    /// A conversation is `[system]?, (user|assistant)*, user`: any number of
    /// prior turns are accepted, and the earlier ones become the session's
    /// durable history rather than part of this prompt. The single-turn shape
    /// (`[user]`, or `[system, user]`) is the same request, unchanged.
    fn prompt(&self) -> Result<(String, Option<String>), ApiError> {
        if self
            .chat
            .tools
            .as_ref()
            .is_some_and(|tools| !tools.is_empty())
        {
            return Err(ApiError::bad_request(
                "Nina module serving does not take tools",
            ));
        }
        let messages = self.chat.messages.as_slice();
        let (head, user) = match messages.split_last() {
            Some((user, head)) => (head, user),
            None => return Err(ApiError::bad_request(
                "Nina module serving takes one user message, optionally after one system message",
            )),
        };
        let (system, turns) = match head.split_first() {
            Some((first, rest)) if first.role == "system" => (Some(first), rest),
            _ => (None, head),
        };
        if user.role != "user"
            || user
                .tool_calls
                .as_ref()
                .is_some_and(|calls| !calls.is_empty())
        {
            return Err(ApiError::bad_request(
                "the last message must be a plain user message",
            ));
        }
        for message in turns {
            if message.role != "user" && message.role != "assistant" {
                return Err(ApiError::bad_request(
                    "a conversation's earlier messages must be user or assistant messages",
                ));
            }
        }
        let mut text = String::new();
        if let Some(system) = system {
            let system = system.text();
            if !system.trim().is_empty() {
                text.push_str(system.trim());
                text.push_str("\n\n");
            }
        }
        // Earlier turns the client sent are folded into the session, not into
        // this prompt: the durable store already holds the ones it held.
        text.push_str(&user.text());
        if text.trim().is_empty() || text.len() > MAX_INPUT_BYTES || text.contains('\0') {
            return Err(ApiError::bad_request(format!(
                "the prompt must be nonempty UTF-8 of at most {MAX_INPUT_BYTES} bytes without NUL"
            )));
        }
        Ok((text, self.session.clone()))
    }

    /// The turns the client sent *before* its question, oldest first.
    fn client_history(&self) -> Vec<(crate::session_memory::Role, String)> {
        self.chat
            .messages
            .iter()
            .rev()
            .skip(1)
            .filter(|m| m.role == "user" || m.role == "assistant")
            .map(|m| {
                let role = if m.role == "assistant" {
                    crate::session_memory::Role::Assistant
                } else {
                    crate::session_memory::Role::User
                };
                (role, m.text())
            })
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect()
    }

    fn files(&self) -> Result<Vec<String>, ApiError> {
        if self.domain_files.len() > MAX_DOMAIN_FILES
            || self.domain_files.iter().any(|f| {
                f.is_empty() || f.len() > MAX_DOMAIN_FILE_BYTES || f.chars().any(char::is_control)
            })
        {
            return Err(ApiError::bad_request(format!(
                "domain_files takes at most {MAX_DOMAIN_FILES} names of 1..={MAX_DOMAIN_FILE_BYTES} bytes without control characters"
            )));
        }
        Ok(self.domain_files.clone())
    }
}

/// Unix seconds now, for a recorded turn.
fn created_now() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// The OpenAI response, with the serving record in `nina_modules`.
pub(crate) fn response_body(model: &str, report: &Value, id: &str, created: u64) -> Value {
    let prompt_tokens = report["prompt_tokens"].as_u64().unwrap_or(0);
    let completion_tokens = report["answer_tokens"].as_u64().unwrap_or(0);
    json!({
        "id": id,
        "object": "chat.completion",
        "created": created,
        "model": model,
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": report["answer"]},
            "finish_reason": report["finish"].as_str().unwrap_or("stop"),
        }],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
        "nina_modules": provenance(report),
    })
}

fn provenance(report: &Value) -> Value {
    let mut served = report["served_by"].clone();
    if let Some(object) = served.as_object_mut() {
        object.insert("context".into(), report["context"].clone());
    }
    served
}

async fn completions(
    State(nina): State<Arc<NinaModules>>,
    body: Result<Json<Request>, JsonRejection>,
) -> Result<Response, ApiError> {
    let request = http::json_body(body)?;
    let resolved = nina.resolve(&request.model, request.domain.as_deref())?;
    let (prompt, session) = request.prompt()?;
    let files = request.files()?;
    let requested = request.chat.token_limit()?;
    // The session's bounded history, injected ahead of the prompt. A server
    // with no sessions directory, a request with no session id, and a session
    // with no history all inject nothing — so a first turn is exactly the
    // single-turn prompt of before.
    let history = match session
        .as_deref()
        .and_then(|id| nina.sessions.as_ref().map(|s| (s, id)))
    {
        Some((memory, id)) if crate::session_memory::SessionMemory::valid_session(id) => {
            memory.history(id).map_err(|e| {
                ApiError::new(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "internal_error",
                    format!("reading session '{id}': {e}"),
                )
            })?
        }
        _ => crate::session_memory::History {
            turns: Vec::new(),
            dropped: 0,
            bytes: 0,
        },
    };
    let subnext_ctx = match nina.subnext.as_ref() {
        Some(bridge) => bridge.plan(&prompt).await.map_err(|e| {
            ApiError::new(
                StatusCode::INTERNAL_SERVER_ERROR,
                "internal_error",
                format!("reading subnext memory: {e}"),
            )
        })?,
        None => String::new(),
    };
    let mut rendered = history.render();
    if !subnext_ctx.is_empty() {
        let block = format!("[subnext memory]\n{subnext_ctx}\n[end of subnext memory]\n");
        if rendered.is_empty() {
            rendered = block;
        } else {
            rendered = format!("{block}{rendered}");
        }
    }
    let report = nina
        .complete(&resolved, &files, &prompt, requested, &rendered)
        .await?;
    if let Some(bridge) = nina.subnext.as_ref() {
        let answer = report["answer"].as_str().unwrap_or("");
        bridge.ingest_turn(&prompt, answer).await.map_err(|e| {
            ApiError::new(
                StatusCode::INTERNAL_SERVER_ERROR,
                "internal_error",
                format!("writing subnext memory: {e}"),
            )
        })?;
    }
    // The turn is appended after the answer, so a crash mid-turn never
    // records a question whose answer was lost.
    if let (Some(memory), Some(id)) = (nina.sessions.as_ref(), session.as_deref()) {
        for (role, text) in request.client_history() {
            memory
                .record(
                    id,
                    crate::session_memory::Turn {
                        role,
                        text,
                        ts: created_now(),
                    },
                )
                .map_err(|e| {
                    ApiError::new(
                        StatusCode::INTERNAL_SERVER_ERROR,
                        "internal_error",
                        format!("writing session '{id}': {e}"),
                    )
                })?;
        }
        let answer = report["answer"].as_str().unwrap_or("").to_string();
        memory
            .record(
                id,
                crate::session_memory::Turn {
                    role: crate::session_memory::Role::User,
                    text: prompt.clone(),
                    ts: created_now(),
                },
            )
            .map_err(|e| {
                ApiError::new(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "internal_error",
                    format!("writing session '{id}': {e}"),
                )
            })?;
        memory
            .record(
                id,
                crate::session_memory::Turn {
                    role: crate::session_memory::Role::Assistant,
                    text: answer,
                    ts: created_now(),
                },
            )
            .map_err(|e| {
                ApiError::new(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "internal_error",
                    format!("writing session '{id}': {e}"),
                )
            })?;
    }
    let id = format!("chatcmpl-{}", seed());
    let created = unix_seconds();
    if request.chat.stream {
        let text = report["answer"].as_str().unwrap_or("").to_string();
        let finish = report["finish"].as_str().unwrap_or("stop");
        let mut closing = chunk_payload(&id, &request.model, created, None, None, Some(finish));
        closing["nina_modules"] = provenance(&report);
        let events = [
            chunk_event(&id, &request.model, created, None, Some("assistant"), None),
            chunk_event(&id, &request.model, created, Some(&text), None, None),
            Event::default().data(closing.to_string()),
            Event::default().data("[DONE]"),
        ];
        return Ok(Sse::new(tokio_stream::iter(
            events.map(Ok::<_, std::convert::Infallible>),
        ))
        .into_response());
    }
    Ok(Json(response_body(&request.model, &report, &id, created)).into_response())
}

async fn models(State(nina): State<Arc<NinaModules>>) -> Json<ModelList> {
    Json(ModelList {
        object: "list",
        data: nina
            .model_ids()
            .into_iter()
            .map(|id| ModelCard {
                id,
                object: "model",
                owned_by: "nina",
            })
            .collect(),
    })
}

async fn health(State(nina): State<Arc<NinaModules>>) -> Json<Value> {
    Json(json!({"status": "ok", "backend": "nina-modules", "experts": nina.experts.len()}))
}

async fn info(State(nina): State<Arc<NinaModules>>) -> Json<Value> {
    Json(nina.info())
}

/// Serve the store until shutdown.
pub(super) async fn serve(args: &Args, store: &Path) -> Result<(), Box<dyn std::error::Error>> {
    if !(1..=64).contains(&args.max_batch) {
        return Err(Error::Format(
            "Nina module serving requires --max-batch between 1 and 64".into(),
        )
        .into());
    }
    let native_opts = args.nina_stream_native.then_some(NativeStreamOptions {
        repetition_penalty: args.nina_repetition_penalty,
        no_repeat_ngram_size: args.nina_no_repeat_ngram,
        threads: args.nina_threads,
    });
    let decoder = if native_opts.is_some() {
        args.nina_decoder.as_deref()
    } else {
        Some(args.nina_decoder.as_deref().ok_or_else(|| {
            Error::Format(
                "--nina-modules needs --nina-decoder (the Unifur dblocks binary) or --nina-stream-native"
                    .into(),
            )
        })?)
    };
    let root = args
        .nina_root
        .clone()
        .unwrap_or_else(|| std::env::temp_dir().join(format!("peregrine-nina-{}", args.port)));
    let sessions = args.nina_sessions.as_ref().map(|dir| {
        crate::session_memory::SessionMemory::new(
            dir.clone(),
            args.nina_session_bytes.unwrap_or(4096),
        )
    });
    if let Some(memory) = sessions.as_ref() {
        eprintln!(
            "peregrine-serve: Nina sessions {} (at most {} bytes of history per prompt)",
            memory.dir().display(),
            args.nina_session_bytes.unwrap_or(4096)
        );
    }
    let subnext = match args.nina_subnext_store.as_ref() {
        Some(store_path) => {
            let dcr = args.nina_subnext_dcr.as_deref().ok_or_else(|| {
                Error::Format("--nina-subnext-store requires --nina-subnext-dcr".into())
            })?;
            eprintln!(
                "peregrine-serve: Nina Subnext unlimited memory {} (budget {} tokens)",
                store_path.display(),
                args.nina_subnext_budget
            );
            Some(SubnextBridge::new(
                store_path.clone(),
                dcr,
                args.nina_subnext_budget,
            )?)
        }
        None => None,
    };
    let nina = NinaModules::load(
        store,
        NinaEngineOptions {
            decoder,
            native: native_opts,
        },
        root,
        args.nina_threshold,
        args.max_tokens,
        args.max_batch,
        sessions,
    )?
    .with_subnext(subnext);
    eprintln!(
        "peregrine-serve: Nina module store {} (mode {}, manifest sha256 {}, {} expert(s))",
        nina.store.display(),
        if nina.native.is_some() {
            "native-stream"
        } else {
            "dblocks-subprocess"
        },
        nina.manifest_sha256,
        nina.experts.len()
    );
    let api_key = args.api_key.as_deref().map(Arc::<str>::from);
    let app = Router::new()
        .route("/v1/models", get(models))
        .route("/v1/chat/completions", post(completions))
        .route_layer(middleware::from_fn_with_state(api_key, http::authorize))
        .route("/health", get(health))
        .route("/info", get(info))
        .layer(DefaultBodyLimit::max(MAX_BODY_BYTES))
        .with_state(Arc::new(nina));
    let listener = bind(&args.host, args.port).await?;
    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await?;
    Ok(())
}

fn format_episodic_evidence(raw_json: &str) -> Option<String> {
    let trimmed = raw_json.trim();
    if trimmed.is_empty() {
        return None;
    }
    let items: Vec<Value> = serde_json::from_str(trimmed).ok()?;
    if items.is_empty() {
        return None;
    }
    let mut lines = vec!["# ACTIVE CONTEXT (episodic evidence fallback)".to_string()];
    for item in items {
        let text = item
            .get("text")
            .and_then(Value::as_str)
            .map(str::trim)
            .unwrap_or("");
        if text.is_empty() {
            continue;
        }
        let id = item.get("id").and_then(Value::as_str).unwrap_or("evid");
        let span = item
            .get("provenance")
            .and_then(|p| p.get("path"))
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty());
        match span {
            Some(path) => lines.push(format!("[{id}] {text} · span={path}")),
            None => lines.push(format!("[{id}] {text}")),
        }
    }
    if lines.len() > 1 {
        Some(lines.join("\n"))
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn store(dir: &Path) -> std::io::Result<()> {
        std::fs::create_dir_all(dir)?;
        std::fs::write(
            dir.join("manifest.json"),
            json!({
                "format_version": 1,
                "base_digest": "b".repeat(64),
                "student_config": {"context": 64},
                "domains": [
                    {"module": {"group": "coding", "key": "jsts"}, "contract_domain": "coding/js_ts", "module_digest": "1".repeat(64)},
                    {"module": {"group": "coding", "key": "rust"}, "contract_domain": "coding/rust", "module_digest": "2".repeat(64)},
                    {"module": {"group": "cybersecurity", "key": "web_security"}, "contract_domain": "cybersecurity/web_security", "module_digest": "3".repeat(64)},
                ],
            })
            .to_string(),
        )
    }

    fn scratch(name: &str) -> PathBuf {
        std::env::temp_dir().join(format!(
            "peregrine-nina-modules-{name}-{}",
            std::process::id()
        ))
    }

    fn loaded(
        name: &str,
        decoder: &Path,
    ) -> Result<(PathBuf, NinaModules), Box<dyn std::error::Error>> {
        let dir = scratch(name);
        store(&dir.join("store"))?;
        let nina = NinaModules::load(
            &dir.join("store"),
            NinaEngineOptions {
                decoder: Some(decoder),
                native: None,
            },
            dir.join("root"),
            Some(0.6),
            16,
            2,
            None,
        )?;
        Ok((dir, nina))
    }

    fn status(result: Result<Resolved, ApiError>) -> Option<StatusCode> {
        result.err().map(|e| e.status)
    }

    #[test]
    fn model_ids_and_domains_resolve_to_the_decoder_domain(
    ) -> Result<(), Box<dyn std::error::Error>> {
        let (dir, nina) = loaded("resolve", Path::new("/bin/sh"))?;
        assert_eq!(
            nina.model_ids(),
            [
                "nina/auto",
                "nina/coding/js_ts",
                "nina/coding/rust",
                "nina/cybersecurity/web_security"
            ]
        );
        let domain =
            |model: &str, field: Option<&str>| nina.resolve(model, field).map(|r| r.domain);
        assert_eq!(domain("nina/auto", None).ok().as_deref(), Some("auto"));
        assert_eq!(domain("nina", None).ok().as_deref(), Some("auto"));
        assert_eq!(
            domain("nina/coding/rust", None).ok().as_deref(),
            Some("coding/rust")
        );
        assert_eq!(
            domain("nina/coding/jsts", None).ok().as_deref(),
            Some("coding/js_ts"),
            "registry spelling"
        );
        assert_eq!(
            domain("nina/auto", Some("cybersecurity/web_security"))
                .ok()
                .as_deref(),
            Some("cybersecurity/web_security")
        );
        assert_eq!(
            domain("nina/coding/rust", Some("auto")).ok().as_deref(),
            Some("coding/rust")
        );
        assert_eq!(
            domain("nina/coding/rust", Some("coding/rust"))
                .ok()
                .as_deref(),
            Some("coding/rust")
        );
        assert_eq!(
            status(nina.resolve("nina/coding/go", None)),
            Some(StatusCode::NOT_FOUND)
        );
        assert_eq!(
            status(nina.resolve("gpt-4o", None)),
            Some(StatusCode::NOT_FOUND)
        );
        assert_eq!(
            status(nina.resolve("nina/auto", Some("coding/go"))),
            Some(StatusCode::BAD_REQUEST)
        );
        assert_eq!(
            status(nina.resolve("nina/coding/rust", Some("cybersecurity/web_security"))),
            Some(StatusCode::BAD_REQUEST)
        );
        std::fs::remove_dir_all(dir)?;
        Ok(())
    }

    #[test]
    fn omni_request_without_model_defaults_to_auto() -> Result<(), Box<dyn std::error::Error>> {
        let mut body = json!({
            "messages": [{"role": "user", "content": "Reply with exactly: ok"}],
            "max_tokens": 16, "temperature": 0.0, "top_p": 0.95, "tool_choice": "none"
        });
        let request: Request = serde_json::from_value(body.clone())?;
        assert_eq!(request.model, "nina/auto");
        assert_eq!(
            request.prompt().map_err(|e| e.message)?.0,
            "Reply with exactly: ok"
        );

        body["model"] = json!("nina/coding/rust");
        assert_eq!(
            serde_json::from_value::<Request>(body.clone())?.model,
            "nina/coding/rust"
        );
        body["model"] = Value::Null;
        assert!(serde_json::from_value::<Request>(body).is_err());
        Ok(())
    }

    #[test]
    fn requests_take_one_user_message_and_bounded_file_hints(
    ) -> Result<(), Box<dyn std::error::Error>> {
        let request: Request = serde_json::from_value(json!({
            "model": "nina/auto",
            "domain_files": ["src/main.rs"],
            "messages": [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "fix it"}],
        }))?;
        let (prompt, session) = request.prompt().map_err(|e| e.message)?;
        assert_eq!(prompt, "Be brief.\n\nfix it");
        assert!(session.is_none(), "no session field is no session");
        assert_eq!(request.files().ok(), Some(vec!["src/main.rs".to_string()]));
        let history: Request = serde_json::from_value(json!({
            "model": "nina/auto",
            "messages": [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}, {"role": "user", "content": "c"}],
        }))?;
        // A real conversation is now accepted: the earlier turns are folded
        // into the session, and the prompt is the trailing question alone.
        let (prompt, _) = history.prompt().map_err(|e| e.message)?;
        assert_eq!(prompt, "c");
        assert_eq!(history.client_history().len(), 2);
        let control: Request = serde_json::from_value(json!({
            "model": "nina/auto", "domain_files": ["a\nb"], "messages": [{"role": "user", "content": "x"}],
        }))?;
        assert!(control.files().is_err());
        Ok(())
    }

    #[test]
    fn decoder_arguments_keep_free_text_in_one_argument() -> Result<(), Box<dyn std::error::Error>>
    {
        let (dir, nina) = loaded("args", Path::new("/bin/sh"))?;
        let args = nina.decoder_args(
            &Resolved {
                domain: "auto".into(),
            },
            &["--root=/etc".to_string()],
            "--json --modules /x",
            8,
        );
        assert_eq!(&args[..2], ["nina", "chat"]);
        assert!(args.contains(&"--domain=auto".to_string()));
        assert!(args.contains(&"--route-threshold=0.6".to_string()));
        assert!(args.contains(&"--domain-file=--root=/etc".to_string()));
        assert_eq!(
            args.last().map(String::as_str),
            Some("--prompt=--json --modules /x")
        );
        std::fs::remove_dir_all(dir)?;
        Ok(())
    }

    fn report(nina: &NinaModules, digest: &str) -> Value {
        json!({
            "schema": "nina-chat/1",
            "answer": "ok",
            "answer_tokens": 2,
            "prompt_tokens": 9,
            "finish": "stop",
            "context": {"source": "none (bare prompt)", "hits": 0},
            "served_by": {
                "manifest_sha256": nina.manifest_sha256,
                "base_digest": nina.base_digest,
                "experts": [{"contract_domain": "coding/rust", "module_digest": digest}],
                "selection": {"mode": "explicit"},
            },
        })
    }

    #[test]
    fn reports_from_another_store_or_expert_are_refused() -> Result<(), Box<dyn std::error::Error>>
    {
        let (dir, nina) = loaded("report", Path::new("/bin/sh"))?;
        let good = report(&nina, &"2".repeat(64));
        let checked = nina
            .check_report(good.to_string().as_bytes())
            .map_err(|e| e.message)?;
        let body = response_body("nina/coding/rust", &checked, "chatcmpl-1", 7);
        assert_eq!(body["choices"][0]["message"]["content"], "ok");
        assert_eq!(body["usage"]["total_tokens"], 11);
        assert_eq!(
            body["nina_modules"]["experts"][0]["contract_domain"],
            "coding/rust"
        );
        assert_eq!(body["nina_modules"]["context"]["hits"], 0);
        let wrong_expert = report(&nina, &"9".repeat(64));
        assert!(nina
            .check_report(wrong_expert.to_string().as_bytes())
            .is_err());
        let mut wrong_store = good.clone();
        wrong_store["served_by"]["manifest_sha256"] = json!("0".repeat(64));
        assert!(nina
            .check_report(wrong_store.to_string().as_bytes())
            .is_err());
        assert!(nina.check_report(b"not json").is_err());
        std::fs::remove_dir_all(dir)?;
        Ok(())
    }

    #[tokio::test]
    async fn a_fake_decoder_is_run_with_the_resolved_domain(
    ) -> Result<(), Box<dyn std::error::Error>> {
        let dir = scratch("fake");
        std::fs::create_dir_all(&dir)?;
        let manifest_sha = {
            store(&dir.join("store"))?;
            peregrine_core::sha256::sha256_hex(&std::fs::read(dir.join("store/manifest.json"))?)
        };
        // The fake decoder echoes its arguments inside a valid report.
        let script = dir.join("dblocks");
        std::fs::write(
            &script,
            format!(
                "#!/bin/sh\nprintf '{{\"schema\":\"nina-chat/1\",\"answer\":\"%s\",\"answer_tokens\":1,\"prompt_tokens\":3,\"finish\":\"stop\",\"served_by\":{{\"manifest_sha256\":\"{manifest_sha}\",\"base_digest\":\"{}\",\"experts\":[]}}}}' \"$6\"\n",
                "b".repeat(64)
            ),
        )?;
        let chmod = std::process::Command::new("chmod")
            .arg("+x")
            .arg(&script)
            .status()?;
        assert!(chmod.success());
        let nina = NinaModules::load(
            &dir.join("store"),
            NinaEngineOptions {
                decoder: Some(&script),
                native: None,
            },
            dir.join("root"),
            None,
            16,
            1,
            None,
        )?;
        let resolved = nina
            .resolve("nina/coding/rust", None)
            .map_err(|e| e.message)?;
        let report = nina
            .complete(&resolved, &[], "hello", Some(4), "")
            .await
            .map_err(|e| e.message)?;
        assert_eq!(report["answer"], "--domain=coding/rust");
        let too_long = nina
            .complete(&resolved, &[], &"x".repeat(60), Some(8), "")
            .await;
        assert_eq!(
            too_long.err().map(|e| e.status),
            Some(StatusCode::PAYLOAD_TOO_LARGE)
        );
        std::fs::remove_dir_all(dir)?;
        Ok(())
    }

    /// The same store, with a window wide enough for an injected
    /// transcript (the default fixture's 64-byte window is deliberately
    /// narrow, which is what the oversized-prompt test measures).
    fn wide_store(dir: &Path, context: usize) -> Result<(), Box<dyn std::error::Error>> {
        std::fs::create_dir_all(dir)?;
        std::fs::write(
            dir.join("manifest.json"),
            json!({
                "format_version": 1,
                "base_digest": "b".repeat(64),
                "student_config": {"context": context},
                "domains": [
                    {"module": {"group": "coding", "key": "rust"}, "contract_domain": "coding/rust", "module_digest": "2".repeat(64)},
                ],
            })
            .to_string(),
        )?;
        Ok(())
    }

    /// A fake decoder that echoes the assembled `--prompt` argument, so a
    /// test can see exactly what the server handed the model.
    fn echo_prompt_decoder(dir: &Path) -> Result<PathBuf, Box<dyn std::error::Error>> {
        let manifest_sha = {
            wide_store(&dir.join("store"), 64 * 1024)?;
            peregrine_core::sha256::sha256_hex(&std::fs::read(dir.join("store/manifest.json"))?)
        };
        let script = dir.join("dblocks");
        std::fs::write(
            &script,
            format!(
                "#!/bin/sh\nprintf '{{\"schema\":\"nina-chat/1\",\"answer\":\"%s\",                 \"answer_tokens\":1,\"prompt_tokens\":3,\"finish\":\"stop\",                 \"served_by\":{{\"manifest_sha256\":\"{manifest_sha}\",\
                 \"base_digest\":\"{}\",\"experts\":[]}}}}' \"$8\" | tr -d '\\n'\n",
                "b".repeat(64)
            ),
        )?;
        let chmod = std::process::Command::new("chmod")
            .arg("+x")
            .arg(&script)
            .status()?;
        assert!(chmod.success());
        Ok(script)
    }

    /// The same fixture, but with a durable session store attached.
    fn loaded_with_sessions(
        budget: usize,
        tag: &str,
    ) -> Result<(PathBuf, NinaModules), Box<dyn std::error::Error>> {
        let dir = scratch(tag);
        let script = echo_prompt_decoder(&dir)?;
        let nina = NinaModules::load(
            &dir.join("store"),
            NinaEngineOptions {
                decoder: Some(&script),
                native: None,
            },
            dir.join("root"),
            None,
            1024,
            1,
            Some(crate::session_memory::SessionMemory::new(
                dir.join("sessions"),
                budget,
            )),
        )?;
        Ok((dir, nina))
    }

    /// A request with a session id gets the session's bounded history
    /// injected ahead of its prompt, and the turn is appended afterwards — the
    /// multi-turn contract the single-turn mode did not have.
    #[tokio::test]
    async fn a_session_injects_history_ahead_of_the_question(
    ) -> Result<(), Box<dyn std::error::Error>> {
        let (dir, nina) = loaded_with_sessions(4096, "session-history")?;
        let sessions = nina.sessions.as_ref().ok_or("no sessions attached")?;
        for (role, text) in [
            (crate::session_memory::Role::User, "what is the server ip?"),
            (crate::session_memory::Role::Assistant, "10.0.4.12"),
        ] {
            sessions.record(
                "chat",
                crate::session_memory::Turn {
                    role,
                    text: text.into(),
                    ts: 1,
                },
            )?;
        }
        let resolved = nina.resolve("nina/auto", None).map_err(|e| e.message)?;
        let history = sessions.history("chat")?.render();
        let report = nina
            .complete(&resolved, &[], "and the gateway?", Some(8), &history)
            .await
            .map_err(|e| e.message)?;
        let prompt = report["answer"]
            .as_str()
            .ok_or("the decoder reported no prompt")?;
        assert!(prompt.contains("what is the server ip?"), "{prompt}");
        assert!(prompt.contains("10.0.4.12"), "{prompt}");
        assert!(prompt.contains("and the gateway?"), "{prompt}");
        // The history comes first: a prefix, not a suffix.
        let history_at = prompt
            .find("what is the server ip?")
            .ok_or("no history in the prompt")?;
        let question_at = prompt
            .find("and the gateway?")
            .ok_or("no question in the prompt")?;
        assert!(
            history_at < question_at,
            "history must precede the question"
        );
        std::fs::remove_dir_all(dir)?;
        Ok(())
    }

    /// A server with sessions still serves a single turn with nothing
    /// injected: the first request of a conversation is unchanged.
    #[tokio::test]
    async fn a_first_turn_injects_nothing() -> Result<(), Box<dyn std::error::Error>> {
        let (dir, nina) = loaded_with_sessions(4096, "session-first")?;
        let resolved = nina
            .resolve("nina/coding/rust", None)
            .map_err(|e| e.message)?;
        let report = nina
            .complete(&resolved, &[], "hello", Some(4), "")
            .await
            .map_err(|e| e.message)?;
        assert_eq!(report["answer"], "--prompt=hello");
        std::fs::remove_dir_all(dir)?;
        Ok(())
    }

    /// The session turns are durable: what a request recorded is what the
    /// next request's history holds, after the server is gone.
    #[test]
    fn recorded_turns_survive_the_server() -> Result<(), Box<dyn std::error::Error>> {
        let (dir, nina) = loaded_with_sessions(4096, "session-durable")?;
        let sessions = nina.sessions.as_ref().ok_or("no sessions attached")?;
        for (role, text) in [
            (crate::session_memory::Role::User, "what is the server ip?"),
            (crate::session_memory::Role::Assistant, "10.0.4.12"),
        ] {
            sessions.record(
                "chat",
                crate::session_memory::Turn {
                    role,
                    text: text.into(),
                    ts: 1,
                },
            )?;
        }
        drop(nina);
        // A fresh store over the same directory reads the same history.
        let reopened = crate::session_memory::SessionMemory::new(dir.join("sessions"), 4096);
        let history = reopened.history("chat")?;
        assert_eq!(history.turns.len(), 2);
        assert!(history.render().contains("10.0.4.12"));
        std::fs::remove_dir_all(dir)?;
        Ok(())
    }

    #[test]
    fn native_stream_rejects_missing_engine_and_invalid_penalties(
    ) -> Result<(), Box<dyn std::error::Error>> {
        let dir = scratch("native-validate");
        store(&dir.join("store"))?;
        let missing = NinaModules::load(
            &dir.join("store"),
            NinaEngineOptions {
                decoder: None,
                native: None,
            },
            dir.join("root"),
            None,
            16,
            1,
            None,
        );
        assert!(missing.is_err());
        let bad_penalty = NinaModules::load(
            &dir.join("store"),
            NinaEngineOptions {
                decoder: None,
                native: Some(NativeStreamOptions {
                    repetition_penalty: 0.5,
                    no_repeat_ngram_size: 4,
                    threads: 2,
                }),
            },
            dir.join("root"),
            None,
            16,
            1,
            None,
        );
        assert!(bad_penalty.is_err());
        std::fs::remove_dir_all(dir)?;
        Ok(())
    }

    #[test]
    fn format_episodic_evidence_handles_prose_and_empty() {
        assert_eq!(format_episodic_evidence(""), None);
        assert_eq!(format_episodic_evidence("[]"), None);
        assert_eq!(format_episodic_evidence("not json"), None);
        let sample = r#"[{"version":1,"id":"evid_1","text":"Remember that codename is Kestrel-42.","score":2.0,"provenance":{"source":"subnext","path":"s_abc"}}]"#;
        let out = format_episodic_evidence(sample);
        assert_eq!(
            out.as_deref(),
            Some("# ACTIVE CONTEXT (episodic evidence fallback)\n[evid_1] Remember that codename is Kestrel-42. · span=s_abc")
        );
    }
}
