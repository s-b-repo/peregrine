//! peregrine-serve — a native, OpenAI-compatible HTTP server for the peregrine
//! engine (axum/tokio). Exposes `POST /v1/chat/completions` (streaming SSE and
//! non-streaming), `GET /v1/models`, and `GET /health`.
//!
//! Design & safety:
//! - A single [`batch`] engine thread owns the model and continuously batches all
//!   in-flight requests (one decode token per active sequence per step), so
//!   concurrent requests share expert reads instead of serializing behind a lock.
//!   Each handler submits a request and streams decoded token deltas back over an
//!   async channel.
//! - No panics anywhere (deny-lints below); every error becomes an OpenAI-shaped
//!   JSON body. Binds `127.0.0.1` by default; optional bearer `--api-key`;
//!   `max_tokens` and prompt-length caps; graceful Ctrl-C shutdown.

#![forbid(unsafe_code)]
#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

mod batch;
mod envelope;
mod http;
mod identity;
mod jsonmask;
mod kvstore;
mod memo;
mod nina_modules;
mod omni;
mod parity;
mod session_memory;
mod sptc;
mod status;
mod tok;
mod tools;

use std::path::PathBuf;
use std::sync::Arc;

use axum::extract::{rejection::JsonRejection, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{middleware, Json, Router};
use batch::{EngineHandle, EngineOut, EngineRequest, FinishReason, Priority};
use clap::{CommandFactory, Parser};
use peregrine_core::Error;
use peregrine_model::{Model, Sampler};
use serde::{Deserialize, Serialize};
use tok::TokenBackend;
use tokio::sync::{mpsc, Semaphore};
use tokio_stream::wrappers::ReceiverStream;

/// CLI configuration.
#[derive(Parser, Clone)]
#[command(
    name = "peregrine-serve",
    about = "OpenAI-compatible server for peregrine"
)]
struct Args {
    /// Model directory (config.json + *.safetensors + tokenizer.json). Falls back to $COLI_MODEL.
    #[arg(long, conflicts_with = "omni_suite")]
    model: Option<PathBuf>,
    /// Serve trained checkpoints from an Omni suite bundle.
    #[arg(long, value_name = "BUNDLE")]
    omni_suite: Option<PathBuf>,
    /// Omni binary for the suite. Defaults to runtime/omni in the suite artifact root.
    #[arg(long, requires = "omni_suite")]
    omni_bin: Option<PathBuf>,
    /// Suite artifact root. Defaults to BUNDLE/artifacts.
    #[arg(long, requires = "omni_suite")]
    suite_artifacts: Option<PathBuf>,
    /// A Subnext store for the suite's evidence routes.
    #[arg(long, requires = "omni_suite")]
    context_store: Option<PathBuf>,
    /// Serve a Nina expert-module store (shared base + per-language and
    /// per-security-field experts) through the Unifur decoder. Model ids:
    /// `nina/auto`, `nina/<box>/<key>`; see docs/serving.md.
    #[arg(long, value_name = "STORE", conflicts_with_all = ["omni_suite", "model"])]
    nina_modules: Option<PathBuf>,
    /// The Unifur `dblocks` binary that composes and decodes (required with
    /// --nina-modules unless --nina-stream-native is set).
    #[arg(long, value_name = "PATH", requires = "nina_modules")]
    nina_decoder: Option<PathBuf>,
    /// Serve a `unifur-modules/1` store natively via layer-by-layer off-disk
    /// streaming (`NinaModuleStreamer`) instead of shelling out to `dblocks`.
    #[arg(long, requires = "nina_modules")]
    nina_stream_native: bool,
    /// Multiplicative repetition penalty for `--nina-stream-native` (1.0 = off).
    #[arg(long, value_name = "P", requires = "nina_stream_native", default_value_t = 1.0)]
    nina_repetition_penalty: f32,
    /// Block repeated generated n-grams of length N in `--nina-stream-native` (0 = off).
    #[arg(long, value_name = "N", requires = "nina_stream_native", default_value_t = 0)]
    nina_no_repeat_ngram: usize,
    /// Thread hint passed to `NinaModuleStreamer` in `--nina-stream-native`.
    #[arg(long, value_name = "N", requires = "nina_stream_native", default_value_t = 4)]
    nina_threads: usize,
    /// Directory for the decoder's chained chat log and stop marker.
    /// Defaults to `peregrine-nina-<port>` in the temp directory.
    #[arg(long, value_name = "DIR", requires = "nina_modules")]
    nina_root: Option<PathBuf>,
    /// Auto-routing confidence below which the shared base serves alone
    /// (the decoder's default, 0.55, when unset).
    #[arg(long, value_name = "P", requires = "nina_modules")]
    nina_threshold: Option<f64>,
    /// Directory for durable conversation memory: one turn file per session
    /// id, injectable into later prompts. Without it, each request is a
    /// single turn and nothing is persisted.
    #[arg(long, value_name = "DIR", requires = "nina_modules")]
    nina_sessions: Option<PathBuf>,
    /// Bytes of a session's history injected into one prompt (default 4096).
    #[arg(long, value_name = "N", requires = "nina_modules")]
    nina_session_bytes: Option<usize>,
    /// Maximum bytes retained on disk per session turn file (default
    /// `max(16 * --nina-session-bytes, 1 MiB)`; always keeps the newest turn).
    #[arg(long, value_name = "N", requires = "nina_sessions")]
    nina_session_retention_bytes: Option<usize>,
    /// Subnext tamper-evident container directory for unlimited persistent
    /// memory (relevance-ranked retrieval into a bounded attention window).
    #[arg(long, value_name = "DIR", requires = "nina_modules")]
    nina_subnext_store: Option<PathBuf>,
    /// Path to the Subnext `dcr` binary (required with --nina-subnext-store).
    #[arg(long, value_name = "PATH", requires = "nina_subnext_store")]
    nina_subnext_dcr: Option<PathBuf>,
    /// Subnext `B_attention` retrieval token budget per request (default 256).
    #[arg(long, value_name = "N", requires = "nina_subnext_store", default_value_t = 256)]
    nina_subnext_budget: usize,
    /// Bind host (default localhost for safety).
    #[arg(long, default_value = "127.0.0.1")]
    host: String,
    /// Bind port.
    #[arg(long, default_value_t = 8080)]
    port: u16,
    /// Require this bearer token on API requests when set.
    #[arg(
        long,
        env = "PEREGRINE_API_KEY",
        hide_env_values = true,
        value_parser = clap::builder::NonEmptyStringValueParser::new()
    )]
    api_key: Option<String>,
    /// Hard cap on generated tokens per request.
    #[arg(long, default_value_t = 1024)]
    max_tokens: usize,
    /// Hard cap on prompt tokens per request.
    #[arg(long, default_value_t = 8192)]
    max_prompt_tokens: usize,
    /// Public model id for a native checkpoint. Defaults to its directory name.
    #[arg(long)]
    model_id: Option<String>,
    /// Max sequences per batched step, or max concurrent Omni workers in suite mode.
    #[arg(long, default_value_t = 32)]
    max_batch: usize,
    /// Benchmark the tokenizer backends on a text file and exit: encodes the
    /// file through the gigatoken tokenizer, reports MB/s. Needs
    /// `<model>/tokenizer.json`; no model weights are loaded.
    #[arg(long, value_name = "TEXT_FILE", conflicts_with = "omni_suite")]
    bench_tokenizer: Option<PathBuf>,
    /// Server-hosted tools (`--host-tool tokenize`, repeatable): tools the
    /// server executes itself when the model calls them, with sPTC running
    /// pure ones speculatively while the call is still streaming (see
    /// [`sptc`]). An unknown name is a boot error.
    #[arg(long, value_name = "NAME")]
    host_tool: Vec<String>,
    /// Refuse to start unless the model matches this serving manifest
    /// (weights, config, tokenizer, dtype signature, context; see
    /// docs/serving.md). Without it, startup is unchanged.
    #[arg(long, value_name = "MANIFEST_JSON", conflicts_with = "omni_suite")]
    serving_manifest: Option<PathBuf>,
    /// Force full SHA-256 weight verification when `--serving-manifest` is
    /// supplied, even if the manifest does not pin weight digests.
    #[arg(long)]
    verify_hashes: bool,
    /// Hash the model directory (full weight digests) into a serving manifest
    /// at this path and exit. Loads no weights into the engine.
    #[arg(long, value_name = "MANIFEST_JSON", conflicts_with = "omni_suite")]
    write_serving_manifest: Option<PathBuf>,
    /// Add a `peregrine` attribution object (model identity, inference profile,
    /// memo/prefix-cache/KV-store reuse) to every completion, `identity` to
    /// /health and `resources` to /metrics. Per request: `X-Peregrine-Attribution: 1`.
    #[arg(long)]
    attribution: bool,
    /// Admit at most N requests into the engine at once (memo hits excluded).
    #[arg(long, value_name = "N")]
    max_concurrent: Option<usize>,
    /// Refuse new requests (503) while resident memory is at or above this many MiB.
    #[arg(long, value_name = "MIB")]
    memory_budget_mb: Option<u64>,
    /// How long a request over --max-concurrent waits for a slot before a 503.
    #[arg(long, value_name = "MS", default_value_t = 0)]
    admission_wait_ms: u64,
    /// Write a durable lifecycle status record with a heartbeat to this path.
    #[arg(long, value_name = "PATH")]
    status_file: Option<PathBuf>,
    /// Heartbeat period for --status-file.
    #[arg(long, value_name = "SECS", default_value_t = 10)]
    status_interval_secs: u64,
    /// Print the derived lifecycle state of a status file as JSON and exit.
    #[arg(long, value_name = "PATH", conflicts_with = "parity_canary")]
    read_status: Option<PathBuf>,
    /// Print this binary's build provenance as JSON and exit.
    #[arg(long)]
    build_info: bool,
    /// Run the runtime parity canary on --model (greedy output with every KV,
    /// prefix-cache, KV-store and memo path on and off), print JSON, and exit
    /// non-zero on any divergence.
    #[arg(long, conflicts_with = "omni_suite")]
    parity_canary: bool,
    /// Tokens generated per prompt by --parity-canary.
    #[arg(long, value_name = "N", default_value_t = 8)]
    parity_tokens: usize,
}

/// Shared, cloneable server state.
#[derive(Clone)]
struct AppState {
    inner: Arc<Inner>,
}

struct Inner {
    engine: EngineHandle,
    tokenizer: Arc<TokenBackend>,
    encode_slots: Arc<Semaphore>,
    model_id: String,
    args: Args,
    /// Bounded exact response memo. Serves a byte-identical greedy request from a
    /// prior certified completion without entering the model. Deliberately *not*
    /// part of the engine: a memo hit must never become a KV boundary.
    memo: parking_lot::Mutex<memo::ResponseMemo>,
    /// `true` when the loaded model expects ChatML prompts (Qwen family), `false`
    /// for GLM's `[gMASK]<sop>` markup. Captured at load from the model's arch
    /// before it moves into the engine thread; selects `build_prompt`'s dialect.
    chatml_prompt: bool,
    /// The model's vocabulary size, captured at load like `chatml_prompt`.
    /// The encode boundary validates token ids against it: an id outside the
    /// vocabulary means tokenizer/model mismatch, and the model's embed
    /// lookup would otherwise clamp it to the last row — silently serving a
    /// different prompt than the client sent (see `encode_prompt`).
    vocab: usize,
    /// Admission budgets and refusal accounting (`--max-concurrent`,
    /// `--memory-budget-mb`). Admits everything when neither is set.
    envelope: Arc<envelope::Envelope>,
    /// Identity, build and profile facts for `/info` and attribution.
    info: ServerInfo,
    /// The sPTC shadow executor when tools are hosted, `None` — with zero
    /// footprint — otherwise. Hosted tools execute when the model's call
    /// closes; pure ones have already run speculatively while it streamed.
    sptc: Option<Arc<sptc::ShadowRepl>>,
}

/// What this server is: reported on `/info`, in `--attribution` fields and in
/// the status file.
struct ServerInfo {
    model_dir: PathBuf,
    /// Model identity JSON. Computed at startup when a feature needs it
    /// (manifest, attribution, status file), otherwise on the first `/info`.
    identity: tokio::sync::OnceCell<serde_json::Value>,
    /// The verified manifest's `{path_sha256, verified}` summary, if any.
    manifest: Option<serde_json::Value>,
    /// Server-wide inference profile (threads, cache modes, engine knobs).
    profile: serde_json::Value,
    /// `--status-file` run id, if any.
    run_id: Option<String>,
    started: std::time::Instant,
}

impl ServerInfo {
    /// The identity JSON, computing it (without hashing weights) on first use.
    async fn identity(&self, model_id: &str) -> serde_json::Value {
        self.identity
            .get_or_init(|| async {
                let dir = self.model_dir.clone();
                let id = model_id.to_string();
                match tokio::task::spawn_blocking(move || {
                    identity::ModelIdentity::compute(&dir, false)
                })
                .await
                {
                    Ok(Ok(ident)) => ident.to_json(&id),
                    Ok(Err(e)) => serde_json::json!({"id": id, "error": e.to_string()}),
                    Err(e) => serde_json::json!({"id": id, "error": e.to_string()}),
                }
            })
            .await
            .clone()
    }
}

// ---- OpenAI request/response shapes ----

#[derive(Deserialize)]
struct ChatRequest {
    #[serde(default)]
    messages: Vec<ChatMessage>,
    #[serde(default)]
    max_tokens: Option<usize>,
    #[serde(default)]
    max_completion_tokens: Option<usize>,
    #[serde(default)]
    temperature: Option<f32>,
    #[serde(default)]
    top_p: Option<f32>,
    /// Rank cutoff, the companion of `top_p`. Not an OpenAI field, but the one
    /// every client that talks to a Qwen or GLM endpoint sends, because those
    /// model cards publish `top_k` alongside `top_p` in their recommended
    /// settings. Accepting and ignoring it would have answered a different
    /// question than the caller asked.
    #[serde(default)]
    top_k: Option<u32>,
    #[serde(default)]
    stream: bool,
    /// Tool schemas, in OpenAI shape. Rendered into the system turn for the
    /// model (see [`tools::render_preamble`]) — GLM-5.2 does not read a `tools`
    /// field, it reads the markup its tokenizer has tokens for.
    #[serde(default)]
    tools: Option<Vec<tools::ToolDef>>,
    /// Accepted for compatibility. `"none"` suppresses the tool preamble;
    /// `"auto"`, `"required"`, and a named-function choice all render the same
    /// schemas, because forcing a call is a decoding constraint this engine
    /// does not implement — claiming otherwise would be worse than ignoring it.
    #[serde(default)]
    tool_choice: Option<serde_json::Value>,
    /// OpenAI `response_format: {"type": "..."}`. Only `"json_object"` is
    /// honoured (a per-token mask constrains the completion to a valid JSON
    /// object); `"text"` and an absent field are the historical default.
    /// `"json_schema"` is **refused with a 400**, not ignored: schema
    /// conformance is a decoding constraint this engine does not implement,
    /// and silently accepting it would answer a different question than the
    /// caller asked — the same rule `tool_choice` follows below.
    #[serde(default)]
    response_format: Option<serde_json::Value>,
}

/// The two `response_format` shapes this server distinguishes.
#[derive(Deserialize, Debug, Clone, Copy, PartialEq, Eq)]
#[serde(tag = "type", rename_all = "snake_case")]
enum ResponseFormat {
    /// Unconstrained text — the default, identical to an absent field.
    Text,
    /// Valid JSON object, enforced token-by-token (`jsonmask`).
    JsonObject,
}

impl ResponseFormat {
    /// bool form for the engine: true constrains to JSON, false is the
    /// historical default.
    fn parse_text(v: &serde_json::Value) -> Result<bool, ApiError> {
        Ok(Self::parse(v)? == ResponseFormat::JsonObject)
    }

    /// Validate a raw `response_format` value into this type, or explain
    /// why the request is refused. Unknown types and `json_schema` both
    /// fail here rather than falling back to text: a caller that asked for
    /// constrained JSON and got prose has no way to notice.
    fn parse(v: &serde_json::Value) -> Result<ResponseFormat, ApiError> {
        let kind = v
            .get("type")
            .and_then(|t| t.as_str())
            .ok_or_else(|| ApiError::bad_request("response_format needs a string `type` field"))?;
        match kind {
            "text" => Ok(ResponseFormat::Text),
            "json_object" => Ok(ResponseFormat::JsonObject),
            "json_schema" => Err(ApiError::bad_request(
                "response_format json_schema is not supported (schema conformance is a \
                 decoding constraint this engine does not implement); use json_object \
                 for a valid-JSON guarantee",
            )),
            other => Err(ApiError::bad_request(format!(
                "unsupported response_format type {other:?} (supported: text, json_object)"
            ))),
        }
    }
}

impl ChatRequest {
    fn token_limit(&self) -> Result<Option<usize>, ApiError> {
        match self.max_completion_tokens.or(self.max_tokens) {
            Some(0) => Err(ApiError::bad_request(
                "the completion token limit must be positive",
            )),
            limit => Ok(limit),
        }
    }
}

#[derive(Deserialize, Clone)]
struct ChatMessage {
    role: String,
    /// Absent, `null`, a string, or an array of content parts — every shape the
    /// OpenAI-compatible clients actually send. An assistant turn that is
    /// *only* tool calls carries no content at all, so this cannot be required.
    #[serde(default)]
    content: Option<MessageContent>,
    /// Assistant turns replaying the model's own calls.
    ///
    /// A `role: "tool"` turn's `tool_call_id` needs no field here: serde ignores
    /// unknown members, and the prompt form is positional — results render in
    /// the order they arrive, so nothing correlates them by id.
    #[serde(default)]
    tool_calls: Option<Vec<serde_json::Value>>,
}

/// The two content encodings OpenAI clients use, plus the parts form's
/// non-text members (images, files) which this text-only engine drops.
#[derive(Deserialize, Clone)]
#[serde(untagged)]
enum MessageContent {
    Text(String),
    Parts(Vec<ContentPart>),
}

#[derive(Deserialize, Clone)]
struct ContentPart {
    #[serde(default)]
    text: Option<String>,
}

impl ChatMessage {
    /// The message's text, with the parts form flattened. Non-text parts
    /// contribute nothing rather than a placeholder: a caption invented here
    /// would be indistinguishable to the model from something the user wrote.
    fn text(&self) -> String {
        match &self.content {
            None => String::new(),
            Some(MessageContent::Text(s)) => s.clone(),
            Some(MessageContent::Parts(ps)) => ps
                .iter()
                .filter_map(|p| p.text.as_deref())
                .collect::<Vec<_>>()
                .join(""),
        }
    }
}

#[derive(Serialize)]
struct ModelList {
    object: &'static str,
    data: Vec<ModelCard>,
}
#[derive(Serialize)]
struct ModelCard {
    id: String,
    object: &'static str,
    owned_by: &'static str,
}

// ---- error → OpenAI JSON ----

struct ApiError {
    status: StatusCode,
    message: String,
    kind: &'static str,
    /// Seconds for a `Retry-After` header; only resource-envelope refusals set it.
    retry_after: Option<u32>,
}
impl ApiError {
    fn new(status: StatusCode, kind: &'static str, message: impl Into<String>) -> ApiError {
        ApiError {
            status,
            kind,
            message: message.into(),
            retry_after: None,
        }
    }
    /// A resource-envelope refusal: 503 with `Retry-After`.
    fn refused(r: &envelope::Refusal) -> ApiError {
        ApiError {
            retry_after: Some(1),
            ..ApiError::new(
                StatusCode::SERVICE_UNAVAILABLE,
                "overloaded_error",
                r.message(),
            )
        }
    }
    fn bad_request(m: impl Into<String>) -> ApiError {
        ApiError::new(StatusCode::BAD_REQUEST, "invalid_request_error", m)
    }
    fn internal(m: impl Into<String>) -> ApiError {
        ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, "internal_error", m)
    }
}
impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let body = serde_json::json!({
            "error": { "message": self.message, "type": self.kind }
        });
        match self.retry_after {
            None => (self.status, Json(body)).into_response(),
            Some(secs) => (
                self.status,
                [(axum::http::header::RETRY_AFTER, secs.to_string())],
                Json(body),
            )
                .into_response(),
        }
    }
}
impl From<Error> for ApiError {
    fn from(e: Error) -> ApiError {
        ApiError::internal(e.to_string())
    }
}

/// Convert a tokenizer error into our error type — the one boundary that
/// needs it, kept in a single helper.
fn tk<T>(r: Result<T, peregrine_core::Error>) -> Result<T, ApiError> {
    r.map_err(|e| ApiError::internal(format!("tokenizer: {e}")))
}

/// Build the GLM-5.2 prompt from chat messages (no chat_template ships in the
/// tokenizer): `[gMASK]<sop>` then `<|role|>\n{content}` per turn, ending with
/// an empty `<|assistant|>` turn to generate into.
/// `tools` are rendered into the *first* system turn (GLM's own template puts
/// them there); a conversation with no system turn gets one, since a tools
/// block appended to a user turn reads to the model as the user quoting
/// schemas at it.
fn build_prompt(messages: &[ChatMessage], tools: &[tools::ToolDef], chatml: bool) -> String {
    if chatml {
        return build_prompt_chatml(messages, tools);
    }
    let mut s = String::from("[gMASK]<sop>");
    let preamble = if tools.is_empty() {
        String::new()
    } else {
        tools::render_preamble(tools)
    };
    let mut preamble_placed = preamble.is_empty();
    if !preamble_placed && !messages.iter().any(|m| m.role == "system") {
        s.push_str("<|system|>\n");
        s.push_str(preamble.trim_start_matches('\n'));
        preamble_placed = true;
    }
    for m in messages {
        let role = match m.role.as_str() {
            "system" => "<|system|>",
            "assistant" => "<|assistant|>",
            "user" => "<|user|>",
            // A tool result is an observation turn — the role the model was
            // trained to read results in, not a user message about one.
            "tool" => "<|observation|>",
            // unknown roles are treated as user content, never trusted as markup
            _ => "<|user|>",
        };
        s.push_str(role);
        s.push('\n');
        if m.role == "tool" {
            s.push_str("<tool_response>\n");
            s.push_str(&m.text());
            s.push_str("\n</tool_response>");
        } else {
            s.push_str(&m.text());
        }
        if m.role == "system" && !preamble_placed {
            s.push_str(&preamble);
            preamble_placed = true;
        }
        // An assistant turn that called tools replays as the markup it emitted.
        if m.role == "assistant" {
            if let Some(calls) = &m.tool_calls {
                s.push_str(&tools::render_assistant_calls(calls));
            }
        }
    }
    s.push_str("<|assistant|>\n");
    s
}

/// Build a ChatML prompt (Qwen family): `<|im_start|>role\n{content}<|im_end|>`
/// per turn, ending with an open `<|im_start|>assistant\n` to generate into.
/// GLM's `[gMASK]<sop>` markup is invalid here — feeding it to Qwen tokenizes to
/// stray control tokens and degenerates the output, which is the bug this fixes.
fn build_prompt_chatml(messages: &[ChatMessage], tools: &[tools::ToolDef]) -> String {
    let mut s = String::new();
    let preamble = if tools.is_empty() {
        String::new()
    } else {
        tools::render_preamble(tools)
    };
    let mut preamble_placed = preamble.is_empty();
    // A tools block with no system turn gets its own, so the model does not read
    // it as the user quoting schemas (same rule as the GLM path).
    if !preamble_placed && !messages.iter().any(|m| m.role == "system") {
        s.push_str("<|im_start|>system\n");
        s.push_str(preamble.trim_start_matches('\n'));
        s.push_str("<|im_end|>\n");
        preamble_placed = true;
    }
    for m in messages {
        let role = match m.role.as_str() {
            "system" => "system",
            "assistant" => "assistant",
            "tool" => "tool",
            _ => "user", // unknown roles are user content, never trusted as markup
        };
        s.push_str("<|im_start|>");
        s.push_str(role);
        s.push('\n');
        if m.role == "tool" {
            s.push_str("<tool_response>\n");
            s.push_str(&m.text());
            s.push_str("\n</tool_response>");
        } else {
            s.push_str(&m.text());
        }
        if m.role == "system" && !preamble_placed {
            s.push('\n');
            s.push_str(preamble.trim_start_matches('\n'));
            preamble_placed = true;
        }
        if m.role == "assistant" {
            if let Some(calls) = &m.tool_calls {
                s.push_str(&tools::render_assistant_calls(calls));
            }
        }
        s.push_str("<|im_end|>\n");
    }
    s.push_str("<|im_start|>assistant\n");
    // Pre-close the reasoning block — what the shipped chat_template.jinja
    // emits for `enable_thinking=false`.
    //
    // Without it the model opens `<think>` itself (Qwen3.5 is trained to) and
    // reasons, and this server's OutputFilter DROPS `<think>…</think>` by
    // design. A request whose budget runs out before `</think>` then returns
    // completion_tokens == max_tokens with an EMPTY string and no content
    // deltas: the model worked, every token was reasoning, the filter
    // discarded all of it. That is why the failure was content-dependent
    // rather than length-dependent — it tracks how long the model reasons, not
    // how long the prompt is — and why "/no_think" in the user text did
    // nothing, since the model's own opening tag is not the user's to suppress.
    //
    // `COLI_QWEN_THINK=1` restores reasoning for callers who want it and will
    // budget for it: with the filter dropping the block, a small max_tokens
    // spends the whole budget on text nobody sees.
    if !matches!(
        std::env::var("COLI_QWEN_THINK").as_deref(),
        Ok("1") | Ok("true")
    ) {
        s.push_str("<think>\n\n</think>\n\n");
    }
    s
}

/// The tool schemas this request should expose to the model, honouring
/// `tool_choice: "none"`.
fn active_tools(req: &ChatRequest) -> &[tools::ToolDef] {
    if req.tool_choice.as_ref().and_then(|v| v.as_str()) == Some("none") {
        return &[];
    }
    req.tools.as_deref().unwrap_or(&[])
}

/// A monotonically-unique-ish seed for the sampler without extra deps.
fn seed() -> u64 {
    use std::time::{SystemTime, UNIX_EPOCH};
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0x9E3779B9)
}

/// One request's sampling configuration, resolved and clamped.
///
/// A struct rather than three positional floats: `submit_request` and
/// `resolve_params` both carry it end to end, and a `(f32, f32, usize)` tuple is
/// exactly the shape a caller silently transposes.
#[derive(Clone, Copy, Debug)]
struct Sampling {
    temperature: f32,
    top_p: f32,
    /// `0` is off — see [`peregrine_model::Sampler::with_top_k`].
    top_k: usize,
}

/// Everything about a request that is not the prompt or the token budget,
/// bundled so the submit path stays under the argument ceiling as fields
/// accumulate (priority, class, attribution, and now `response_format`).
#[derive(Clone)]
struct GenReq {
    sampling: Sampling,
    priority: Priority,
    class: peregrine_model::TokenClass,
    attribution: Option<Arc<batch::RequestAttribution>>,
    /// Constrain the completion to a JSON object (`response_format`).
    json_object: bool,
}

/// Submit a request to the batch engine and return its token-id stream. The
/// caller decodes ids to text — incrementally for streaming, in one shot
/// otherwise — so the engine stays tokenizer-free and both paths share it.
fn submit_request(
    state: &AppState,
    ids: &[u32],
    max_new: usize,
    gen: GenReq,
) -> Result<mpsc::UnboundedReceiver<EngineOut>, ApiError> {
    // Unbounded on purpose: the engine thread emits into this channel for every
    // active sequence, so a bounded channel lets one connected-but-not-reading
    // client block the engine and freeze *every* concurrent stream. The queue is
    // bounded in practice by `max_new` token ids (kilobytes), and the handler
    // still paces the client.
    let (tx, rx) = mpsc::unbounded_channel::<EngineOut>();
    let prompt: Vec<i32> = ids.iter().map(|&x| x as i32).collect();
    let GenReq {
        sampling,
        priority,
        class,
        attribution,
        json_object,
    } = gen;
    let sampler =
        Sampler::new(sampling.temperature, sampling.top_p, seed()).with_top_k(sampling.top_k);
    state
        .inner
        .engine
        .submit(EngineRequest {
            prompt,
            max_new,
            sampler,
            out: tx,
            priority,
            class,
            attribution,
            json_object,
        })
        .map_err(|r| match r {
            // Backpressure, not failure: the backlog is at COLI_QUEUE_DEPTH and
            // the honest answer is "retry", not a queue that grows until the
            // client times out anyway.
            batch::SubmitRefused::Full => {
                state
                    .inner
                    .envelope
                    .refused_engine_queue
                    .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                ApiError::new(
                    StatusCode::SERVICE_UNAVAILABLE,
                    "overloaded_error",
                    "engine queue is full; retry later",
                )
            }
            batch::SubmitRefused::Down(m) => {
                ApiError::internal(format!("batch engine is not running: {m}"))
            }
        })?;
    Ok(rx)
}

/// Classify the workload from the tail of the last user message — the part of
/// the conversation the model is about to continue, so the best signal for
/// what routing distribution decode will see. The tail is capped at 512 chars
/// (classification is a ratio heuristic; more text doesn't sharpen it).
fn classify_request(messages: &[ChatMessage]) -> peregrine_model::TokenClass {
    // `match`, not `.map(..).unwrap_or_default()`: no-user-turn is a real case
    // here (a tools-only or system-only request), and the empty string is the
    // answer to it rather than a stand-in for one.
    let last_user = match messages.iter().rev().find(|m| m.role == "user") {
        Some(m) => m.text(),
        None => String::new(),
    };
    let last_user = last_user.as_str();
    let tail_start = last_user.len().saturating_sub(512);
    // step forward to a char boundary so the slice is valid UTF-8
    let mut start = tail_start;
    while start < last_user.len() && !last_user.is_char_boundary(start) {
        start += 1;
    }
    peregrine_model::classify_str(&last_user[start..])
}

/// The per-token text lookup the engine's JSON mask advances with. Captures
/// the tokenizer the HTTP side owns; the engine thread calls it at token rate
/// for `response_format` requests only.
fn json_tok_text(tokenizer: Arc<TokenBackend>) -> batch::TokText {
    std::sync::Arc::new(move |id: i32| {
        if id < 0 {
            // A padded or sentinel id has no text; the automaton rejects it.
            String::new()
        } else {
            tokenizer.token_text_or_empty(id as u32)
        }
    })
}

/// Parse an `X-Peregrine-Priority` header value into a [`Priority`]. Unknown
/// values fall back to `Normal` — a deliberately-lax mapping so a client can't
/// break admission by sending an unrecognized string.
fn priority_from_header(v: Option<&str>) -> Priority {
    match v.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        Some("high") | Some("1") | Some("true") => Priority::High,
        _ => Priority::Normal,
    }
}

/// Resolve + validate common generation params against the server caps.
async fn resolve_params(
    state: &AppState,
    req: &ChatRequest,
) -> Result<(Vec<u32>, usize, Sampling), ApiError> {
    if req.messages.is_empty() {
        return Err(ApiError::bad_request("messages must not be empty"));
    }
    let max_new = req
        .token_limit()?
        .unwrap_or(256)
        .min(state.inner.args.max_tokens);
    let (_, ids) = encode_prompt(state, req).await?;

    let temperature = req.temperature.unwrap_or(0.0).clamp(0.0, 2.0);
    let top_p = req.top_p.unwrap_or(0.95).clamp(0.0, 1.0);
    // `0` is "no rank cutoff", which is both the historical behaviour and what
    // vLLM/SGLang mean by `top_k: 0` or `-1`. A negative value cannot arrive —
    // the field is unsigned — so the only clamp needed is the vocabulary's own,
    // and `Sampler` applies that itself.
    let top_k = req.top_k.unwrap_or(0) as usize;
    Ok((
        ids,
        max_new,
        Sampling {
            temperature,
            top_p,
            top_k,
        },
    ))
}

async fn encode_prompt(
    state: &AppState,
    req: &ChatRequest,
) -> Result<(String, Vec<u32>), ApiError> {
    let permit = Arc::clone(&state.inner.encode_slots)
        .try_acquire_owned()
        .map_err(|error| {
            peregrine_io::note_advisory_err("tokenizer admission", &error);
            state
                .inner
                .envelope
                .refused_tokenizer
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            ApiError::new(
                StatusCode::SERVICE_UNAVAILABLE,
                "overloaded_error",
                "tokenizer is busy",
            )
        })?;
    let prompt = build_prompt(&req.messages, active_tools(req), state.inner.chatml_prompt);
    let tokenizer = Arc::clone(&state.inner.tokenizer);
    // Retain admission until the blocking task completes, including after a disconnect.
    let (prompt, ids) = tokio::task::spawn_blocking(move || {
        let result = tokenizer.encode(&prompt).map(|ids| (prompt, ids));
        drop(permit);
        result
    })
    .await
    .map_err(|e| ApiError::internal(format!("encode task: {e}")))?
    .map_err(ApiError::from)?;
    let cap = state.inner.args.max_prompt_tokens;
    if ids.len() > cap {
        return Err(ApiError::new(
            StatusCode::PAYLOAD_TOO_LARGE,
            "invalid_request_error",
            format!("prompt is {} tokens; max is {cap}", ids.len()),
        ));
    }
    // Out-of-vocabulary ids mean the tokenizer that encoded this prompt is
    // not the model's tokenizer. The model's embed lookup clamps such ids to
    // the last row, which would silently serve a different prompt — refuse
    // here, at the boundary that can see both sides, with the mismatch named.
    let vocab = state.inner.vocab;
    if let Some(&bad) = ids.iter().find(|&&id| id as usize >= vocab) {
        return Err(ApiError::new(
            StatusCode::BAD_REQUEST,
            "invalid_request_error",
            format!("token id {bad} is outside the model vocabulary ({vocab}) — tokenizer/model mismatch"),
        ));
    }
    Ok((prompt, ids))
}

/// A header value as UTF-8, treating a non-UTF-8 value as absent — the lax
/// parse both header consumers (auth, priority) want. The rejection is
/// reported (`COLI_DEBUG=1`) rather than silently `.ok()`-dropped.
fn header_utf8(v: &axum::http::HeaderValue) -> Option<&str> {
    match v.to_str() {
        Ok(s) => Some(s),
        Err(e) => {
            peregrine_core::note_advisory_err("non-UTF-8 request header ignored", &e);
            None
        }
    }
}

async fn health(State(state): State<AppState>) -> Json<serde_json::Value> {
    let (hits, misses, entries, bytes) = state.inner.memo.lock().stats();
    let mut v = serde_json::json!({
        "status": "ok",
        "tokenizer": state.inner.tokenizer.name(),
        // Response-memo counters. `hits` are requests answered without entering the
        // model at all, so this is the one rate on this endpoint that describes work
        // *not* done. Zeroes when COLI_MEMO_ENTRIES/COLI_MEMO_MB disable it.
        "memo": { "hits": hits, "misses": misses, "entries": entries, "bytes": bytes }
    });
    // `--attribution` only: the default body stays exactly the documented one.
    if state.inner.args.attribution {
        v["identity"] = state.inner.info.identity(&state.inner.model_id).await;
        v["build"] = build_info().summary_json();
    }
    Json(v)
}

/// This binary's build provenance.
fn build_info() -> peregrine_core::provenance::BuildInfo {
    peregrine_core::build_info!()
}

/// `GET /info` — what is being served and with what: model identity (config,
/// tokenizer and weight digests, dtype signature, context), manifest
/// verification, build provenance, the server-wide inference profile and the
/// resource envelope (current/peak RSS, cgroup OOM counters, admission and
/// refusal counts). Unauthenticated like `/health`: digests and counters only,
/// no paths and no request content.
async fn info(State(state): State<AppState>) -> Json<serde_json::Value> {
    let inner = &state.inner;
    let (hits, misses, entries, bytes) = inner.memo.lock().stats();
    Json(serde_json::json!({
        "object": "peregrine.info",
        "backend": "native",
        "model": inner.info.identity(&inner.model_id).await,
        "manifest": inner.info.manifest,
        "build": build_info().to_json(),
        "profile": inner.info.profile,
        "resources": inner.envelope.resources_json(),
        "memo": { "hits": hits, "misses": misses, "entries": entries, "bytes": bytes },
        "status_run_id": inner.info.run_id,
        "uptime_s": inner.info.started.elapsed().as_secs(),
    }))
}

/// Whether this request asked for attribution (`X-Peregrine-Attribution`).
fn wants_attribution(headers: &HeaderMap) -> bool {
    matches!(
        headers
            .get("x-peregrine-attribution")
            .and_then(header_utf8)
            .map(|s| s.trim().to_ascii_lowercase())
            .as_deref(),
        Some("1") | Some("true") | Some("yes")
    )
}

/// Per-response attribution (`--attribution` / `X-Peregrine-Attribution`):
/// which model and build answered, under which inference profile, and
/// whether the memo, the prefix cache or the disk KV store did part of the work.
struct AttributionCtx {
    model: serde_json::Value,
    profile: serde_json::Value,
    sampling: Sampling,
    max_new: usize,
    prompt_tokens: usize,
}

impl AttributionCtx {
    fn render(
        &self,
        served_from: &str,
        sink: Option<&batch::RequestAttribution>,
    ) -> serde_json::Value {
        let (admitted, prefix, kvstore) = sink.map_or((false, 0, 0), |s| s.snapshot());
        let greedy = self.sampling.temperature == 0.0;
        let memo_hit = served_from == "memo";
        serde_json::json!({
            "served_from": served_from,
            "model": self.model,
            "build": build_info().summary_json(),
            "profile": {
                "sampling": {
                    "temperature": self.sampling.temperature,
                    "top_p": self.sampling.top_p,
                    "top_k": self.sampling.top_k,
                    "max_new": self.max_new,
                    "greedy": greedy,
                    "seed": if greedy { serde_json::Value::Null } else { serde_json::json!("clock") },
                },
                "server": self.profile,
            },
            "cache": {
                "memo_hit": memo_hit,
                "prefix_cache_tokens": prefix,
                "kvstore_tokens": kvstore,
                "prompt_tokens": self.prompt_tokens,
                "prefilled_tokens": if memo_hit || !admitted { 0 } else { self.prompt_tokens.saturating_sub(prefix + kvstore) },
            },
        })
    }
}

/// `GET /metrics` — the engine's live telemetry.
///
/// This endpoint is why `PlanOptimizer::snapshot` says "safe to call from a
/// `/metrics` handler" and why `BubbleTuner::ewma_snapshot` says "used for
/// /metrics": both were written for a handler that did not exist, so the
/// adaptive runtime observed itself and then had nowhere to say so. Everything
/// here was already being computed every forward.
///
/// Deliberately **not** behind `check_auth`, matching `/health`: an operator
/// scraping liveness and an operator scraping load are the same operator, and
/// requiring a key on one but not the other is the kind of asymmetry that ends
/// with monitoring disabled. Nothing here is request content — only counters.
async fn metrics(State(state): State<AppState>) -> Json<serde_json::Value> {
    let t = state.inner.engine.telemetry();
    let (hits, misses, entries, bytes) = state.inner.memo.lock().stats();
    // `cpu_bytes` is carried in `LaneTimings` and was dropped here until
    // 2026-08-10, which mattered more than one field usually would: `io_us` and
    // `cpu_us` are **sums across threads** (rings and workers, different counts),
    // so neither is comparable to wall time or to the other without knowing both
    // thread counts. Bytes do not double-count that way, so `cpu_bytes` per
    // forward is the one figure here that converts to an aggregate rate directly.
    // (It is bytes fed to compute — warm-cache hits included — not disk bytes.)
    let lane = |l: &peregrine_model::LaneTimings| {
        serde_json::json!({
            "io_us": l.io_us,
            "cpu_us": l.cpu_us,
            "gpu_us": l.gpu_us,
            "reduce_us": l.reduce_us,
            "cpu_bytes": l.cpu_bytes,
        })
    };
    let mut v = serde_json::json!({
        "steps": t.steps,
        "active": t.active,
        "pending": t.pending,
        // Two lane views, and they answer different questions: `last` is what the
        // most recent token cost, `ewma` is which lane structurally dominates —
        // the one the balancer acts on. Reporting only one hides either a spike
        // or a trend.
        "lane_last": lane(&t.lane_last),
        "lane_ewma": lane(&t.lane_ewma),
        "bias": format!("{:?}", t.runtime.bias),
        "io_ewma_us": t.runtime.io_ewma_us,
        "io_sq_full": t.runtime.io_sq_full,
        "prefetch_accuracy": t.runtime.prefetch_accuracy,
        "cache_hit_rate": t.runtime.cache_hit_rate,
        // Cumulative and byte-convertible: delta these across two scrapes and
        // multiply by bytes-per-expert for a live disk rate. `disk_reads` counts
        // *experts* (six regions each), not regions or device requests.
        // `prefetch_reads` is the speculative lane, which contributes to device
        // load but to no lane timing.
        "ecache": t.ecache.map(|(h, m, d)| serde_json::json!({
            "hits": h, "misses": m, "disk_reads": d, "prefetch_reads": t.prefetch_reads,
        })),
        "routing_entropy_ewma": t.runtime.entropy_ewma,
        // The MTP head's pinned residency (`COLI_MTP_PIN_MB` /
        // `COLI_MTP_PIN_VRAM_MB`). Both `0` with the knobs unset. Read these
        // against `ecache.disk_reads`: the pin is worth its bytes exactly when
        // holding N of that layer's experts stops N experts' worth of re-reads
        // per draft step, and nothing else in this scrape can say whether it did.
        "mtp_pinned": { "cache": t.runtime.mtp_pinned_cache, "vram": t.runtime.mtp_pinned_vram },
        // What the expert reads above actually bought. Delta these against
        // `ecache` across two scrapes for the metric this engine is ultimately
        // tuned on — SSD bytes per *accepted* token:
        //   tokens per expert read = d(tokens) / d(hits + misses)
        //   tokens per disk read   = d(tokens) / d(disk_reads)
        //   rows per token         = d(rows)   / d(tokens)     <- 1.0 unspeculated
        // Wall clock cannot separate a speculative win from a workload that had
        // no drafts in it; these can.
        "decode": { "tokens_emitted": t.tokens_emitted, "rows": t.decode_rows },
        // Admission latency: the span between submit and becoming a Prefilling.
        // Every other latency instrument here starts counting once a request is
        // already being served, so queue time was indistinguishable from slow
        // decode. mean_us = wait_us / admits; `checked_div` keeps that quotient
        // and reads 0 when nothing has been admitted yet — there is no mean
        // over zero admissions, and 0 is the metric's no-data answer.
        "queue": {
            "wait_us": t.queue_wait_us,
            "admits": t.queue_admits,
            "max_us": t.queue_wait_max_us,
            "mean_us": t.queue_wait_us.checked_div(t.queue_admits).unwrap_or(0),
        },
        // CPU-package energy, or null when the host will not give up the RAPL
        // counter (root-only on most current kernels — the PLATYPUS
        // mitigation). d(energy_uj) / d(decode.tokens_emitted) is microjoules
        // per token. Read it as a FLOOR on system energy, not an estimate: RAPL
        // sees the package, and on this engine the component doing the most
        // work is the SSD, which it cannot see at all.
        "energy_uj": t.energy_uj,
        // MTP speculation: delta across scrapes for a live accept rate. Every
        // proposed draft is a verify row in the batched forward; the accept
        // rate is what says whether COLI_DRAFT's depth pays for those rows.
        "spec": {
            "proposed": t.spec_proposed,
            "accepted": t.spec_accepted,
            // Drafts the COLI_SPEC_CONF floor cut short (0 with the floor off).
            "conf_stops": t.spec_conf_stops,
            // Drafts the COLI_SPEC_UNION_MAX byte ceiling cut short. conf_stops
            // vs union_stops says which term of (1+accepted)/union_growth binds.
            "union_stops": t.spec_union_stops,
            // Drafts COLI_SPEC_BYTEPRICE cut by this sequence's measured
            // acceptance EMA (accept_ema^g below the survival floor). The
            // per-sequence twin of conf_stops: a stream whose drafts keep
            // missing stops early here instead of paying verify rows for a
            // run that would have been rejected anyway.
            "byteprice_stops": t.spec_byteprice_stops,
            // response_format: tokens emitted under the JSON mask, and the
            // drafts it suppressed (a mask forbids speculation — accept_run
            // decides by the unmasked argmax). masked_tokens at 0 with
            // suppressed at 0 means no structured request was ever served.
            "json_masked_tokens": t.json_masked_tokens,
            "json_spec_suppressed": t.json_spec_suppressed,
            // COLI_DRAFT_TREE: hedges taken, and hedges that paid (the accepted
            // path left the prompt-lookup branch). trees climbing with
            // branch_wins flat means the extra rows buy nothing.
            "trees": t.spec_trees,
            "tree_branch_wins": t.spec_tree_branch_wins,
            "accept_rate": if t.spec_proposed > 0 {
                t.spec_accepted as f64 / t.spec_proposed as f64
            } else { 0.0 },
            // COLI_SPEC_GDN's cost side; all zero on a KV-only arch, where a
            // reject is a truncate and there is nothing to copy. `replays` is
            // the number of ticks that missed the free full-acceptance path —
            // raising the COLI_SPEC_CONF floor is what drives it down.
            "gdn_snapshot_bytes": t.gdn_snapshot_bytes,
            "gdn_replays": t.gdn_replays,
            "gdn_replay_rows": t.gdn_replay_rows,
        },
        // Prompt-lookup drafting (COLI_DRAFT_NGRAM), deliberately its own
        // block: an n-gram draft costs a backward scan and an MTP draft costs a
        // sparse-MoE layer, so pooling their accept rates would hide which
        // source is doing the work.
        "ngram": {
            "proposed": t.ngram_proposed,
            "accepted": t.ngram_accepted,
            "accept_rate": if t.ngram_proposed > 0 {
                t.ngram_accepted as f64 / t.ngram_proposed as f64
            } else { 0.0 },
        },
        // sPTC (null when no tools are hosted): speculation's hit rate is the
        // number to read. `speculated` counts enqueued guesses, `verified_hits`
        // the ones the model's actual close confirmed — hits close to
        // speculations with `sync_runs` low means the shadow is saving a
        // client-visible wait per hosted call; the reverse says the pool is
        // only burning CPU on guesses that never verify.
        "sptc": state.inner.sptc.as_ref().map(|s| {
            let st = s.stats();
            serde_json::json!({
                "tools": st.tools,
                "speculation_enabled": st.speculation_enabled,
                "speculated": st.speculated,
                "verified_hits": st.verified_hits,
                "sync_runs": st.sync_runs,
                "hosted_calls": st.hosted_calls,
                "rejected_input": st.rejected_input,
                "rejected_busy": st.rejected_busy,
                "table": { "entries": st.table_entries, "bytes": st.table_bytes, "evictions": st.table_evictions },
            })
        }),
        // RLM recursive refinement (COLI_RLM): passes emitted and tokens that
        // triggered at least one.
        "rlm": { "passes": t.rlm.0, "tokens_recursed": t.rlm.1 },
        // Disk-persisted KV sessions (COLI_KV_STORE_DIR); null when off.
        "kvstore": t.kvstore.map(|k| serde_json::json!({
            // Historical keys first, same names — a dashboard pinned to
            // `saved`/`loaded` keeps reading.
            "saved": k.saves, "loaded": k.hits, "tokens_restored": k.tokens_restored,
            "lookups": k.lookups, "misses": k.misses,
            // The selective-write gate (COLI_KV_STORE_MIN_DEMAND): every
            // skip is a one-off prompt's checkpoint not competing with
            // expert streaming for the same NVMe.
            "saves_skipped_demand": k.saves_skipped_demand,
            "evictions": k.evictions,
            // Lookups whose head was evicted earlier — the demand a smarter
            // policy (or a bigger budget) would have served.
            "redemands_after_eviction": k.redemands_after_eviction,
        })),
        // O_DIRECT slab buffers in flight (null when experts are resident);
        // pinned at the pool cap = reads serializing on buffer availability.
        "io_slab_in_use": t.io_slab_in_use,
        // Which implementation is dispatching, read from the dispatch path
        // itself — not from `COLI_MOE_ENGINE`, which says what was requested.
        "moe_engine": peregrine_model::concurrent::moe_engine_name(),
        "gpu": {
            "calls": t.runtime.gpu.calls,
            "experts": t.runtime.gpu.experts,
            "rows": t.runtime.gpu.rows,
            "transfer_fraction": t.runtime.gpu.transfer_fraction(),
            // Whether COLI_CUDA_GRAPH is actually replaying. Zero replays with
            // nonzero captures means the launch-shape key is churning and the
            // knob is costing throughput rather than saving it.
            "graph_captures": t.runtime.gpu.graph_captures,
            "graph_replays": t.runtime.gpu.graph_replays,
            "graph_invalidations": t.runtime.gpu.graph_invalidations,
            "graph_uncacheable": t.runtime.gpu.graph_uncacheable,
        },
        "memo": { "hits": hits, "misses": misses, "entries": entries, "bytes": bytes },
    });
    // `--attribution` only: current and peak RSS (VmHWM), cgroup OOM counters,
    // and admission/refusal counts. The default scrape is unchanged.
    if state.inner.args.attribution {
        v["resources"] = state.inner.envelope.resources_json();
    }
    Json(v)
}

async fn list_models(State(state): State<AppState>) -> Result<Json<ModelList>, ApiError> {
    Ok(Json(ModelList {
        object: "list",
        data: vec![ModelCard {
            id: state.inner.model_id.clone(),
            object: "model",
            owned_by: "peregrine",
        }],
    }))
}

async fn chat_completions(
    State(state): State<AppState>,
    headers: HeaderMap,
    body: Result<Json<ChatRequest>, JsonRejection>,
) -> Result<Response, ApiError> {
    let req = http::json_body(body)?;
    let (ids, max_new, sampling) = resolve_params(&state, &req).await?;
    // `response_format` is validated here, before anything is generated: an
    // unsupported value (notably `json_schema`) must be a 400 rather than a
    // silently-unconstrained completion.
    let json_object = match req.response_format {
        Some(ref fmt) => ResponseFormat::parse_text(fmt)?,
        None => false,
    };
    let model_id = state.inner.model_id.clone();
    let priority = priority_from_header(headers.get("x-peregrine-priority").and_then(header_utf8));
    let class = classify_request(&req.messages);
    let tokenizer = state.inner.tokenizer.clone();

    let completion_id = format!("chatcmpl-{}", seed());
    let created = unix_seconds();
    let prompt_tokens = ids.len();
    // Attribution is opt-in (`--attribution` or the request header); without it
    // every response below is byte-for-byte the historical one.
    let attribution = if state.inner.args.attribution || wants_attribution(&headers) {
        Some(Arc::new(AttributionCtx {
            model: state.inner.info.identity(&model_id).await,
            profile: state.inner.info.profile.clone(),
            sampling,
            max_new,
            prompt_tokens,
        }))
    } else {
        None
    };

    // Response memo. Only greedy requests are eligible (see `MemoKey::eligible`), and
    // the key is the complete request semantics, so a one-token or one-option change
    // misses. A hit is answered here — before `submit_request` — so it never enters
    // the engine, never occupies a batch slot and never publishes KV state.
    let memo_key = memo::MemoKey::eligible(sampling.temperature).then(|| memo::MemoKey {
        ids: ids.clone(),
        max_new,
        top_p_bits: sampling.top_p.to_bits(),
        top_k: sampling.top_k,
        model: model_id.clone(),
    });
    if let Some(key) = &memo_key {
        let hit = state.inner.memo.lock().get(key);
        if let Some(out_ids) = hit {
            // Stored as token ids, so the transport framing is rebuilt fresh: this
            // request's own completion id and timestamp, and whichever wire format it
            // asked for. A streaming request can be served from an entry a
            // non-streaming one created. The replay decodes and re-chunks the whole
            // completion — CPU time proportional to its length — so it runs on the
            // blocking pool like every other decode.
            let stream = req.stream;
            let tool_defs = active_tools(&req).to_vec();
            let replay_tok = tokenizer.clone();
            let replay_sptc = state.inner.sptc.clone();
            let frame = ReplayFrame {
                completion_id: completion_id.clone(),
                model_id: model_id.clone(),
                created,
                prompt_tokens,
            };
            let attr = attribution.as_ref().map(|a| a.render("memo", None));
            return tokio::task::spawn_blocking(move || {
                let reason = if out_ids.len() == max_new {
                    FinishReason::Length
                } else {
                    FinishReason::Stop
                };
                memo_response(
                    stream,
                    &tool_defs,
                    &replay_tok,
                    &out_ids,
                    &frame,
                    ReplayOpts {
                        sptc: replay_sptc,
                        reason,
                        attribution: attr,
                    },
                )
            })
            .await
            .map_err(|e| ApiError::internal(format!("memo replay task: {e}")))?;
        }
    }

    // The resource envelope: a concurrency slot and memory headroom, or a
    // clear 503 now rather than an OOM later. Admits everything when no
    // budget is configured. Held until the response is complete.
    let ticket = state
        .inner
        .envelope
        .admit()
        .await
        .map_err(|r| ApiError::refused(&r))?;
    let sink = attribution
        .as_ref()
        .map(|_| Arc::new(batch::RequestAttribution::default()));
    let mut rx = submit_request(
        &state,
        &ids,
        max_new,
        GenReq {
            sampling,
            priority,
            class,
            attribution: sink.clone(),
            json_object,
        },
    )?;

    if req.stream {
        // SSE: an async task decodes engine token ids into text deltas and pushes
        // OpenAI chunk events; the response streams them.
        let (sse_tx, sse_rx) = mpsc::channel::<Result<Event, std::convert::Infallible>>(64);
        let mid = model_id.clone();
        let cid = completion_id.clone();
        let memo_state = state.inner.clone();
        // The schemas outlive the request body here: the filter types arguments
        // from them, and the spawned task owns everything it touches.
        let stream_tools: Vec<tools::ToolDef> = active_tools(&req).to_vec();
        let sptc = state.inner.sptc.clone();
        tokio::spawn(async move {
            let mut dec = tokenizer.stream();
            let mut out_ids: Vec<u32> = Vec::new();
            // Tool markup arrives split across tokens, so the decoded text goes
            // through the filter before any of it becomes a delta: a client must
            // never see half a `<tool_call>`.
            let mut filter = tools::OutputFilter::with_tools(&stream_tools);
            // sPTC: while a hosted tool's call is still streaming, its complete
            // argument pairs are speculated in the background. `None` (no tools
            // hosted) makes both call sites no-ops on a code path that is
            // otherwise untouched.
            let mut spec = sptc::Speculator::new();
            let mut emitted_calls = 0usize;
            // OpenAI clients expect the role in the first chunk.
            if sse_tx
                .send(Ok(chunk_event(
                    &cid,
                    &mid,
                    created,
                    None,
                    Some("assistant"),
                    None,
                )))
                .await
                .is_err()
            {
                return; // client disconnected before the first frame
            }
            let reason = loop {
                let msg = tokio::select! {
                    () = sse_tx.closed() => return,
                    msg = rx.recv() => msg,
                }
                .unwrap_or_else(|| EngineOut::Error("inference ended before completion".into()));
                match msg {
                    EngineOut::Token(t) => {
                        out_ids.push(t);
                        let decoded = dec.push(t);
                        if decoded.is_empty() {
                            continue; // token only extended an unfinished character
                        }
                        let delta = filter.push(&decoded);
                        if let Some(shadow) = &sptc {
                            spec.observe(shadow, &filter);
                        }
                        for c in filter.take_calls() {
                            let call = c.to_openai(emitted_calls, &call_id(&cid, emitted_calls));
                            let call = if let Some(shadow) = &sptc {
                                shadow.attach_result(call, &c)
                            } else {
                                call
                            };
                            emitted_calls += 1;
                            if sse_tx
                                .send(Ok(tool_call_chunk_event(&cid, &mid, created, call)))
                                .await
                                .is_err()
                            {
                                return; // client disconnected
                            }
                        }
                        if delta.is_empty() {
                            continue; // text held back as a possible partial marker
                        }
                        let ev = chunk_event(&cid, &mid, created, Some(&delta), None, None);
                        if sse_tx.send(Ok(ev)).await.is_err() {
                            return; // client disconnected
                        }
                    }
                    EngineOut::Finished(reason) => break reason,
                    EngineOut::Error(m) => {
                        if sse_tx.send(Ok(sse_error(&m))).await.is_err() {
                            peregrine_core::note_advisory_err(
                                "SSE error event",
                                &"client already disconnected",
                            );
                        }
                        return;
                    }
                }
            };
            let decoded_tail = match dec.finish(&tokenizer, &out_ids) {
                Ok(text) => text,
                Err(error) => {
                    if sse_tx
                        .send(Ok(sse_error(&error.to_string())))
                        .await
                        .is_err()
                    {
                        peregrine_core::note_advisory_err("SSE decode error", &error);
                    }
                    return;
                }
            };
            if let Some(key) = memo_key {
                memo_state.memo.lock().insert(key, out_ids);
            }
            // tail frames: a send error just means the client hung up first
            let tail = {
                let mut t = filter.push(&decoded_tail);
                t.push_str(&filter.finish());
                t
            };
            let tail_ev = if tail.is_empty() {
                None
            } else {
                Some(chunk_event(&cid, &mid, created, Some(&tail), None, None))
            };
            let mut hung_up = false;
            if let Some(ev) = tail_ev {
                hung_up = sse_tx.send(Ok(ev)).await.is_err();
            }
            // A call closed only by end-of-generation still reaches the client.
            for c in filter.take_calls() {
                let call = c.to_openai(emitted_calls, &call_id(&cid, emitted_calls));
                let call = if let Some(shadow) = &sptc {
                    shadow.attach_result(call, &c)
                } else {
                    call
                };
                emitted_calls += 1;
                hung_up = hung_up
                    || sse_tx
                        .send(Ok(tool_call_chunk_event(&cid, &mid, created, call)))
                        .await
                        .is_err();
            }
            let finish = if emitted_calls > 0 {
                "tool_calls"
            } else {
                reason.as_str()
            };
            let attr = attribution
                .as_ref()
                .map(|a| a.render("engine", sink.as_deref()));
            if hung_up
                || sse_tx
                    .send(Ok(finish_event(&cid, &mid, created, finish, attr)))
                    .await
                    .is_err()
                || sse_tx
                    .send(Ok(Event::default().data("[DONE]")))
                    .await
                    .is_err()
            {
                peregrine_core::note_advisory_err(
                    "SSE stream tail",
                    &"client disconnected before [DONE]",
                );
            }
            // The envelope slot lives exactly as long as the generation (an
            // early return above releases it the same way, by drop).
            drop(ticket);
        });
        let stream = ReceiverStream::new(sse_rx);
        Ok(Sse::new(stream)
            .keep_alive(KeepAlive::default())
            .into_response())
    } else {
        // Non-streaming: collect the whole token stream, decode once, one JSON
        // body. The loop exits on `Finished` (the reason) and propagates an
        // engine error; a dropped channel is an "ended early" error.
        let mut out_ids: Vec<u32> = Vec::new();
        let reason = loop {
            let msg = rx
                .recv()
                .await
                .ok_or_else(|| ApiError::internal("inference ended before completion"))?;
            match msg {
                EngineOut::Token(t) => out_ids.push(t),
                EngineOut::Finished(reason) => break reason,
                EngineOut::Error(m) => return Err(ApiError::internal(m)),
            }
        };
        // The stream closed without an error, so this completion is whole and
        // may be memoized. The error arm above returns instead, so a failed
        // generation is never stored.
        if let Some(key) = memo_key {
            state.inner.memo.lock().insert(key, out_ids.clone());
        }
        let n_out = out_ids.len();
        // Decode is CPU-bound like encode (and takes a shard lock like it), so
        // it belongs on the blocking pool for the same reason as encode.
        let decoded = tokio::task::spawn_blocking(move || tokenizer.decode(&out_ids))
            .await
            .map_err(|e| ApiError::internal(format!("decode task: {e}")))?;
        let (text, calls) = split_output(&tk(decoded)?, active_tools(&req));
        let frame = ReplayFrame {
            completion_id,
            model_id,
            created,
            prompt_tokens,
        };
        let mut body = json_completion(
            &text,
            &calls,
            state.inner.sptc.as_deref(),
            &frame,
            n_out,
            reason,
        );
        if let Some(a) = &attribution {
            body["peregrine"] = a.render("engine", sink.as_deref());
        }
        drop(ticket);
        Ok(Json(body).into_response())
    }
}

/// What the model is actually being asked: the rendered prompt string and the
/// exact ids it tokenizes to, for the same `messages` a completion would take.
///
/// Exists because two sessions independently lost hours to "what tokens are
/// these" during one debugging pass — the answer required rendering the
/// checkpoint's chat template through a reference tokenizer by hand, and it
/// turned out to be the whole explanation (the template opens a `<think>`
/// block this server's filter then drops). A server that can generate tokens
/// but cannot show them makes that class of question archaeology.
///
/// Authenticated like every other `/v1/*` route, and deliberately echoes the
/// prompt VERBATIM including control markup — that is the point: the bug being
/// hunted is usually in the markup.
async fn debug_tokenize(
    State(state): State<AppState>,
    body: Result<Json<ChatRequest>, JsonRejection>,
) -> Result<Json<serde_json::Value>, ApiError> {
    let req = http::json_body(body)?;
    let (prompt, ids) = encode_prompt(&state, &req).await?;
    // Per-id decode alongside the ids: take the lock-free handle once instead
    // of acquiring a shard mutex per token (up to `max_prompt_tokens` times).
    let pieces: Vec<Option<String>> = match state.inner.tokenizer.decode_handle() {
        Some(handle) => ids
            .iter()
            .map(|&token| {
                handle
                    .token_bytes(token)
                    .map(|bytes| String::from_utf8_lossy(bytes).into_owned())
            })
            .collect(),
        None => ids
            .iter()
            .map(|&token| state.inner.tokenizer.piece(token))
            .collect(),
    };
    Ok(Json(serde_json::json!({
        "prompt": prompt,
        "ids": ids,
        "pieces": pieces,
        "n_tokens": ids.len(),
    })))
}

/// The OpenAI `chat.completion` body. Shared by the generated and memoized paths so
/// a replayed response cannot drift in shape from a fresh one. `sptc` resolves
/// hosted tools' results into the calls (identically on both paths — a pure
/// tool answers the same from a speculation, a synchronous run, or a replay).
/// The wire identity rides in one [`ReplayFrame`] rather than as four positional
/// fields — the same shape a caller silently transposes.
fn json_completion(
    text: &str,
    calls: &[tools::ParsedCall],
    sptc: Option<&sptc::ShadowRepl>,
    frame: &ReplayFrame,
    completion_tokens: usize,
    reason: FinishReason,
) -> serde_json::Value {
    let mut message = serde_json::Map::new();
    message.insert("role".into(), serde_json::json!("assistant"));
    // `content` stays present-but-null when the turn was only tool calls: a
    // client that reads `content` unconditionally gets null, not the markup.
    message.insert(
        "content".into(),
        if text.trim().is_empty() && !calls.is_empty() {
            serde_json::Value::Null
        } else {
            serde_json::json!(text)
        },
    );
    if !calls.is_empty() {
        let arr: Vec<serde_json::Value> = calls
            .iter()
            .enumerate()
            .map(|(i, c)| {
                let openai = c.to_openai(i, &call_id(&frame.completion_id, i));
                match sptc {
                    Some(shadow) => shadow.attach_result(openai, c),
                    None => openai,
                }
            })
            .collect();
        message.insert("tool_calls".into(), serde_json::Value::Array(arr));
    }
    // A turn with calls finishes as `tool_calls`; agent clients branch on this
    // rather than on the presence of the array.
    let finish = if calls.is_empty() {
        reason.as_str()
    } else {
        "tool_calls"
    };
    serde_json::json!({
        "id": &frame.completion_id,
        "object": "chat.completion",
        "created": frame.created,
        "model": &frame.model_id,
        "choices": [{
            "index": 0,
            "message": serde_json::Value::Object(message),
            "finish_reason": finish
        }],
        "usage": {
            "prompt_tokens": frame.prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": frame.prompt_tokens + completion_tokens
        }
    })
}

/// The wire identity one response is framed with: the completion id, model id,
/// timestamp, and prompt-token count that go into the OpenAI body and every
/// tool-call id. Built fresh for a generated response and rebuilt for a memo
/// replay — always *this* request's identifiers and timestamp, never the
/// original's (see [`memo_response`]).
struct ReplayFrame {
    completion_id: String,
    model_id: String,
    created: u64,
    prompt_tokens: usize,
}

/// Serve a memoized completion in whichever wire format this request asked for.
///
/// The memo holds token ids, so the framing is rebuilt here rather than replayed:
/// this request's own completion id and `created` timestamp, and its own choice of
/// SSE or JSON. That is what lets a streaming request be answered from an entry a
/// non-streaming one created — and it is why storing rendered wire bytes would have
/// been a mistake, since it would leak the original request's identifiers.
///
/// The SSE path re-chunks through the same [`tok::IncrementalDecoder`] as a live
/// stream, so a multi-byte character is split across deltas identically. It is sent
/// as one ready-made stream with no engine behind it. Hosted tools resolve their
/// results on this path too, exactly as the live streaming task does — a replay
/// must not drift in shape from a fresh stream.
/// What a memo replay needs beyond the stored token ids and the wire identity:
/// the hosted-tool executor (when tools are hosted), the finish reason the
/// original request would have reported, and the attribution block to attach.
struct ReplayOpts {
    sptc: Option<Arc<sptc::ShadowRepl>>,
    reason: FinishReason,
    attribution: Option<serde_json::Value>,
}

fn memo_response(
    stream: bool,
    tool_defs: &[tools::ToolDef],
    tokenizer: &TokenBackend,
    out_ids: &[u32],
    frame: &ReplayFrame,
    opts: ReplayOpts,
) -> Result<Response, ApiError> {
    let ReplayOpts {
        sptc,
        reason,
        attribution,
    } = opts;
    let (completion_id, model_id) = (frame.completion_id.as_str(), frame.model_id.as_str());
    let created = frame.created;
    if !stream {
        let (text, calls) = split_output(&tk(tokenizer.decode(out_ids))?, tool_defs);
        let mut body =
            json_completion(&text, &calls, sptc.as_deref(), frame, out_ids.len(), reason);
        if let Some(a) = attribution {
            body["peregrine"] = a;
        }
        return Ok(Json(body).into_response());
    }
    let mut events: Vec<Result<Event, std::convert::Infallible>> = vec![Ok(chunk_event(
        completion_id,
        model_id,
        created,
        None,
        Some("assistant"),
        None,
    ))];
    let mut dec = tokenizer.stream();
    // The replay runs through the same filter as a live stream, so a memoized
    // tool call comes back as a call and not as the markup that produced it.
    let mut filter = tools::OutputFilter::with_tools(tool_defs);
    let mut emitted_calls = 0usize;
    for &t in out_ids {
        let decoded = dec.push(t);
        if decoded.is_empty() {
            continue;
        }
        let delta = filter.push(&decoded);
        for c in filter.take_calls() {
            let call = c.to_openai(emitted_calls, &call_id(completion_id, emitted_calls));
            // Hosted tools resolve here exactly as on the live streaming path:
            // a replay that dropped `peregrine_result` would serve the same
            // completion in a different shape depending on whether it was
            // memoized.
            let call = if let Some(shadow) = &sptc {
                shadow.attach_result(call, &c)
            } else {
                call
            };
            emitted_calls += 1;
            events.push(Ok(tool_call_chunk_event(
                completion_id,
                model_id,
                created,
                call,
            )));
        }
        if !delta.is_empty() {
            events.push(Ok(chunk_event(
                completion_id,
                model_id,
                created,
                Some(&delta),
                None,
                None,
            )));
        }
    }
    let tail = {
        let decoded_tail = tk(dec.finish(tokenizer, out_ids))?;
        let mut t = filter.push(&decoded_tail);
        t.push_str(&filter.finish());
        t
    };
    if !tail.is_empty() {
        events.push(Ok(chunk_event(
            completion_id,
            model_id,
            created,
            Some(&tail),
            None,
            None,
        )));
    }
    for c in filter.take_calls() {
        let call = c.to_openai(emitted_calls, &call_id(completion_id, emitted_calls));
        let call = if let Some(shadow) = &sptc {
            shadow.attach_result(call, &c)
        } else {
            call
        };
        emitted_calls += 1;
        events.push(Ok(tool_call_chunk_event(
            completion_id,
            model_id,
            created,
            call,
        )));
    }
    let finish = if emitted_calls > 0 {
        "tool_calls"
    } else {
        reason.as_str()
    };
    events.push(Ok(finish_event(
        completion_id,
        model_id,
        created,
        finish,
        attribution,
    )));
    events.push(Ok(Event::default().data("[DONE]")));
    Ok(Sse::new(tokio_stream::iter(events))
        .keep_alive(KeepAlive::default())
        .into_response())
}

/// Split a whole generation into visible text and tool calls. The one-shot
/// counterpart of the streaming filter, so both wire formats agree on what was
/// content and what was markup.
fn split_output(raw: &str, tool_defs: &[tools::ToolDef]) -> (String, Vec<tools::ParsedCall>) {
    let mut f = tools::OutputFilter::with_tools(tool_defs);
    let mut text = f.push(raw);
    text.push_str(&f.finish());
    (text, f.take_calls())
}

/// A tool call's id, derived from the completion id so it is unique per
/// response and stable between the streaming and non-streaming renderings of
/// the same generation — a client correlates its tool result against this.
fn call_id(completion_id: &str, index: usize) -> String {
    format!(
        "call_{}_{index}",
        completion_id.trim_start_matches("chatcmpl-")
    )
}

/// Wall-clock seconds since the epoch, for the OpenAI `created` field.
fn unix_seconds() -> u64 {
    use std::time::{SystemTime, UNIX_EPOCH};
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

/// One streaming chunk in OpenAI `chat.completion.chunk` shape. `id`/`created`
/// are stable across a response's chunks (clients correlate on them); `role` is
/// set only on the opening chunk, `finish` only on the closing one.
fn chunk_event(
    id: &str,
    model_id: &str,
    created: u64,
    delta: Option<&str>,
    role: Option<&str>,
    finish: Option<&str>,
) -> Event {
    Event::default().data(chunk_payload(id, model_id, created, delta, role, finish).to_string())
}

/// The closing chunk. With `attribution` it carries one extra top-level
/// `peregrine` field; without it, it is exactly `chunk_event`'s finish chunk.
fn finish_event(
    id: &str,
    model_id: &str,
    created: u64,
    finish: &str,
    attribution: Option<serde_json::Value>,
) -> Event {
    let mut payload = chunk_payload(id, model_id, created, None, None, Some(finish));
    if let Some(a) = attribution {
        payload["peregrine"] = a;
    }
    Event::default().data(payload.to_string())
}

fn chunk_payload(
    id: &str,
    model_id: &str,
    created: u64,
    delta: Option<&str>,
    role: Option<&str>,
    finish: Option<&str>,
) -> serde_json::Value {
    let mut delta_obj = serde_json::Map::new();
    if let Some(r) = role {
        delta_obj.insert("role".into(), serde_json::json!(r));
    }
    if let Some(d) = delta {
        delta_obj.insert("content".into(), serde_json::json!(d));
    }
    serde_json::json!({
        "id": id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model_id,
        "choices": [{ "index": 0, "delta": serde_json::Value::Object(delta_obj), "finish_reason": finish }]
    })
}

/// A streaming chunk carrying one whole tool call.
///
/// OpenAI streams a call in fragments (name first, `arguments` accumulated
/// across deltas); this emits it complete in a single delta instead. Both are
/// legal — a client concatenates argument fragments either way — and a whole
/// call is the only form this server can honestly send, since the markup is
/// not a valid call until its closing tag arrives.
fn tool_call_chunk_event(id: &str, model_id: &str, created: u64, call: serde_json::Value) -> Event {
    let payload = serde_json::json!({
        "id": id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model_id,
        "choices": [{
            "index": 0,
            "delta": { "tool_calls": [call] },
            "finish_reason": serde_json::Value::Null
        }]
    });
    Event::default().data(payload.to_string())
}

fn sse_error(message: &str) -> Event {
    Event::default().data(serde_json::json!({ "error": { "message": message } }).to_string())
}

/// Tokenizer throughput bench, three rows for the three regimes:
///  - `line`  — one facade `encode` per non-empty line (the serve pattern of
///    many short encodes; the historical row, comparable to the documented
///    HF-ratio measurement),
///  - `whole` — one `encode_into` call over the entire file (the engine's
///    single-core capability; matches upstream's single-thread bench shape),
///  - `parN`  — `encode_batch` over the lines with N forked workers (what
///    upstream's batch layer does; engages only on bulk input).
///
/// Correctness is the parity test suite's job (`tests/tokenizer_parity.rs`,
/// HF oracle as a dev-dependency); this only measures throughput. Numbers are
/// local to this box; no docs-level claims.
fn bench_tokenizer(
    model_dir: &std::path::Path,
    file: &std::path::Path,
) -> Result<(), Box<dyn std::error::Error>> {
    let json = peregrine_io::read_file(&model_dir.join("tokenizer.json"))?;
    let text = String::from_utf8_lossy(&peregrine_io::read_file(file)?).into_owned();
    let lines: Vec<&str> = text.lines().filter(|l| !l.is_empty()).collect();
    let bytes: usize = lines.iter().map(|l| l.len()).sum();
    if lines.is_empty() {
        return Err("bench file has no non-empty lines".into());
    }
    eprintln!("bench: {} lines, {:.1} MB", lines.len(), bytes as f64 / 1e6);

    let mut giga = peregrine_token::GigaTokenizer::from_hf_json_bytes(&json)
        .map_err(|e| format!("gigatoken: {e}"))?;

    // warmup (fills the pretoken memo cache the way a running server would;
    // the ids themselves are not needed here)
    for l in lines.iter().take(64) {
        giga.encode(l);
    }

    let mbs = |b: usize, s: f64| b as f64 / 1e6 / s.max(1e-9);

    // Three passes per row, best-of reported: a single pass on this box swings
    // by more than the few-percent effects the tokenizer changes under test
    // produce (same discipline as docs/measurement.md, scaled down to
    // milliseconds). Min, not mean — the floor is the machine's capability;
    // the excursions above it are scheduler noise.
    const PASSES: usize = 3;

    let mut line_ids = 0usize;
    let mut line_s = f64::INFINITY;
    for _ in 0..PASSES {
        let t0 = std::time::Instant::now();
        line_ids = 0;
        for l in &lines {
            line_ids += giga.encode(l).len();
        }
        line_s = line_s.min(t0.elapsed().as_secs_f64());
    }
    println!(
        "gigatoken/line  : {:8.2} MB/s  ({line_ids} ids, best of {PASSES}: {line_s:.3}s)",
        mbs(bytes, line_s)
    );

    let mut out: Vec<u32> = Vec::with_capacity(text.len() / 3);
    let mut whole_s = f64::INFINITY;
    for _ in 0..PASSES {
        out.clear();
        let t0 = std::time::Instant::now();
        giga.encode_into(&text, &mut out);
        whole_s = whole_s.min(t0.elapsed().as_secs_f64());
    }
    println!(
        "gigatoken/whole : {:8.2} MB/s  ({} ids, best of {PASSES}: {whole_s:.3}s)",
        mbs(text.len(), whole_s),
        out.len()
    );
    drop(out); // keep the parallel row's peak RSS to its own output

    // Batch input at upstream's granularity: documents, not lines — the file
    // sliced at line boundaries into ~256 KiB pieces (also keeps the output
    // to a few hundred Vecs instead of one per line).
    let mut docs: Vec<&str> = Vec::new();
    let mut start = 0usize;
    let mut acc = 0usize;
    for line in text.split_inclusive('\n') {
        acc += line.len();
        if acc >= 256 << 10 {
            let end = start + acc;
            docs.push(&text[start..end]);
            start = end;
            acc = 0;
        }
    }
    if start < text.len() {
        docs.push(&text[start..]);
    }
    let workers = match std::thread::available_parallelism() {
        Ok(n) => n.get(),
        Err(e) => {
            eprintln!("bench: available_parallelism unknown ({e}); using 1 worker");
            1
        }
    };
    // p1 pays one-time worker construction (the pool persists on the
    // instance) and is inherently a single observation; p2 is the steady
    // state a long batch run sees, best of PASSES.
    let t0 = std::time::Instant::now();
    let par_ids: usize = giga
        .encode_batch(&docs, workers)
        .iter()
        .map(|v| v.len())
        .sum();
    let par_s = t0.elapsed().as_secs_f64();
    println!(
        "gigatoken/par{workers:<2} p1: {:8.2} MB/s  ({} docs, {par_ids} ids, {par_s:.3}s)",
        mbs(text.len(), par_s),
        docs.len()
    );
    let mut par_s = f64::INFINITY;
    let mut par_ids = 0usize;
    for _ in 0..PASSES {
        let t0 = std::time::Instant::now();
        par_ids = giga
            .encode_batch(&docs, workers)
            .iter()
            .map(|v| v.len())
            .sum();
        par_s = par_s.min(t0.elapsed().as_secs_f64());
    }
    println!(
        "gigatoken/par{workers:<2} p2: {:8.2} MB/s  ({} docs, {par_ids} ids, best of {PASSES}: {par_s:.3}s)",
        mbs(text.len(), par_s),
        docs.len()
    );
    Ok(())
}

/// Install `peregrine-sched`'s two-lane engine when `COLI_MOE_ENGINE=sched`.
///
/// Mirrors `peregrine-engine`'s installer, and for the same structural reason:
/// `peregrine-sched` depends on `peregrine-model`, so only a binary can bridge
/// the two. Slower by construction (no GPU lane, no warm cache, no prefetch) —
/// it is an A/B against the default, not a default.
fn install_moe_engine() {
    // Matched through `as_deref()` — the idiom every other env gate in this
    // repo uses. `unwrap_or_default()` is a [P] hit and `Err(_)` a [B] one,
    // and both audits are right: neither says which case it is handling.
    let var = std::env::var("COLI_MOE_ENGINE");
    match var.as_deref() {
        Ok("sched") => {}
        // Unset, empty, or the default engine: nothing to install.
        Ok("") | Ok("concurrent") => return,
        Ok(other) => {
            eprintln!("peregrine: COLI_MOE_ENGINE={other} is not a known engine (concurrent|sched); using concurrent");
            return;
        }
        _ => return,
    }
    let depth: u32 = std::env::var("COLI_IO_DEPTH")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(256);
    match peregrine_sched::SchedEngine::new(depth) {
        Ok(engine) => {
            if peregrine_model::concurrent::install_moe_engine(Box::new(engine)) {
                eprintln!("peregrine-serve: MoE engine = sched (ring depth {depth}) — two-lane: no GPU lane, no warm cache, no prefetch");
            }
        }
        Err(e) => eprintln!("peregrine-serve: COLI_MOE_ENGINE=sched requested but the io_uring ring failed ({e}); using concurrent"),
    }
    // Confirm against the dispatch path rather than against the branch above.
    // Every message in this function reports an *intent*; this one reports what
    // `moe_forward_dispatch` will actually do, and the two differ whenever the
    // ring failed or something installed first.
    if !peregrine_model::concurrent::moe_engine_installed() {
        eprintln!("peregrine-serve: MoE dispatch = concurrent (no alternative engine installed)");
    }
}

async fn bind(host: &str, port: u16) -> Result<tokio::net::TcpListener, std::io::Error> {
    let host = host
        .strip_prefix('[')
        .and_then(|name| name.strip_suffix(']'))
        .unwrap_or(host);
    let listener = tokio::net::TcpListener::bind((host, port)).await?;
    eprintln!(
        "peregrine-serve listening on http://{}",
        listener.local_addr()?
    );
    Ok(listener)
}

async fn shutdown_signal() {
    use tokio::signal::unix::{signal, SignalKind};

    let result = match signal(SignalKind::terminate()) {
        Ok(mut terminate) => tokio::select! {
            result = tokio::signal::ctrl_c() => result,
            _ = terminate.recv() => Ok(()),
        },
        Err(error) => {
            eprintln!("peregrine-serve: SIGTERM handler unavailable ({error})");
            tokio::signal::ctrl_c().await
        }
    };
    if let Err(error) = result {
        eprintln!("peregrine-serve: shutdown signal handler failed ({error})");
    }
    eprintln!("peregrine-serve shutting down");
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Cap glibc arenas while still strictly single-threaded: `mallopt(3)` is
    // MT-Unsafe, so it must run before Tokio or `StatusHandle` spawns threads.
    peregrine_model::cap_malloc_arenas();
    tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()?
        .block_on(async_main())
}

async fn async_main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();
    // Report-and-exit modes that need no model.
    if args.build_info {
        println!("{}", serde_json::to_string_pretty(&build_info().to_json())?);
        return Ok(());
    }
    if let Some(path) = &args.read_status {
        println!(
            "{}",
            serde_json::to_string_pretty(&status::describe(path)?)?
        );
        return Ok(());
    }
    if args.max_tokens == 0 || args.max_prompt_tokens == 0 || args.max_batch == 0 {
        Args::command()
            .error(
                clap::error::ErrorKind::ValueValidation,
                "token limits and batch size must be positive",
            )
            .exit();
    }
    if let Some(bundle) = &args.omni_suite {
        return omni::serve(&args, bundle).await;
    }
    if let Some(store) = &args.nina_modules {
        return nina_modules::serve(&args, store).await;
    }
    let Some(dir) = args
        .model
        .clone()
        .or_else(|| std::env::var_os("COLI_MODEL").map(PathBuf::from))
    else {
        Args::command()
            .error(
                clap::error::ErrorKind::MissingRequiredArgument,
                "supply --model, COLI_MODEL, or --omni-suite",
            )
            .exit();
    };
    // `--status-file`: a durable lifecycle record with a heartbeat. Claimed
    // before anything heavy so a failure to load is recorded as `failed`.
    let status = match &args.status_file {
        Some(path) => Some(Arc::new(status::StatusHandle::start(
            path,
            std::time::Duration::from_secs(args.status_interval_secs.max(1)),
        )?)),
        None => None,
    };
    let result = serve_native(args, dir, status.clone()).await;
    if let Some(s) = &status {
        s.finish(match &result {
            Ok(None) => Ok(()),
            Ok(Some(problem)) => Err(problem.clone()),
            Err(e) => Err(e.to_string()),
        });
    }
    result.map(|_| ())
}

/// The KV dtype the engine runs with (`COLI_KV_DTYPE`), lowercase.
fn kv_dtype_name() -> String {
    format!("{:?}", peregrine_model::kv_dtype()).to_ascii_lowercase()
}

/// The compute pool width as `peregrine-par` resolves it: `COLI_PAR_THREADS`,
/// else `min(cores, 16)`.
fn par_threads() -> (usize, &'static str) {
    match std::env::var("COLI_PAR_THREADS")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|&n| n >= 1)
    {
        Some(n) => (n, "COLI_PAR_THREADS"),
        None => (
            std::thread::available_parallelism()
                .map(|n| n.get().min(16))
                .unwrap_or(4),
            "default",
        ),
    }
}

/// The server-wide inference profile: everything outside a request that can
/// change how (or whether) its answer is computed.
fn server_profile(
    args: &Args,
    knobs: &batch::EngineKnobs,
    prefix_cachable: bool,
    memo: &memo::ResponseMemo,
    tokenizer: &str,
) -> serde_json::Value {
    let (threads, threads_from) = par_threads();
    let (memo_entries, memo_bytes) = memo.limits();
    let kv_store = std::env::var("COLI_KV_STORE_DIR").is_ok_and(|d| !d.trim().is_empty());
    serde_json::json!({
        "max_batch": args.max_batch,
        "max_tokens": args.max_tokens,
        "max_prompt_tokens": args.max_prompt_tokens,
        "par_threads": threads,
        "par_threads_from": threads_from,
        "kv_dtype": kv_dtype_name(),
        "prefix_cache": prefix_cachable && knobs.prefix_cache_bytes() > 0,
        "kv_store": prefix_cachable && kv_store,
        "memo": {"enabled": memo.enabled(), "max_entries": memo_entries, "max_bytes": memo_bytes},
        "moe_engine": peregrine_model::concurrent::moe_engine_name(),
        "qwen_think": matches!(std::env::var("COLI_QWEN_THINK").as_deref(), Ok("1") | Ok("true")),
        "tokenizer": tokenizer,
        "engine": knobs.describe(),
    })
}

/// `--write-serving-manifest`: hash the model directory and pin it.
fn write_manifest(
    dir: &std::path::Path,
    out: &std::path::Path,
    model_id: &str,
    args: &Args,
) -> Result<(), Box<dyn std::error::Error>> {
    eprintln!(
        "peregrine-serve: hashing {} for a serving manifest (reads every weight byte)",
        dir.display()
    );
    let t0 = std::time::Instant::now();
    let id = identity::ModelIdentity::compute(dir, true)?;
    let secs = t0.elapsed().as_secs_f64();
    let served = identity::Served {
        model_id: model_id.to_string(),
        max_prompt_tokens: args.max_prompt_tokens,
        max_tokens: args.max_tokens,
        kv_dtype: kv_dtype_name(),
    };
    let manifest = id.to_manifest(model_id, &served)?;
    peregrine_core::durable::write_atomic(out, &serde_json::to_vec_pretty(&manifest)?)?;
    eprintln!(
        "peregrine-serve: wrote serving manifest {} ({} shard(s), {} weight bytes, weights sha256 {}; \
         hashed in {secs:.1} s, {:.1} MB/s)",
        out.display(),
        id.shards.len(),
        id.weight_bytes(),
        id.weights_sha256.as_deref().unwrap_or("?"),
        id.weight_bytes() as f64 / 1e6 / secs.max(1e-9)
    );
    Ok(())
}

/// `--parity-canary`: run every reuse path on the model and report.
async fn run_parity_canary(
    dir: &std::path::Path,
    tokens: usize,
) -> Result<(), Box<dyn std::error::Error>> {
    let d = dir.to_path_buf();
    let report = tokio::task::spawn_blocking(move || -> Result<parity::ParityReport, Error> {
        let vocab = peregrine_core::Cfg::load(&d)?.vocab as usize;
        let scratch = std::env::temp_dir().join(format!("peregrine_parity_{}", std::process::id()));
        std::fs::create_dir_all(&scratch)?;
        let report = parity::run(&d, &parity::default_prompts(vocab), tokens, &scratch);
        if let Err(e) = std::fs::remove_dir_all(&scratch) {
            peregrine_core::note_advisory_err("parity scratch cleanup", &e);
        }
        report
    })
    .await??;
    println!("{}", serde_json::to_string_pretty(&report.to_json())?);
    if !report.passed() {
        return Err(format!("parity canary: {} divergence(s)", report.divergences.len()).into());
    }
    Ok(())
}

/// The native server's routes. `/health`, `/metrics` and `/info` are
/// unauthenticated; everything under `/v1` checks the API key.
fn build_router(state: AppState, api_key: Option<Arc<str>>) -> Router {
    Router::new()
        .route("/v1/models", get(list_models))
        .route("/v1/chat/completions", post(chat_completions))
        .route("/v1/debug/tokenize", post(debug_tokenize))
        .route_layer(middleware::from_fn_with_state(api_key, http::authorize))
        .route("/health", get(health))
        .route("/metrics", get(metrics))
        .route("/info", get(info))
        .with_state(state)
}

/// Native single-model serving. `Ok(Some(problem))` is a run that ended
/// without an error exit but not cleanly (the engine thread panicked or did
/// not drain) — the status file records it as `failed`; the exit code is the
/// historical `0`.
async fn serve_native(
    mut args: Args,
    dir: PathBuf,
    status: Option<Arc<status::StatusHandle>>,
) -> Result<Option<String>, Box<dyn std::error::Error>> {
    use peregrine_core::lifecycle::RunState;
    eprintln!("{}", peregrine_model::startup_banner());
    install_moe_engine();
    // Tokenizer throughput bench: encode a text file through both backends and
    // exit — no model weights loaded, so it runs anywhere tokenizer.json does.
    if let Some(file) = &args.bench_tokenizer {
        bench_tokenizer(&dir, file)?;
        return Ok(None);
    }
    let model_id = args.model_id.take().unwrap_or_else(|| {
        dir.file_name().map_or_else(
            || "peregrine".into(),
            |name| name.to_string_lossy().into_owned(),
        )
    });
    if let Some(out) = &args.write_serving_manifest {
        write_manifest(&dir, out, &model_id, &args)?;
        return Ok(None);
    }
    if args.parity_canary {
        run_parity_canary(&dir, args.parity_tokens.max(1)).await?;
        return Ok(None);
    }
    // Parsed before the weights load, so a malformed manifest fails fast.
    let manifest = args
        .serving_manifest
        .as_deref()
        .map(identity::Manifest::load)
        .transpose()?;
    if let Some(s) = &status {
        s.set(RunState::Loading);
    }
    // Overlap tokenizer JSON load/parse/cache-seeding with weight loading.
    let tok_dir = dir.clone();
    let tok_handle = std::thread::Builder::new()
        .name("peregrine-tok-load".into())
        .spawn(move || TokenBackend::load(&tok_dir));
    let mut model = match Model::load(&dir) {
        Ok(m) => m,
        Err(e) => {
            match tok_handle {
                Ok(h) => match h.join() {
                    Ok(Ok(_)) => {}
                    Ok(Err(te)) => peregrine_core::note_advisory_err("tokenizer load", &te),
                    Err(panic_payload) => peregrine_core::note_advisory_err(
                        "tokenizer load",
                        &format!("loader thread panicked: {panic_payload:?}"),
                    ),
                },
                Err(se) => peregrine_core::note_advisory_err("tokenizer load thread spawn", &se),
            }
            return Err(e.into());
        }
    };
    // `COLI_PREDICT_SOURCE`: force a specific prefetch predictor. The stdio binary
    // has always honoured this and the server never did, so the one knob that can
    // select `PhaseAware` was unreachable from the **batched** engine — which is
    // precisely where per-sequence prefetch lives, and so the only place the
    // phase-aware predictor was ever meant to matter. Applied before the model
    // moves into the engine thread; no thread affinity involved, unlike the perf
    // counter, which stays with whoever decodes.
    if let Some(name) = model.apply_predictor_override() {
        eprintln!("peregrine-serve: prefetch predictor = {name} (COLI_PREDICT_SOURCE)");
    }
    let tokenizer = match tok_handle {
        Ok(h) => match h.join() {
            Ok(res) => Arc::new(res.map_err(|e| format!("tokenizer: {e}"))?),
            Err(panic_payload) => {
                return Err(format!("tokenizer loader thread panicked: {panic_payload:?}").into());
            }
        },
        Err(e) => {
            peregrine_core::note_advisory_err("tokenizer load thread spawn", &e);
            Arc::new(TokenBackend::load(&dir).map_err(|te| format!("tokenizer: {te}"))?)
        }
    };
    // sPTC: hosted tools + the shadow executor. Inert (None) unless
    // --host-tool names at least one tool; speculation is the COLI_SPTC kill
    // switch's to veto. Built after the tokenizer because the hosted set is
    // the tokenizer-query family.
    let sptc =
        sptc::ShadowRepl::from_args(&args.host_tool, &tokenizer, sptc::speculation_enabled())?;
    if let Some(shadow) = &sptc {
        let st = shadow.stats();
        eprintln!(
            "[sptc] hosting tools: {}; speculation {}",
            st.tools.join(", "),
            if st.speculation_enabled {
                "on (COLI_SPTC)"
            } else {
                "off (COLI_SPTC=0)"
            }
        );
    }
    // Capture the prompt dialect before the model moves into the engine thread.
    let chatml_prompt = model.uses_chatml_prompt();
    let vocab = model.cfg.vocab as usize;
    let prefix_cachable = model.prefix_cachable();

    // Identity: verified against the manifest when one is supplied (refusing
    // to start on any difference), computed cheaply when a feature reports it,
    // and otherwise left for the first `/info` request.
    let served = identity::Served {
        model_id: model_id.clone(),
        max_prompt_tokens: args.max_prompt_tokens,
        max_tokens: args.max_tokens,
        kv_dtype: kv_dtype_name(),
    };
    let mut identity_json = None;
    let mut manifest_summary = None;
    if let (Some(m), Some(path)) = (&manifest, &args.serving_manifest) {
        if let Some(s) = &status {
            s.set(RunState::Verifying);
        }
        let hash = m.needs_weight_hashes() || args.verify_hashes;
        if hash {
            eprintln!(
                "peregrine-serve: verifying serving manifest {} (hashing weights in full)",
                path.display()
            );
        }
        let d = dir.clone();
        let t0 = std::time::Instant::now();
        let id = tokio::task::spawn_blocking(move || identity::ModelIdentity::compute(&d, hash))
            .await??;
        // Measured read+hash throughput of the installed media — the figure
        // that decides whether full digests are affordable at every start.
        let hash_seconds = t0.elapsed().as_secs_f64();
        let hashed_bytes = if hash { id.weight_bytes() } else { 0 };
        let mut problems = m.verify(&id, &served);
        // What was hashed must be what the engine opened.
        let loaded: std::collections::BTreeSet<String> = model
            .checkpoint_shards()
            .map(|(p, _)| identity::shard_name(&dir, p))
            .collect();
        let hashed: std::collections::BTreeSet<String> =
            id.shards.iter().map(|s| s.file.clone()).collect();
        if loaded != hashed {
            problems.push(format!(
                "the engine opened shards {loaded:?} but identity resolved {hashed:?}"
            ));
        }
        if !problems.is_empty() {
            return Err(identity::mismatch_error(path, &problems).into());
        }
        eprintln!(
            "peregrine-serve: serving manifest {} verified ({} shard(s), weights identified by {}, manifest sha256 {}; \
             {:.1} s, {:.1} MB/s hashed)",
            path.display(),
            id.shards.len(),
            id.weights_mode(),
            m.sha256,
            hash_seconds,
            hashed_bytes as f64 / 1e6 / hash_seconds.max(1e-9)
        );
        manifest_summary = Some(serde_json::json!({
            "verified": true,
            "sha256": m.sha256,
            "weights_identified_by": id.weights_mode(),
            "hash_seconds": hash_seconds,
            "hashed_bytes": hashed_bytes,
        }));
        identity_json = Some(id.to_json(&model_id));
    } else if args.attribution || status.is_some() {
        let d = dir.clone();
        match tokio::task::spawn_blocking(move || identity::ModelIdentity::compute(&d, false)).await
        {
            Ok(Ok(id)) => identity_json = Some(id.to_json(&model_id)),
            Ok(Err(e)) => peregrine_core::note_advisory_err("model identity", &e),
            Err(e) => peregrine_core::note_advisory_err("model identity task", &e),
        }
    }

    let knobs = batch::EngineKnobs::from_env();
    let memo = memo::ResponseMemo::from_env();
    let profile = server_profile(&args, &knobs, prefix_cachable, &memo, tokenizer.name());
    // One engine thread owns the model and continuously batches all requests.
    // The engine is tokenizer-free; `response_format` needs per-token text to
    // advance its JSON prefix automaton, so it borrows this one closure from
    // the HTTP side (which owns the tokenizer) and calls it at token rate for
    // masked sequences only.
    let tok_text = json_tok_text(Arc::clone(&tokenizer));
    let (engine, engine_join) = batch::spawn_full(
        model,
        args.max_batch,
        batch::EngineKnobs::from_env(),
        Some(tok_text),
    )?;

    let listener = bind(&args.host, args.port).await?;
    let api_key = args.api_key.take().map(Arc::<str>::from);
    let envelope = Arc::new(envelope::Envelope::new(
        args.max_concurrent,
        args.memory_budget_mb,
        args.admission_wait_ms,
    ));
    if let (Some(budget), Some(rss)) = (
        args.memory_budget_mb,
        peregrine_io::mem::proc_memory().rss_bytes,
    ) {
        if rss >= budget.saturating_mul(1 << 20) {
            eprintln!(
                "peregrine-serve: resident set after load is {} MiB, already at or above --memory-budget-mb {budget}; \
                 only one request at a time will be admitted",
                rss >> 20
            );
        }
    }
    if let Some(s) = &status {
        s.attach_envelope(Arc::clone(&envelope));
        s.set_extra(
            "model",
            identity_json
                .clone()
                .unwrap_or_else(|| serde_json::json!({"id": model_id})),
        );
        s.set_extra(
            "manifest",
            manifest_summary.clone().unwrap_or(serde_json::Value::Null),
        );
        s.set_extra("build", build_info().summary_json());
        s.set_extra(
            "listen",
            serde_json::json!(listener.local_addr().map(|a| a.to_string()).ok()),
        );
    }
    let server_info = ServerInfo {
        model_dir: dir.clone(),
        identity: tokio::sync::OnceCell::new_with(identity_json),
        manifest: manifest_summary,
        profile,
        run_id: status.as_ref().map(|s| s.run_id()),
        started: std::time::Instant::now(),
    };
    let state = AppState {
        inner: Arc::new(Inner {
            engine,
            tokenizer,
            encode_slots: Arc::new(Semaphore::new(args.max_batch.clamp(4, 64))),
            model_id,
            args,
            memo: parking_lot::Mutex::new(memo),
            chatml_prompt,
            vocab,
            envelope,
            info: server_info,
            sptc,
        }),
    };

    let app = build_router(state, api_key);

    if let Some(s) = &status {
        s.set(RunState::Ready);
    }
    let drain_status = status.clone();
    axum::serve(listener, app)
        .with_graceful_shutdown(async move {
            shutdown_signal().await;
            if let Some(s) = drain_status {
                s.set(RunState::Draining);
            }
        })
        .await?;

    // Wait for the engine thread to drain before returning from `main`.
    //
    // The join handle was `_engine_join` until 2026-08-08 — held, never joined —
    // so the process exited while the engine thread was still alive and
    // `Model::drop` never ran. That silently cost two things the server is
    // documented to do: **`route_stats.json` is written at Drop**, so the HTTP
    // server never persisted routing heat or co-activation across sessions
    // (`COLI_ROUTE_STATS_PERSIST` had no effect here, only in the stdio binary),
    // and the `[ecache]` / `[prefetch] used/wasted/accuracy` shutdown counters
    // never printed — which is why a lane-count sweep against this server could
    // not read the one diagnostic that says whether prefetch is earning its keep.
    //
    // Bounded, because the wait is not guaranteed to end: the engine exits when
    // both request senders drop, and those live in an `Arc<Inner>` that a
    // detached SSE pump task may still hold — graceful shutdown waits for
    // connections, not for `tokio::spawn`ed tasks. Losing the counters is a bad
    // trade for a server that will not exit, so this reports and moves on.
    let (done_tx, done_rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let ok = engine_join.join().is_ok();
        if done_tx.send(ok).is_err() {
            // `main` hit the timeout below and stopped listening. Expected, not a
            // fault — but it means the drain finished *after* the deadline, which
            // is the one case where raising the deadline would have helped.
            peregrine_core::note_advisory_err(
                "engine join handoff",
                &"engine drained after main stopped waiting — consider a longer shutdown deadline",
            );
        }
    });
    let problem = match done_rx.recv_timeout(std::time::Duration::from_secs(30)) {
        Ok(true) => None,
        Ok(false) => {
            eprintln!("peregrine-serve: batch engine thread panicked");
            Some("batch engine thread panicked".to_string())
        }
        // Timeout and Disconnected mean different things and get different words:
        // the first is a slow drain, the second is a watchdog that died before
        // reporting — which would otherwise look like a clean shutdown.
        Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {
            eprintln!(
                "peregrine-serve: batch engine still busy after 30s; \
                 route_stats.json and the [ecache]/[prefetch] counters may be incomplete"
            );
            Some("batch engine still busy after 30s".to_string())
        }
        Err(std::sync::mpsc::RecvTimeoutError::Disconnected) => {
            eprintln!("peregrine-serve: engine join watchdog exited without reporting");
            Some("engine join watchdog exited without reporting".to_string())
        }
    };
    Ok(problem)
}

#[cfg(test)]
mod tests {
    //! The HTTP surface's own contracts — the ones that live in `main.rs` rather
    //! than in `tools.rs`.
    //!
    //! This module did not exist before 2026-08-08, which meant the entire
    //! tool-calling integration — prompt assembly, `tool_choice`, the OpenAI
    //! response shape — was reachable only through a running server with a
    //! loaded model, so nothing exercised it. `tools.rs` was well covered on its
    //! own; the wiring between it and the wire format was not covered at all.
    //!
    //! Fixtures go through `serde_json::from_value` rather than being built by
    //! hand: `ChatRequest`/`ChatMessage` are `Deserialize`-only, and going in
    //! through the wire shape tests the deserialization contract at the same
    //! time — which is precisely what `docs/serving.md` was stale about.

    use super::*;
    use serde_json::json;

    fn msgs(v: serde_json::Value) -> Result<Vec<ChatMessage>, serde_json::Error> {
        serde_json::from_value(v)
    }

    fn tool_defs() -> Result<Vec<tools::ToolDef>, serde_json::Error> {
        serde_json::from_value(json!([{
            "type": "function",
            "function": {
                "name": "bash",
                "description": "run a command",
                "parameters": {"type": "object", "properties": {"command": {"type": "string"}}}
            }
        }]))
    }

    #[test]
    fn the_preamble_lands_in_the_first_system_turn_and_only_there() -> Result<(), serde_json::Error>
    {
        let m = msgs(json!([
            {"role": "system", "content": "you are first"},
            {"role": "system", "content": "you are second"},
            {"role": "user", "content": "hi"}
        ]))?;
        let p = build_prompt(&m, &tool_defs()?, false);
        assert_eq!(
            p.matches("# Tools").count(),
            1,
            "exactly one preamble:\n{p}"
        );
        let first = p.find("you are first").unwrap_or(usize::MAX);
        let tools_at = p.find("# Tools").unwrap_or(usize::MAX);
        let second = p.find("you are second").unwrap_or(usize::MAX);
        assert!(
            first < tools_at && tools_at < second,
            "preamble belongs to the FIRST system turn:\n{p}"
        );
        Ok(())
    }

    #[test]
    fn chatml_preclosed_reasoning_so_the_filter_has_something_to_emit(
    ) -> Result<(), serde_json::Error> {
        let m = msgs(json!([{"role": "user", "content": "Hi"}]))?;
        let p = build_prompt(&m, &[], true);
        assert!(
            p.ends_with("<|im_start|>assistant\n<think>\n\n</think>\n\n"),
            "the reasoning block must arrive pre-closed; got {p:?}"
        );
        // What the filter does with each shape, which is why the default is
        // what it is: ordinary text reaches the client, an unclosed reasoning
        // block is swallowed whole.
        let mut f = tools::OutputFilter::with_tools(&[]);
        assert_eq!(f.push("Paris is the capital."), "Paris is the capital.");
        let mut f2 = tools::OutputFilter::with_tools(&[]);
        assert!(
            f2.push("<think>reasoning that never closes").is_empty(),
            "unclosed reasoning is dropped — the empty-response failure this default avoids"
        );
        Ok(())
    }

    #[test]
    fn chatml_dialect_renders_qwen_markup_not_glm() -> Result<(), serde_json::Error> {
        let m = msgs(json!([
            {"role": "system", "content": "be terse"},
            {"role": "user", "content": "hi"}
        ]))?;
        let p = build_prompt(&m, &[], true);
        // ChatML markup, ending on an assistant turn with the reasoning block
        // already closed (see `chatml_preclosed_reasoning_so_the_filter_has_
        // something_to_emit` for why that closure is load-bearing rather than
        // cosmetic).
        assert!(
            p.contains("<|im_start|>system\nbe terse<|im_end|>\n"),
            "system turn:\n{p}"
        );
        assert!(
            p.contains("<|im_start|>user\nhi<|im_end|>\n"),
            "user turn:\n{p}"
        );
        assert!(
            p.contains("<|im_start|>assistant\n"),
            "assistant turn:\n{p}"
        );
        // Never GLM's control tokens — feeding those to Qwen is the bug this fixes.
        assert!(
            !p.contains("[gMASK]") && !p.contains("<sop>") && !p.contains("<|user|>"),
            "no GLM markup:\n{p}"
        );
        Ok(())
    }

    #[test]
    fn a_system_turn_is_synthesized_only_when_there_are_tools() -> Result<(), serde_json::Error> {
        // Same messages, opposite outcomes — the shape that keeps a conditional
        // from quietly becoming unconditional.
        let m = msgs(json!([{"role": "user", "content": "hi"}]))?;
        let with = build_prompt(&m, &tool_defs()?, false);
        let without = build_prompt(&m, &[], false);
        assert!(
            with.contains("<|system|>"),
            "tools with no system turn must synthesize one:\n{with}"
        );
        assert!(with.contains("# Tools"), "{with}");
        assert!(
            !without.contains("<|system|>"),
            "no tools must not invent a system turn:\n{without}"
        );
        Ok(())
    }

    #[test]
    fn a_tool_result_replays_as_an_observation_not_a_user_turn() -> Result<(), serde_json::Error> {
        let m = msgs(json!([
            {"role": "user", "content": "read it"},
            {"role": "tool", "content": "file contents"}
        ]))?;
        let p = build_prompt(&m, &[], false);
        assert!(
            p.contains("<|observation|>\n<tool_response>\nfile contents\n</tool_response>"),
            "{p}"
        );
        Ok(())
    }

    #[test]
    fn an_unknown_role_is_treated_as_user_content_and_never_as_markup(
    ) -> Result<(), serde_json::Error> {
        let m = msgs(json!([{"role": "<|system|>evil", "content": "hi"}]))?;
        let p = build_prompt(&m, &[], false);
        assert!(
            p.contains("<|user|>\nhi"),
            "unknown role falls back to user:\n{p}"
        );
        assert!(
            !p.contains("evil"),
            "the role string must never reach the prompt:\n{p}"
        );
        Ok(())
    }

    #[test]
    fn an_assistant_turns_calls_replay_as_the_markup_the_model_emitted(
    ) -> Result<(), serde_json::Error> {
        // The round trip that ties this file to tools.rs: render a call into the
        // prompt, then parse that same markup back and require the same call.
        // A divergence between the render and parse sides is invisible to either
        // module's own tests.
        let m = msgs(json!([{
            "role": "assistant", "content": null,
            "tool_calls": [{
                "id": "call_1", "type": "function",
                "function": {"name": "read", "arguments": "{\"filePath\":\"/etc/hosts\"}"}
            }]
        }]))?;
        let p = build_prompt(&m, &[], false);
        // Slice out just the markup: the surrounding `[gMASK]<sop>` and
        // `<|assistant|>` role markers are prompt scaffolding, not model output,
        // and feeding them to the output filter would (correctly) return them as
        // visible text.
        let start = p.find("<tool_call>").unwrap_or(0);
        let end = p
            .rfind("</tool_call>")
            .map_or(p.len(), |i| i + "</tool_call>".len());
        let (text, calls) = split_output(&p[start..end], &[]);
        assert_eq!(text, "", "the replayed markup is a call, not visible text");
        assert_eq!(calls.len(), 1, "prompt: {p}");
        assert_eq!(calls[0].name, "read");
        assert_eq!(calls[0].arguments["filePath"], json!("/etc/hosts"));
        Ok(())
    }

    #[test]
    fn tool_choice_none_is_the_only_value_that_disables_tools() -> Result<(), serde_json::Error> {
        let base = json!({"messages": [{"role": "user", "content": "hi"}], "tools": [{
            "type": "function", "function": {"name": "bash"}
        }]});
        let with_choice = |c: serde_json::Value| -> Result<usize, serde_json::Error> {
            let mut v = base.clone();
            v["tool_choice"] = c;
            let req: ChatRequest = serde_json::from_value(v)?;
            Ok(active_tools(&req).len())
        };
        assert_eq!(with_choice(json!("none"))?, 0, "\"none\" disables tools");
        assert_eq!(
            with_choice(json!("auto"))?,
            1,
            "\"auto\" leaves them active"
        );
        assert_eq!(
            with_choice(json!("required"))?,
            1,
            "peregrine never forces a call"
        );
        // The object form is a *decision*, not an oversight: `.as_str()` is None,
        // so a client naming one function still gets all of them.
        assert_eq!(
            with_choice(json!({"type": "function", "function": {"name": "bash"}}))?,
            1,
            "the object form does not narrow the set"
        );
        let req: ChatRequest = serde_json::from_value(base)?;
        assert_eq!(
            active_tools(&req).len(),
            1,
            "absent tool_choice leaves them active"
        );
        Ok(())
    }

    #[test]
    fn content_may_be_a_string_an_array_of_parts_null_or_absent() -> Result<(), serde_json::Error> {
        let m = msgs(json!([
            {"role": "user", "content": "plain"},
            {"role": "user", "content": [{"type": "text", "text": "a"}, {"type": "image_url"}, {"type": "text", "text": "b"}]},
            {"role": "user", "content": null},
            {"role": "user"}
        ]))?;
        assert_eq!(m[0].text(), "plain");
        assert_eq!(
            m[1].text(),
            "ab",
            "text parts concatenate; non-text parts are dropped"
        );
        assert_eq!(m[2].text(), "");
        assert_eq!(m[3].text(), "");
        Ok(())
    }

    #[test]
    fn a_calls_only_turn_nulls_content_and_finishes_as_tool_calls() {
        let frame = ReplayFrame {
            completion_id: "chatcmpl-abc".into(),
            model_id: "m".into(),
            created: 0,
            prompt_tokens: 1,
        };
        let calls = vec![tools::ParsedCall {
            name: "read".into(),
            arguments: json!({"p": 1}),
        }];
        // No hosted tools configured → `sptc` is None; the wire shape is the
        // plain OpenAI one and `json_completion` must not touch it.
        let v = json_completion("", &calls, None, &frame, 1, FinishReason::Length);
        let choice = &v["choices"][0];
        assert_eq!(
            choice["message"]["content"],
            serde_json::Value::Null,
            "null, not \"\""
        );
        assert_eq!(choice["finish_reason"], json!("tool_calls"));
        assert_eq!(
            choice["message"]["tool_calls"][0]["id"],
            json!("call_abc_0")
        );
        assert!(
            choice["message"]["tool_calls"][0]
                .get("peregrine_result")
                .is_none(),
            "no hosted tools configured → no result field, wire shape untouched"
        );

        // Opposite outcome over the same function: no calls → text and "stop".
        let plain = json_completion("hello", &[], None, &frame, 1, FinishReason::Stop);
        let choice = &plain["choices"][0];
        assert_eq!(choice["message"]["content"], json!("hello"));
        assert_eq!(choice["finish_reason"], json!("stop"));
        assert_eq!(
            choice["message"].get("tool_calls"),
            None,
            "no empty array when there are no calls"
        );
        let capped = json_completion("hello", &[], None, &frame, 1, FinishReason::Length);
        assert_eq!(capped["choices"][0]["finish_reason"], "length");
    }

    #[test]
    fn a_call_id_is_stable_per_completion_and_unique_per_index() {
        assert_eq!(call_id("chatcmpl-xyz", 0), "call_xyz_0");
        assert_eq!(
            call_id("chatcmpl-xyz", 0),
            call_id("chatcmpl-xyz", 0),
            "stable"
        );
        assert_ne!(
            call_id("chatcmpl-xyz", 0),
            call_id("chatcmpl-xyz", 1),
            "unique per index"
        );
        assert_ne!(
            call_id("chatcmpl-a", 0),
            call_id("chatcmpl-b", 0),
            "unique per completion"
        );
    }

    #[test]
    fn split_output_separates_visible_text_from_calls() -> Result<(), serde_json::Error> {
        let (text, calls) = split_output(
            "here you go<tool_call>bash\n<arg_key>command</arg_key>\n<arg_value>ls</arg_value>\n</tool_call>",
            &tool_defs()?,
        );
        assert_eq!(text, "here you go", "trimmed, and no markup");
        assert_eq!(calls.len(), 1);
        assert_eq!(
            calls[0].arguments["command"],
            json!("ls"),
            "declared string stays a string"
        );
        Ok(())
    }

    /// The committed GPT-2 fixture, for tests that need a real tokenizer
    /// (the same fixture the sptc and parity suites load).
    fn test_tokenizer() -> Result<Arc<TokenBackend>, Error> {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../peregrine-token/tests/fixtures/gpt2_tokenizer.json");
        let bytes = peregrine_core::Context::ctx(std::fs::read(&path), || {
            format!("fixture at {}", path.display())
        })?;
        let giga = peregrine_token::GigaTokenizer::from_hf_json_bytes(&bytes)
            .map_err(|e| Error::Format(format!("fixture is BPE: {e}")))?;
        Ok(Arc::new(TokenBackend::from_giga_for_test(giga)))
    }

    // `#[tokio::test]` because axum's SSE response spawns its keep-alive task
    // on `into_response`, which requires a runtime context.
    #[tokio::test]
    async fn a_memoized_streaming_replay_attaches_hosted_tool_results_like_a_fresh_stream(
    ) -> Result<(), Error> {
        // The contract under test: a replayed streaming completion must carry
        // `peregrine_result` for a hosted call exactly as the live stream does
        // (see `json_completion`'s "identically on both paths"). The shadow's
        // `hosted_calls` counter is the observable — `attach_result` is the
        // only thing on the replay path that can increment it, and it is
        // incremented once per hosted call the replay re-emits.
        let tok = test_tokenizer()?;
        let shadow = sptc::ShadowRepl::from_args(&["tokenize".to_string()], &tok, true)?
            .ok_or_else(|| Error::Format("a requested tool must be hosted".into()))?;
        assert_eq!(shadow.stats().hosted_calls, 0, "nothing has run yet");
        let ids = tok
            .encode("<tool_call>tokenize\n<arg_key>text</arg_key>\n<arg_value>hello world</arg_value>\n</tool_call>")?;
        let frame = ReplayFrame {
            completion_id: "chatcmpl-replay".into(),
            model_id: "glm-5.2".into(),
            created: 0,
            prompt_tokens: 1,
        };
        let resp = memo_response(
            true,
            &[],
            &tok,
            &ids,
            &frame,
            ReplayOpts {
                sptc: Some(Arc::clone(&shadow)),
                reason: FinishReason::Stop,
                attribution: None,
            },
        )
        .map_err(|e| Error::Format(format!("{}: {}", e.kind, e.message)))?;
        assert_eq!(resp.status(), StatusCode::OK, "the replay built a response");
        assert_eq!(
            shadow.stats().hosted_calls,
            1,
            "the replay's hosted call went through attach_result, as a fresh stream's would"
        );
        Ok(())
    }
}

#[cfg(test)]
mod serving_identity_tests {
    //! The serving-identity, attribution and envelope contracts, driven
    //! through the real router on a tiny synthetic model (never real weights)
    //! with the committed GPT-2 tokenizer fixture.

    use super::*;
    use serde_json::{json, Value};
    use std::io::{Read, Write};

    type TestResult = Result<(), Box<dyn std::error::Error>>;

    fn model_dir(tag: &str) -> Result<PathBuf, Box<dyn std::error::Error>> {
        let d =
            std::env::temp_dir().join(format!("peregrine_serve_id_{}_{}", std::process::id(), tag));
        if d.exists() {
            std::fs::remove_dir_all(&d)?;
        }
        // Vocab 50257 to match the GPT-2 fixture tokenizer below: serve now
        // (correctly) rejects token ids outside the model vocabulary, so the
        // fixture pair must actually agree — the old 32-vocab model only
        // "worked" because the embed lookup clamped every id to 31.
        peregrine_model::testkit::build_tiny_model_with_vocab(&d, 50257)?;
        let fixture = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../peregrine-token/tests/fixtures/gpt2_tokenizer.json");
        std::fs::copy(fixture, d.join("tokenizer.json"))?;
        Ok(d)
    }

    /// One HTTP/1.1 exchange over a plain socket: `(status, head, body)`.
    fn http(
        addr: std::net::SocketAddr,
        method: &str,
        path: &str,
        headers: &[(&str, &str)],
        body: Option<&Value>,
    ) -> Result<(u16, String, String), Box<dyn std::error::Error>> {
        let mut s = std::net::TcpStream::connect(addr)?;
        let payload = match body {
            Some(b) => b.to_string(),
            None => String::new(),
        };
        let mut req = format!("{method} {path} HTTP/1.1\r\nHost: test\r\nConnection: close\r\n");
        for (k, v) in headers {
            req.push_str(&format!("{k}: {v}\r\n"));
        }
        if body.is_some() {
            req.push_str(&format!(
                "Content-Type: application/json\r\nContent-Length: {}\r\n",
                payload.len()
            ));
        }
        req.push_str("\r\n");
        req.push_str(&payload);
        s.write_all(req.as_bytes())?;
        let mut raw = String::new();
        s.read_to_string(&mut raw)?;
        let (head, body) = raw
            .split_once("\r\n\r\n")
            .ok_or("malformed HTTP response")?;
        let status = head.split_whitespace().nth(1).ok_or("no status")?.parse()?;
        Ok((status, head.to_string(), body.to_string()))
    }

    fn json_body(body: &str) -> Result<Value, Box<dyn std::error::Error>> {
        Ok(serde_json::from_str(body.trim())?)
    }

    /// Build the native app state exactly as `serve_native` does.
    fn state_for(
        dir: &std::path::Path,
        args: Args,
    ) -> Result<(AppState, std::thread::JoinHandle<()>), Box<dyn std::error::Error>> {
        let model = Model::load(dir)?;
        let tokenizer = Arc::new(TokenBackend::load(dir)?);
        let knobs = batch::EngineKnobs::from_env();
        let memo = memo::ResponseMemo::new(8, 1 << 20);
        let profile = server_profile(
            &args,
            &knobs,
            model.prefix_cachable(),
            &memo,
            tokenizer.name(),
        );
        let chatml_prompt = model.uses_chatml_prompt();
        let vocab = model.cfg.vocab as usize;
        let (engine, join) = batch::spawn_full(model, 4, batch::EngineKnobs::from_env(), None)?;
        let envelope = Arc::new(envelope::Envelope::new(
            args.max_concurrent,
            args.memory_budget_mb,
            0,
        ));
        let state = AppState {
            inner: Arc::new(Inner {
                engine,
                tokenizer,
                encode_slots: Arc::new(Semaphore::new(4)),
                model_id: "tiny".into(),
                args,
                memo: parking_lot::Mutex::new(memo),
                chatml_prompt,
                vocab,
                envelope,
                info: ServerInfo {
                    model_dir: dir.to_path_buf(),
                    identity: tokio::sync::OnceCell::new(),
                    manifest: None,
                    profile,
                    run_id: None,
                    started: std::time::Instant::now(),
                },
                sptc: None,
            }),
        };
        Ok((state, join))
    }

    #[test]
    fn identity_and_attribution_appear_only_when_asked_for() -> TestResult {
        let dir = model_dir("http")?;
        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()?;
        let args = Args::try_parse_from([
            "peregrine-serve",
            "--model",
            "unused",
            "--max-concurrent",
            "3",
            "--max-tokens",
            "8",
        ])?;
        let (state, join) = state_for(&dir, args)?;
        let app = build_router(state, None);
        let listener = rt.block_on(tokio::net::TcpListener::bind("127.0.0.1:0"))?;
        let addr = listener.local_addr()?;
        let (stop_tx, stop_rx) = tokio::sync::oneshot::channel::<()>();
        let server = rt.spawn(async move {
            axum::serve(listener, app)
                .with_graceful_shutdown(async {
                    if stop_rx.await.is_err() {
                        peregrine_core::note_advisory_err("test server", &"stop sender dropped");
                    }
                })
                .await
        });

        // Default /health and /metrics keep their documented shape.
        let (code, _, body) = http(addr, "GET", "/health", &[], None)?;
        assert_eq!(code, 200);
        let health = json_body(&body)?;
        let keys: Vec<&str> = health
            .as_object()
            .map_or_else(Vec::new, |o| o.keys().map(String::as_str).collect());
        assert_eq!(
            keys,
            ["memo", "status", "tokenizer"],
            "default /health is unchanged: {health}"
        );
        let (_, _, body) = http(addr, "GET", "/metrics", &[], None)?;
        assert!(
            json_body(&body)?.get("resources").is_none(),
            "default /metrics is unchanged"
        );

        // /info: identity digests reproducible with sha256sum, build, envelope.
        let (code, _, body) = http(addr, "GET", "/info", &[], None)?;
        assert_eq!(code, 200);
        let info = json_body(&body)?;
        let cfg_sha = peregrine_core::sha256::sha256_hex(&std::fs::read(dir.join("config.json"))?);
        let tok_sha =
            peregrine_core::sha256::sha256_hex(&std::fs::read(dir.join("tokenizer.json"))?);
        assert_eq!(info["model"]["config_sha256"], json!(cfg_sha));
        assert_eq!(info["model"]["tokenizer_sha256"], json!(tok_sha));
        assert_eq!(info["model"]["prompt_format"], json!("glm"));
        assert_eq!(info["build"]["package"], json!("peregrine-serve"));
        assert!(
            info["build"].get("git_revision").is_some() && info["build"].get("rustc").is_some()
        );
        assert_eq!(info["resources"]["admission"]["max_concurrent"], json!(3));
        assert!(
            info["resources"]["peak_rss_bytes"]
                .as_u64()
                .is_some_and(|b| b > 0),
            "{info}"
        );
        assert_eq!(info["profile"]["max_tokens"], json!(8));

        // A plain completion carries no attribution.
        let req =
            json!({"messages": [{"role": "user", "content": "hello there"}], "max_tokens": 4});
        let (code, _, body) = http(addr, "POST", "/v1/chat/completions", &[], Some(&req))?;
        assert_eq!(code, 200, "{body}");
        let plain = json_body(&body)?;
        assert!(
            plain.get("peregrine").is_none(),
            "no attribution unless asked: {plain}"
        );

        // The same greedy request with the header: answered by the memo, and says so.
        let attr = [("X-Peregrine-Attribution", "1")];
        let (_, _, body) = http(addr, "POST", "/v1/chat/completions", &attr, Some(&req))?;
        let memo_hit = json_body(&body)?;
        assert_eq!(
            memo_hit["choices"], plain["choices"],
            "attribution adds a field, never changes content"
        );
        let p = &memo_hit["peregrine"];
        assert_eq!(p["served_from"], json!("memo"), "{memo_hit}");
        assert_eq!(p["cache"]["memo_hit"], json!(true));
        assert_eq!(p["model"]["config_sha256"], json!(cfg_sha));
        assert_eq!(p["profile"]["sampling"]["greedy"], json!(true));
        assert_eq!(p["profile"]["sampling"]["max_new"], json!(4));
        assert!(p["profile"]["server"]["par_threads"]
            .as_u64()
            .is_some_and(|n| n >= 1));
        assert!(p["build"].get("git_dirty").is_some());

        // A long prompt twice with different budgets: the memo misses (the key
        // includes max_tokens) and the engine's prefix cache serves the head.
        let long = "the quick brown fox jumps over the lazy dog ".repeat(12);
        let first = json!({"messages": [{"role": "user", "content": long}], "max_tokens": 2});
        let (_, _, body) = http(addr, "POST", "/v1/chat/completions", &attr, Some(&first))?;
        let a = json_body(&body)?;
        assert_eq!(a["peregrine"]["served_from"], json!("engine"), "{a}");
        let prompt_tokens = a["usage"]["prompt_tokens"].as_u64().unwrap_or(0);
        assert!(
            prompt_tokens > 64,
            "the prompt must clear the prefix cache's floor: {prompt_tokens}"
        );
        assert_eq!(
            a["peregrine"]["cache"]["prefilled_tokens"],
            json!(prompt_tokens),
            "a cold first request prefills everything"
        );
        let second = json!({"messages": [{"role": "user", "content": long}], "max_tokens": 3});
        let (_, _, body) = http(addr, "POST", "/v1/chat/completions", &attr, Some(&second))?;
        let b = json_body(&body)?;
        let reused = b["peregrine"]["cache"]["prefix_cache_tokens"]
            .as_u64()
            .unwrap_or(0);
        assert!(
            reused > 0,
            "the prefix cache answered part of the prompt: {b}"
        );
        assert_eq!(
            b["peregrine"]["cache"]["prefilled_tokens"],
            json!(prompt_tokens - reused)
        );
        assert_eq!(b["peregrine"]["served_from"], json!("engine"));

        // Streaming: the closing chunk carries it, and only with the header.
        let stream_req = json!({"messages": [{"role": "user", "content": "stream me"}], "max_tokens": 3, "stream": true});
        let (_, _, body) = http(
            addr,
            "POST",
            "/v1/chat/completions",
            &attr,
            Some(&stream_req),
        )?;
        assert!(
            body.contains("\"peregrine\"") && body.contains("[DONE]"),
            "{body}"
        );
        let (_, _, body) = http(addr, "POST", "/v1/chat/completions", &[], Some(&stream_req))?;
        assert!(
            !body.contains("\"peregrine\"") && body.contains("[DONE]"),
            "{body}"
        );

        // Every admitted request released its slot.
        let (_, _, body) = http(addr, "GET", "/info", &[], None)?;
        let after = json_body(&body)?;
        assert_eq!(after["resources"]["admission"]["in_flight"], json!(0));
        assert!(
            after["resources"]["admission"]["admitted"]
                .as_u64()
                .is_some_and(|n| n >= 4),
            "{after}"
        );

        if stop_tx.send(()).is_err() {
            return Err("server already stopped".into());
        }
        rt.block_on(server)??;
        drop(rt);
        if join.join().is_err() {
            return Err("engine thread panicked".into());
        }
        std::fs::remove_dir_all(&dir)?;
        Ok(())
    }

    /// A tokenizer whose ids exceed the model vocabulary is a misconfigured
    /// container (or a wrong tokenizer file): the request must be refused
    /// with the mismatch named, not silently clamped to the embed table's
    /// last row and served as a different prompt.
    #[test]
    fn chat_rejects_token_ids_outside_the_model_vocabulary() -> TestResult {
        let d = std::env::temp_dir().join(format!("peregrine_serve_oov_{}", std::process::id()));
        if d.exists() {
            std::fs::remove_dir_all(&d)?;
        }
        peregrine_model::testkit::build_tiny_model(&d)?; // vocab 32
        let fixture = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../peregrine-token/tests/fixtures/gpt2_tokenizer.json");
        std::fs::copy(fixture, d.join("tokenizer.json"))?;
        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()?;
        let args = Args::try_parse_from(["peregrine-serve", "--model", "unused"])?;
        let (state, join) = state_for(&d, args)?;
        let app = build_router(state, None);
        let listener = rt.block_on(tokio::net::TcpListener::bind("127.0.0.1:0"))?;
        let addr = listener.local_addr()?;
        let (stop_tx, stop_rx) = tokio::sync::oneshot::channel::<()>();
        let server = rt.spawn(async move {
            axum::serve(listener, app)
                .with_graceful_shutdown(async {
                    if stop_rx.await.is_err() {
                        peregrine_core::note_advisory_err("test server", &"stop sender dropped");
                    }
                })
                .await
        });
        let req =
            json!({"messages": [{"role": "user", "content": "hello there"}], "max_tokens": 4});
        let (code, _, body) = http(addr, "POST", "/v1/chat/completions", &[], Some(&req))?;
        assert_eq!(code, 400, "{body}");
        assert!(
            body.contains("outside the model vocabulary"),
            "the refusal must name the mismatch: {body}"
        );
        if stop_tx.send(()).is_err() {
            return Err("server already stopped".into());
        }
        rt.block_on(server)??;
        drop(rt);
        if join.join().is_err() {
            return Err("engine thread panicked".into());
        }
        std::fs::remove_dir_all(&d)?;
        Ok(())
    }

    #[test]
    fn the_finish_chunk_is_byte_identical_without_attribution() {
        let with_none = finish_event("chatcmpl-1", "m", 7, "stop", None);
        let historical = chunk_event("chatcmpl-1", "m", 7, None, None, Some("stop"));
        assert_eq!(format!("{with_none:?}"), format!("{historical:?}"));
        let with = finish_event(
            "chatcmpl-1",
            "m",
            7,
            "stop",
            Some(json!({"served_from": "engine"})),
        );
        assert!(format!("{with:?}").contains("served_from"));
    }

    #[test]
    fn an_envelope_refusal_is_a_503_with_retry_after() {
        let r = ApiError::refused(&envelope::Refusal::Concurrency {
            limit: 2,
            waited_ms: 0,
        })
        .into_response();
        assert_eq!(r.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(
            r.headers()
                .get(axum::http::header::RETRY_AFTER)
                .map(|v| v.as_bytes()),
            Some(&b"1"[..])
        );
        // Every other error keeps its historical headers.
        let plain = ApiError::bad_request("x").into_response();
        assert!(plain
            .headers()
            .get(axum::http::header::RETRY_AFTER)
            .is_none());
    }

    #[test]
    fn a_mismatched_manifest_refuses_to_start_and_the_status_file_says_failed() -> TestResult {
        let dir = model_dir("manifest")?;
        let work = dir.join("work");
        std::fs::create_dir_all(&work)?;
        let manifest = work.join("serving.json");
        let status_path = work.join("status.json");
        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()?;
        let d = dir.to_string_lossy().into_owned();
        let m = manifest.to_string_lossy().into_owned();

        // Pin the bundle.
        let args = Args::try_parse_from([
            "peregrine-serve",
            "--model",
            &d,
            "--write-serving-manifest",
            &m,
        ])?;
        assert!(matches!(
            rt.block_on(serve_native(args, dir.clone(), None)),
            Ok(None)
        ));
        let pinned: Value = serde_json::from_slice(&std::fs::read(&manifest)?)?;
        assert_eq!(pinned["schema"], json!(identity::MANIFEST_SCHEMA));
        assert!(pinned["weights"][0]["sha256"].is_string());

        // The intact bundle passes verification (and then fails only to bind,
        // because the port is taken — proving the gate let it through).
        let taken = std::net::TcpListener::bind("127.0.0.1:0")?;
        let port = taken.local_addr()?.port().to_string();
        let args = Args::try_parse_from([
            "peregrine-serve",
            "--model",
            &d,
            "--serving-manifest",
            &m,
            "--port",
            &port,
        ])?;
        let err = match rt.block_on(serve_native(args, dir.clone(), None)) {
            Err(e) => e.to_string(),
            Ok(_) => String::from("started"),
        };
        assert!(
            !err.contains("serving manifest") && err.to_ascii_lowercase().contains("in use"),
            "verification must pass and only the bind fail: {err}"
        );

        // A swapped tokenizer: refused, with the reason, and recorded as failed.
        let mut tok = std::fs::read(dir.join("tokenizer.json"))?;
        tok.push(b' ');
        std::fs::write(dir.join("tokenizer.json"), tok)?;
        let args = Args::try_parse_from([
            "peregrine-serve",
            "--model",
            &d,
            "--serving-manifest",
            &m,
            "--port",
            &port,
        ])?;
        let status = Arc::new(status::StatusHandle::start(
            &status_path,
            std::time::Duration::from_secs(5),
        )?);
        let result = rt.block_on(serve_native(args, dir.clone(), Some(Arc::clone(&status))));
        let err = match &result {
            Err(e) => e.to_string(),
            Ok(_) => String::from("started"),
        };
        assert!(
            err.contains("refusing to start") && err.contains("tokenizer.json sha256"),
            "{err}"
        );
        status.finish(result.map(|_| ()).map_err(|e| e.to_string()));
        let rec = status::describe(&status_path)?;
        assert_eq!(rec["derived_state"], json!("failed"));
        assert!(
            rec["record"]["error"]
                .as_str()
                .is_some_and(|e| e.contains("tokenizer.json sha256")),
            "{rec}"
        );
        drop(taken);
        std::fs::remove_dir_all(&dir)?;
        Ok(())
    }

    #[test]
    fn native_stream_cli_flags_and_disconnect_releases_permit() -> TestResult {
        let dir = std::env::temp_dir().join(format!(
            "peregrine_main_native_sse_{}_{}",
            std::process::id(),
            seed()
        ));
        let store = dir.join("store");
        let write_st = |rel: &str,
                        layer: Option<usize>,
                        tensors: &[(&str, Vec<usize>, Vec<f32>)]|
         -> Result<Value, Box<dyn std::error::Error>> {
            let mut data = Vec::<u8>::new();
            let mut header = serde_json::Map::new();
            let mut sorted: Vec<_> = tensors.iter().collect();
            sorted.sort_by_key(|(name, _, _)| *name);
            for (name, shape, vals) in sorted {
                let start = data.len();
                for &v in vals {
                    data.extend_from_slice(&v.to_le_bytes());
                }
                header.insert(
                    (*name).to_string(),
                    json!({"dtype": "F32", "shape": shape, "data_offsets": [start, data.len()]}),
                );
            }
            let mut hdr = serde_json::to_vec(&Value::Object(header))?;
            while hdr.len() % 8 != 0 {
                hdr.push(b' ');
            }
            let mut file_bytes = Vec::with_capacity(8 + hdr.len() + data.len());
            file_bytes.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
            file_bytes.extend_from_slice(&hdr);
            file_bytes.extend_from_slice(&data);
            let path = store.join(rel);
            if let Some(parent) = path.parent() {
                std::fs::create_dir_all(parent)?;
            }
            std::fs::write(&path, &file_bytes)?;
            Ok(json!({
                "path": rel,
                "sha256": peregrine_core::sha256::sha256_hex(&file_bytes),
                "bytes": file_bytes.len() as u64,
                "layer": layer,
            }))
        };
        let (h, c, f, inter, vocab) = (4usize, 2usize, 2usize, 2usize, 259usize);
        std::fs::create_dir_all(&store)?;
        std::fs::write(
            store.join("config.json"),
            json!({
                "hidden_size": h,
                "num_layers": 1,
                "num_heads": 1,
                "num_kv_heads": 1,
                "context": 32,
                "intermediate_size": inter,
                "cond_hidden_size": c,
                "frequency_embedding_size": f,
                "attention": "dense",
                "rotary_fraction": 0.5,
                "qk_norm": false,
                "experts_per_box": 1,
                "top_box": 1,
                "top_expert": 1,
                "mosme_every": 2,
                "vocab_size": vocab,
            })
            .to_string(),
        )?;
        let mut emb = vec![0.0f32; vocab * h];
        for d in 0..h {
            emb[65 * h + d] = 1.0;
        }
        let files = vec![
            write_st(
                "base/embed.safetensors",
                None,
                &[
                    ("model.token_embedding.weight", vec![vocab, h], emb),
                    ("model.time_embedder.linear_1.weight", vec![f, c], vec![0.0; f * c]),
                    ("model.time_embedder.linear_1.bias", vec![c], vec![0.0; c]),
                    ("model.time_embedder.linear_2.weight", vec![c, c], vec![0.0; c * c]),
                    ("model.time_embedder.linear_2.bias", vec![c], vec![0.0; c]),
                ],
            )?,
            write_st(
                "base/head.safetensors",
                None,
                &[
                    ("readout.weight", vec![2, h], vec![0.0; 2 * h]),
                    ("readout.bias", vec![h], vec![0.0; h]),
                ],
            )?,
            write_st(
                "base/norm.safetensors",
                None,
                &[("model.final_norm.Rms.weight", vec![h], vec![1.0; h])],
            )?,
            write_st(
                "base/layer-000.safetensors",
                Some(0),
                &[
                    ("model.layers.0.ada_ln.linear.weight", vec![c, 6 * h], vec![0.0; c * 6 * h]),
                    ("model.layers.0.ada_ln.linear.bias", vec![6 * h], vec![0.0; 6 * h]),
                    ("model.layers.0.layernorm_before.Rms.weight", vec![h], vec![1.0; h]),
                    ("model.layers.0.layernorm_after.Rms.weight", vec![h], vec![1.0; h]),
                    ("model.layers.0.attention.query.weight", vec![h, h], vec![0.0; h * h]),
                    ("model.layers.0.attention.query.bias", vec![h], vec![0.0; h]),
                    ("model.layers.0.attention.key.weight", vec![h, h], vec![0.0; h * h]),
                    ("model.layers.0.attention.key.bias", vec![h], vec![0.0; h]),
                    ("model.layers.0.attention.value.weight", vec![h, h], vec![0.0; h * h]),
                    ("model.layers.0.attention.value.bias", vec![h], vec![0.0; h]),
                    ("model.layers.0.attention.dense.weight", vec![h, h], vec![0.0; h * h]),
                    ("model.layers.0.attention.dense.bias", vec![h], vec![0.0; h]),
                    ("model.layers.0.mlp.Dense.fc_in.weight", vec![h, inter], vec![0.0; h * inter]),
                    ("model.layers.0.mlp.Dense.fc_in.bias", vec![inter], vec![0.0; inter]),
                    ("model.layers.0.mlp.Dense.fc_out.weight", vec![inter, h], vec![0.0; inter * h]),
                    ("model.layers.0.mlp.Dense.fc_out.bias", vec![h], vec![0.0; h]),
                ],
            )?,
        ];
        std::fs::write(
            store.join("manifest.json"),
            json!({
                "format_version": 1,
                "base_digest": "b".repeat(64),
                "student_config": {"context": 32},
                "domains": [
                    {"module": {"group": "field", "key": "general"}, "contract_domain": "field/general", "module_digest": "2".repeat(64)},
                ],
                "files": files,
            })
            .to_string(),
        )?;

        let store_arg = store.to_string_lossy().into_owned();
        let args = Args::try_parse_from([
            "peregrine-serve",
            "--nina-modules",
            &store_arg,
            "--nina-stream-native",
            "--nina-repetition-penalty",
            "1.1",
            "--nina-no-repeat-ngram",
            "3",
            "--nina-threads",
            "2",
            "--max-batch",
            "1",
        ])?;
        assert!(args.nina_stream_native);
        assert_eq!(args.nina_no_repeat_ngram, 3);
        assert_eq!(args.nina_threads, 2);

        let opts = nina_modules::NativeStreamOptions {
            repetition_penalty: 1.0,
            no_repeat_ngram_size: 0,
            threads: args.nina_threads,
        };
        let nina = nina_modules::NinaModules::load(
            &store,
            nina_modules::NinaEngineOptions {
                decoder: None,
                native: Some(opts),
            },
            dir.join("root"),
            None,
            8,
            1,
            None,
        )?;
        let streamer = Arc::new(peregrine_model::nina_stream::NinaModuleStreamer::open(
            &store,
            peregrine_core::module_store::Verify::Full,
            opts.threads,
        )?);
        let resolved = nina.resolve("nina/auto", None).map_err(|e| e.message)?;

        let rt = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(2)
            .enable_all()
            .build()?;
        rt.block_on(async {
            // 1. Simulate client disconnect right after the first streamed delta;
            // the single admission permit (`max_batch = 1`) must be released once
            // the blocking worker observes the dropped receiver.
            let mut handle = nina
                .complete_native_stream(
                    streamer.clone(),
                    opts,
                    &resolved,
                    "A",
                    6,
                    ("none (native stream)", 0),
                )
                .map_err(|e| e.message)?;
            let first = handle.deltas.recv().await;
            assert!(first.is_some(), "expected at least one streamed delta");
            drop(handle);

            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
            let second = loop {
                match nina.complete_native_stream(
                    streamer.clone(),
                    opts,
                    &resolved,
                    "A",
                    3,
                    ("none (native stream)", 0),
                ) {
                    Ok(h) => break h,
                    Err(err) if err.status == axum::http::StatusCode::SERVICE_UNAVAILABLE => {
                        if std::time::Instant::now() >= deadline {
                            return Err("permit was not released after client disconnect".into());
                        }
                        tokio::time::sleep(std::time::Duration::from_millis(5)).await;
                    }
                    Err(err) => return Err(err.message.into()),
                }
            };
            let mut deltas = second.deltas;
            let mut text = String::new();
            while let Some(chunk) = deltas.recv().await {
                text.push_str(&chunk);
            }
            let report = second.report.await?.map_err(|e| e.message)?;
            assert_eq!(text, "AAA");
            assert_eq!(report["answer"].as_str(), Some("AAA"));
            assert_eq!(report["finish"].as_str(), Some("length"));
            Ok::<(), Box<dyn std::error::Error>>(())
        })?;
        std::fs::remove_dir_all(&dir)?;
        Ok(())
    }
}
