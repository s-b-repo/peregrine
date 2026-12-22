[« Docs index](README.md)

# Serving: `peregrine-serve` HTTP server

`peregrine-serve` is the native OpenAI-compatible HTTP server (axum/tokio) with
continuous batching. One dedicated engine thread (`peregrine-batch`) owns the
model; HTTP handlers only exchange token ids with it over channels. The crate
is `#![forbid(unsafe_code)]`.

```bash
cargo run --release -p peregrine-serve -- --model /path/to/model --port 8080
```

Boot logs the tokenizer backend and listening address to stderr. SIGINT and
SIGTERM drain in-flight connections before shutdown.

`scripts/start-serve.sh` forwards the same CLI flags for native and Omni
serving. Set `PEREGRINE_CUDA=1` to build it with CUDA.

## Serve the trained Nina and TRISKELE models

Point the standalone server at an extracted Nina demo bundle with its Omni,
Subnext, and Unifur runtimes and trained checkpoints.

```bash
cargo run --locked --release -p peregrine-serve -- \
  --omni-suite /path/to/triskele-nina-demo --port 8080 --max-batch 4
```

Peregrine lists the bundle's model IDs and aliases at `/v1/models`. Choose an ID
when calling `/v1/chat/completions`. For example, ask the default Nina evidence
route about Subnext.

```bash
curl --fail-with-body http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  --data '{"model":"nina","messages":[{"role":"user","content":"What does Subnext do for the Omni pipeline?"}]}'
```

Omni selects the checkpoint and invokes its native inference runtime. The
JSON response includes the model's checkpoint or task metadata in `omni`.
With `"stream": true`, Peregrine sends the completed reply as a text delta.
Bundles with a chat-capable worker accept an alternating conversation history
for their chat routes. When the bundle supports handing off Nina chat
generation, Peregrine invokes the Unifur decoder for the trained checkpoint
and applies the requested completion limit and the server cap. Older workers
advertise model families as strings. A worker can declare history support
explicitly in its roster with `{"family":"text generation","input":"messages"}`
and accept history over `invoke --messages`.

Use `--context-store` to point the evidence models at an indexed Subnext store.
`--suite-artifacts` selects a different artifact directory and `--omni-bin`
selects a different Omni executable. In this mode `--max-batch` sets the
maximum number of simultaneous Omni workers.

| Flag | Default | Notes |
|---|---|---|
| `--omni-suite <bundle>` | unset | serve the bundle's trained checkpoints; conflicts with `--model` |
| `--suite-artifacts <dir>` | `<bundle>/artifacts` | artifact root (chat bundle, `runtime/dblocks`, references) |
| `--omni-bin <path>` | `runtime/omni` under the artifact root | Omni executable |
| `--context-store <dir>` | unset | indexed Subnext store for the evidence routes |

`--max-batch` must be between 1 and 64 here. Requests are not queued: when
every worker is busy the server answers `503 overloaded_error`. Input is
limited to 16 KiB of UTF-8 text without NUL, an unknown model id is a `404`,
and a request that runs past the 115-second inference deadline gets
`504 timeout_error`. `--api-key` protects `/v1/*`; `/health` and `/info` stay
open.

## Serve a Nina expert-module store

A Nina module store (`manifest.json`, `base/`, `experts/<box>/<key>/`, exported
by Unifur's `expert_modules`) holds one shared base plus one plug-in expert per
programming language and per security field. Experts are trained in isolation,
so nothing in the weights chooses between them: the request does.

```bash
cargo run --locked --release -p peregrine-serve -- \
  --nina-modules /path/to/store --nina-decoder /path/to/dblocks \
  --nina-root /var/lib/peregrine-nina --port 8080 --max-batch 2
```

`/v1/models` lists `nina/auto` and one `nina/<box>/<key>` per stored expert,
spelled as in the domain contract (`nina/coding/rust`, `nina/coding/js_ts`,
`nina/cybersecurity/web_security`). The registry spelling (`nina/coding/jsts`)
is accepted too. In `--nina-modules` mode, clients such as `omni model peregrine`
can omit the `model` field. The server then uses `nina/auto` and reports that
ID in the response. An explicit `domain` still selects the requested expert.

- `nina/<box>/<key>` serves that expert. An explicit choice always wins.
- `nina/auto` (or `nina`) lets Unifur's deterministic classifier choose from
  code fences, file names and extensions, shebangs, language keywords and
  security-field vocabulary. Below the confidence threshold
  (`--nina-threshold`, default 0.55) the shared base answers alone and the
  response says so.
- Two optional extension fields refine the choice: `domain`
  (`box/key[,box/key...]` or `auto`) and `domain_files` (up to 8 file names the
  request is about, such as the workspace file an agent is editing). A `domain`
  that names a different expert than the model id is a `400`.

```bash
curl --fail-with-body http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  --data '{"model":"nina/auto","domain_files":["src/lib.rs"],
           "messages":[{"role":"user","content":"Why does this not compile?"}]}'
```

Each request runs `dblocks nina chat --modules STORE --json`. It composes the
base plus the selected expert(s) only (minimal layout: no other expert is
resident or costs compute), decodes greedily, and appends the turn to the
chained log under `--nina-root` (default `peregrine-nina-<port>` in the temp
directory). The request takes one user message, optionally after one system
message. Tools are refused.

The response is a normal `chat.completion` plus one extra top-level object,
`nina_modules`, which OpenAI clients ignore. On a stream it rides on the closing
chunk.

| Field | Meaning |
|---|---|
| `manifest_sha256` | sha256 of the store's `manifest.json` |
| `base_digest` | the shared base every expert was trained against |
| `experts[]` | `contract_domain`, `module`, `box_id`, `module_digest` of each serving expert; empty for base-only |
| `base_only` | `true` when no expert served |
| `selection` | `mode` (`explicit`, `auto`, `base_only`), `reason`, `threshold`, and for auto the classifier's `confidence`, `top_k` and evidence |
| `context` | Subnext working-set summary (hits, injected ids) |

Peregrine reads `manifest.json` at startup and refuses (`500`) any answer whose
reported manifest digest, base digest or expert digest differs: a store changed
under a running server is not served silently. `/info` reports the store's
digests, experts, context window and threshold. `--max-tokens` caps generation
as usual; a prompt that does not fit the store's context window with the
requested tokens gets a `413`.

| Flag | Default | Notes |
|---|---|---|
| `--nina-modules <store>` | unset | serve a module store; conflicts with `--model` and `--omni-suite` |
| `--nina-decoder <dblocks>` | **required** with `--nina-modules` | the Unifur CLI that composes and decodes |
| `--nina-root <dir>` | `$TMPDIR/peregrine-nina-<port>` | chained chat log and operator stop marker |
| `--nina-threshold <p>` | `0.55` (Unifur's) | auto-routing confidence below which the base serves alone |
| `--nina-sessions <dir>` | unset | durable conversation memory: one turn file per request `session` id |
| `--nina-session-bytes <n>` | `4096` | bytes of a session's history injected into one prompt |
| `--nina-session-retention-bytes <n>` | `max(16 × --nina-session-bytes, 1 MiB)` | maximum bytes retained on disk per session turn file (requires `--nina-sessions`; trims oldest JSONL lines while always keeping the newest turn; clamped `>= 1`) |

With `--nina-sessions`, a request's `session` field selects a conversation:
`[system]?, (user|assistant)*, user` is accepted (without it, one user message
only), the session's newest turns are injected as a labelled transcript ahead
of the current prompt, and the question and answer are appended afterwards.
Only the injected window is capped by `--nina-session-bytes`, and the turns
that did not fit are reported (`history.dropped`) rather than silently
dropped; on-disk retention is bounded by `--nina-session-retention-bytes`
(default `max(16 × --nina-session-bytes, 1 MiB)`). A first turn, or a server
without `--nina-sessions`, injects nothing.

Native streaming safety (`nina_modules.rs`):

- `flush_utf8_prefix` holds incomplete trailing multi-byte UTF-8 sequences for
  the next byte and emits invalid sequences lossily so valid bytes after them
  do not stall. Any remaining trailing bytes flush at stream end only when
  `stream_open && res.is_ok()`.
- If the background native stream task reports an error or closes `report_rx`
  before sending a completion report, SSE emits an explicit `{"error": ...}`
  event and ends the stream instead of hanging or faking completion.

In the continuous-batching engine (`batch.rs`), `finish_prefill_chunk` rejects
malformed logit buffers where `logits.len()` matches neither `vocab` nor
`chunk_len * vocab` (returning `0` emitted tokens rather than slicing past or
silently reading garbage).

Limits in this mode:

- `--max-batch` (1 to 64) is the number of decoder processes that may run at
  once. Requests are not queued: when all are busy the server answers
  `503 overloaded_error`.
- The prompt must be non-empty UTF-8 of at most 16 KiB without NUL, and
  `domain_files` takes at most 8 names of up to 512 bytes each, without
  control characters.
- Generation is capped at the smallest of the request's budget,
  `--max-tokens` and the decoder's own 1024-token ceiling.
- A decoder run that passes the 115-second deadline is killed and the request
  gets `504 timeout_error`. An unknown model id is a `404` that lists the ids
  this store serves.
- `--api-key` protects `/v1/*`; `/health` and `/info` stay open. The decoder
  process does not inherit `PEREGRINE_API_KEY`.

Building the store and the `dblocks` decoder is Unifur's side. Peregrine's
unit tests drive this mode with a fake decoder script, so check a new store
with one real request and confirm that `nina_modules.experts` names the
expert you expected.

## CLI flags

The following defaults describe single-model serving.

| Flag | Default | Notes |
|---|---|---|
| `--model <dir>` | **required** (env: `COLI_MODEL`) | model dir with `config.json`, `*.safetensors`, `tokenizer.json` |
| `--host <host>` | `127.0.0.1` | localhost-only by default |
| `--port <port>` | `8080` | |
| `--api-key <key>` | unset (env: `PEREGRINE_API_KEY`) | enables bearer auth when set |
| `--max-tokens <n>` | `1024` | hard server cap on generated tokens per request |
| `--max-prompt-tokens <n>` | `8192` | hard cap on encoded prompt tokens (413 above it) |
| `--model-id <id>` | Checkpoint directory name | id reported by `/v1/models` and echoed in responses |
| `--max-batch <n>` | `32` | continuous-batching width ceiling |
| `--bench-tokenizer <file>` | unset | tokenizer throughput bench, then exit (no weights loaded) |
| `--host-tool <name>` | none (repeatable) | server-hosted tools (`tokenize`, `detokenize`, `count_tokens`) executed when the model calls them, speculated while the call streams — [sPTC](sptc.md); unknown name = boot error |

Opt-in serving identity, resource and lifecycle flags. Each is off by default,
and without them startup, routes and response bodies are unchanged. See
[Serving identity, attribution and the resource envelope](#serving-identity-attribution-and-the-resource-envelope).

| Flag | Default | Notes |
|---|---|---|
| `--serving-manifest <json>` | unset | refuse to start unless the model matches the manifest |
| `--write-serving-manifest <json>` | unset | hash the model directory into a manifest, then exit (no engine load) |
| `--attribution` | off | `peregrine` object on completions, `identity` on `/health`, `resources` on `/metrics` |
| `--max-concurrent <n>` | unset | at most `n` requests in the engine; others wait or get `503` |
| `--memory-budget-mb <mib>` | unset | `503` while resident memory is at or above the budget |
| `--admission-wait-ms <ms>` | `0` | how long an over-budget request waits for a slot |
| `--status-file <path>` | unset | durable lifecycle record with a heartbeat |
| `--status-interval-secs <s>` | `10` | heartbeat period. Readers call the record stale after 3 missed beats |
| `--read-status <path>` | — | print the derived state of a status file as JSON, then exit |
| `--build-info` | — | print build provenance as JSON, then exit |
| `--parity-canary` | — | run the runtime parity canary on `--model`, print JSON, exit non-zero on divergence |
| `--parity-tokens <n>` | `8` | tokens per prompt for `--parity-canary` |

## Endpoints

### `GET /health`

No auth. `200` →
`{"status":"ok","tokenizer":"gigatoken","memo":{"hits":0,"misses":0,"entries":0,"bytes":0}}`
(the `tokenizer` value names the lane actually in use — `huggingface` when the
HF fallback serves the checkpoint).

`memo.hits` counts requests answered from the [response memo](#response-memo) without
entering the model at all — the one rate here that measures work *not* done.

### `GET /v1/models`

Auth required when an API key is configured. Returns one model card:

```json
{"object":"list","data":[{"id":"glm-5.2","object":"model","owned_by":"peregrine"}]}
```

### `POST /v1/debug/tokenize`

Auth required when an API key is configured (like every `/v1/*` route). A
debugging aid for prompt/markup bugs: accepts the same `messages` body as
chat completions, runs the exact prompt-building + encoding path, and
returns `{"prompt": …, "ids": […], "pieces": […], "n_tokens": N}` —
per-token-id decoded pieces alongside the ids (an id that renders to nothing
is often the signature that matters). **The prompt is echoed verbatim,
control markup included** — that is the point, but it means the response
contains whatever you sent it, so keep auth on.

### `POST /v1/chat/completions`

Auth required when an API key is configured. Request fields (all optional
except that `messages` must be non-empty; unknown fields are ignored):

| Field | Type | Default | Behavior |
|---|---|---|---|
| `messages` | `[{role, content, …}]` | — | required non-empty. `content` may be a string, `null`, absent, or an **array of `{type, text}` parts** (parts without `text` are dropped, the rest concatenated). Assistant turns may carry `tool_calls`; `role: "tool"` is accepted and replayed as an observation |
| `tools` | `[{type, function:{name, description, parameters}}]` | none | tool schemas, rendered into the system turn — see [Tool calling](#tool-calling) |
| `tool_choice` | string or object | none | only the exact string `"none"` is honoured, and it disables tools for that request. Any other value (including `"auto"`, `"required"`, or an object naming a function) leaves all tools active — peregrine does not force a call |
| `max_completion_tokens` or `max_tokens` | int | `256` | Positive completion budget capped by `--max-tokens`. `max_completion_tokens` takes precedence when both are present. |
| `temperature` | float | `0.0` (greedy) | clamped to `[0.0, 2.0]`; note the default differs from OpenAI's `1.0` |
| `top_p` | float | `0.95` | clamped to `[0.0, 1.0]` |
| `top_k` | int | `0` (off) | rank cutoff, applied **before** `top_p` and renormalized — the order DFlash and the Qwen/GLM model cards use. Not an OpenAI field; accepted because every client talking to those model families sends it. `0` is off, as in vLLM/SGLang |
| `stream` | bool | `false` | SSE streaming when `true` |
| `response_format` | `{"type": "json_object"}` | none | constrain the completion to a valid JSON **object**, enforced per token by an incremental prefix automaton — see [Structured output](#structured-output). `{"type": "text"}` and an absent field are identical |

`model`, `n`, `stop`, `seed`, `logprobs`, penalties, and
`stream_options` are not supported (ignored). Stop ids
come from the model's `config.json` `eos_token_id` and are never emitted.
Non-greedy sampling is seeded from the clock, so it is not reproducible;
`temperature: 0` is deterministic.

The loaded architecture selects either the GLM prompt format with
`[gMASK]<sop>` and role markers or Qwen's ChatML format.

**Non-streaming response** (`200`):

```json
{"id":"chatcmpl-<nanos>","object":"chat.completion","created":1755100000,
 "model":"glm-5.2",
 "choices":[{"index":0,"message":{"role":"assistant","content":"..."},
             "finish_reason":"stop"}],
 "usage":{"prompt_tokens":12,"completion_tokens":34,"total_tokens":46}}
```

The finish reason is `"stop"` at EOS, `"length"` when the token budget is
exhausted, or `"tool_calls"` when the response includes tool calls.

**Streaming response** (`200`, `text/event-stream`; keep-alive comment every
15 s). The first chunk carries the assistant role delta; every chunk carries
the completion `id` and `created`. Content chunks:

```
data: {"id":"chatcmpl-<nanos>","object":"chat.completion.chunk","created":...,"model":"glm-5.2","choices":[{"index":0,"delta":{"content":"<text>"},"finish_reason":null}]}
```

then a final finish chunk with an empty delta, then `data: [DONE]`.
Deltas are decoded-text suffixes — a token that doesn't lengthen the decoded
string emits no chunk. If an engine error occurs mid-stream, the stream emits
`data: {"error":{"message":"..."}}` and ends without a finish chunk or
`[DONE]`. A client disconnect aborts the request and the sequence is retired
on the next engine step. A full queue returns an OpenAI-shaped `503`
`overloaded_error`. The default backlog is 128 requests.

**Errors** use the OpenAI shape `{"error":{"message":"…","type":"…"}}`:

| Status | Trigger |
|---|---|
| 400 | Empty messages or a zero completion budget |
| 401 | missing or invalid API key (`Authorization: Bearer <key>` required) |
| 413 | prompt exceeds `--max-prompt-tokens` |
| 500 | tokenizer failure or engine error |

Bearer authentication runs before JSON extraction. Authenticated requests with
malformed JSON receive a structured client error.

### Tool calling

OpenAI clients send tool *schemas* in a `tools` array and expect calls back in
`choices[].message.tool_calls`. GLM-5.2 reads schemas from the system turn and
emits calls as `<tool_call>` markup its tokenizer has dedicated tokens for.
peregrine bridges the two in both directions, so an OpenAI-shaped client needs
no changes.

**Request → prompt.** Schemas render into a `# Tools` block inside the **first**
system turn (a system turn is synthesized if the request has none). This is
GLM's own template placement: a bare tools turn with no system content trains
the model to answer the schema instead of using it. `tool_choice: "none"`
suppresses the block entirely; see the field table for why no other value
changes anything. Assistant turns carrying `tool_calls` are rendered back into
`<tool_call>` markup so a multi-turn conversation replays to the model in the
form it emitted, and `role: "tool"` turns become `<|observation|>` with the
result wrapped in `<tool_response>`.

**Output → response.** A streaming filter splits the token stream into visible
text, tool calls, and `<think>` reasoning, holding back any suffix that could
still turn out to be a marker — so a `<tool_call>` arriving one character at a
time never leaks a fragment to the client. Then:

- A response that includes a tool call reports `"tool_calls"`.
- `content` is `null` on a calls-only turn, and the text otherwise.
- Call ids are `call_<completion-id-without-the-chatcmpl-prefix>_<index>`, stable
  between the streaming and non-streaming paths for the same completion.
- Argument values are typed **from the declared schema**, falling back to
  sniffing only for undeclared parameters. This is what keeps a shell command
  `1.10` a string instead of the float `1.1`, and a file named `true` a string
  instead of a boolean.
- `<think>` blocks are dropped, not shown.

**One deliberate divergence from OpenAI's streaming shape:** peregrine emits one
*whole* call per SSE chunk, where OpenAI fragments `arguments` across deltas. The
markup is not a well-formed call until its closing tag arrives, so emitting
partial arguments would mean emitting text that may never become valid JSON.
Clients that accumulate `arguments` deltas still work — they receive one delta
containing the whole string.

**Truncation.** A call cut off at the token cap is still parsed and returned:
the call is the point of the turn, so a recovered one beats a discarded one. An
unclosed `<think>` block is *not* recovered — reasoning is not for the client —
so a response truncated mid-reasoning is an empty one.

### `X-Peregrine-Priority` header

On `/v1/chat/completions` only. `high`, `1`, or `true` (case-insensitive) →
high priority; anything else, or absence, → normal. Each engine tick drains
the high queue first. Priority reorders **admission only** — it never changes
any request's token stream.

## Structured output

`response_format: {"type": "json_object"}` constrains a completion to a valid
JSON object. The constraint is applied to the sampler's logits token by token —
an invalid continuation has probability zero rather than merely being
discouraged — by a hand-rolled prefix automaton (`serve/src/jsonmask.rs`, no
new dependency): a context stack for nested objects/arrays plus one scalar
sub-state. A token survives only if the text so far remains a prefix of *some*
valid JSON object document; incomplete is fine, dead is not.

What it guarantees and what it does not:

- **Guarantees:** the completion parses as a JSON object, or the request ends
  with an explicit error (`response_format: no token can continue this JSON
  document`) if the tokenizer has no piece the automaton requires. A document
  that has closed ends the run as a normal stop.
- **Does not:** schema conformance. `json_schema` is **refused with a 400**
  rather than silently ignored — the same rule `tool_choice` follows, because a
  caller that asked for constrained JSON and got prose has no way to notice.
- **Speculation is suppressed** for a constrained sequence: `accept_run`
  decides by the model's own argmax over the *unmasked* logits, so masking only
  the commit would break the greedy identity speculation exists to preserve.
  `/metrics` reports `spec.json_masked_tokens` and
  `spec.json_spec_suppressed` beside it.

The automaton is tokenizer-agnostic (it sees each token's text), so it needs
the server's tokenizer to advance — wired at spawn, and if it is unavailable
the request is refused rather than served unconstrained.

## Response memo

`COLI_MEMO_ENTRIES` (default 32) and `COLI_MEMO_MB` (default 64) bound a cache of
completed responses; either at `0` disables it. A hit answers the request *before*
it reaches the engine, so it consumes no batch slot and produces no KV state.

This is worth more here than on a typical inference server: one token costs a pass
over gigabytes of streamed experts, and an OpenAI-compatible endpoint is re-asked the
same question constantly — health checks, retried requests, eval fixtures, clients
that re-send an unchanged conversation.

Three rules keep it from being a correctness hazard.

- **The key is the complete request semantics** — prompt token ids, `max_tokens`,
  `top_p` (by bit pattern), `top_k` and the model id — **compared field-by-field,
  never hashed.** Same rule as the prefix cache, same reason: a hash collision would serve
  one caller another caller's answer, silently and unboundedly.
- **Only `temperature == 0` is eligible.** Sampling draws against a clock-derived
  seed; replaying a stored draw would quietly turn a sampling endpoint into a
  deterministic one, and a user asking twice for variety would get the same text with
  no indication why. Greedy decoding is reproducible by contract, so that is where
  memoization is honest.
- **Entries hold token ids, not wire bytes.** The framing is rebuilt per request —
  its own completion id and `created` — so a streaming request can be served from an
  entry a non-streaming request created, and no request's identifiers leak into
  another's response.

A generation that did not finish (engine error, client disconnect mid-stream) is
never stored: a truncated answer replayed as a complete one is worse than no memo.

## Continuous batching

- **Chunked prefill:** one pending prompt advances per engine tick (round-robin
  across pending prompts), interleaved with decode — admitting a long prompt
  never stalls the in-flight batch. The chunk grows geometrically with position
  (`max(64, pos/4)`; `COLI_PREFILL_CHUNK_DIV`, `0` = fixed 64), which keeps
  total prefill work linear in prompt length instead of quadratic.
  Bit-identical to whole-prompt prefill (asserted by
  `engine_chunked_prefill_matches_reference`).
- **Fused prefill (default on):** the prefill chunk rides the decode batch's
  forward, sharing one routed-expert union instead of streaming two disjoint
  ones (`COLI_FUSE_PREFILL=0` restores the two-forward tick).
  `COLI_MAX_BATCH_ROWS` optionally bounds the fused forward's total rows
  (chunk yields first; draft depth bounds itself to fit).
- **Prefix cache (default 2048 MB):** completed prompts *and their generated
  tokens* seed later requests sharing a token prefix — a multi-turn client's
  next request is a refcount bump, not a re-prefill (`COLI_PREFIX_CACHE_MB`,
  `0` disables). Matching is exact-token comparison, never a hash.
- **Working cap:** `--max-batch` is the ceiling. With `COLI_BATCH_SLA_MS=<ms>`
  an EWMA of per-step wall time shrinks the cap when over the SLA and regrows
  it (up to the ceiling) when comfortably under.
- **Decode-heavy window:** `COLI_ADAPTIVE_WINDOW=N` runs prefill only every
  Nth tick (default 1; prefill always runs when nothing is decoding).
- **Reheat:** every 256 batched decode steps the GPU tier re-selects its
  hottest residents (no-op without a GPU tier).
- **Idle maintenance:** when nothing is in flight the engine runs bounded
  warm-cache recompression sweeps (`COLI_CACHE_COMPRESS_IDLE`), aborting the
  moment a request arrives.
- **Workload classes:** the handler classifies each request's last user
  message tail (code/JSON/math/prose/mixed) to select per-class prefetch
  breadth; the setting is batch-global, latest admission wins.

Why batching pays: decoding B sequences together reads each routed expert
**once per step and shares it across the batch** — a measured 4.4× aggregate
gain at B=16 on the real 744B model. See [Benchmarks](benchmarks.md).

## Observability: `GET /metrics`

Unauthenticated JSON snapshot, published by the engine thread once per tick
(the thread owns the `Model`; handlers only clone the latest snapshot).
**Native mode only** — the Omni-suite and Nina module-store routers do not
serve `/metrics`. Fields beyond the lane timings and cache counters documented
in [configuration.md](configuration.md): `spec` (MTP drafts
`proposed`/`accepted`/`accept_rate` — each proposed draft is a verify row of
expert reads, so the accept rate is what says whether `COLI_DRAFT`'s depth
pays), `rlm` (recursive-refinement passes and tokens, `COLI_RLM`),
`io_slab_in_use` (O_DIRECT landing buffers in flight; pinned at the pool cap
means reads are serializing on buffers), `memo` (response-memo counters),
`mtp_pinned` (`cache`/`vram` bytes of MTP experts held resident — both zero
with `COLI_MTP_PIN_MB`/`COLI_MTP_PIN_VRAM_MB` unset), `kvstore`
(`saved`/`loaded`/`tokens_restored`, `null` unless `COLI_KV_STORE_DIR` is
set), `sptc` (hosted-tool speculation counters and shadow-table occupancy;
`null` unless `--host-tool` names a tool), `moe_engine` (the dispatch the
engine actually took, read from the dispatch path itself), `routing_entropy_ewma`,
and `gpu` (`calls`/`experts`/`rows`/`transfer_fraction` plus the CUDA-graph
cache counters `graph_captures`/`graph_replays`/`graph_invalidations`/
`graph_uncacheable` — zero replays with nonzero captures means the
launch-shape key is churning and `COLI_CUDA_GRAPH` is costing throughput).
On a recurrent arch under `COLI_SPEC_GDN`, `spec` also carries
`gdn_snapshot_bytes` / `gdn_replays` / `gdn_replay_rows` — the cost side of that
rollback, which is what decides whether it pays at a given batch width.

`decode` (`tokens_emitted`, `rows`) is the **numerator** `/metrics` was missing.
The denominator was already there: `ecache.hits + misses` is every routed-expert
entry the streaming lane resolved and `ecache.disk_reads` the subset that
reached the device. Delta both across two scrapes and the metric this engine is
ultimately tuned on falls out directly:

```
tokens per expert read = Δdecode.tokens_emitted / Δ(ecache.hits + ecache.misses)
tokens per disk read   = Δdecode.tokens_emitted / Δecache.disk_reads
rows per token         = Δdecode.rows           / Δdecode.tokens_emitted
```

The first two are *SSD bytes per accepted token* — the figure
[`speculative-decoding-alternatives.md`](speculative-decoding-alternatives.md)
names as the only one that decides a speculative technique on the streaming
track — measured rather than derived. The third is speculation's row overhead
and is what an expert-union budget would be spent against.

Read `rows per token` with one correction: a request's **first** token is
sampled from the prefill's last position and costs no decode row, so the ratio
sits just below 1.0 unspeculated and approaches 1.0 as requests lengthen. Above
1.0 is speculation's overhead.

`queue` (`wait_us`, `admits`, `max_us`, `mean_us`) is admission latency — the
span between `submit` and a request becoming a `Prefilling`. Every other latency
instrument here starts counting once a request is *already being served*, so
queue time was indistinguishable from slow decode; with `COLI_QUEUE_DEPTH`
shedding at the door, this is what separates "at capacity" from "over capacity".
Counted per admission, not per submit: a refused request never waited.

`energy_uj` is cumulative CPU-package energy, so `Δenergy_uj ÷
Δdecode.tokens_emitted` is microjoules per token. It reads `null` unless the host
grants the RAPL counter — it is root-only on current kernels (the PLATYPUS
mitigation) — and `null` rather than `0` because zero energy and no permission
are different facts. Treat it as a **floor** on system energy: RAPL sees the
package, and the component doing the most work on this engine is the SSD, which
it cannot see. See [external-audit-response.md](external-audit-response.md) for
the udev rule and the caveats in full.
Cumulative counters are meant to be delta'd across two scrapes. At shutdown
the engine prints `[prefix-cache]`, `[spec]` and `[rlm]` summary lines to
stderr (each silent when its feature never engaged).

## Speculation and refinement

With an MTP head in the checkpoint, `COLI_DRAFT=<g>` drafts `g` tokens per
sequence per tick and verifies them in the same batched forward (greedy
requests take argmax-identity acceptance; sampled requests join only under
`COLI_DRAFT_SAMPLED`, via distribution-preserving rejection sampling).
`COLI_DRAFT_NGRAM=<n>` adds a **second draft source** to the same verify path:
prompt-lookup, which proposes whatever followed the last occurrence of the
current suffix ([note](configuration.md#coli_draft_ngram)). It costs a backward
scan rather than a model call, takes priority over the head whenever it matches,
works on a checkpoint with no MTP head at all, and is reported separately under
`ngram` on `/metrics` — pooling a free source's accept rate with an expensive
one's hides which is doing the work.

On a **recurrent** arch (Qwen3.5-hybrid) drafting additionally needs
`COLI_SPEC_GDN=1`: a linear-attention layer keeps a delta-rule state rather
than rows, so a rejected draft cannot be truncated away and has to be rolled
back by snapshot/restore plus a re-advance over the accepted rows
([note](configuration.md#coli_spec_gdn)). Same greedy stream either way; the
snapshot is ~151 MB per drafting sequence per tick at 27B dims, which is why it
is a knob and why `/metrics` reports `gdn_snapshot_bytes` beside the accept
rate.

`COLI_RLM=1` additionally refines *uncertain* decision rows (top-2 margin /
entropy policy, `COLI_RLM_*` knobs) with recursive replay passes over the
request's own KV before the token is picked — composed with speculation
exactly as the stdio engine's `generate_speculative` does: raw logits decide
acceptance, only the post-acceptance contested row refines, sampled
speculative runs are never refined. Both are off by default and structurally
bit-identical when off.

## Runtime tokenizer

The server loads `<model-dir>/tokenizer.json`. Supported ByteLevel BPE files use
[gigatoken](tokenizer.md), whose encode cache persists across requests and whose
decoder shares an immutable vocabulary. Other formats supported by Hugging
Face Tokenizers use its sequence decoder. For those formats, the stream sends
the fully decoded text in one delta so punctuation and spacing match JSON
responses.

`--bench-tokenizer <file>` runs without loading weights and prints three
throughput rows: `gigatoken/line` (one encode per line — the serve pattern,
and the row behind the documented 34×-vs-HF measurement),
`gigatoken/whole` (one call over the whole file — single-core engine
capability, ~3× the line row), and `gigatoken/parN p1/p2` (parallel
`encode_batch` over ~256 KiB slices, cold then warm — the warm row is the
batch-layer steady state). See
[Tokenizer → Throughput anatomy](tokenizer.md#throughput-anatomy).

## Serving identity, attribution and the resource envelope

From outside, an incompatible serving route looks like bad weights. A
different checkpoint, tokenizer, quantization or context limit gives worse
answers, and the response does not say why. These opt-in features record what
is being served, refuse to serve the wrong thing, and say which machinery
produced each answer.

### Serving manifest

```bash
# Pin a known-good bundle (reads every weight byte once).
peregrine-serve --model /models/qwen --write-serving-manifest qwen.serving.json
# Serve it. Any difference refuses to start and lists every mismatch.
peregrine-serve --model /models/qwen --serving-manifest qwen.serving.json
```

A manifest (`"schema": "peregrine.serving-manifest/v1"`) must pin
`config_sha256`, `tokenizer_sha256`, `weights` (one `{file, bytes, sha256}`
per shard that the loader resolves, including `model_paths.json` roots),
`dtypes` (tensor count per stored dtype, which is the quantization
signature), and `context` (`max_position_embeddings`, or `null`). It may also
pin `model_id`, `weights_sha256`, `arch`, `prompt_format` (`glm` or `chatml`)
and `serving.{max_prompt_tokens, max_tokens, kv_dtype}`. The server hashes
weight shards in full only when the manifest pins their `sha256`. A
`bytes`-only entry checks the file size. Each file digest is a plain SHA-256,
so `sha256sum` reproduces it. The server also checks that the shards it
hashed are the ones the engine opened. A malformed manifest fails before the
weights load.

### `GET /info`

`GET /info` needs no authentication, like `/health`. It reports digests and
counters, with no paths or request content. It returns:

- `model`: `config_sha256`, `tokenizer_sha256`, `weights_sha256` (the
  aggregate over `file NUL bytes NUL sha256` lines. It is `null` unless a
  manifest made the server hash the weights), `weights_stat_sha256`
  (aggregate over names and sizes, always present), `dtypes`, `context`,
  `arch` and `prompt_format`. Without a manifest or `--attribution`, the
  server computes this on the first `/info` request and never hashes weights.
- `manifest`: `{verified, sha256, weights_identified_by}` or `null`.
- `build`: build provenance (see below).
- `profile`: the server-wide inference profile, including batch width, token
  caps, `par_threads`, KV dtype, prefix cache, KV store and memo settings, the
  MoE engine and every resolved engine knob.
- `resources`: `rss_bytes`, `peak_rss_bytes` (`VmHWM`), `swap_bytes`,
  `cgroup_oom` (`oom`/`oom_kill` from cgroup v2 `memory.events`), and
  `admission` (budgets, `in_flight`, `peak_in_flight`, `admitted`,
  `waited_for_slot`, `admitted_over_memory_budget` and refusals by reason:
  `concurrency`, `memory`, `engine_queue_full`, `tokenizer_busy`).

Omni-suite mode serves `/info` too. It reports the routes, the registered
Nina chat checkpoint (`generator_sha256`, `generator_step`, `context`), the
build and the process resources.

### Per-response attribution

With `--attribution`, or on any request that sends `X-Peregrine-Attribution: 1`,
a completion gains one top-level `peregrine` object. In a stream, this object
is on the closing chunk. Other fields stay the same.

```json
"peregrine": {
  "served_from": "engine",
  "model": {"id": "qwen", "config_sha256": "…", "tokenizer_sha256": "…", "weights_sha256": "…", "…": "…"},
  "build": {"git_revision": "…", "git_dirty": true, "source_diff_sha256": "…"},
  "profile": {"sampling": {"temperature": 0.0, "top_p": 0.95, "top_k": 0, "max_new": 256, "greedy": true, "seed": null},
              "server": {"par_threads": 12, "kv_dtype": "f32", "prefix_cache": true, "…": "…"}},
  "cache": {"memo_hit": false, "prefix_cache_tokens": 1984, "kvstore_tokens": 0,
            "prompt_tokens": 2050, "prefilled_tokens": 66}
}
```

`served_from` is `memo` when the response memo answered without entering the
model. `prefix_cache_tokens` and `kvstore_tokens` count prompt positions whose
KV came from the in-memory prefix cache or the disk KV store. The engine
records them at admission. A sampled request reports `"seed": "clock"`
because its draw cannot be replayed. With `--attribution`, `/health` also
gains `identity` and `build`, and `/metrics` gains `resources`.

### Resource envelope

`--max-concurrent N` admits at most N requests into the engine at once. Memo
hits never count. A request over the budget waits up to `--admission-wait-ms`
for a slot. After that, it gets `503 overloaded_error` with `Retry-After: 1`
and a message that names the budget. `--memory-budget-mb M` refuses new
requests while `VmRSS` is at or above M MiB, so the server returns a clear 503
instead of risking an OOM kill. When nothing is in flight, the server always
admits one request and counts it in `admitted_over_memory_budget`.
`COLI_KV_BUDGET_MB` follows the same rule, because refusing forever is worse
than one bounded overshoot. Every refusal is counted in
`resources.admission.refused`.

### Status file

`--status-file run/serve.status.json` writes a `peregrine.status/v1` record
atomically (temp file, then rename). Each transition is written as it happens:
`starting` → `loading` → `verifying` → `ready` → `draining` → `stopped`, or
`failed` with `error`. The server also rewrites the record on every heartbeat
with current and peak RSS and the admission counters. The record names its
writer by pid, the pid's kernel start time and the boot id. A reader derives
the state instead of trusting the stored one:

- A writer that died without a terminal state is `interrupted`. This covers a
  killed or OOM-killed process, pid reuse and a reboot.
- A live writer whose heartbeat is older than `stale_after_ms` is `stale`.

`peregrine-serve --read-status <path>` prints the derived state.
`peregrine_core::lifecycle::read_status` is the library form. The next start
reports a dead predecessor as `previous_run`, including its peak RSS. The
server refuses to start on a file that a live run still owns.

### Build provenance

The `peregrine-serve` and `peregrine` binaries embed the git revision, a dirty
flag, `source_diff_sha256`, an untracked-file digest, the `Cargo.lock` digest,
the `rustc -V` output, and the build profile, target, features and rustflags.
`source_diff_sha256` reproduces with
`git diff --binary HEAD -- crates cuda Cargo.toml Cargo.lock | sha256sum`.
Print the provenance with `peregrine-serve --build-info` or
`peregrine build-info`. It also appears on `/info` and in attribution. The
build never fails when git or the repository is absent. In that case, values
read `null`. `PEREGRINE_BUILD_GIT_REV` and `PEREGRINE_BUILD_GIT_DIRTY` pin
them for builds from an exported tree.

### Runtime parity canary

`peregrine-serve --model <dir> --parity-canary` decodes three prompts of 5, 96
and 400 tokens greedily through every reuse path. It compares each path with
incremental KV decoding and exits non-zero on any divergence. The paths are:

- no KV cache, which re-prefills on every step
- incremental KV decoding
- the batching engine with the prefix cache off
- the engine with the prefix cache on, running each prompt twice
- a disk KV store that saves, restores into a fresh store and continues
- the response memo

A path that never engaged is reported as `exercised: false`. For example, the
prefix cache does not engage on a recurrent arch. The unit tests in
`crates/peregrine-serve/src/parity.rs` run the canary on tiny synthetic GLM,
Qwen and hybrid models.

## Examples

```bash
# non-streaming
curl -s localhost:8080/v1/chat/completions -H 'content-type: application/json' \
  -d '{"messages":[{"role":"user","content":"hi"}]}'

# streaming, high priority, with auth
curl -sN localhost:8080/v1/chat/completions \
  -H 'content-type: application/json' \
  -H 'authorization: Bearer SECRET' \
  -H 'x-peregrine-priority: high' \
  -d '{"messages":[{"role":"user","content":"hi"}],"stream":true}'
```

## `peregrine-gen` — watch generation live, and time it

A streaming client that prints the completion as it arrives and reports what the
engine did. It exists because `curl -N` shows you the text but nothing about the
*shape* of the run, and `scripts/bench-prefetch-arms.sh` reports one lumped
`decode_s` per request — which on a mostly-prefill request is largely prefill.

```bash
peregrine-gen "Explain how a mixture-of-experts layer routes a token."
peregrine-gen --port 8137 --max-tokens 8 --json timings.json < prompt.txt
```

```
── peregrine-gen ──────────────────────────────────────────────
  generated    2 tokens, 3 chars
  ttft         2m 23s  (prefill + first token)
  total        2m 38s
  decode rate  15.23 s/tok (0.066 tok/s)  (excludes ttft)
  inter-token  min 15.1s  p50 15.1s  p95 15.1s  max 15.1s
```

**Text goes to stdout, statistics to stderr**, so `peregrine-gen "..." > out.txt`
captures a clean completion while the summary stays on the terminal, and
`2> stats.txt` captures plain text with no escape codes.

Three things are tuned to this engine rather than generic:

- **Seconds per token, not tokens per second.** Streaming experts off disk puts
  decode in the tens of seconds per token at GLM-5.2 shapes, where `tok/s` reads
  `0.07` and says nothing. The unit flips automatically above 1 tok/s.
- **The status line ticks from its own thread.** A token can take a minute; a line
  that only redrew on arrival would be indistinguishable from a hang.
- **The inter-token spread is the headline.** A token served from the warm cache
  and one that streams a full ~11.3 GB routed union differ by an order of
  magnitude, so `min/p50/p95/max` carry the signal an average destroys. A
  slowest/fastest ratio ≥ 2× is called out explicitly, and `--json` writes every
  interval for offline analysis.

TTFT is measured to the first delta and **excluded from the interval
percentiles** — prefill is work that happens once, and folding it in would drag
every percentile with it.

No new dependencies: raw HTTP/1.1 over `std::net::TcpStream` including
chunked-transfer decoding, plus `serde_json` for the event payloads.
