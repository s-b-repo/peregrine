//! Remote MoE engine — `docs/scale-out-design.md` §5's sanctioned seam.
//!
//! [`RemoteMoeEngine`] implements the existing [`MoeEngine`] trait by
//! forwarding whole-layer calls to a remote host process that serves them
//! with [`serve_remote_moe`] over TCP. The override is deliberately the
//! design doc's: it names transport, a shard map, and failure semantics as
//! everything beyond the trait, so those are the three things implemented
//! here —
//!
//! - **Transport**: length-prefixed little-endian binary frames (format
//!   below), one persistent connection per engine instance, calls serialized
//!   on it. The serving host computes with its *own* loaded checkpoint and
//!   its own streaming context, so a call carries layer + activations +
//!   worker count + a config fingerprint, never weights.
//! - **Shard map**: this slice is one remote host per engine
//!   (`COLI_REMOTE_ADDR` in the engine binary). Splitting one call's
//!   experts across several hosts needs a masked partial-call API the
//!   trait does not have yet; that remains future work, stated rather than
//!   papered over with a fake split.
//! - **Failure semantics**: there is **no silent fallback**. A refused
//!   connection, a truncated frame, a timeout, or a config-fingerprint
//!   mismatch (different `n_layers`/`hidden`/`n_experts` — i.e. a different
//!   checkpoint revision than the server loaded) is an `Err` from
//!   `moe_forward`, so the forward that asked fails loudly instead of
//!   quietly computing somewhere else. The fingerprint check happens
//!   server-side per request, which is what makes serving a different
//!   checkpoint revision a reported error rather than plausible numbers
//!   from the wrong weights.
//!
//! Ordering: one in-flight call per connection, responses matched to
//! requests by that serialization — nothing is summed on arrival, so the
//! gather-ordering constraint from the design doc holds by construction
//! (the output vector is the server's layer result, complete, before the
//! client sees it).
//!
//! Wire format (all integers little-endian):
//! - frame: `u32 total_len`, then `total_len` payload bytes.
//! - request payload: `u32 magic` (`PRMX`), `u8 version` (=1),
//!   `u32 layer`, `u32 s_n`, `u32 workers`, `u32 n_layers`, `u32 hidden`,
//!   `u32 n_experts`, then `s_n * hidden` f32 activations.
//! - response payload: `u32 magic`, `u8 version`, `u8 status`
//!   (0 = ok, 1 = error); on ok, `s_n * hidden` f32 outputs follow; on
//!   error, a `u16` length + UTF-8 message follows.

use std::io::{Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use peregrine_core::{Context, Error};

use crate::concurrent::{moe_forward_concurrent, MoeCall, MoeEngine};
use crate::model::Model;

const MAGIC: u32 = 0x5052_4d58; // "PRMX"
const VERSION: u8 = 1;
const STATUS_OK: u8 = 0;
const STATUS_ERR: u8 = 1;
/// Sanity bound on either frame direction: a GLM-scale layer call is
/// `s_n * hidden * 4` bytes on the way in (a few MB at serving shapes);
/// anything near this cap is a desynchronized stream, not a bigger batch.
const MAX_FRAME: u32 = 1 << 29;
const IO_TIMEOUT: Duration = Duration::from_secs(120);

fn fingerprint(cfg: &peregrine_core::Cfg) -> (u32, u32, u32) {
    (
        cfg.n_layers.max(0) as u32,
        cfg.hidden.max(0) as u32,
        cfg.n_experts.max(0) as u32,
    )
}

fn write_frame(stream: &mut TcpStream, payload: &[u8]) -> Result<(), Error> {
    if payload.len() > MAX_FRAME as usize {
        return Err(Error::Format(format!(
            "remote MoE frame of {} bytes exceeds the {}-byte sanity cap",
            payload.len(),
            MAX_FRAME
        )));
    }
    stream
        .write_all(&(payload.len() as u32).to_le_bytes())
        .ctx(|| "write remote MoE frame length".to_string())?;
    stream
        .write_all(payload)
        .ctx(|| "write remote MoE frame".to_string())?;
    stream.flush().ctx(|| "flush remote MoE frame".to_string())?;
    Ok(())
}

fn read_exact_frame(stream: &mut TcpStream) -> Result<Vec<u8>, Error> {
    let mut len_buf = [0u8; 4];
    stream
        .read_exact(&mut len_buf)
        .ctx(|| "read remote MoE frame length".to_string())?;
    let len = u32::from_le_bytes(len_buf);
    if len > MAX_FRAME {
        return Err(Error::Format(format!(
            "remote MoE frame of {len} bytes exceeds the {MAX_FRAME}-byte sanity cap (stream desynchronized?)"
        )));
    }
    let mut payload = vec![0u8; len as usize];
    stream
        .read_exact(&mut payload)
        .ctx(|| "read remote MoE frame payload".to_string())?;
    Ok(payload)
}

/// Client [`MoeEngine`]: forwards layer calls to the host at `addr`.
pub struct RemoteMoeEngine {
    addr: String,
    stream: Mutex<Option<TcpStream>>,
}

impl RemoteMoeEngine {
    /// An engine forwarding to `addr` (`host:port`). Connects lazily on the
    /// first call and reconnects after a failure; construction never fails.
    pub fn new(addr: impl Into<String>) -> RemoteMoeEngine {
        RemoteMoeEngine {
            addr: addr.into(),
            stream: Mutex::new(None),
        }
    }

    fn connect(&self) -> Result<TcpStream, Error> {
        let stream = TcpStream::connect(&self.addr)
            .ctx(|| format!("connect to remote MoE engine at {}", self.addr))?;
        stream
            .set_read_timeout(Some(IO_TIMEOUT))
            .ctx(|| "set remote MoE read timeout".to_string())?;
        stream
            .set_write_timeout(Some(IO_TIMEOUT))
            .ctx(|| "set remote MoE write timeout".to_string())?;
        if let Err(e) = stream.set_nodelay(true) {
            peregrine_io::note_advisory_err("remote MoE client set_nodelay", &e);
        }
        Ok(stream)
    }
}

impl MoeEngine for RemoteMoeEngine {
    fn moe_forward(
        &self,
        ctx: &crate::concurrent::ForwardCtx,
        call: MoeCall,
    ) -> Result<Vec<f32>, Error> {
        let (n_layers, hidden, n_experts) = fingerprint(ctx.cfg);
        let payload_bytes = call
            .x
            .len()
            .checked_mul(4)
            .and_then(|b| b.checked_add(4 + 1 + 24))
            .ok_or_else(|| Error::Format("remote MoE request payload overflows usize".into()))?;
        let mut payload = Vec::with_capacity(payload_bytes);
        payload.extend_from_slice(&MAGIC.to_le_bytes());
        payload.push(VERSION);
        payload.extend_from_slice(&(call.layer as u32).to_le_bytes());
        payload.extend_from_slice(&(call.s_n as u32).to_le_bytes());
        payload.extend_from_slice(&(ctx.workers as u32).to_le_bytes());
        payload.extend_from_slice(&n_layers.to_le_bytes());
        payload.extend_from_slice(&hidden.to_le_bytes());
        payload.extend_from_slice(&n_experts.to_le_bytes());
        for v in call.x {
            payload.extend_from_slice(&v.to_le_bytes());
        }

        let mut slot = self.stream.lock().unwrap_or_else(|e| {
            let mut s = e.into_inner();
            // A panic mid-frame can leave a partially written TCP stream.
            *s = None;
            s
        });
        let mut guard_ok = false;
        let result = (|| -> Result<Vec<f32>, Error> {
            let stream = match slot.as_mut() {
                Some(s) => s,
                None => {
                    *slot = Some(self.connect()?);
                    slot.as_mut().ok_or_else(|| {
                        Error::Format("remote MoE stream vanished after connect".into())
                    })?
                }
            };
            write_frame(stream, &payload)
                .ctx(|| format!("send layer {} to remote MoE engine", call.layer))?;
            let resp = read_exact_frame(stream)
                .ctx(|| format!("receive layer {} from remote MoE engine", call.layer))?;
            parse_response(&resp, call.x.len())
        })();
        if result.is_ok() {
            guard_ok = true;
        }
        if !guard_ok {
            // Failure semantics: drop the possibly-desynchronized stream so
            // the next call reconnects cleanly; the error itself propagates
            // (no silent local fallback).
            *slot = None;
        }
        result
    }

    fn name(&self) -> &'static str {
        "remote"
    }
}

fn parse_response(payload: &[u8], expected_floats: usize) -> Result<Vec<f32>, Error> {
    if payload.len() < 6 {
        return Err(Error::Format(format!(
            "remote MoE response of {} bytes is too short for a header",
            payload.len()
        )));
    }
    let magic = u32::from_le_bytes([payload[0], payload[1], payload[2], payload[3]]);
    if magic != MAGIC {
        return Err(Error::Format(format!(
            "remote MoE response magic {magic:#x} is not PRMX (stream desynchronized?)"
        )));
    }
    if payload[4] != VERSION {
        return Err(Error::Format(format!(
            "remote MoE protocol version {} is not understood (this build speaks {VERSION})",
            payload[4]
        )));
    }
    match payload[5] {
        STATUS_OK => {
            let body = &payload[6..];
            let expected_bytes = expected_floats.checked_mul(4).ok_or_else(|| {
                Error::Format("remote MoE expected byte count overflows usize".into())
            })?;
            if body.len() != expected_bytes {
                return Err(Error::Format(format!(
                    "remote MoE response carries {} payload bytes for {expected_floats} floats",
                    body.len()
                )));
            }
            Ok(body
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect())
        }
        STATUS_ERR => {
            if payload.len() < 8 {
                return Err(Error::Format(
                    "remote MoE error response is too short for its message length".into(),
                ));
            }
            let mlen = u16::from_le_bytes([payload[6], payload[7]]) as usize;
            let msg = String::from_utf8_lossy(&payload[8..8 + mlen.min(payload.len() - 8)]);
            Err(Error::Format(format!("remote MoE engine refused the call: {msg}")))
        }
        other => Err(Error::Format(format!(
            "remote MoE response status {other} is neither ok nor error"
        ))),
    }
}

/// Handle a bound remote-MoE server's listen address and lifetime.
pub struct RemoteServer {
    addr: SocketAddr,
    stop: Arc<AtomicBool>,
    handle: Option<std::thread::JoinHandle<()>>,
}

const MAX_CONNS: usize = 16;

struct ConnGuard(Arc<AtomicUsize>);

impl Drop for ConnGuard {
    fn drop(&mut self) {
        self.0.fetch_sub(1, Ordering::AcqRel);
    }
}

impl RemoteServer {
    /// The bound address (useful with an ephemeral `:0` port).
    pub fn addr(&self) -> SocketAddr {
        self.addr
    }

    /// Stop accepting and join the accept thread. Existing connections are
    /// finished by their handler threads seeing the stop flag between
    /// frames; a connection idle mid-frame is bounded by its read timeout.
    pub fn shutdown(mut self) {
        self.stop_only();
        if let Some(h) = self.handle.take() {
            if h.join().is_err() {
                peregrine_io::note_advisory_err(
                    "remote MoE accept thread join",
                    &"accept thread panicked",
                );
            }
        }
    }

    fn stop_only(&self) {
        self.stop.store(true, Ordering::Relaxed);
        // Wake a blocking accept, if the platform parked in one.
        if let Err(e) = TcpStream::connect(self.addr) {
            peregrine_io::note_advisory_err("remote MoE shutdown wake connect", &e);
        }
    }
}

impl Drop for RemoteServer {
    fn drop(&mut self) {
        if self.handle.is_some() {
            self.stop_only();
        }
    }
}

/// Serve `model`'s MoE layers remotely on `bind` (`host:port`, `:0` picks
/// an ephemeral port — read it back with [`RemoteServer::addr`]).
pub fn serve_remote_moe(model: Arc<Model>, bind: &str) -> Result<RemoteServer, Error> {
    let listener = TcpListener::bind(bind).ctx(|| format!("bind remote MoE server on {bind}"))?;
    let addr = listener
        .local_addr()
        .ctx(|| format!("local address of remote MoE server on {bind}"))?;
    listener
        .set_nonblocking(true)
        .ctx(|| "set remote MoE listener nonblocking".to_string())?;
    let stop = Arc::new(AtomicBool::new(false));
    let active_conns = Arc::new(AtomicUsize::new(0));
    let accept_stop = Arc::clone(&stop);
    let handle = std::thread::spawn(move || {
        while !accept_stop.load(Ordering::Relaxed) {
            match listener.accept() {
                Ok((mut stream, _)) => {
                    let prev = active_conns.fetch_add(1, Ordering::AcqRel);
                    if prev >= MAX_CONNS {
                        active_conns.fetch_sub(1, Ordering::AcqRel);
                        let frame = error_frame("remote MoE server connection limit reached");
                        if let Err(e) = write_frame(&mut stream, &frame) {
                            peregrine_io::note_advisory_err(
                                "remote MoE refuse over-limit conn",
                                &e,
                            );
                        }
                        continue;
                    }
                    let model = Arc::clone(&model);
                    let conn_stop = Arc::clone(&accept_stop);
                    let guard = ConnGuard(Arc::clone(&active_conns));
                    if let Err(e) = std::thread::Builder::new()
                        .name("peregrine-remote-conn".into())
                        .spawn(move || serve_conn(stream, model, conn_stop, guard))
                    {
                        peregrine_io::note_advisory_err("spawn remote MoE conn handler", &e);
                    }
                }
                Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                    std::thread::sleep(Duration::from_millis(5));
                }
                Err(e) => {
                    peregrine_io::note_advisory_err("remote MoE accept", &e);
                    std::thread::sleep(Duration::from_millis(20));
                }
            }
        }
    });
    Ok(RemoteServer {
        addr,
        stop,
        handle: Some(handle),
    })
}

fn serve_conn(
    mut stream: TcpStream,
    model: Arc<Model>,
    stop: Arc<AtomicBool>,
    conn_guard: ConnGuard,
) {
    if let Err(e) = stream.set_read_timeout(Some(IO_TIMEOUT)) {
        peregrine_io::note_advisory_err("remote MoE server set_read_timeout", &e);
        return;
    }
    if let Err(e) = stream.set_write_timeout(Some(IO_TIMEOUT)) {
        peregrine_io::note_advisory_err("remote MoE server set_write_timeout", &e);
        return;
    }
    if let Err(e) = stream.set_nodelay(true) {
        peregrine_io::note_advisory_err("remote MoE server set_nodelay", &e);
    }
    while !stop.load(Ordering::Relaxed) {
        let payload = match read_exact_frame(&mut stream) {
            Ok(p) => p,
            Err(e) => {
                // Client went away or shutdown closed the socket.
                peregrine_io::note_advisory_err("remote MoE read frame", &e);
                return;
            }
        };
        let resp = handle_request(&model, &payload);
        if write_frame(&mut stream, &resp).is_err() {
            return;
        }
    }
    drop(conn_guard);
}

fn error_frame(msg: &str) -> Vec<u8> {
    let bytes = msg.as_bytes();
    let take = bytes.len().min(u16::MAX as usize);
    let mut out = Vec::with_capacity(8 + take);
    out.extend_from_slice(&MAGIC.to_le_bytes());
    out.push(VERSION);
    out.push(STATUS_ERR);
    out.extend_from_slice(&(take as u16).to_le_bytes());
    out.extend_from_slice(&bytes[..take]);
    out
}

fn ok_frame(y: &[f32]) -> Vec<u8> {
    let Some(cap) = y.len().checked_mul(4).and_then(|b| b.checked_add(6)) else {
        return error_frame("remote MoE response frame overflows usize");
    };
    let mut out = Vec::with_capacity(cap);
    out.extend_from_slice(&MAGIC.to_le_bytes());
    out.push(VERSION);
    out.push(STATUS_OK);
    for v in y {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

/// Parse one request payload and compute it on `model`; every failure —
/// malformed frame, fingerprint mismatch, non-sparse layer, MoE error —
/// becomes a status-1 frame so the connection stays usable and the client
/// sees the actual cause.
fn handle_request(model: &Model, payload: &[u8]) -> Vec<u8> {
    match handle_request_inner(model, payload) {
        Ok(y) => ok_frame(&y),
        Err(e) => error_frame(&e.to_string()),
    }
}

fn handle_request_inner(model: &Model, payload: &[u8]) -> Result<Vec<f32>, Error> {
    // magic(4) version(1) layer(4) s_n(4) workers(4) n_layers(4) hidden(4) n_experts(4) = 29
    if payload.len() < 29 {
        return Err(Error::Format(format!(
            "remote MoE request of {} bytes is too short for its header",
            payload.len()
        )));
    }
    let get_u32 = |at: usize| u32::from_le_bytes([payload[at], payload[at + 1], payload[at + 2], payload[at + 3]]);
    if get_u32(0) != MAGIC {
        return Err(Error::Format("remote MoE request magic is not PRMX".into()));
    }
    if payload[4] != VERSION {
        return Err(Error::Format(format!(
            "remote MoE protocol version {} is not understood (this build speaks {VERSION})",
            payload[4]
        )));
    }
    let layer = get_u32(5) as usize;
    let s_n = get_u32(9) as usize;
    let workers = get_u32(13) as usize;
    let (n_layers, hidden, n_experts) = (get_u32(17), get_u32(21), get_u32(25));
    let (want_layers, want_hidden, want_experts) = fingerprint(&model.cfg);
    if (n_layers, hidden, n_experts) != (want_layers, want_hidden, want_experts) {
        return Err(Error::Format(format!(
            "config fingerprint mismatch: client is (layers={n_layers}, hidden={hidden}, experts={n_experts}), \
             this server loaded (layers={want_layers}, hidden={want_hidden}, experts={want_experts}) — \
             the remote host must serve the same checkpoint revision"
        )));
    }
    let want_floats = s_n
        .checked_mul(hidden as usize)
        .ok_or_else(|| Error::Format("remote MoE request dimensions overflow usize".into()))?;
    let want_bytes = want_floats
        .checked_mul(4)
        .ok_or_else(|| Error::Format("remote MoE request byte count overflows usize".into()))?;
    let body = &payload[29..];
    if body.len() != want_bytes {
        return Err(Error::Format(format!(
            "remote MoE request carries {} activation bytes for s_n={s_n} hidden={hidden}; expected {}",
            body.len(),
            want_bytes
        )));
    }
    let x: Vec<f32> = body
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let (router_w, router_bias, shared) =
        model.remote_layer(layer).ok_or_else(|| {
            Error::Format(format!(
                "layer {layer} is not a sparse MoE layer on this checkpoint (n_layers={want_layers})"
            ))
        })?;
    let mut ctx = model.remote_ctx();
    ctx.workers = workers.max(1);
    moe_forward_concurrent(&ctx, layer, &x, router_w, router_bias, shared, s_n)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny_pair(tag: &str) -> Result<(std::path::PathBuf, Model, Model), Error> {
        let dir =
            std::env::temp_dir().join(format!("peregrine_remote_{}_{tag}", std::process::id()));
        if let Err(e) = std::fs::remove_dir_all(&dir) {
            assert_eq!(e.kind(), std::io::ErrorKind::NotFound, "stale fixture: {e}");
        }
        crate::testkit::build_tiny_model(&dir)?;
        let client = Model::load_streaming(&dir, true)?;
        let server = Model::load_streaming(&dir, true)?;
        Ok((dir, client, server))
    }

    #[test]
    fn parse_response_handles_short_and_long_error_messages_without_panicking() {
        let build_err = |declared_len: u16, body: &[u8]| {
            let mut p = Vec::with_capacity(8 + body.len());
            p.extend_from_slice(&MAGIC.to_le_bytes());
            p.push(VERSION);
            p.push(STATUS_ERR);
            p.extend_from_slice(&declared_len.to_le_bytes());
            p.extend_from_slice(body);
            p
        };
        // Short message (< 8 bytes, total payload < 16 bytes) used to panic with start > end.
        let short = build_err(3, b"bad");
        assert!(matches!(parse_response(&short, 4), Err(Error::Format(ref m)) if m.ends_with("bad")));
        // Empty message (mlen = 0, payload.len() = 8) used to panic too.
        let empty = build_err(0, b"");
        assert!(parse_response(&empty, 4).is_err());
        // Message longer than 8 bytes used to truncate to "".
        let long = build_err(16, b"fingerprint miss");
        assert!(matches!(
            parse_response(&long, 4),
            Err(Error::Format(ref m)) if m.contains("fingerprint miss")
        ));
        // Declared length exceeding payload clamps safely instead of panicking.
        let clamped = build_err(100, b"trunc");
        assert!(matches!(
            parse_response(&clamped, 4),
            Err(Error::Format(ref m)) if m.ends_with("trunc")
        ));
        // Overflowing expected_floats returns Err instead of wrapping.
        let mut ok = Vec::new();
        ok.extend_from_slice(&MAGIC.to_le_bytes());
        ok.push(VERSION);
        ok.push(STATUS_OK);
        assert!(parse_response(&ok, usize::MAX / 2).is_err());
    }

    #[test]
    fn handle_request_inner_rejects_dimension_overflow() -> Result<(), Error> {
        let (dir, _client, server) = tiny_pair("overflow")?;
        let mut payload = Vec::with_capacity(29);
        payload.extend_from_slice(&MAGIC.to_le_bytes());
        payload.push(VERSION);
        payload.extend_from_slice(&0u32.to_le_bytes()); // layer
        payload.extend_from_slice(&u32::MAX.to_le_bytes()); // s_n
        payload.extend_from_slice(&1u32.to_le_bytes()); // workers
        let (nl, h, ne) = fingerprint(&server.cfg);
        payload.extend_from_slice(&nl.to_le_bytes());
        payload.extend_from_slice(&h.to_le_bytes());
        payload.extend_from_slice(&ne.to_le_bytes());
        let res = handle_request_inner(&server, &payload);
        assert!(res.is_err(), "huge s_n must error cleanly: {res:?}");
        std::fs::remove_dir_all(&dir)?;
        Ok(())
    }

    #[test]
    fn loopback_remote_matches_local_bit_for_bit() -> Result<(), Error> {
        let (dir, client, server) = tiny_pair("loopback")?;
        let srv = serve_remote_moe(Arc::new(server), "127.0.0.1:0")?;
        let addr = srv.addr().to_string();
        let result = (|| -> Result<(), Error> {
            let layer = client.cfg.first_dense.max(0) as usize;
            let (router_w, router_bias, shared) = client
                .remote_layer(layer)
                .ok_or_else(|| Error::Format("tiny model has no sparse layer".into()))?;
            let hidden = client.cfg.hidden.max(0) as usize;
            let s_n = 2usize;
            let mut z = 0x9e37u64;
            let x: Vec<f32> = (0..s_n * hidden)
                .map(|_| {
                    z ^= z << 13;
                    z ^= z >> 7;
                    z ^= z << 17;
                    (z % 1000) as f32 / 500.0 - 1.0
                })
                .collect();
            let ctx = client.remote_ctx();
            let local = moe_forward_concurrent(&ctx, layer, &x, router_w, router_bias, shared, s_n)?;
            let engine = RemoteMoeEngine::new(addr);
            let remote = engine.moe_forward(
                &ctx,
                MoeCall {
                    layer,
                    x: &x,
                    router_w,
                    router_bias,
                    shared,
                    s_n,
                },
            )?;
            assert_eq!(
                local.iter().map(|v| v.to_bits()).collect::<Vec<u32>>(),
                remote.iter().map(|v| v.to_bits()).collect::<Vec<u32>>(),
                "loopback remote result must be bit-identical to the local forward"
            );
            assert_eq!(engine.name(), "remote");
            Ok(())
        })();
        srv.shutdown();
        std::fs::remove_dir_all(&dir)?;
        result
    }

    #[test]
    fn fingerprint_mismatch_is_refused_by_name() -> Result<(), Error> {
        let (dir, _client, server) = tiny_pair("fingerprint")?;
        let srv = serve_remote_moe(Arc::new(server), "127.0.0.1:0")?;
        let addr = srv.addr();
        let result = (|| -> Result<(), Error> {
            let mut stream = TcpStream::connect(addr)?;
            // A request claiming a different checkpoint revision.
            let mut payload = Vec::new();
            payload.extend_from_slice(&MAGIC.to_le_bytes());
            payload.push(VERSION);
            payload.extend_from_slice(&0u32.to_le_bytes()); // layer
            payload.extend_from_slice(&1u32.to_le_bytes()); // s_n
            payload.extend_from_slice(&1u32.to_le_bytes()); // workers
            payload.extend_from_slice(&999u32.to_le_bytes()); // n_layers (wrong)
            payload.extend_from_slice(&16u32.to_le_bytes()); // hidden
            payload.extend_from_slice(&4u32.to_le_bytes()); // n_experts
            payload.extend_from_slice(&0f32.to_le_bytes());
            write_frame(&mut stream, &payload)?;
            let resp = read_exact_frame(&mut stream)?;
            assert_eq!(resp[5], STATUS_ERR, "mismatch must be a status-1 frame");
            let mlen = u16::from_le_bytes([resp[6], resp[7]]) as usize;
            let msg = String::from_utf8_lossy(&resp[8..8 + mlen]);
            assert!(
                msg.contains("fingerprint mismatch"),
                "refusal must name the cause: {msg}"
            );
            Ok(())
        })();
        srv.shutdown();
        std::fs::remove_dir_all(&dir)?;
        result
    }

    #[test]
    fn unreachable_server_is_an_error_not_a_silent_fallback() -> Result<(), Error> {
        let (dir, client, _server) = tiny_pair("unreachable")?;
        // Reserve then release a port so the address is (almost surely) closed.
        let probe = TcpListener::bind("127.0.0.1:0")?;
        let addr = probe.local_addr()?.to_string();
        drop(probe);
        let layer = client.cfg.first_dense.max(0) as usize;
        let (router_w, router_bias, shared) = client
            .remote_layer(layer)
            .ok_or_else(|| Error::Format("tiny model has no sparse layer".into()))?;
        let hidden = client.cfg.hidden.max(0) as usize;
        let x = vec![0.25f32; 2 * hidden];
        let ctx = client.remote_ctx();
        let engine = RemoteMoeEngine::new(addr);
        let out = engine.moe_forward(
            &ctx,
            MoeCall {
                layer,
                x: &x,
                router_w,
                router_bias,
                shared,
                s_n: 2,
            },
        );
        assert!(
            out.is_err(),
            "a dead remote must error, never silently compute locally: {out:?}"
        );
        std::fs::remove_dir_all(&dir)?;
        Ok(())
    }

    #[test]
    fn serve_then_shutdown_releases_the_port() -> Result<(), Error> {
        let (dir, _client, server) = tiny_pair("shutdown")?;
        let srv = serve_remote_moe(Arc::new(server), "127.0.0.1:0")?;
        let addr = srv.addr();
        srv.shutdown();
        let again = TcpListener::bind(addr)?;
        drop(again);
        std::fs::remove_dir_all(&dir)?;
        Ok(())
    }
}
