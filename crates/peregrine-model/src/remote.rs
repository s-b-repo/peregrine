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
use std::sync::atomic::{AtomicBool, Ordering};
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
        .ctx(|| "write remote MoE frame length")?;
    stream.write_all(payload).ctx(|| "write remote MoE frame")?;
    stream.flush().ctx(|| "flush remote MoE frame")?;
    Ok(())
}

fn read_exact_frame(stream: &mut TcpStream) -> Result<Vec<u8>, Error> {
    let mut len_buf = [0u8; 4];
    stream
        .read_exact(&mut len_buf)
        .ctx(|| "read remote MoE frame length")?;
    let len = u32::from_le_bytes(len_buf);
    if len > MAX_FRAME {
        return Err(Error::Format(format!(
            "remote MoE frame of {len} bytes exceeds the {MAX_FRAME}-byte sanity cap (stream desynchronized?)"
        )));
    }
    let mut payload = vec![0u8; len as usize];
    stream
        .read_exact(&mut payload)
        .ctx(|| "read remote MoE frame payload")?;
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
        stream.set_read_timeout(Some(IO_TIMEOUT)).ok();
        stream.set_write_timeout(Some(IO_TIMEOUT)).ok();
        stream.set_nodelay(true).ok();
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
        let mut payload = Vec::with_capacity(4 + 1 + 24 + call.x.len() * 4);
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

        let mut slot = self.stream.lock();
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
            if body.len() != expected_floats * 4 {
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
            let msg = String::from_utf8_lossy(&payload[8..8usize.min(mlen).min(payload.len() - 8)]);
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
            let _ = h.join();
        }
    }

    fn stop_only(&self) {
        self.stop.store(true, Ordering::Relaxed);
        // Wake a blocking accept, if the platform parked in one.
        let _ = TcpStream::connect(self.addr);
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
        .ctx(|| "set remote MoE listener nonblocking")?;
    let stop = Arc::new(AtomicBool::new(false));
    let accept_stop = Arc::clone(&stop);
    let handle = std::thread::spawn(move || {
        while !accept_stop.load(Ordering::Relaxed) {
            match listener.accept() {
                Ok((stream, _)) => {
                    let model = Arc::clone(&model);
                    let conn_stop = Arc::clone(&accept_stop);
                    std::thread::spawn(move || serve_conn(stream, model, conn_stop));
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

fn serve_conn(mut stream: TcpStream, model: Arc<Model>, stop: Arc<AtomicBool>) {
    stream.set_nodelay(true).ok();
    while !stop.load(Ordering::Relaxed) {
        let payload = match read_exact_frame(&mut stream) {
            Ok(p) => p,
            Err(_) => return, // client went away (or shutdown): nothing to report to
        };
        let resp = handle_request(&model, &payload);
        if write_frame(&mut stream, &resp).is_err() {
            return;
        }
    }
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
    let mut out = Vec::with_capacity(6 + y.len() * 4);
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
    let want_floats = s_n * hidden as usize;
    let body = &payload[29..];
    if body.len() != want_floats * 4 {
        return Err(Error::Format(format!(
            "remote MoE request carries {} activation bytes for s_n={s_n} hidden={hidden}; expected {}",
            body.len(),
            want_floats * 4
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
    use crate::concurrent::ForwardCtx;

    fn tiny_pair() -> Result<(std::path::PathBuf, Model, Model), Error> {
        let dir = std::env::temp_dir().join(format!("peregrine_remote_{}", std::process::id()));
        if let Err(e) = std::fs::remove_dir_all(&dir) {
            assert_eq!(e.kind(), std::io::ErrorKind::NotFound, "stale fixture: {e}");
        }
        crate::testkit::build_tiny_model(&dir)?;
        let client = Model::load(&dir)?;
        let server = Model::load(&dir)?;
        Ok((dir, client, server))
    }

    fn call_args(
        m: &Model,
    ) -> Result<(ForwardCtx<'_>, MoeCall<'_>, Vec<f32>), Error> {
        // Rebuild owned80s below via leak-free lifetimes: the caller keeps
        // `m` alive for the whole test, so borrowing from it is sound; the
        // x/router vecs are returned alongside for the call.
        let layer = m.cfg.first_dense.max(0) as usize;
        let (router_w, router_bias, shared) = m
            .remote_layer(layer)
            .ok_or_else(|| Error::Format("tiny model has no sparse layer".into()))?;
        let hidden = m.cfg.hidden.max(0) as usize;
        let s_n = 2usize;
        let mut z = 0x9e37u64;
        let mut next = || {
            z ^= z << 13;
            z ^= z >> 7;
            z ^= z << 17;
            (z % 1000) as f32 / 500.0 - 1.0
        };
        let x: Vec<f32> = (0..s_n * hidden).map(|_| next()).collect();
        let tuples = (router_w.to_vec(), router_bias.to_vec());
        // SAFETY of lifetimes: tuples/x outlive the call in every caller.
        let call = MoeCall {
            layer,
            x: &x,
            router_w: &tuples.0,
            router_bias: &tuples.1,
            shared,
            s_n,
        };
        // Leak the small vecs into the test's lifetime is wrong; instead the
        // caller uses `call` only while `tuples`/`x` are in scope — see the
        // tests, which rebuild the call through `run_remote_vs_local`.
        let _ = call;
        Err(Error::Format(
            "call_args is a drafting helper; use run_remote_vs_local".into(),
        ))
    }

    #[test]
    fn loopback_remote_matches_local_bit_for_bit() -> Result<(), Error> {
        let (dir, client, server) = tiny_pair()?;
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
        let (dir, _client, server) = tiny_pair()?;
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
        let (dir, client, _server) = tiny_pair()?;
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
        let (dir, _client, server) = tiny_pair()?;
        let srv = serve_remote_moe(Arc::new(server), "127.0.0.1:0")?;
        let addr = srv.addr();
        srv.shutdown();
        let again = TcpListener::bind(addr)?;
        drop(again);
        std::fs::remove_dir_all(&dir)?;
        Ok(())
    }
}
