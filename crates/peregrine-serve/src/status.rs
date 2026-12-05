//! `--status-file`: the server's lifecycle as a durable, heartbeating record
//! (see `peregrine_core::lifecycle` for the reader's contract).
//!
//! A heartbeat thread — a plain OS thread, so it keeps beating while the main
//! thread is blocked loading weights — rewrites the record every interval with
//! current and peak RSS. Transitions are written immediately. A previous
//! record left by a run that died without a terminal state is reported as
//! `previous_run` (that is how an OOM-killed predecessor is noticed), and a
//! record owned by a *live* run refuses the start: two servers must not share
//! one status file.

use std::path::Path;
use std::sync::{mpsc, Arc, OnceLock};
use std::time::Duration;

use parking_lot::Mutex;
use peregrine_core::lifecycle::{read_status, Derived, RunState, StatusFile};
use peregrine_core::Error;
use serde_json::{json, Value};

use crate::envelope::{process_resources_json, Envelope};

/// A running status writer.
pub struct StatusHandle {
    file: Arc<Mutex<StatusFile>>,
    envelope: Arc<OnceLock<Arc<Envelope>>>,
    stop: Mutex<Option<mpsc::Sender<()>>>,
    join: Mutex<Option<std::thread::JoinHandle<()>>>,
}

impl StatusHandle {
    /// Claim `path`, write `starting`, and start the heartbeat.
    pub fn start(path: &Path, interval: Duration) -> Result<StatusHandle, Error> {
        let mut file = StatusFile::new(path, interval.as_millis() as u64);
        if let Some((prev, derived)) = read_status(path)? {
            match derived {
                Derived::Live(state) => {
                    return Err(Error::Format(format!(
                        "status file {} belongs to a live run ({}, pid {}, state {}); \
                         refusing to share it",
                        path.display(),
                        prev["run_id"].as_str().unwrap_or("?"),
                        prev["pid"],
                        state.as_str()
                    )))
                }
                Derived::Interrupted | Derived::Stale => {
                    eprintln!(
                        "peregrine-serve: previous run {} in {} ended without a terminal state ({}; last state {}, \
                         peak RSS {}) — it was killed, OOM-killed or hung",
                        prev["run_id"].as_str().unwrap_or("?"),
                        path.display(),
                        derived.as_str(),
                        prev["state"].as_str().unwrap_or("?"),
                        prev["resources"]["peak_rss_bytes"],
                    );
                    file.set_extra(
                        "previous_run",
                        json!({
                            "run_id": prev["run_id"],
                            "derived_state": derived.as_str(),
                            "last_state": prev["state"],
                            "last_heartbeat_unix_ms": prev["heartbeat_unix_ms"],
                            "peak_rss_bytes": prev["resources"]["peak_rss_bytes"],
                        }),
                    );
                }
                Derived::Terminal(_) | Derived::Unreadable => {}
            }
        }
        file.set_extra("resources", process_resources_json());
        file.set_state(RunState::Starting)?;
        let file = Arc::new(Mutex::new(file));
        let envelope: Arc<OnceLock<Arc<Envelope>>> = Arc::new(OnceLock::new());
        let (stop, rx) = mpsc::channel::<()>();
        let (f, e) = (Arc::clone(&file), Arc::clone(&envelope));
        let join = std::thread::Builder::new()
            .name("peregrine-status".into())
            // Beat on every timeout; a stop message or a dropped handle ends it.
            .spawn(move || {
                while let Err(mpsc::RecvTimeoutError::Timeout) = rx.recv_timeout(interval) {
                    let resources = e
                        .get()
                        .map_or_else(process_resources_json, |env| env.resources_json());
                    let mut s = f.lock();
                    if s.state().is_terminal() {
                        break;
                    }
                    s.set_extra("resources", resources);
                    if let Err(err) = s.write() {
                        peregrine_core::note_advisory_err("status heartbeat", &err);
                    }
                }
            })
            .map_err(|e| Error::Format(format!("spawn status heartbeat: {e}")))?;
        Ok(StatusHandle {
            file,
            envelope,
            stop: Mutex::new(Some(stop)),
            join: Mutex::new(Some(join)),
        })
    }

    pub fn run_id(&self) -> String {
        self.file.lock().run_id().to_string()
    }

    /// Let heartbeats report admission counters too.
    pub fn attach_envelope(&self, env: Arc<Envelope>) {
        if self.envelope.set(env).is_err() {
            peregrine_core::note_advisory_err("status envelope", &"attached twice");
        }
    }

    /// Carry `value` under `key` in every subsequent record.
    pub fn set_extra(&self, key: &str, value: Value) {
        self.file.lock().set_extra(key, value);
    }

    /// Write a transition. A failure after startup is advisory: losing a
    /// status write must not take serving down.
    pub fn set(&self, state: RunState) {
        if let Err(e) = self.file.lock().set_state(state) {
            peregrine_core::note_advisory_err("status transition", &e);
        }
    }

    /// Record the run's end: `stopped`, or `failed` with the error.
    pub fn finish(&self, result: Result<(), String>) {
        if let Some(stop) = self.stop.lock().take() {
            if stop.send(()).is_err() {
                peregrine_core::note_advisory_err(
                    "status heartbeat stop",
                    &"heartbeat already exited",
                );
            }
        }
        let join = self.join.lock().take();
        if let Some(j) = join {
            if j.join().is_err() {
                peregrine_core::note_advisory_err("status heartbeat", &"heartbeat thread panicked");
            }
        }
        let resources = self
            .envelope
            .get()
            .map_or_else(process_resources_json, |env| env.resources_json());
        let mut f = self.file.lock();
        f.set_extra("resources", resources);
        let written = match result {
            Ok(()) => f.set_state(RunState::Stopped),
            Err(message) => f.fail(&message),
        };
        if let Err(e) = written {
            eprintln!(
                "peregrine-serve: could not record the final status in {}: {e}",
                f.path().display()
            );
        }
    }
}

/// `--read-status`: the derived lifecycle of a status file, as JSON.
pub fn describe(path: &Path) -> Result<Value, Error> {
    Ok(match read_status(path)? {
        None => json!({"path": path.display().to_string(), "derived_state": "absent"}),
        Some((record, derived)) => json!({
            "path": path.display().to_string(),
            "derived_state": derived.as_str(),
            "current": matches!(derived, Derived::Live(_)),
            "record": record,
        }),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_run_writes_its_lifecycle_and_ends_terminal() -> Result<(), Error> {
        let dir = std::env::temp_dir().join(format!("peregrine_status_{}", std::process::id()));
        std::fs::create_dir_all(&dir)?;
        let path = dir.join("serve.status.json");
        let h = StatusHandle::start(&path, Duration::from_millis(20))?;
        h.attach_envelope(Arc::new(Envelope::new(Some(2), None, 0)));
        h.set(RunState::Ready);
        std::thread::sleep(Duration::from_millis(80)); // a few heartbeats
        let live = describe(&path)?;
        assert_eq!(live["derived_state"], json!("ready"));
        assert_eq!(live["current"], json!(true));
        assert_eq!(
            live["record"]["resources"]["admission"]["max_concurrent"],
            json!(2),
            "heartbeat carries admission"
        );
        assert!(live["record"]["resources"]["peak_rss_bytes"]
            .as_u64()
            .is_some_and(|b| b > 0));
        // A second server may not claim a live run's file.
        assert!(StatusHandle::start(&path, Duration::from_millis(20)).is_err());
        h.finish(Err("engine thread panicked".into()));
        let done = describe(&path)?;
        assert_eq!(done["derived_state"], json!("failed"));
        assert_eq!(done["record"]["error"], json!("engine thread panicked"));
        // A terminal file is free to reuse, and carries no previous_run.
        let next = StatusHandle::start(&path, Duration::from_millis(20))?;
        assert!(describe(&path)?["record"].get("previous_run").is_none());
        next.finish(Ok(()));
        assert_eq!(describe(&path)?["derived_state"], json!("stopped"));
        std::fs::remove_dir_all(&dir)?;
        Ok(())
    }

    #[test]
    fn a_predecessor_that_died_mid_run_is_reported_on_the_next_start() -> Result<(), Error> {
        let dir =
            std::env::temp_dir().join(format!("peregrine_status_prev_{}", std::process::id()));
        std::fs::create_dir_all(&dir)?;
        let path = dir.join("serve.status.json");
        // What a SIGKILLed / OOM-killed server leaves behind: "ready", a pid
        // that no longer exists, an old heartbeat.
        let corpse = json!({
            "schema": peregrine_core::lifecycle::SCHEMA, "run_id": "999999-1", "pid": 4_000_000_000u64,
            "state": "ready", "heartbeat_unix_ms": 1, "stale_after_ms": 1000,
            "resources": {"peak_rss_bytes": 123456},
        });
        std::fs::write(&path, serde_json::to_vec(&corpse)?)?;
        assert_eq!(describe(&path)?["derived_state"], json!("interrupted"));
        let h = StatusHandle::start(&path, Duration::from_millis(50))?;
        let rec = describe(&path)?;
        assert_eq!(rec["record"]["previous_run"]["run_id"], json!("999999-1"));
        assert_eq!(
            rec["record"]["previous_run"]["derived_state"],
            json!("interrupted")
        );
        assert_eq!(
            rec["record"]["previous_run"]["peak_rss_bytes"],
            json!(123456)
        );
        h.finish(Ok(()));
        std::fs::remove_dir_all(&dir)?;
        Ok(())
    }
}
