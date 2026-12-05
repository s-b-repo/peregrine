//! Durable run-status files with a heartbeat, so a stale file cannot pass for
//! a live run.
//!
//! A status file that only records "running" outlives a killed process and
//! reads as current forever. This module fixes the contract: the writer stamps
//! a heartbeat on every write and records who it is (pid, the pid's kernel
//! start time, boot id), and a reader *derives* the state instead of trusting
//! the stored one:
//!
//! | stored state | evidence | derived |
//! |---|---|---|
//! | `stopped` / `failed` | — | as stored (terminal; only a live writer can write these) |
//! | non-terminal | different boot, or the pid is gone / reused | `interrupted` |
//! | non-terminal | writer alive but heartbeat older than `stale_after_ms` | `stale` |
//! | non-terminal | fresh heartbeat | as stored |
//!
//! `interrupted` and `stale` are never written by a writer — a killed process
//! cannot report its own death — which is exactly why they must be derived.
//!
//! Every write goes through [`crate::durable::write_atomic`], so a reader sees
//! either the previous complete record or the new one, never a torn file.

use crate::{Context, Error};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

/// Schema tag written into every record.
pub const SCHEMA: &str = "peregrine.status/v1";

/// States a writer may record.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RunState {
    Starting,
    Loading,
    Verifying,
    Ready,
    Draining,
    /// Clean, complete exit.
    Stopped,
    /// The run ended with an error it could report.
    Failed,
}

impl RunState {
    pub fn as_str(self) -> &'static str {
        match self {
            RunState::Starting => "starting",
            RunState::Loading => "loading",
            RunState::Verifying => "verifying",
            RunState::Ready => "ready",
            RunState::Draining => "draining",
            RunState::Stopped => "stopped",
            RunState::Failed => "failed",
        }
    }

    pub fn parse(s: &str) -> Option<RunState> {
        Some(match s {
            "starting" => RunState::Starting,
            "loading" => RunState::Loading,
            "verifying" => RunState::Verifying,
            "ready" => RunState::Ready,
            "draining" => RunState::Draining,
            "stopped" => RunState::Stopped,
            "failed" => RunState::Failed,
            _ => return None,
        })
    }

    pub fn is_terminal(self) -> bool {
        matches!(self, RunState::Stopped | RunState::Failed)
    }
}

/// What a reader concludes about a status record.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Derived {
    /// The writer is alive and heartbeating; carries the stored state.
    Live(RunState),
    /// The writer recorded a terminal state.
    Terminal(RunState),
    /// The writer is gone without recording a terminal state (killed, OOM,
    /// reboot).
    Interrupted,
    /// The writer may still exist but has not heartbeat within the window.
    Stale,
    /// The file is not a status record this build understands.
    Unreadable,
}

impl Derived {
    pub fn as_str(self) -> &'static str {
        match self {
            Derived::Live(s) | Derived::Terminal(s) => s.as_str(),
            Derived::Interrupted => "interrupted",
            Derived::Stale => "stale",
            Derived::Unreadable => "unreadable",
        }
    }
}

/// Facts about the current process a reader needs to judge liveness.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProcessIdentity {
    pub pid: u32,
    /// Field 22 of `/proc/<pid>/stat` (clock ticks after boot). Distinguishes a
    /// reused pid from the original process.
    pub start_ticks: Option<u64>,
    /// `/proc/sys/kernel/random/boot_id`.
    pub boot_id: Option<String>,
}

impl ProcessIdentity {
    pub fn current() -> ProcessIdentity {
        let pid = std::process::id();
        ProcessIdentity {
            pid,
            start_ticks: proc_start_ticks(pid),
            boot_id: boot_id(),
        }
    }
}

/// `starttime` (field 22) out of a `/proc/<pid>/stat` line. The command name
/// (field 2) may contain spaces and parentheses, so fields are counted from
/// the last `)`.
pub fn parse_stat_start_ticks(stat: &str) -> Option<u64> {
    let after = stat.rfind(')').map(|i| &stat[i + 1..])?;
    // After the comm come fields 3.. ; starttime is field 22 → index 19 here.
    after.split_whitespace().nth(19)?.parse().ok()
}

fn proc_start_ticks(pid: u32) -> Option<u64> {
    let s = std::fs::read_to_string(format!("/proc/{pid}/stat")).ok()?;
    parse_stat_start_ticks(&s)
}

fn boot_id() -> Option<String> {
    std::fs::read_to_string("/proc/sys/kernel/random/boot_id")
        .ok()
        .map(|s| s.trim().to_string())
}

/// Wall-clock milliseconds since the epoch.
pub fn now_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

/// How a reader probes whether the recorded writer still exists. A trait so
/// the classification is testable without spawning and killing processes.
pub trait Liveness {
    fn boot_id(&self) -> Option<String>;
    /// `Some(start_ticks)` when a process with `pid` exists; `None` when not.
    fn pid_start_ticks(&self, pid: u32) -> Option<Option<u64>>;
}

/// The real `/proc` probe.
pub struct ProcLiveness;

impl Liveness for ProcLiveness {
    fn boot_id(&self) -> Option<String> {
        boot_id()
    }
    fn pid_start_ticks(&self, pid: u32) -> Option<Option<u64>> {
        if Path::new(&format!("/proc/{pid}")).exists() {
            Some(proc_start_ticks(pid))
        } else if Path::new("/proc/self").exists() {
            None
        } else {
            // No procfs at all: liveness unknown, which the caller treats as
            // "possibly alive" and falls back to the heartbeat age.
            Some(None)
        }
    }
}

/// Classify a parsed status record at time `now_ms`.
pub fn classify(record: &Value, now_ms: u64, live: &dyn Liveness) -> Derived {
    if record.get("schema").and_then(Value::as_str) != Some(SCHEMA) {
        return Derived::Unreadable;
    }
    let Some(state) = record
        .get("state")
        .and_then(Value::as_str)
        .and_then(RunState::parse)
    else {
        return Derived::Unreadable;
    };
    if state.is_terminal() {
        return Derived::Terminal(state);
    }
    let rec_boot = record.get("boot_id").and_then(Value::as_str);
    if let (Some(rec), Some(cur)) = (rec_boot, live.boot_id()) {
        if rec != cur {
            return Derived::Interrupted;
        }
    }
    if let Some(pid) = record
        .get("pid")
        .and_then(Value::as_u64)
        .and_then(|p| u32::try_from(p).ok())
    {
        match live.pid_start_ticks(pid) {
            None => return Derived::Interrupted,
            Some(ticks) => {
                let rec_ticks = record.get("pid_start_ticks").and_then(Value::as_u64);
                if let (Some(a), Some(b)) = (rec_ticks, ticks) {
                    if a != b {
                        return Derived::Interrupted; // the pid was reused
                    }
                }
            }
        }
    }
    let hb = record
        .get("heartbeat_unix_ms")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let stale_after = record
        .get("stale_after_ms")
        .and_then(Value::as_u64)
        .unwrap_or(30_000);
    if now_ms.saturating_sub(hb) > stale_after {
        return Derived::Stale;
    }
    Derived::Live(state)
}

/// Read and classify the status file at `path`. `Ok(None)` when it does not
/// exist.
pub fn read_status(path: &Path) -> Result<Option<(Value, Derived)>, Error> {
    let bytes = match std::fs::read(path) {
        Ok(b) => b,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e).ctx(|| format!("read {}", path.display())),
    };
    let record: Value = match serde_json::from_slice(&bytes) {
        Ok(v) => v,
        Err(e) => {
            crate::note_advisory_err("status file is not JSON", &e);
            return Ok(Some((Value::Null, Derived::Unreadable)));
        }
    };
    let derived = classify(&record, now_unix_ms(), &ProcLiveness);
    Ok(Some((record, derived)))
}

/// Writer side: one run's status record, rewritten atomically on every state
/// change and heartbeat.
pub struct StatusFile {
    path: PathBuf,
    run_id: String,
    who: ProcessIdentity,
    started_ms: u64,
    interval_ms: u64,
    state: RunState,
    transition_ms: u64,
    error: Option<String>,
    /// Caller-supplied fields merged into every record (identity, resources…).
    extra: serde_json::Map<String, Value>,
}

impl StatusFile {
    /// Prepare a writer. Nothing is written until [`Self::set_state`].
    /// `interval_ms` is the promised heartbeat period; readers call the
    /// record stale after three missed beats.
    pub fn new(path: &Path, interval_ms: u64) -> StatusFile {
        let who = ProcessIdentity::current();
        let started_ms = now_unix_ms();
        StatusFile {
            path: path.to_path_buf(),
            run_id: format!("{}-{}", who.pid, started_ms),
            who,
            started_ms,
            interval_ms: interval_ms.max(1),
            state: RunState::Starting,
            transition_ms: started_ms,
            error: None,
            extra: serde_json::Map::new(),
        }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn run_id(&self) -> &str {
        &self.run_id
    }

    pub fn state(&self) -> RunState {
        self.state
    }

    /// Set (or replace) a caller field carried in every subsequent record.
    pub fn set_extra(&mut self, key: &str, value: Value) {
        self.extra.insert(key.to_string(), value);
    }

    /// Record a transition and write it.
    pub fn set_state(&mut self, state: RunState) -> Result<(), Error> {
        if state != self.state {
            self.transition_ms = now_unix_ms();
        }
        self.state = state;
        self.write()
    }

    /// Record a failure (terminal) with its message.
    pub fn fail(&mut self, message: &str) -> Result<(), Error> {
        self.error = Some(message.to_string());
        self.set_state(RunState::Failed)
    }

    /// The record as it would be written now.
    pub fn record(&self) -> Value {
        let now = now_unix_ms();
        let mut v = json!({
            "schema": SCHEMA,
            "run_id": self.run_id,
            "pid": self.who.pid,
            "pid_start_ticks": self.who.start_ticks,
            "boot_id": self.who.boot_id,
            "state": self.state.as_str(),
            "terminal": self.state.is_terminal(),
            "started_unix_ms": self.started_ms,
            "last_transition_unix_ms": self.transition_ms,
            "heartbeat_unix_ms": now,
            "heartbeat_interval_ms": self.interval_ms,
            "stale_after_ms": self.interval_ms.saturating_mul(3).max(1000),
            "error": self.error,
        });
        if let Some(obj) = v.as_object_mut() {
            for (k, val) in &self.extra {
                obj.entry(k.clone()).or_insert_with(|| val.clone());
            }
        }
        v
    }

    /// Write the current record (a heartbeat when the state is unchanged).
    pub fn write(&self) -> Result<(), Error> {
        let bytes = serde_json::to_vec_pretty(&self.record())?;
        crate::durable::write_atomic(&self.path, &bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct Fake {
        boot: Option<String>,
        /// `(pid, start_ticks)` of processes that "exist".
        alive: Vec<(u32, Option<u64>)>,
    }

    impl Liveness for Fake {
        fn boot_id(&self) -> Option<String> {
            self.boot.clone()
        }
        fn pid_start_ticks(&self, pid: u32) -> Option<Option<u64>> {
            self.alive.iter().find(|(p, _)| *p == pid).map(|(_, t)| *t)
        }
    }

    fn rec(state: &str, hb: u64) -> Value {
        json!({
            "schema": SCHEMA, "state": state, "pid": 4242, "pid_start_ticks": 77,
            "boot_id": "boot-a", "heartbeat_unix_ms": hb, "stale_after_ms": 3000,
        })
    }

    fn alive() -> Fake {
        Fake {
            boot: Some("boot-a".into()),
            alive: vec![(4242, Some(77))],
        }
    }

    #[test]
    fn a_fresh_heartbeat_from_a_live_writer_is_current() {
        assert_eq!(
            classify(&rec("ready", 10_000), 11_000, &alive()),
            Derived::Live(RunState::Ready)
        );
    }

    #[test]
    fn a_killed_writer_reads_as_interrupted_not_ready() {
        // The exact failure the finding describes: the file still says
        // "ready" with a heartbeat that looked recent when it was written.
        let gone = Fake {
            boot: Some("boot-a".into()),
            alive: vec![],
        };
        assert_eq!(
            classify(&rec("ready", 10_000), 10_500, &gone),
            Derived::Interrupted
        );
        // A reused pid is the same death in disguise.
        let reused = Fake {
            boot: Some("boot-a".into()),
            alive: vec![(4242, Some(999))],
        };
        assert_eq!(
            classify(&rec("ready", 10_000), 10_500, &reused),
            Derived::Interrupted
        );
        // And so is a reboot.
        let rebooted = Fake {
            boot: Some("boot-b".into()),
            alive: vec![(4242, Some(77))],
        };
        assert_eq!(
            classify(&rec("loading", 10_000), 10_500, &rebooted),
            Derived::Interrupted
        );
    }

    #[test]
    fn a_live_writer_that_stops_heartbeating_is_stale() {
        assert_eq!(
            classify(&rec("ready", 10_000), 13_001, &alive()),
            Derived::Stale
        );
        assert_eq!(
            classify(&rec("ready", 10_000), 13_000, &alive()),
            Derived::Live(RunState::Ready)
        );
    }

    #[test]
    fn terminal_states_are_reported_as_written_however_old() {
        let gone = Fake {
            boot: Some("boot-b".into()),
            alive: vec![],
        };
        assert_eq!(
            classify(&rec("stopped", 0), u64::MAX, &gone),
            Derived::Terminal(RunState::Stopped)
        );
        assert_eq!(
            classify(&rec("failed", 0), u64::MAX, &gone),
            Derived::Terminal(RunState::Failed)
        );
    }

    #[test]
    fn foreign_or_malformed_records_are_unreadable() {
        assert_eq!(
            classify(&json!({"state": "ready"}), 0, &alive()),
            Derived::Unreadable
        );
        let mut r = rec("ready", 0);
        r["state"] = json!("running");
        assert_eq!(classify(&r, 0, &alive()), Derived::Unreadable);
    }

    #[test]
    fn stat_start_ticks_survive_hostile_command_names() {
        let line = "123 (a b) c) S 1 123 123 0 -1 4194560 100 0 0 0 1 2 0 0 20 0 1 0 98765 1000 50";
        assert_eq!(parse_stat_start_ticks(line), Some(98765));
        assert_eq!(parse_stat_start_ticks("garbage"), None);
    }

    #[test]
    fn the_writer_round_trips_through_the_real_reader() -> Result<(), Error> {
        let dir = std::env::temp_dir().join(format!("peregrine_lifecycle_{}", std::process::id()));
        std::fs::create_dir_all(&dir)?;
        let path = dir.join("status.json");
        let mut s = StatusFile::new(&path, 1000);
        s.set_extra("model_id", json!("tiny"));
        s.set_state(RunState::Loading)?;
        let (v, d) = read_status(&path)?.ok_or_else(|| Error::Format("status missing".into()))?;
        assert_eq!(
            d,
            Derived::Live(RunState::Loading),
            "this very process is alive and fresh"
        );
        assert_eq!(v["model_id"], json!("tiny"));
        assert_eq!(v["run_id"], json!(s.run_id()));
        s.fail("weights digest mismatch")?;
        let (v, d) = read_status(&path)?.ok_or_else(|| Error::Format("status missing".into()))?;
        assert_eq!(d, Derived::Terminal(RunState::Failed));
        assert_eq!(v["error"], json!("weights digest mismatch"));
        assert!(read_status(&dir.join("absent.json"))?.is_none());
        std::fs::remove_dir_all(&dir)?;
        Ok(())
    }
}
