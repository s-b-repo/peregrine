//! Durable conversation memory for Nina module serving.
//!
//! The module server used to take **one user message per request** — a real
//! conversation (a `system`, some `user`/`assistant` turns, then a `user`) was
//! refused with a 400, and a client that wanted history had to send the whole
//! transcript inside the prompt or lose it. That is a serving restriction, not
//! a model one: the decoder is stateless, so the memory has to live somewhere.
//!
//! This module is that somewhere. A session is a file of turns in a directory
//! an operator names, serialized per session with an atomic unique temp-sibling
//! + rename so concurrent writers never lose turns or leave a half-line behind,
//! trimmed to a bounded retention budget on disk, and read back as a **bounded
//! active context**: the newest turns first, whole turns only, dropping the
//! oldest until the assembled prompt fits the injection byte budget.
//!
//! # What is injected, and why it is honest
//!
//! The injected history is rendered as a clearly-marked transcript block
//! prepended to the current prompt, never as forged assistant text: the model
//! sees the turns it was given, labelled with their role, and the current
//! question last. [`History::dropped`] counts the turns that did not fit, so
//! a caller can tell "the session remembers this" from "the session's window
//! is full" — a silently truncated conversation reads as a forgotten one.
//!
//! # Scope
//!
//! This is *session* memory: one file per conversation id, addressed by the
//! request's `session` field. It is deliberately not the retrieval store —
//! the Subnext container a `--context-store` names is that, and the two are
//! orthogonal (a session is "what we said", a store is "what is true"). The
//! write path here mirrors the versioned interop contract (an atomic
//! temp-sibling + rename, ids restricted to a file-name-safe alphabet) so the
//! same files a Subnext responder would read are the files written here.

use std::collections::{HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock, Weak};

use parking_lot::Mutex;
use serde::{Deserialize, Serialize};

const MIN_RETENTION_BYTES: usize = 1024 * 1024;
const RETENTION_MULTIPLE: usize = 16;
const LOCK_PRUNE_THRESHOLD: usize = 1024;

static TMP_NONCE: AtomicU64 = AtomicU64::new(0);

/// Process-wide map of weak per-session locks keyed by canonical session path,
/// so even distinct `SessionMemory` handles over the same directory serialize
/// read-modify-write updates without leaking memory for old sessions.
fn session_lock(path: &Path) -> Arc<Mutex<()>> {
    static LOCKS: OnceLock<Mutex<HashMap<PathBuf, Weak<Mutex<()>>>>> = OnceLock::new();
    let key = path
        .parent()
        .and_then(|p| p.canonicalize().ok())
        .zip(path.file_name())
        .map(|(dir, name)| dir.join(name))
        .unwrap_or_else(|| path.to_path_buf());
    let mut map = LOCKS.get_or_init(|| Mutex::new(HashMap::new())).lock();
    if let Some(existing) = map.get(&key).and_then(Weak::upgrade) {
        return existing;
    }
    if map.len() > LOCK_PRUNE_THRESHOLD {
        map.retain(|_, weak| weak.strong_count() > 0);
    }
    let lock = Arc::new(Mutex::new(()));
    map.insert(key, Arc::downgrade(&lock));
    lock
}

/// Modes this dialogue supports.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    User,
    Assistant,
}

/// One turn of a conversation, as persisted.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Turn {
    /// Who spoke.
    pub role: Role,
    /// The turn's text.
    pub text: String,
    /// Unix seconds the turn was recorded at.
    pub ts: u64,
}

/// The bounded active context a session injects into one prompt.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct History {
    /// The turns that fit, oldest first.
    pub turns: Vec<Turn>,
    /// Turns that did not fit the byte budget, oldest of the dropped first.
    pub dropped: usize,
    /// Total bytes of the injected turns.
    pub bytes: usize,
}

impl History {
    /// Render the history as a transcript block to prepend to a prompt.
    ///
    /// Empty when there is nothing to inject, so a first turn costs nothing
    /// and produces exactly the single-turn prompt of before.
    pub fn render(&self) -> String {
        if self.turns.is_empty() {
            return String::new();
        }
        let mut out = String::new();
        out.push_str("[conversation so far]\n");
        for turn in &self.turns {
            let who = match turn.role {
                Role::User => "user",
                Role::Assistant => "assistant",
            };
            out.push_str(who);
            out.push_str(": ");
            out.push_str(&turn.text);
            out.push('\n');
        }
        out.push_str("[end of conversation]\n");
        out
    }
}

/// Where a session's turns live, how many bytes one prompt may carry, and how
/// many bytes of history the on-disk file retains.
#[derive(Debug, Clone)]
pub struct SessionMemory {
    dir: PathBuf,
    /// Bytes of rendered history one prompt may carry.
    inject_budget: usize,
    /// Maximum bytes retained on disk per session file (always keeping the newest turn).
    retention_bytes: usize,
}

impl SessionMemory {
    /// A store rooted at `dir` (created on demand), injecting at most
    /// `inject_budget` bytes of history per prompt and retaining at least
    /// `max(16 * inject_budget, 1 MiB)` bytes per session file.
    pub fn new(dir: impl Into<PathBuf>, inject_budget: usize) -> Self {
        let inject_budget = inject_budget.max(1);
        let retention_bytes = inject_budget
            .saturating_mul(RETENTION_MULTIPLE)
            .max(MIN_RETENTION_BYTES);
        Self {
            dir: dir.into(),
            inject_budget,
            retention_bytes,
        }
    }

    /// Override the per-session on-disk retention budget in bytes.
    pub fn with_retention_bytes(mut self, retention_bytes: usize) -> Self {
        self.retention_bytes = retention_bytes.max(1);
        self
    }

    /// The root directory holding one file per session.
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// The file a session's turns are appended to.
    pub fn path(&self, session: &str) -> PathBuf {
        self.dir.join(format!("{session}.turns.jsonl"))
    }

    /// Is `session` usable as a file-name stem?
    ///
    /// The same alphabet the interop channel restricts ids to, for the same
    /// reason: an id becomes a path component, and a path component that can
    /// spell `..` or a separator can escape the store.
    pub fn valid_session(session: &str) -> bool {
        !session.is_empty()
            && session.len() <= 64
            && session
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
    }

    /// Every recorded turn of `session`, oldest first. An unknown session has
    /// no turns — a first request is not an error — but a *present* file that
    /// does not parse is an error, because silently dropping the front of a
    /// conversation is how a memory forgets.
    pub fn turns(&self, session: &str) -> Result<Vec<Turn>, String> {
        if !Self::valid_session(session) {
            return Err(format!("'{session}' is not a usable session id"));
        }
        let path = self.path(session);
        let lock = session_lock(&path);
        let guard = lock.lock();
        let turns = read_turns_unlocked(&path)?;
        drop(guard);
        Ok(turns)
    }

    /// The bounded active context for `session`'s history.
    ///
    /// Whole turns only, newest kept, oldest dropped until the rendered size
    /// fits the budget.
    pub fn history(&self, session: &str) -> Result<History, String> {
        let all = self.turns(session)?;
        let mut kept: VecDeque<Turn> = VecDeque::new();
        let mut bytes = 0usize;
        let mut dropped = 0usize;
        for turn in all.into_iter().rev() {
            let size = turn.text.len() + 16;
            if bytes + size > self.inject_budget && !kept.is_empty() {
                dropped += 1;
                continue;
            }
            bytes += size;
            kept.push_front(turn);
        }
        Ok(History {
            turns: kept.into(),
            dropped,
            bytes,
        })
    }

    /// Append one turn atomically, trimming the oldest lines to keep the file
    /// within the retention budget (always preserving the newest turn).
    /// Test helper: production calls [`Self::record_with_client_history`] to
    /// deduplicate repeated client transcripts.
    #[cfg(test)]
    pub fn record(&self, session: &str, turn: Turn) -> Result<(), String> {
        self.record_batch(session, &[turn])
    }

    /// Append a batch of turns in a single locked atomic write + retention trim.
    /// Test helper: production calls [`Self::record_with_client_history`].
    #[cfg(test)]
    pub fn record_batch(&self, session: &str, new_turns: &[Turn]) -> Result<(), String> {
        if new_turns.is_empty() {
            return Ok(());
        }
        self.record_with_client_history(session, &[], new_turns)
    }

    /// Atomically record any non-overlapping suffix of `client_history` (to avoid
    /// quadratically re-appending turns already stored in the session) followed
    /// by `current_turns`, trimming oldest lines to `retention_bytes`.
    pub fn record_with_client_history(
        &self,
        session: &str,
        client_history: &[(Role, String)],
        current_turns: &[Turn],
    ) -> Result<(), String> {
        if !Self::valid_session(session) {
            return Err(format!("'{session}' is not a usable session id"));
        }
        if client_history.is_empty() && current_turns.is_empty() {
            return Ok(());
        }
        std::fs::create_dir_all(&self.dir)
            .map_err(|e| format!("creating '{}': {e}", self.dir.display()))?;
        let path = self.path(session);
        let lock = session_lock(&path);
        let guard = lock.lock();
        let mut body = match std::fs::read_to_string(&path) {
            Ok(body) => body,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => String::new(),
            Err(e) => return Err(format!("reading '{}': {e}", path.display())),
        };
        if !client_history.is_empty() {
            let existing = parse_turns(&path, &body)?;
            let missing = missing_history_suffix(&existing, client_history);
            let ts = current_turns.first().map(|t| t.ts).unwrap_or(0);
            if !body.is_empty() && !body.ends_with('\n') {
                body.push('\n');
            }
            for (role, text) in missing {
                let turn = Turn {
                    role: *role,
                    text: text.clone(),
                    ts,
                };
                let line =
                    serde_json::to_string(&turn).map_err(|e| format!("serializing a turn: {e}"))?;
                body.push_str(&line);
                body.push('\n');
            }
        } else if !body.is_empty() && !body.ends_with('\n') {
            body.push('\n');
        }
        for turn in current_turns {
            let line =
                serde_json::to_string(turn).map_err(|e| format!("serializing a turn: {e}"))?;
            body.push_str(&line);
            body.push('\n');
        }
        let trimmed = trim_jsonl_to_budget(&body, self.retention_bytes);
        let nonce = TMP_NONCE.fetch_add(1, Ordering::Relaxed);
        let temp = path.with_file_name(format!(
            "{}.tmp.{}.{}",
            path.file_name().and_then(|n| n.to_str()).unwrap_or("turns"),
            std::process::id(),
            nonce
        ));
        if let Err(e) = std::fs::write(&temp, trimmed.as_bytes()) {
            if let Err(rm_err) = std::fs::remove_file(&temp) {
                if rm_err.kind() != std::io::ErrorKind::NotFound {
                    peregrine_io::note_advisory_err("clean session temp file", &rm_err);
                }
            }
            return Err(format!("writing '{}': {e}", temp.display()));
        }
        if let Err(e) = std::fs::rename(&temp, &path) {
            if let Err(rm_err) = std::fs::remove_file(&temp) {
                if rm_err.kind() != std::io::ErrorKind::NotFound {
                    peregrine_io::note_advisory_err("clean session temp file", &rm_err);
                }
            }
            return Err(format!("renaming '{}': {e}", temp.display()));
        }
        drop(guard);
        Ok(())
    }
}

/// Return the slice of `client_history` that is not already present in
/// `existing`, preventing quadratic re-appending when clients send full
/// conversation transcripts on every turn (including after retention trimming).
pub(crate) fn missing_history_suffix<'a>(
    existing: &[Turn],
    client_history: &'a [(Role, String)],
) -> &'a [(Role, String)] {
    if client_history.is_empty() || existing.is_empty() {
        return client_history;
    }
    let eq_turn = |t: &Turn, c: &(Role, String)| t.role == c.0 && t.text == c.1;
    // Case 1: retention trimmed older entries so `existing` matches a suffix of `client_history`.
    if existing.len() <= client_history.len()
        && client_history[client_history.len() - existing.len()..]
            .iter()
            .zip(existing.iter())
            .all(|(c, t)| eq_turn(t, c))
    {
        return &[];
    }
    // Case 2: normal multi-turn overlap where `existing` ends with `client_history[..k]`.
    let max_k = existing.len().min(client_history.len());
    for k in (1..=max_k).rev() {
        if existing[existing.len() - k..]
            .iter()
            .zip(client_history[..k].iter())
            .all(|(t, c)| eq_turn(t, c))
        {
            return &client_history[k..];
        }
    }
    client_history
}

fn read_turns_unlocked(path: &Path) -> Result<Vec<Turn>, String> {
    let text = match std::fs::read_to_string(path) {
        Ok(text) => text,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => return Err(format!("reading '{}': {e}", path.display())),
    };
    parse_turns(path, &text)
}

fn parse_turns(path: &Path, text: &str) -> Result<Vec<Turn>, String> {
    let mut turns = Vec::new();
    for line in text.lines() {
        if line.trim().is_empty() {
            continue;
        }
        let turn: Turn = serde_json::from_str(line)
            .map_err(|e| format!("'{}' has a turn that does not parse: {e}", path.display()))?;
        turns.push(turn);
    }
    Ok(turns)
}

/// Drop oldest complete lines from the front until `len <= budget`, always
/// retaining the final non-empty line so the newest turn is never lost.
fn trim_jsonl_to_budget(body: &str, budget: usize) -> &str {
    if body.len() <= budget {
        return body;
    }
    let mut start = 0usize;
    let total = body.len();
    while total - start > budget {
        let Some(rel_nl) = body[start..].find('\n') else {
            break;
        };
        let next = start + rel_nl + 1;
        if next >= total || body[next..].trim().is_empty() {
            break;
        }
        start = next;
    }
    &body[start..]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scratch(stem: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("nina_sessions_{}_{}", std::process::id(), stem));
        if let Err(e) = std::fs::remove_dir_all(&dir) {
            if e.kind() != std::io::ErrorKind::NotFound {
                peregrine_io::note_advisory_err("pre-clean session test tmpdir", &e);
            }
        }
        dir
    }

    fn turn(role: Role, text: &str) -> Turn {
        Turn {
            role,
            text: text.to_string(),
            ts: 0,
        }
    }

    #[test]
    fn a_first_session_has_no_history_and_renders_nothing() -> Result<(), String> {
        let dir = scratch("empty");
        let memory = SessionMemory::new(&dir, 4096);
        assert!(memory.history("new")?.turns.is_empty());
        assert!(memory.history("new")?.render().is_empty());
        drop(std::fs::remove_dir_all(&dir));
        Ok(())
    }

    #[test]
    fn turns_round_trip_and_render_as_a_labelled_transcript() -> Result<(), String> {
        let dir = scratch("roundtrip");
        let memory = SessionMemory::new(&dir, 4096);
        memory.record("chat", turn(Role::User, "what is the server ip?"))?;
        memory.record("chat", turn(Role::Assistant, "10.0.4.12"))?;
        let history = memory.history("chat")?;
        assert_eq!(history.turns.len(), 2);
        assert_eq!(history.dropped, 0);
        let rendered = history.render();
        assert!(
            rendered.starts_with("[conversation so far]\n"),
            "{rendered}"
        );
        assert!(
            rendered.contains("user: what is the server ip?\n"),
            "{rendered}"
        );
        assert!(rendered.contains("assistant: 10.0.4.12\n"), "{rendered}");
        assert!(rendered.ends_with("[end of conversation]\n"), "{rendered}");
        drop(std::fs::remove_dir_all(&dir));
        Ok(())
    }

    /// The injection budget keeps the *newest* turns and reports the rest,
    /// so a caller can tell a full window from a forgotten conversation.
    #[test]
    fn an_over_budget_history_keeps_the_newest_turns_and_reports_the_rest() -> Result<(), String> {
        let dir = scratch("budget");
        let memory = SessionMemory::new(&dir, 64);
        for index in 0..8 {
            memory.record(
                "chat",
                turn(
                    Role::User,
                    &format!("question number {index} with some padding text"),
                ),
            )?;
        }
        let history = memory.history("chat")?;
        assert!(!history.turns.is_empty(), "the newest turn is always kept");
        assert!(
            history.dropped > 0,
            "older turns must be reported as dropped"
        );
        assert!(history.bytes <= memory.inject_budget);
        let last = history
            .turns
            .last()
            .ok_or_else(|| "no turns kept".to_string())?;
        assert!(
            last.text.contains("question number 7"),
            "the newest turn must survive: {}",
            last.text
        );
        drop(std::fs::remove_dir_all(&dir));
        Ok(())
    }

    /// Sessions are files: one session's turns never reach another's prompt.
    #[test]
    fn two_sessions_do_not_share_history() -> Result<(), String> {
        let dir = scratch("isolation");
        let memory = SessionMemory::new(&dir, 4096);
        memory.record("alpha", turn(Role::User, "the ip is 10.0.4.12"))?;
        memory.record("beta", turn(Role::User, "unrelated"))?;
        let alpha = memory.history("alpha")?.render();
        let beta = memory.history("beta")?.render();
        assert!(alpha.contains("10.0.4.12"), "{alpha}");
        assert!(!beta.contains("10.0.4.12"), "history leaked: {beta}");
        drop(std::fs::remove_dir_all(&dir));
        Ok(())
    }

    /// A session id that is not file-name-safe is refused, not sanitised: an
    /// id that can spell `..` must never become a path component.
    #[test]
    fn an_unsafe_session_id_is_refused() {
        let dir = scratch("bad_id");
        let memory = SessionMemory::new(&dir, 4096);
        assert!(memory.history("../escape").is_err());
        assert!(memory.history("").is_err());
        assert!(memory.record("has/slash", turn(Role::User, "x")).is_err());
        drop(std::fs::remove_dir_all(&dir));
    }

    /// A corrupt turn file is an error, not an empty history: silently
    /// dropping the front of a conversation is how a memory forgets.
    #[test]
    fn a_corrupt_turn_file_is_an_error_not_an_empty_history() -> Result<(), String> {
        let dir = scratch("corrupt");
        let memory = SessionMemory::new(&dir, 4096);
        memory.record("chat", turn(Role::User, "hello"))?;
        let path = memory.path("chat");
        std::fs::write(&path, b"not json at all\n").map_err(|e| e.to_string())?;
        let error = memory
            .history("chat")
            .err()
            .ok_or_else(|| "a corrupt file read as empty history".to_string())?;
        assert!(error.contains("does not parse"), "{error}");
        drop(std::fs::remove_dir_all(&dir));
        Ok(())
    }

    #[test]
    fn concurrent_record_and_history_never_lose_turns_or_corrupt() -> Result<(), String> {
        let dir = scratch("concurrent");
        let memory = SessionMemory::new(&dir, 64 * 1024);
        let threads = 8usize;
        let per_thread = 16usize;
        let mut handles = Vec::with_capacity(threads);
        for tid in 0..threads {
            let mem = memory.clone();
            handles.push(std::thread::spawn(move || -> Result<(), String> {
                for i in 0..per_thread {
                    mem.record("shared", turn(Role::User, &format!("t{tid}-m{i}")))?;
                    let hist = mem.history("shared")?;
                    assert!(!hist.turns.is_empty());
                }
                Ok(())
            }));
        }
        for h in handles {
            h.join()
                .map_err(|err| format!("concurrent session worker panicked: {err:?}"))??;
        }
        let all = memory.turns("shared")?;
        assert_eq!(all.len(), threads * per_thread);
        for entry in std::fs::read_dir(&dir).map_err(|e| e.to_string())? {
            let name = entry
                .map_err(|e| e.to_string())?
                .file_name()
                .to_string_lossy()
                .into_owned();
            assert!(!name.contains(".tmp."), "leftover temp file {name}");
        }
        drop(std::fs::remove_dir_all(&dir));
        Ok(())
    }

    #[test]
    fn record_trims_file_to_retention_budget() -> Result<(), String> {
        let dir = scratch("retention");
        let memory = SessionMemory::new(&dir, 64).with_retention_bytes(256);
        for i in 0..20 {
            memory.record(
                "chat",
                turn(Role::User, &format!("retention payload number {i:02}")),
            )?;
        }
        let size = std::fs::metadata(memory.path("chat"))
            .map_err(|e| e.to_string())?
            .len();
        assert!(size <= 256, "expected trimmed file <= 256 bytes, got {size}");
        let turns = memory.turns("chat")?;
        assert!(!turns.is_empty());
        assert_eq!(
            turns.last().map(|t| t.text.as_str()),
            Some("retention payload number 19")
        );
        drop(std::fs::remove_dir_all(&dir));
        Ok(())
    }

    #[test]
    fn client_history_deduplication_prevents_quadratic_reappend() -> Result<(), String> {
        let dir = scratch("dedup");
        let memory = SessionMemory::new(&dir, 4096);
        memory.record_with_client_history(
            "chat",
            &[],
            &[turn(Role::User, "u1"), turn(Role::Assistant, "a1")],
        )?;
        memory.record_with_client_history(
            "chat",
            &[
                (Role::User, "u1".into()),
                (Role::Assistant, "a1".into()),
            ],
            &[turn(Role::User, "u2"), turn(Role::Assistant, "a2")],
        )?;
        memory.record_with_client_history(
            "chat",
            &[
                (Role::User, "u1".into()),
                (Role::Assistant, "a1".into()),
                (Role::User, "u2".into()),
                (Role::Assistant, "a2".into()),
            ],
            &[turn(Role::User, "u3"), turn(Role::Assistant, "a3")],
        )?;
        let turns = memory.turns("chat")?;
        assert_eq!(turns.len(), 6, "prior turns must not be re-appended");
        let texts: Vec<&str> = turns.iter().map(|t| t.text.as_str()).collect();
        assert_eq!(texts, ["u1", "a1", "u2", "a2", "u3", "a3"]);
        drop(std::fs::remove_dir_all(&dir));
        Ok(())
    }
}
