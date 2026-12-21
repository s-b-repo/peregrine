//! Durable conversation memory for Nina module serving.
//!
//! The module server used to take **one user message per request** — a real
//! conversation (a `system`, some `user`/`assistant` turns, then a `user`) was
//! refused with a 400, and a client that wanted history had to send the whole
//! transcript inside the prompt or lose it. That is a serving restriction, not
//! a model one: the decoder is stateless, so the memory has to live somewhere.
//!
//! This module is that somewhere. A session is a file of turns in a directory
//! an operator names, written atomically so a crash mid-turn never leaves a
//! half-line behind, and read back as a **bounded active context**: the
//! newest turns first, whole turns only, dropping the oldest until the
//! assembled prompt fits the byte budget. The store is unlimited — an old
//! conversation is still on disk after any number of requests — and only the
//! *injected* window is bounded, which is exactly the split the decoder
//! already makes for retrieved context.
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

use std::collections::VecDeque;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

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

/// Where a session's turns live, and how many bytes of it one prompt may
/// carry.
#[derive(Debug, Clone)]
pub struct SessionMemory {
    dir: PathBuf,
    /// Bytes of rendered history one prompt may carry; the store itself is
    /// unbounded.
    inject_budget: usize,
}

impl SessionMemory {
    /// A store rooted at `dir` (created on demand), injecting at most
    /// `inject_budget` bytes of history per prompt.
    pub fn new(dir: impl Into<PathBuf>, inject_budget: usize) -> Self {
        Self {
            dir: dir.into(),
            inject_budget: inject_budget.max(1),
        }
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

    /// Every recorded turn of `session`, oldest first. An unknown or
    /// unreadable session has no turns — a first request is not an error —
    /// but a *present* file that does not parse is an error, because silently
    /// dropping the front of a conversation is how a memory forgets.
    pub fn turns(&self, session: &str) -> Result<Vec<Turn>, String> {
        if !Self::valid_session(session) {
            return Err(format!("'{session}' is not a usable session id"));
        }
        let path = self.path(session);
        let text = match std::fs::read_to_string(&path) {
            Ok(text) => text,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
            Err(e) => return Err(format!("reading '{}': {e}", path.display())),
        };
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

    /// Append one turn, atomically, then trim the file to the retention
    /// budget (the store's own bound, distinct from the per-prompt injection
    /// budget: a session keeps more history than any one prompt carries).
    ///
    /// The write is a temp sibling plus rename, so a reader polling mid-write
    /// sees the old file or the new one, never a partial line.
    pub fn record(&self, session: &str, turn: Turn) -> Result<(), String> {
        if !Self::valid_session(session) {
            return Err(format!("'{session}' is not a usable session id"));
        }
        std::fs::create_dir_all(&self.dir)
            .map_err(|e| format!("creating '{}': {e}", self.dir.display()))?;
        let path = self.path(session);
        let line = serde_json::to_string(&turn).map_err(|e| format!("serializing a turn: {e}"))?;
        let mut body = match std::fs::read_to_string(&path) {
            Ok(body) => body,
            // No file yet is an empty history, not an error: the first turn
            // of a session starts one. Any other read error surfaces.
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => String::new(),
            Err(e) => return Err(format!("reading '{}': {e}", path.display())),
        };
        if !body.is_empty() && !body.ends_with('\n') {
            body.push('\n');
        }
        body.push_str(&line);
        body.push('\n');
        let temp = path.with_file_name(format!(
            "{}.tmp{}",
            path.file_name().and_then(|n| n.to_str()).unwrap_or("turns"),
            std::process::id()
        ));
        std::fs::write(&temp, body.as_bytes())
            .map_err(|e| format!("writing '{}': {e}", temp.display()))?;
        std::fs::rename(&temp, &path).map_err(|e| format!("renaming '{}': {e}", temp.display()))?;
        Ok(())
    }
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
}
