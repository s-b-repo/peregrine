//! Prompt-lookup drafting: a speculative draft source with no weights, no
//! forward pass, and no training.
//!
//! Every other draft source this engine has costs something before the verify
//! forward runs. The MTP head costs a full sparse-MoE layer per draft step —
//! on the streaming container that is ~300 MB of SSD at topk=8, *per step*,
//! because a draft runs at `s_n = 1` and gets no batch-union amortization. A
//! separate draft model would cost its own weights.
//!
//! This one costs a backward scan of the token history. It proposes the
//! continuation that followed the last time the current suffix appeared, which
//! is the right guess exactly when the output repeats something already in
//! context — quoted code, an edited file, a repeated identifier, a list the
//! model is walking. That is a large fraction of what this box actually serves.
//!
//! **Why it matters more here than on a compute-bound engine.** Both peregrine
//! and colibrì measured naive speculation as a net loss on streamed experts,
//! and for the same reason: a *rejected* draft still pays for its verify row's
//! expert reads. `docs/ideas-from-colibri.md` states the corollary — speculation on
//! a disk-bound engine only loses when drafts are rejected, so a draft source
//! whose acceptance approaches 1 sidesteps the failure mode entirely. A
//! literal repeat from context is that source.
//!
//! Correctness is not this module's problem: whatever it proposes is checked by
//! `accept_run` against the model's own argmax, so a bad guess costs a verify
//! row and never a token.

use std::collections::HashMap;

/// Longest suffix this drafter will try to match. Beyond ~3 the extra
/// specificity buys little — a 4-gram that repeats almost always contains a
/// 3-gram that repeats in the same place — while each extra length is another
/// backward scan.
pub const DEFAULT_MAX_NGRAM: usize = 3;

/// Shortest suffix it will accept as evidence. **Two, not one.** A single-token
/// match fires constantly (any repeated `,` or `the`) and predicts almost
/// nothing, and on the streaming track every one of those wrong drafts is a
/// verify row streaming its own expert union. The floor is where the
/// acceptance-≈1 argument above stops holding.
pub const DEFAULT_MIN_NGRAM: usize = 2;

/// Default backward scan cap (tokens). Keeps prompt-lookup drafting O(1)
/// amortized at very long contexts while covering recent code/text repeats.
pub const DEFAULT_MAX_WINDOW: usize = 16_384;

/// Proposes drafts by finding the current suffix earlier in the same sequence.
#[derive(Clone, Copy, Debug)]
pub struct NgramDrafter {
    max_n: usize,
    min_n: usize,
    max_window: usize,
}

impl Default for NgramDrafter {
    fn default() -> Self {
        NgramDrafter {
            max_n: DEFAULT_MAX_NGRAM,
            min_n: DEFAULT_MIN_NGRAM,
            max_window: DEFAULT_MAX_WINDOW,
        }
    }
}

impl NgramDrafter {
    /// A drafter matching suffixes of up to `max_n` tokens. `max_n` below
    /// [`DEFAULT_MIN_NGRAM`] disables it, which is the honest reading of
    /// "match shorter than the floor".
    pub fn new(max_n: usize) -> NgramDrafter {
        NgramDrafter {
            max_n,
            min_n: DEFAULT_MIN_NGRAM,
            max_window: DEFAULT_MAX_WINDOW,
        }
    }

    /// Cap the backward scan to the most recent `max_window` positions
    /// (`0` disables the cap).
    pub fn with_max_window(mut self, max_window: usize) -> NgramDrafter {
        self.max_window = max_window;
        self
    }

    /// Whether this drafter can propose anything at all.
    pub fn is_enabled(&self) -> bool {
        self.max_n >= self.min_n
    }

    /// Draft up to `depth` tokens to follow `hist ++ [next]`.
    ///
    /// `next` is the engine's pending token — already emitted, fed at the next
    /// tick's row 0 — so it is part of the pattern being matched but is not
    /// itself in `hist` yet. Taking it as a separate argument avoids copying
    /// the whole history every tick just to append one element.
    ///
    /// Returns the tokens that followed the **most recent** earlier occurrence
    /// of the longest matching suffix, or empty when nothing matches. Most
    /// recent rather than first because locality is the whole signal: the loop
    /// body the model is repeating now is the one it wrote a moment ago, not
    /// the one from the top of the prompt.
    pub fn draft(&self, hist: &[i32], next: i32, depth: usize) -> Vec<i32> {
        if depth == 0 || !self.is_enabled() {
            return Vec::new();
        }
        // The sequence being matched is `hist ++ [next]`, indexed without
        // materializing it.
        let vlen = hist.len() + 1;
        let at = |i: usize| -> i32 {
            if i < hist.len() {
                hist[i]
            } else {
                next
            }
        };
        let longest = self.max_n.min(vlen.saturating_sub(1));
        if longest < self.min_n {
            return Vec::new();
        }
        // Single backward pass anchored on the final token `next` (matching at
        // index `end` inside `hist`). Stops immediately on a `longest` match
        // and records only the first (most recent) match for each shorter
        // length in `min_n..longest`, eliminating the `max_n×` repeated scans.
        let lo = if self.max_window == 0 {
            0
        } else {
            hist.len().saturating_sub(self.max_window)
        };
        let mut best_len = 0usize;
        let mut best_from = 0usize;
        for end in (lo..hist.len()).rev() {
            if hist[end] != next {
                continue;
            }
            // Count how many tokens immediately before `end` match the suffix
            // ending at `vlen - 1`, capped at `longest`.
            let max_here = longest.min(end + 1);
            if max_here <= best_len {
                continue;
            }
            let mut matched = 1usize;
            while matched < max_here {
                if hist[end - matched] != at(vlen - 1 - matched) {
                    break;
                }
                matched += 1;
            }
            if matched >= self.min_n && matched > best_len {
                best_len = matched;
                best_from = end + 1;
                if best_len == longest {
                    break;
                }
            }
        }
        if best_len == 0 {
            return Vec::new();
        }
        let take = depth.min(vlen - best_from);
        (best_from..best_from + take).map(at).collect()
    }
}

/// Sentinel for unset state link or end position in [`SuffixAutomaton`].
const SAM_NONE: u32 = u32::MAX;

#[inline]
fn sam_u32(n: usize) -> Option<u32> {
    if n < SAM_NONE as usize {
        Some(n as u32)
    } else {
        None
    }
}

/// Upper bound on inline linear-scan edge lists before promoting to a hash map.
const SAM_SMALL_EDGE_LIMIT: usize = 16;

/// Cap on suffix-link recency/count updates performed per single [`SuffixAutomaton::push`],
/// keeping online push strictly bounded even on adversarial unary runs (`a^n`).
/// Batched [`SuffixAutomaton::extend`] runs one linear topological pass for exact stats.
const SAM_MAX_ONLINE_LINK_WALK: usize = 64;

/// Hard ceiling on `max_states` so every state id and token offset fits in `u32`
/// without colliding with [`SAM_NONE`].
const SAM_MAX_ALLOWED_STATES: usize = (u32::MAX / 2) as usize;

/// Default state cap for [`SuffixAutomaton`]. A suffix automaton over `n` tokens
/// has at most `2n - 1` states, so 32,768 states covers ~16,384 tokens worst-case
/// in ~1.5 MiB of CPU RAM (zero weights, zero VRAM).
pub const DEFAULT_SAM_MAX_STATES: usize = 32_768;

/// Default shortest suffix match accepted by [`SuffixAutomaton`], matching
/// [`DEFAULT_MIN_NGRAM`] to avoid noisy 1-token speculative verify rows.
pub const DEFAULT_SAM_MIN_MATCH: usize = DEFAULT_MIN_NGRAM;

/// Default tail length read from `history` during [`SuffixAutomaton::draft`]
/// (`0` disables the cap).
pub const DEFAULT_SAM_MAX_QUERY: usize = 256;

/// Default conservative cold SSD miss penalty ratio for [`DraftCostGuard`],
/// expressed as multiples of a 1-row cached decode step.
pub const DEFAULT_COLD_MISS_PENALTY_RATIO: f32 = 4.0;

/// Default marginal hot-path compute cost ratio per extra parallel verify row.
pub const DEFAULT_ROW_COMPUTE_RATIO: f32 = 0.15;

/// Default MoE expert-union growth factor per extra verify row (`1.0` assumes
/// full independent cold expert union across draft rows — conservative).
pub const DEFAULT_EXPERT_UNION_GROWTH: f32 = 1.0;

#[derive(Clone, Debug)]
enum SamEdges {
    Empty,
    One(u32, u32),
    Small(Box<Vec<(u32, u32)>>),
    Map(Box<HashMap<u32, u32>>),
}

impl SamEdges {
    fn get(&self, tok: u32) -> Option<u32> {
        match self {
            SamEdges::Empty => None,
            SamEdges::One(t, to) => {
                if *t == tok {
                    Some(*to)
                } else {
                    None
                }
            }
            SamEdges::Small(entries) => entries.iter().find(|(t, _)| *t == tok).map(|(_, to)| *to),
            SamEdges::Map(map) => map.get(&tok).copied(),
        }
    }

    fn insert(&mut self, tok: u32, to: u32) {
        match self {
            SamEdges::Empty => *self = SamEdges::One(tok, to),
            SamEdges::One(t, existing) => {
                if *t == tok {
                    *existing = to;
                } else {
                    *self = SamEdges::Small(Box::new(vec![(*t, *existing), (tok, to)]));
                }
            }
            SamEdges::Small(entries) => {
                if let Some((_, existing)) = entries.iter_mut().find(|(t, _)| *t == tok) {
                    *existing = to;
                } else if entries.len() < SAM_SMALL_EDGE_LIMIT {
                    entries.push((tok, to));
                } else {
                    let mut map = HashMap::with_capacity(entries.len() + 4);
                    for (t, v) in entries.drain(..) {
                        map.insert(t, v);
                    }
                    map.insert(tok, to);
                    *self = SamEdges::Map(Box::new(map));
                }
            }
            SamEdges::Map(map) => {
                map.insert(tok, to);
            }
        }
    }

    fn len(&self) -> usize {
        match self {
            SamEdges::Empty => 0,
            SamEdges::One(_, _) => 1,
            SamEdges::Small(entries) => entries.len(),
            SamEdges::Map(map) => map.len(),
        }
    }
}

#[derive(Clone, Debug)]
struct SamState {
    edges: SamEdges,
    len: u32,
    link: u32,
    first_end: u32,
    last_end: u32,
    prev_end: u32,
    own_end: u32,
    occ_count: u32,
}

impl SamState {
    fn root() -> SamState {
        SamState {
            edges: SamEdges::Empty,
            len: 0,
            link: SAM_NONE,
            first_end: SAM_NONE,
            last_end: SAM_NONE,
            prev_end: SAM_NONE,
            own_end: SAM_NONE,
            occ_count: 0,
        }
    }

    fn record_end(&mut self, pos: u32) {
        if pos == SAM_NONE {
            return;
        }
        if self.first_end == SAM_NONE || pos < self.first_end {
            self.first_end = pos;
        }
        if self.last_end == SAM_NONE {
            self.last_end = pos;
        } else if pos > self.last_end {
            self.prev_end = self.last_end;
            self.last_end = pos;
        } else if pos < self.last_end && (self.prev_end == SAM_NONE || pos > self.prev_end) {
            self.prev_end = pos;
        }
    }

    fn select_continuation_end(&self, tokens_len: usize) -> Option<usize> {
        if self.last_end != SAM_NONE && (self.last_end as usize).saturating_add(1) < tokens_len {
            return Some(self.last_end as usize);
        }
        if self.prev_end != SAM_NONE && (self.prev_end as usize).saturating_add(1) < tokens_len {
            return Some(self.prev_end as usize);
        }
        None
    }
}

/// Proposal returned by [`SuffixAutomaton::draft_with_meta`] and
/// [`SuffixAutomaton::draft_after_with_meta`].
#[derive(Clone, Debug, PartialEq)]
pub struct SuffixDraft {
    /// Proposed continuation tokens (empty when no suffix meets `min_match`).
    pub tokens: Vec<u32>,
    /// Length of the longest matched context suffix that had a continuation.
    pub match_len: usize,
    /// Zero-based ending token index inside the automaton's current window for
    /// the selected (most recent) occurrence.
    pub end_pos: Option<usize>,
    /// Total occurrences of the matched suffix in the current window (including
    /// the live tail occurrence when present).
    pub occ_count: usize,
    /// Number of distinct continuation tokens observed after the matched suffix
    /// in the current window.
    pub branch_count: usize,
    /// Heuristic confidence in `[0.0, 1.0]` increasing with `match_len` and
    /// repetition count and decreasing with continuation branching.
    pub confidence: f32,
}

impl SuffixDraft {
    fn empty() -> SuffixDraft {
        SuffixDraft {
            tokens: Vec::new(),
            match_len: 0,
            end_pos: None,
            occ_count: 0,
            branch_count: 0,
            confidence: 0.0,
        }
    }
}

/// CPU-resident incremental suffix automaton (SAM-Decoding / SuffixDecoding).
///
/// Indexes a bounded window of `u32` token IDs with zero extra weights or VRAM.
/// [`Self::push`] and [`Self::extend`] run in `O(1)` amortized time;
/// [`Self::draft`] finds the longest matching context suffix and its most recent
/// earlier continuation in `O(min(history.len(), max_query))` instead of scanning
/// the full token history.
///
/// Memory is strictly bounded by `max_states`: when appending a token would
/// exceed the cap, the automaton rebuilds from the most recent quarter of its
/// state budget so RSS stays flat across long sessions with `O(1)` amortized
/// rebuild cost.
#[derive(Clone, Debug)]
pub struct SuffixAutomaton {
    tokens: Vec<u32>,
    states: Vec<SamState>,
    last: u32,
    max_states: usize,
    min_match: usize,
    max_query: usize,
}

impl Default for SuffixAutomaton {
    fn default() -> Self {
        SuffixAutomaton::new()
    }
}

impl SuffixAutomaton {
    /// Construct an empty automaton with default bounds and `min_match = 2`.
    pub fn new() -> SuffixAutomaton {
        SuffixAutomaton {
            tokens: Vec::new(),
            states: vec![SamState::root()],
            last: 0,
            max_states: DEFAULT_SAM_MAX_STATES,
            min_match: DEFAULT_SAM_MIN_MATCH,
            max_query: DEFAULT_SAM_MAX_QUERY,
        }
    }

    /// Cap the automaton's state count (`0` disables indexing and drafting;
    /// non-zero caps below `4` clamp to `4` so a 2-token suffix can fit).
    pub fn with_max_states(mut self, max_states: usize) -> SuffixAutomaton {
        self.max_states = if max_states == 0 {
            0
        } else {
            max_states.clamp(4, SAM_MAX_ALLOWED_STATES)
        };
        if self.max_states == 0 {
            self.tokens.clear();
            self.states.clear();
            self.last = 0;
        } else {
            if self.states.is_empty() {
                self.states.push(SamState::root());
                self.last = 0;
            }
            if self.states.len() > self.max_states {
                self.compact_for_incoming(0, true);
            }
        }
        self
    }

    /// Minimum matched suffix length required before proposing tokens
    /// (clamped to at least `1`).
    pub fn with_min_match(mut self, min_match: usize) -> SuffixAutomaton {
        self.min_match = min_match.max(1);
        self
    }

    /// Cap the number of trailing history tokens examined per draft query
    /// (`0` disables the cap).
    pub fn with_max_query(mut self, max_query: usize) -> SuffixAutomaton {
        self.max_query = max_query;
        self
    }

    /// Whether indexing and drafting are enabled.
    pub fn is_enabled(&self) -> bool {
        self.max_states > 0
    }

    /// Number of tokens currently retained in the automaton window.
    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    /// Whether no tokens are currently indexed.
    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }

    /// Current number of automaton states (always `<= self.max_states()`).
    pub fn state_count(&self) -> usize {
        self.states.len()
    }

    /// Configured state cap.
    pub fn max_states(&self) -> usize {
        self.max_states
    }

    /// Drop all indexed tokens and reset to the root state (preserving caps).
    pub fn reset(&mut self) {
        self.tokens.clear();
        self.states.clear();
        self.last = 0;
        if self.max_states > 0 {
            self.states.push(SamState::root());
        }
    }

    /// Append one token incrementally in `O(1)` worst-case amortized time.
    ///
    /// Ancestor recency/occurrence updates walk at most
    /// `SAM_MAX_ONLINE_LINK_WALK` (64) suffix links so adversarial periodic or
    /// unary runs stay bounded; call [`Self::extend`] on larger batches for an
    /// exact linear topological stats pass.
    pub fn push(&mut self, tok: u32) {
        if self.max_states == 0 {
            return;
        }
        if self.states.len().saturating_add(2) > self.max_states {
            self.compact_for_incoming(1, true);
        }
        self.push_raw(tok, true);
    }

    /// Append a slice of tokens incrementally. For larger slices, inserts all
    /// tokens in one pass and runs a single linear topological stats pass so
    /// `occ_count`, `first_end`, `last_end`, and `prev_end` are exact.
    pub fn extend(&mut self, toks: &[u32]) {
        if self.max_states == 0 || toks.is_empty() {
            return;
        }
        let max_retained = self.max_retained_tokens();
        let batch_stats = toks.len() >= 16 && toks.len().saturating_mul(16) >= self.states.len();
        if !batch_stats {
            for &tok in toks {
                self.push(tok);
            }
            return;
        }
        if toks.len() > max_retained {
            self.reset();
            let start = toks.len() - max_retained;
            for &tok in &toks[start..] {
                self.push_raw(tok, false);
            }
            self.recompute_stats();
            return;
        }
        for &tok in toks {
            if self.states.len().saturating_add(2) > self.max_states {
                self.compact_for_incoming(1, false);
            }
            self.push_raw(tok, false);
        }
        self.recompute_stats();
    }

    /// Propose up to `max_depth` continuation tokens following the most recent
    /// earlier occurrence of the longest matching suffix of `history`.
    pub fn draft(&self, history: &[u32], max_depth: usize) -> Vec<u32> {
        self.draft_with_meta(history, max_depth).tokens
    }

    /// Same as [`Self::draft`], returning match length, occurrence count,
    /// branching factor, and confidence metadata.
    pub fn draft_with_meta(&self, history: &[u32], max_depth: usize) -> SuffixDraft {
        if self.max_states == 0 || max_depth == 0 || self.tokens.len() < 2 || history.is_empty() {
            return SuffixDraft::empty();
        }
        let query = if self.max_query == 0 || history.len() <= self.max_query {
            history
        } else {
            &history[history.len() - self.max_query..]
        };
        let mut s = 0u32;
        let mut matched = 0usize;
        for &tok in query {
            self.advance(&mut s, &mut matched, tok);
        }
        self.finish_draft(s, matched, max_depth)
    }

    /// Like [`Self::draft_with_meta`], matching `hist ++ [next]` without
    /// materializing the concatenated slice.
    pub fn draft_after_with_meta(
        &self,
        hist: &[u32],
        next: u32,
        max_depth: usize,
    ) -> SuffixDraft {
        if self.max_states == 0 || max_depth == 0 || self.tokens.len() < 2 {
            return SuffixDraft::empty();
        }
        let hist_query = if self.max_query == 0 {
            hist
        } else {
            let take = self.max_query.saturating_sub(1);
            let start = hist.len().saturating_sub(take);
            &hist[start..]
        };
        let mut s = 0u32;
        let mut matched = 0usize;
        if self.max_query != 1 {
            for &tok in hist_query {
                self.advance(&mut s, &mut matched, tok);
            }
        }
        self.advance(&mut s, &mut matched, next);
        self.finish_draft(s, matched, max_depth)
    }

    fn max_retained_tokens(&self) -> usize {
        self.max_states.saturating_sub(2) / 2
    }

    fn compact_for_incoming(&mut self, incoming: usize, recompute: bool) {
        let max_retained = self.max_retained_tokens();
        let target = (self.max_states / 4)
            .max(1)
            .min(max_retained)
            .saturating_sub(incoming.saturating_sub(1));
        let keep = target.min(self.tokens.len());
        let start = self.tokens.len().saturating_sub(keep);
        let tail = self.tokens[start..].to_vec();
        self.reset();
        for tok in tail {
            self.push_raw(tok, false);
        }
        if recompute {
            self.recompute_stats();
        }
    }

    fn push_raw(&mut self, tok: u32, update_links: bool) {
        let Some(pos) = sam_u32(self.tokens.len()) else {
            return;
        };
        let Some(cur) = sam_u32(self.states.len()) else {
            return;
        };
        self.tokens.push(tok);
        let last_len = self.states[self.last as usize].len;
        self.states.push(SamState {
            edges: SamEdges::Empty,
            len: last_len.saturating_add(1),
            link: 0,
            first_end: pos,
            last_end: pos,
            prev_end: SAM_NONE,
            own_end: pos,
            occ_count: 1,
        });

        let mut p = self.last;
        while p != SAM_NONE && self.states[p as usize].edges.get(tok).is_none() {
            self.states[p as usize].edges.insert(tok, cur);
            // Every state on `last`'s suffix-link chain ended at `pos - 1`;
            // refreshing `last_end`/`prev_end` here is idempotent and O(1)
            // amortized because the edge-insertion loop itself is O(1) amortized.
            if update_links && pos > 0 && p != 0 {
                self.states[p as usize].record_end(pos - 1);
            }
            p = self.states[p as usize].link;
        }

        if p == SAM_NONE {
            self.states[cur as usize].link = 0;
        } else if let Some(q) = self.states[p as usize].edges.get(tok) {
            let p_len = self.states[p as usize].len;
            if p_len.saturating_add(1) == self.states[q as usize].len {
                self.states[cur as usize].link = q;
            } else if let Some(clone) = sam_u32(self.states.len()) {
                let q_edges = self.states[q as usize].edges.clone();
                let q_link = self.states[q as usize].link;
                let q_first = self.states[q as usize].first_end;
                let q_last = self.states[q as usize].last_end;
                let q_prev = self.states[q as usize].prev_end;
                let q_occ = self.states[q as usize].occ_count;
                self.states.push(SamState {
                    edges: q_edges,
                    len: p_len.saturating_add(1),
                    link: q_link,
                    first_end: q_first,
                    last_end: q_last,
                    prev_end: q_prev,
                    own_end: SAM_NONE,
                    occ_count: q_occ,
                });
                while p != SAM_NONE && self.states[p as usize].edges.get(tok) == Some(q) {
                    self.states[p as usize].edges.insert(tok, clone);
                    p = self.states[p as usize].link;
                }
                self.states[q as usize].link = clone;
                self.states[cur as usize].link = clone;
            }
        }
        self.last = cur;

        if update_links {
            let mut u = self.states[cur as usize].link;
            let mut steps = 0usize;
            while u != 0 && u != SAM_NONE && steps < SAM_MAX_ONLINE_LINK_WALK {
                self.states[u as usize].record_end(pos);
                self.states[u as usize].occ_count =
                    self.states[u as usize].occ_count.saturating_add(1);
                u = self.states[u as usize].link;
                steps += 1;
            }
        }
    }

    fn recompute_stats(&mut self) {
        let n = self.states.len();
        if n <= 1 {
            return;
        }
        let mut max_len = 0usize;
        for st in &mut self.states {
            st.first_end = st.own_end;
            st.last_end = st.own_end;
            st.prev_end = SAM_NONE;
            st.occ_count = if st.own_end != SAM_NONE { 1 } else { 0 };
            let l = st.len as usize;
            if l > max_len {
                max_len = l;
            }
        }
        if max_len == 0 {
            return;
        }
        let mut counts = vec![0usize; max_len + 1];
        for st in &self.states[1..] {
            counts[st.len as usize] += 1;
        }
        for i in 1..=max_len {
            counts[i] += counts[i - 1];
        }
        let mut order = vec![0u32; n - 1];
        for (idx, st) in self.states.iter().enumerate().skip(1) {
            let slot = counts[st.len as usize] - 1;
            counts[st.len as usize] = slot;
            if let Some(state_id) = sam_u32(idx) {
                order[slot] = state_id;
            }
        }
        for &v in order.iter().rev() {
            let v_idx = v as usize;
            let p = self.states[v_idx].link;
            if p == SAM_NONE || p == 0 {
                continue;
            }
            let p_idx = p as usize;
            let v_occ = self.states[v_idx].occ_count;
            let v_first = self.states[v_idx].first_end;
            let v_last = self.states[v_idx].last_end;
            let v_prev = self.states[v_idx].prev_end;
            self.states[p_idx].occ_count = self.states[p_idx].occ_count.saturating_add(v_occ);
            if v_first != SAM_NONE
                && (self.states[p_idx].first_end == SAM_NONE
                    || v_first < self.states[p_idx].first_end)
            {
                self.states[p_idx].first_end = v_first;
            }
            self.states[p_idx].record_end(v_last);
            self.states[p_idx].record_end(v_prev);
        }
    }

    fn advance(&self, s: &mut u32, matched: &mut usize, tok: u32) {
        while *s != 0 && self.states[*s as usize].edges.get(tok).is_none() {
            *s = self.states[*s as usize].link;
            *matched = self.states[*s as usize].len as usize;
        }
        if let Some(next) = self.states[*s as usize].edges.get(tok) {
            *s = next;
            *matched += 1;
        }
    }

    fn finish_draft(&self, mut s: u32, mut matched: usize, max_depth: usize) -> SuffixDraft {
        let tokens_len = self.tokens.len();
        while s != 0 {
            let st = &self.states[s as usize];
            matched = matched.min(st.len as usize);
            if matched < self.min_match {
                break;
            }
            if let Some(end_pos) = st.select_continuation_end(tokens_len) {
                let start = end_pos + 1;
                let avail = tokens_len - start;
                let take = max_depth.min(avail);
                let occ_count = (st.occ_count as usize).max(1);
                let branch_count = st.edges.len().max(1);
                let cont_occ = if st.last_end != SAM_NONE
                    && (st.last_end as usize).saturating_add(1) == tokens_len
                {
                    occ_count.saturating_sub(1).max(1)
                } else {
                    occ_count
                };
                let length_factor = (matched as f32) / (matched as f32 + 2.0);
                let branch_factor = 1.0 / (branch_count as f32);
                let occ_factor = 0.75 + 0.25 * ((cont_occ.min(4) as f32) / 4.0);
                let confidence = (length_factor * branch_factor * occ_factor).clamp(0.0, 1.0);
                return SuffixDraft {
                    tokens: self.tokens[start..start + take].to_vec(),
                    match_len: matched,
                    end_pos: Some(end_pos),
                    occ_count,
                    branch_count,
                    confidence,
                };
            }
            s = st.link;
            if s == SAM_NONE {
                break;
            }
        }
        SuffixDraft::empty()
    }
}

/// Output of [`DraftCostGuard::evaluate`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DraftCostDecision {
    /// Recommended draft depth in `0..=draft_len` (`0` disables speculation).
    pub recommended_depth: usize,
    /// Expected number of accepted draft tokens at `recommended_depth`.
    pub expected_accepted: f32,
    /// Normalized expected throughput ratio vs `d = 0` (`>= 1.0`).
    pub expected_speedup: f32,
    /// Normalized step cost at `d = 0` (1 base token).
    pub base_step_cost: f32,
    /// Normalized step cost at `recommended_depth`.
    pub chosen_step_cost: f32,
}

/// Pure analytical SP-MoE style speculative draft-depth cost guard (zero I/O).
///
/// Compares geometric expected accepted tokens
/// `T(d) = sum_{j=0..=d} accept_rate^j` against normalized step cost
/// `C(d) = (1 + d * row_compute_ratio) + (1 - cache_hit_rate) * cold_miss_penalty_ratio * (1 + d * expert_union_growth)`,
/// returning `0` whenever cold SSD expert-union miss amplification outweighs
/// the expected token gain.
#[derive(Clone, Copy, Debug)]
pub struct DraftCostGuard {
    cold_miss_penalty_ratio: f32,
    row_compute_ratio: f32,
    expert_union_growth: f32,
    min_speedup: f32,
}

impl Default for DraftCostGuard {
    fn default() -> Self {
        DraftCostGuard::new(DEFAULT_COLD_MISS_PENALTY_RATIO)
    }
}

impl DraftCostGuard {
    /// Construct a cost guard with the given conservative cold-miss penalty ratio.
    pub fn new(cold_miss_penalty_ratio: f32) -> DraftCostGuard {
        DraftCostGuard {
            cold_miss_penalty_ratio,
            row_compute_ratio: DEFAULT_ROW_COMPUTE_RATIO,
            expert_union_growth: DEFAULT_EXPERT_UNION_GROWTH,
            min_speedup: 1.0,
        }
    }

    /// Marginal hot-path compute cost per extra parallel verify row (relative to 1 row).
    pub fn with_row_compute_ratio(mut self, ratio: f32) -> DraftCostGuard {
        self.row_compute_ratio = ratio;
        self
    }

    /// Per-row cold expert-union growth factor (`1.0` = full linear union across rows).
    pub fn with_expert_union_growth(mut self, alpha: f32) -> DraftCostGuard {
        self.expert_union_growth = alpha;
        self
    }

    /// Minimum throughput speedup ratio required to enable `d > 0` (clamped `>= 1.0`).
    pub fn with_min_speedup(mut self, min_speedup: f32) -> DraftCostGuard {
        self.min_speedup = min_speedup;
        self
    }

    /// Configured cold-miss penalty ratio.
    pub fn cold_miss_penalty_ratio(&self) -> f32 {
        self.cold_miss_penalty_ratio
    }

    /// Return the recommended draft depth in `0..=draft_len` using this guard's
    /// configured penalty ratio.
    pub fn recommend_depth(
        &self,
        accept_rate: f32,
        cache_hit_rate: f32,
        draft_len: usize,
    ) -> usize {
        self.evaluate(accept_rate, cache_hit_rate, draft_len)
            .recommended_depth
    }

    /// Return the recommended draft depth using an explicit `cold_miss_penalty_ratio`.
    pub fn recommend_depth_with_penalty(
        &self,
        accept_rate: f32,
        cache_hit_rate: f32,
        draft_len: usize,
        cold_miss_penalty_ratio: f32,
    ) -> usize {
        DraftCostGuard {
            cold_miss_penalty_ratio,
            row_compute_ratio: self.row_compute_ratio,
            expert_union_growth: self.expert_union_growth,
            min_speedup: self.min_speedup,
        }
        .recommend_depth(accept_rate, cache_hit_rate, draft_len)
    }

    /// Convenience helper using default conservative row-compute and union-growth ratios.
    pub fn recommend_depth_for(
        accept_rate: f32,
        cache_hit_rate: f32,
        draft_len: usize,
        cold_miss_penalty_ratio: f32,
    ) -> usize {
        DraftCostGuard::new(cold_miss_penalty_ratio).recommend_depth(
            accept_rate,
            cache_hit_rate,
            draft_len,
        )
    }

    /// Evaluate all candidate depths `0..=draft_len` and return the optimal decision.
    pub fn evaluate(
        &self,
        accept_rate: f32,
        cache_hit_rate: f32,
        draft_len: usize,
    ) -> DraftCostDecision {
        let h = if cache_hit_rate.is_nan() {
            0.0
        } else {
            cache_hit_rate.clamp(0.0, 1.0)
        };
        let penalty_invalid = self.cold_miss_penalty_ratio.is_nan()
            || !self.cold_miss_penalty_ratio.is_finite();
        let penalty = if penalty_invalid {
            0.0
        } else {
            self.cold_miss_penalty_ratio.max(0.0)
        };
        let miss_frac = 1.0 - h;
        let base_step_cost = 1.0 + miss_frac * penalty;
        let safe_base = DraftCostDecision {
            recommended_depth: 0,
            expected_accepted: 0.0,
            expected_speedup: 1.0,
            base_step_cost,
            chosen_step_cost: base_step_cost,
        };
        if draft_len == 0
            || accept_rate.is_nan()
            || !self.row_compute_ratio.is_finite()
            || !self.expert_union_growth.is_finite()
            || !self.min_speedup.is_finite()
            || (penalty_invalid && miss_frac > 0.0)
        {
            return safe_base;
        }
        let a = accept_rate.clamp(0.0, 1.0);
        if a <= 0.0 {
            return safe_base;
        }
        let row_cost = self.row_compute_ratio.max(0.0);
        let union_alpha = self.expert_union_growth.max(0.0);
        let min_speedup = self.min_speedup.max(1.0);

        let mut best = safe_base;
        let mut expected_tokens = 1.0f32;
        let mut pow_a = 1.0f32;
        for d in 1..=draft_len {
            pow_a *= a;
            expected_tokens += pow_a;
            let df = d as f32;
            let step_cost = (1.0 + df * row_cost) + miss_frac * penalty * (1.0 + df * union_alpha);
            if step_cost <= 0.0 || !step_cost.is_finite() {
                break;
            }
            let numerator = expected_tokens * base_step_cost;
            if !numerator.is_finite() {
                break;
            }
            let speedup = numerator / step_cost;
            if speedup >= min_speedup && speedup > best.expected_speedup {
                best = DraftCostDecision {
                    recommended_depth: d,
                    expected_accepted: expected_tokens - 1.0,
                    expected_speedup: speedup,
                    base_step_cost,
                    chosen_step_cost: step_cost,
                };
            }
        }
        best
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn proposes_the_continuation_of_a_repeated_suffix() {
        // "1 2 3 4 5" earlier; the sequence now ends "… 3 4", so 5 follows.
        let d = NgramDrafter::new(3);
        let hist = [1i32, 2, 3, 4, 5, 9, 9, 1, 2, 3];
        assert_eq!(d.draft(&hist, 4, 2), vec![5, 9]);
    }

    #[test]
    fn the_pending_token_is_part_of_the_pattern() {
        // Without `next` in the suffix this matches on "…2" and predicts 3.
        // With it the suffix is "2 3" and the prediction is 4 — the point of
        // taking the pending token rather than drafting from `hist` alone.
        let d = NgramDrafter::new(3);
        let hist = [1i32, 2, 3, 4, 5, 8, 1, 2];
        assert_eq!(d.draft(&hist, 3, 1), vec![4]);
    }

    #[test]
    fn prefers_the_most_recent_occurrence() {
        // "7 7" is followed by 1 the first time and by 2 the second. Locality
        // says the recent continuation is the live one.
        let d = NgramDrafter::new(2);
        let hist = [7i32, 7, 1, 5, 5, 7, 7, 2, 6, 7];
        assert_eq!(d.draft(&hist, 7, 1), vec![2]);
    }

    #[test]
    fn prefers_a_longer_match_over_a_shorter_more_recent_one() {
        // A 2-gram "5 6" matches later in the history than the 3-gram
        // "4 5 6" does. The longer match is stronger evidence and must win,
        // or the length loop is pointless.
        let d = NgramDrafter::new(3);
        let hist = [4i32, 5, 6, 111, 0, 0, 5, 6, 222, 0, 4, 5];
        assert_eq!(d.draft(&hist, 6, 1), vec![111]);
        // With 3-grams disabled the same history gives the shorter match.
        assert_eq!(NgramDrafter::new(2).draft(&hist, 6, 1), vec![222]);
    }

    #[test]
    fn no_match_drafts_nothing() {
        let d = NgramDrafter::new(3);
        assert!(d.draft(&[1i32, 2, 3], 9, 4).is_empty());
    }

    #[test]
    fn never_reads_past_the_end_of_history() {
        // The most recent possible match ends one token short of the sequence,
        // so only one token follows it however deep the request. Asking for
        // four must yield one, not four — and must not read out of bounds.
        let d = NgramDrafter::new(2);
        assert_eq!(d.draft(&[7i32, 5, 5], 5, 4), vec![5]);
        // An earlier match has more room, and the drafter takes all of it —
        // "1 2" was followed by "7 1 2", so three tokens is the honest answer.
        assert_eq!(d.draft(&[1i32, 2, 7, 1], 2, 4), vec![7, 1, 2]);
    }

    #[test]
    fn degenerate_inputs_are_empty_not_panics() {
        let d = NgramDrafter::new(3);
        assert!(d.draft(&[], 1, 4).is_empty(), "no history");
        assert!(d.draft(&[1i32, 1, 1], 1, 0).is_empty(), "zero depth");
        assert!(!NgramDrafter::new(1).is_enabled(), "below the floor is off");
        assert!(
            d.draft(&[1i32], 1, 2).is_empty(),
            "one token cannot form a 2-gram match"
        );
    }

    #[test]
    fn a_period_one_repeat_matches_but_does_not_extrapolate() {
        // "a a a a" — the suffix "a a" occurs one position back, and the
        // window arithmetic has to allow a match ending exactly where the
        // suffix begins. It yields one token, not two: this drafter only ever
        // *replays* what the history holds, it never invents a continuation.
        // A run of identical tokens therefore drafts one per tick rather than
        // filling the depth, which is the conservative behaviour — on the
        // streaming track an invented token that misses costs a verify row's
        // worth of expert reads.
        let d = NgramDrafter::new(2);
        assert_eq!(d.draft(&[5i32, 5, 5], 5, 4), vec![5]);
    }

    #[test]
    fn max_window_bounds_scan_distance() {
        let mut hist = vec![10i32, 20, 99];
        hist.extend(std::iter::repeat_n(0, 100));
        hist.push(10);
        assert!(NgramDrafter::new(2).with_max_window(16).draft(&hist, 20, 1).is_empty());
        assert_eq!(
            NgramDrafter::new(2).with_max_window(0).draft(&hist, 20, 1),
            vec![99]
        );
    }

    /// Brute-force longest-suffix, most-recent-earlier-occurrence oracle.
    fn suffix_oracle(
        corpus: &[u32],
        history: &[u32],
        min_match: usize,
        max_depth: usize,
    ) -> (Vec<u32>, usize, Option<usize>) {
        if max_depth == 0 || corpus.len() < 2 || history.is_empty() {
            return (Vec::new(), 0, None);
        }
        let max_len = history.len().min(corpus.len() - 1);
        if max_len < min_match {
            return (Vec::new(), 0, None);
        }
        for len in (min_match..=max_len).rev() {
            let suffix = &history[history.len() - len..];
            // Search from the latest end index that still has a continuation.
            let mut end = corpus.len() - 2;
            loop {
                if end + 1 >= len && &corpus[end + 1 - len..=end] == suffix {
                    let start = end + 1;
                    let take = max_depth.min(corpus.len() - start);
                    return (corpus[start..start + take].to_vec(), len, Some(end));
                }
                if end == 0 {
                    break;
                }
                end -= 1;
            }
        }
        (Vec::new(), 0, None)
    }

    fn lcg_next(state: &mut u64) -> u64 {
        *state = state
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        *state
    }

    fn check_matches_oracle(name: &str, corpus: &[u32], queries: &[Vec<u32>], max_depth: usize) {
        let mut sam_ext = SuffixAutomaton::new().with_max_query(0);
        sam_ext.extend(corpus);
        let mut sam_push = SuffixAutomaton::new().with_max_query(0);
        for &tok in corpus {
            sam_push.push(tok);
        }
        for (qi, q) in queries.iter().enumerate() {
            let (exp_toks, exp_len, exp_end) = suffix_oracle(corpus, q, DEFAULT_SAM_MIN_MATCH, max_depth);
            let got_ext = sam_ext.draft_with_meta(q, max_depth);
            assert_eq!(
                (got_ext.tokens.as_slice(), got_ext.match_len, got_ext.end_pos),
                (exp_toks.as_slice(), exp_len, exp_end),
                "{name} extend mismatch on query {qi}"
            );
            let got_push = sam_push.draft_with_meta(q, max_depth);
            assert_eq!(
                (got_push.tokens.as_slice(), got_push.match_len, got_push.end_pos),
                (exp_toks.as_slice(), exp_len, exp_end),
                "{name} push mismatch on query {qi}"
            );
            assert_eq!(sam_ext.draft(q, max_depth), exp_toks, "{name} draft() mismatch");
        }
    }

    #[test]
    fn suffix_automaton_matches_oracle_on_code_sql_json_and_random_corpora() {
        // Code-like repetitive token stream (fn blocks, guards, returns).
        let fn_a: [u32; 14] = [10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23];
        let fn_b: [u32; 14] = [10, 11, 12, 13, 24, 15, 16, 17, 18, 25, 20, 21, 26, 23];
        let mut code = Vec::new();
        for _ in 0..8 {
            code.extend_from_slice(&fn_a);
            code.extend_from_slice(&fn_b);
        }
        let code_queries = vec![
            fn_a[..4].to_vec(),
            fn_b[..5].to_vec(),
            vec![15, 16, 17, 18],
            vec![99, 100, 11, 12, 13],
            code[code.len() - 10..].to_vec(),
        ];
        check_matches_oracle("code", &code, &code_queries, 6);

        // SQL-like repeated query template with varying table/where ids.
        let mut sql = Vec::new();
        for tid in 100u32..116 {
            sql.extend_from_slice(&[1, 2, 3, 4, tid, 5, 6, 7, 8, tid + 50, 9]);
        }
        let sql_queries = vec![
            vec![1, 2, 3, 4],
            vec![5, 6, 7, 8],
            vec![1, 2, 3, 4, 105],
            vec![7, 8, 165],
            vec![9, 1, 2],
        ];
        check_matches_oracle("sql", &sql, &sql_queries, 8);

        // JSON-like key/value repetitions with structural punctuation.
        let mut json = Vec::new();
        for i in 0u32..12 {
            json.extend_from_slice(&[
                30, 31, 32, 33, 34, 35, 200 + i, 36, 37, 38, 34, 39, 300 + (i % 3), 40,
            ]);
        }
        let json_queries = vec![
            vec![30, 31, 32, 33, 34],
            vec![36, 37, 38, 34],
            vec![34, 39, 301],
            vec![30, 31],
            json[json.len() - 6..].to_vec(),
        ];
        check_matches_oracle("json", &json, &json_queries, 5);

        // Deterministic LCG random corpus (small alphabet to force rich branching > 16 edges).
        let mut rng = 0x5EED_CAFE_1234_5678u64;
        let mut rand_small = Vec::with_capacity(400);
        for _ in 0..400 {
            rand_small.push((lcg_next(&mut rng) % 24) as u32);
        }
        let mut rand_queries = Vec::new();
        for i in 0..40 {
            let start = (lcg_next(&mut rng) as usize) % (rand_small.len() - 8);
            let len = 2 + (i % 7);
            rand_queries.push(rand_small[start..start + len].to_vec());
        }
        rand_queries.push(vec![999, 998, 997]);
        rand_queries.push(rand_small[rand_small.len() - 5..].to_vec());
        check_matches_oracle("random-small", &rand_small, &rand_queries, 6);

        // Injected long match in larger alphabet corpus.
        let mut rand_big = Vec::with_capacity(500);
        for _ in 0..500 {
            rand_big.push((lcg_next(&mut rng) % 5000) as u32);
        }
        let needle = [4242u32, 4243, 4244, 4245, 4246, 4247, 4248];
        rand_big.splice(50..50, needle.iter().copied());
        rand_big.splice(350..350, needle.iter().copied());
        let big_queries = vec![
            vec![4242, 4243, 4244, 4245],
            vec![9999, 4243, 4244, 4245, 4246],
            rand_big[rand_big.len() - 4..].to_vec(),
        ];
        check_matches_oracle("random-big", &rand_big, &big_queries, 4);
    }

    #[test]
    fn suffix_automaton_prefers_recent_occurrence_and_longer_match() {
        let mut sam = SuffixAutomaton::new();
        // "7 7" appears before 1, then later before 2, then at the tail.
        let corpus = [7u32, 7, 1, 5, 5, 7, 7, 2, 6, 7, 7];
        sam.extend(&corpus);
        let d = sam.draft_with_meta(&[7, 7], 2);
        assert_eq!(d.tokens, vec![2, 6]);
        assert_eq!(d.match_len, 2);
        assert_eq!(d.end_pos, Some(6));
        assert_eq!(d.occ_count, 3);
        assert_eq!(d.branch_count, 2);

        // Longer 3-gram "4 5 6" beats shorter, more recent 2-gram "5 6".
        let mut sam_len = SuffixAutomaton::new();
        sam_len.extend(&[4u32, 5, 6, 111, 0, 0, 5, 6, 222, 0, 4, 5, 6]);
        let dl = sam_len.draft_with_meta(&[0, 4, 5, 6], 1);
        assert_eq!(dl.tokens, vec![111]);
        assert_eq!(dl.match_len, 3);
        assert_eq!(dl.end_pos, Some(2));
        assert_eq!(dl.branch_count, 1);

        // Incremental push also preserves recency across a long unary run (> 64 tokens).
        let mut sam_run = SuffixAutomaton::new();
        for _ in 0..200 {
            sam_run.push(9);
        }
        sam_run.push(42);
        let dr = sam_run.draft_with_meta(&[9, 9], 3);
        assert_eq!(dr.tokens, vec![42]);
        assert_eq!(dr.match_len, 2);
        assert_eq!(dr.end_pos, Some(199));
    }

    #[test]
    fn suffix_automaton_tracks_confidence_and_branching() {
        let mut sam = SuffixAutomaton::new();
        // Unique continuation for [10, 20, 30, 40] -> 50 repeated 4 times;
        // ambiguous continuation for [10, 20] -> {30, 60, 70, 80}.
        let mut corpus = Vec::new();
        for _ in 0..4 {
            corpus.extend_from_slice(&[10u32, 20, 30, 40, 50, 99]);
        }
        corpus.extend_from_slice(&[10, 20, 60, 10, 20, 70, 10, 20, 80]);
        sam.extend(&corpus);

        let high = sam.draft_with_meta(&[10, 20, 30, 40], 2);
        let low = sam.draft_with_meta(&[10, 20], 2);
        assert_eq!(high.tokens, vec![50, 99]);
        assert_eq!(high.branch_count, 1);
        assert_eq!(high.occ_count, 4);
        assert_eq!(low.branch_count, 4);
        assert!(high.confidence > low.confidence);
        assert!((0.0..=1.0).contains(&high.confidence));
        assert!((0.0..=1.0).contains(&low.confidence));
    }

    #[test]
    fn suffix_automaton_bounded_state_cap_and_reset() {
        for cap in [4usize, 6, 16, 64] {
            let mut sam = SuffixAutomaton::new().with_max_states(cap);
            assert_eq!(sam.max_states(), cap);
            let mut rng = 0x1234_5678_9ABC_DEF0u64;
            for _ in 0..500 {
                let tok = (lcg_next(&mut rng) % 12) as u32;
                sam.push(tok);
                assert!(
                    sam.state_count() <= cap,
                    "state_count {} exceeded cap {cap}",
                    sam.state_count()
                );
            }
            // Inject a repeat right at the end when cap allows a 2-token suffix + continuation.
            if cap >= 16 {
                sam.extend(&[70, 71, 72, 70, 71]);
                assert!(sam.state_count() <= cap);
                assert_eq!(sam.draft(&[70, 71], 1), vec![72]);
            }
            // Oversized extend batch must still obey the cap and keep the recent tail.
            let big: Vec<u32> = (0..300u32).map(|i| i % 9).collect();
            sam.extend(&big);
            assert!(sam.state_count() <= cap);

            sam.reset();
            assert!(sam.is_empty());
            assert_eq!(sam.len(), 0);
            assert_eq!(sam.state_count(), 1);
            assert!(sam.draft(&[70, 71], 2).is_empty());
        }

        // Shrinking an already-populated automaton enforces the new cap immediately.
        let mut sam_shrink = SuffixAutomaton::new().with_max_states(128);
        let seq: Vec<u32> = (0..60u32).map(|i| i % 7).collect();
        sam_shrink.extend(&seq);
        let sam_shrunk = sam_shrink.with_max_states(20);
        assert!(sam_shrunk.state_count() <= 20);

        // Cap 0 disables indexing and drafting cleanly.
        let mut sam_off = SuffixAutomaton::new().with_max_states(0);
        assert!(!sam_off.is_enabled());
        sam_off.extend(&[1, 2, 3, 1, 2]);
        assert_eq!(sam_off.state_count(), 0);
        assert!(sam_off.is_empty());
        assert!(sam_off.draft(&[1, 2], 2).is_empty());
    }

    #[test]
    fn suffix_automaton_edge_cases_and_draft_after() {
        let mut sam = SuffixAutomaton::new();
        assert!(sam.is_empty());
        assert!(sam.draft(&[], 4).is_empty(), "empty automaton and history");
        assert!(sam.draft(&[1, 2], 4).is_empty(), "empty automaton");

        sam.push(42);
        assert_eq!(sam.len(), 1);
        assert!(sam.draft(&[42], 4).is_empty(), "single token cannot form 2-gram");
        assert!(sam.draft(&[42], 0).is_empty(), "zero depth");

        sam.extend(&[1, 2, 3, 4, 1, 2]);
        assert!(sam.draft(&[], 4).is_empty(), "empty history");
        assert!(sam.draft(&[1, 2], 0).is_empty(), "zero depth");
        assert!(sam.draft(&[2], 4).is_empty(), "default min_match is 2");

        // Opt-in min_match = 1 allows single-token matching.
        let sam_m1 = sam.clone().with_min_match(1);
        assert_eq!(sam_m1.draft(&[2], 2), vec![3, 4]);

        // draft_after_with_meta avoids concatenating hist ++ [next].
        let via_concat = sam.draft_with_meta(&[1, 2], 2);
        let via_after = sam.draft_after_with_meta(&[1], 2, 2);
        assert_eq!(via_after, via_concat);
        assert_eq!(via_after.tokens, vec![3, 4]);

        // Period-1 repeat replays one token rather than extrapolating.
        let mut sam_p1 = SuffixAutomaton::new();
        sam_p1.extend(&[5, 5, 5, 5]);
        assert_eq!(sam_p1.draft(&[5, 5, 5, 5], 4), vec![5]);

        // max_query bounds the suffix slice inspected.
        let mut sam_q = SuffixAutomaton::new().with_max_query(2);
        sam_q.extend(&[4, 5, 6, 111, 0, 5, 6, 222, 0, 4, 5, 6]);
        // Only [5, 6] is inspected, so the more recent 2-gram wins over 3-gram [4, 5, 6].
        assert_eq!(sam_q.draft(&[4, 5, 6], 1), vec![222]);
        assert_eq!(sam_q.draft_after_with_meta(&[4, 5], 6, 1).tokens, vec![222]);
    }

    #[test]
    fn draft_cost_guard_caps_under_cold_misses_and_allows_hot_repeats() {
        let guard = DraftCostGuard::default();

        // Low cache hit + conservative default penalty (4.0) returns 0 for moderate accept rates
        // so cold SSD expert-union amplification never degrades throughput.
        assert_eq!(guard.recommend_depth(0.5, 0.2, 4), 0);
        assert_eq!(guard.recommend_depth(0.7, 0.2, 4), 0);

        // Even high acceptance (0.9) is gated to 0 when cold-miss penalty is severe.
        assert_eq!(DraftCostGuard::recommend_depth_for(0.9, 0.2, 4, 12.0), 0);

        // Moderate hit rate + high acceptance caps depth rather than blindly using full draft_len.
        let capped = guard.recommend_depth(0.9, 0.5, 4);
        assert!(capped > 0 && capped < 4, "expected partial cap, got {capped}");

        // High cache hit rate + repetitive high-acceptance traffic allows full draft depth.
        assert_eq!(guard.recommend_depth(0.95, 0.95, 4), 4);
        assert_eq!(guard.recommend_depth(0.85, 0.95, 4), 4);

        // Exact literal repeats (accept_rate = 1.0) remain worthwhile even at moderate penalty.
        assert_eq!(guard.recommend_depth(1.0, 0.2, 4), 4);

        // Zero acceptance or zero draft_len always returns 0, even when fully cached.
        assert_eq!(guard.recommend_depth(0.0, 1.0, 4), 0);
        assert_eq!(guard.recommend_depth(0.95, 0.95, 0), 0);

        // NaN / infinite inputs degrade conservatively without panicking or emitting NaN.
        let nan_a = guard.evaluate(f32::NAN, 0.9, 4);
        assert_eq!(nan_a.recommended_depth, 0);
        assert!(nan_a.expected_speedup.is_finite());
        let nan_p = DraftCostGuard::new(f32::NAN).evaluate(0.95, 0.5, 4);
        assert_eq!(nan_p.recommended_depth, 0);
        let inf_p = DraftCostGuard::new(f32::INFINITY).evaluate(0.95, 0.5, 4);
        assert_eq!(inf_p.recommended_depth, 0);

        // Monotonicity checks over a grid.
        let accepts = [0.0f32, 0.2, 0.5, 0.75, 0.9, 1.0];
        let hits = [0.0f32, 0.25, 0.5, 0.75, 0.95, 1.0];
        let penalties = [0.0f32, 1.0, 4.0, 8.0, 16.0];
        for &p in &penalties {
            let g = DraftCostGuard::new(p);
            for &a in &accepts {
                let mut prev = 0usize;
                for &h in &hits {
                    let d = g.evaluate(a, h, 6);
                    assert!(d.recommended_depth >= prev, "depth dropped as hit_rate rose");
                    assert!(d.recommended_depth <= 6);
                    if d.recommended_depth == 0 {
                        assert_eq!(d.expected_accepted, 0.0);
                        assert_eq!(d.expected_speedup, 1.0);
                    } else {
                        assert!(d.expected_speedup >= 1.0);
                        assert!(d.expected_accepted > 0.0);
                    }
                    assert_eq!(
                        d.recommended_depth,
                        DraftCostGuard::recommend_depth_for(a, h, 6, p)
                    );
                    assert_eq!(
                        d.recommended_depth,
                        guard.recommend_depth_with_penalty(a, h, 6, p)
                    );
                    prev = d.recommended_depth;
                }
            }
        }
        for &h in &hits {
            for &a in &accepts {
                let mut prev = usize::MAX;
                for &p in &penalties {
                    let d = DraftCostGuard::recommend_depth_for(a, h, 6, p);
                    assert!(d <= prev, "depth rose as cold_miss_penalty_ratio rose");
                    prev = d;
                }
            }
        }
    }
}
