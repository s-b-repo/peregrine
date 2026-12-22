//! Incremental JSON-object prefix automaton for `response_format` masking.
//!
//! A generated text is mask-valid iff, after every token, the text so far
//! is a *prefix of some valid JSON object document* — incomplete is fine,
//! dead is not. The machine is a hand-rolled pushdown: a context stack for
//! nested objects/arrays plus one scalar sub-state (string / number /
//! literal) at a time. It is deliberately a *prefix* automaton, not a
//! validator: `"{"a": tru` is alive (true can still complete), `{"a": truX`
//! is dead, and no end-of-input acceptance check is ever applied — the
//! model's stop conditions decide when generation ends, the mask only
//! forbids continuations that could never become valid JSON.
//!
//! What this buys over a "force JSON mode" prompt suffix: the constraint
//! is applied per token to the sampler's logits, so an invalid
//! continuation token has probability zero rather than merely being
//! discouraged. What it does not buy: schema conformance. `json_object`
//! mode promises valid JSON, not a particular shape; `json_schema`
//! requests are refused loudly at the HTTP boundary instead of being
//! silently ignored (the previous behaviour for the whole field).

/// Structural expectation at one nesting level.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Expect {
    /// Nothing yet: only `{` (the document must be an object) may start.
    TopStart,
    /// Just consumed `{`: a key string or `}` may follow.
    ObjFirst,
    /// After a comma in an object: a key string must follow.
    ObjKey,
    /// After a key string: `:` must follow.
    ObjColon,
    /// A value must follow (after `:` in an object).
    ObjValue,
    /// Just consumed `[`: a value or `]` may follow.
    ArrFirst,
    /// After a comma in an array: a value must follow.
    ArrValue,
    /// A value just completed inside an object: `,` or `}` may follow.
    ObjAfter,
    /// A value just completed inside an array: `,` or `]` may follow.
    ArrAfter,
    /// The top-level object closed: only whitespace may follow.
    Done,
}

/// An in-progress scalar. When present it takes precedence over `Expect`;
/// completing it rewrites the stack top via [`JsonObjectMask::complete_value`]
/// (or, for a key string, to `ObjColon`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Scalar {
    Str { is_key: bool, escape: Escape },
    Num { phase: NumPhase },
    Lit { word: &'static str, pos: usize },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Escape {
    None,
    Slash,
    /// After `\u`: this many hex digits still owed.
    Unicode(u8),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum NumPhase {
    /// `-` consumed, no digit yet.
    AfterMinus,
    /// Integer part; leading-zero rule encoded by `zero` at entry.
    Int,
    /// Integer part was exactly `0`: no further digit may follow.
    IntZero,
    /// `.` consumed, no fraction digit yet.
    FracStart,
    Frac,
    /// `e`/`E` consumed, optional sign may follow.
    ExpStart,
    /// Exponent sign consumed, no digit yet.
    ExpSign,
    Exp,
}

/// Prefix automaton for one JSON-object completion.
#[derive(Debug, Clone)]
pub struct JsonObjectMask {
    stack: Vec<Expect>,
    scalar: Option<Scalar>,
    dead: bool,
}

impl Default for JsonObjectMask {
    fn default() -> Self {
        JsonObjectMask::new()
    }
}

impl JsonObjectMask {
    pub fn new() -> JsonObjectMask {
        JsonObjectMask {
            stack: vec![Expect::TopStart],
            scalar: None,
            dead: false,
        }
    }

    /// True once a fed character made the text a prefix of no valid JSON
    /// object. Dead is sticky: no continuation revives it.
    pub fn is_dead(&self) -> bool {
        self.dead
    }

    /// True when the top-level object has closed — a complete document.
    /// (Generation may legitimately stop earlier, mid-value; this exists
    /// for tests and for callers that want to know the document finished.)
    pub fn is_complete(&self) -> bool {
        !self.dead && self.scalar.is_none() && self.stack.last() == Some(&Expect::Done)
    }

    /// Feed one character. Returns false iff the text is now dead.
    pub fn feed(&mut self, c: char) -> bool {
        if self.dead {
            return false;
        }
        if self.scalar.is_some() {
            self.feed_scalar(c)
        } else {
            self.feed_structural(c)
        }
    }

    /// Feed a whole token's text: allowed iff every character keeps the
    /// prefix alive. The mask is consumed either way by design — callers
    /// clone it to test a candidate token and keep the original when the
    /// token is rejected (that is how a voter's mask stays per-token).
    pub fn feed_str(&mut self, s: &str) -> bool {
        for c in s.chars() {
            if !self.feed(c) {
                return false;
            }
        }
        true
    }

    /// Would appending `token_text` keep the prefix alive? Does not mutate.
    pub fn allows(&self, token_text: &str) -> bool {
        if self.dead {
            return false;
        }
        let mut probe = self.clone();
        probe.feed_str(token_text)
    }

    fn die(&mut self) -> bool {
        self.dead = true;
        false
    }

    /// A value (scalar, string, or a just-closed container) completed in
    /// the current context: rewrite the stack top to its after-value
    /// expectation, or to `Done` when the stack empties at the top.
    fn complete_value(&mut self) {
        match self.stack.last_mut() {
            None => self.stack.push(Expect::Done),
            Some(top) => {
                *top = match *top {
                    Expect::ObjValue | Expect::ObjFirst => Expect::ObjAfter,
                    Expect::ArrValue | Expect::ArrFirst => Expect::ArrAfter,
                    Expect::TopStart => Expect::Done,
                    // A container closing inside Done/After cannot arise:
                    // values only start where a value is expected.
                    other => other,
                };
            }
        }
    }

    /// A container just opened: the parent's expectation is suspended
    /// until the container closes and calls `complete_value`. Nothing to
    /// rewrite — `complete_value` reads the parent (`ObjValue`/`ArrValue`)
    /// after the pop.
    fn feed_structural(&mut self, c: char) -> bool {
        if c == ' ' || c == '\t' || c == '\n' || c == '\r' {
            return true;
        }
        let top = match self.stack.last() {
            Some(t) => *t,
            None => return self.die(),
        };
        match top {
            Expect::TopStart => {
                if c == '{' {
                    if let Some(t) = self.stack.last_mut() {
                        *t = Expect::ObjFirst;
                    }
                    true
                } else {
                    self.die()
                }
            }
            Expect::ObjFirst | Expect::ObjKey => {
                if c == '"' {
                    self.scalar = Some(Scalar::Str {
                        is_key: true,
                        escape: Escape::None,
                    });
                    true
                } else if c == '}' && top == Expect::ObjFirst {
                    self.stack.pop();
                    self.complete_value();
                    true
                } else {
                    self.die()
                }
            }
            Expect::ObjColon => {
                if c == ':' {
                    if let Some(t) = self.stack.last_mut() {
                        *t = Expect::ObjValue;
                    }
                    true
                } else {
                    self.die()
                }
            }
            Expect::ObjValue | Expect::ArrValue => self.start_value(c, false),
            Expect::ArrFirst => {
                if c == ']' {
                    self.stack.pop();
                    self.complete_value();
                    true
                } else {
                    self.start_value(c, false)
                }
            }
            Expect::ObjAfter => match c {
                ',' => {
                    if let Some(t) = self.stack.last_mut() {
                        *t = Expect::ObjKey;
                    }
                    true
                }
                '}' => {
                    self.stack.pop();
                    self.complete_value();
                    true
                }
                _ => self.die(),
            },
            Expect::ArrAfter => match c {
                ',' => {
                    if let Some(t) = self.stack.last_mut() {
                        *t = Expect::ArrValue;
                    }
                    true
                }
                ']' => {
                    self.stack.pop();
                    self.complete_value();
                    true
                }
                _ => self.die(),
            },
            Expect::Done => self.die(),
        }
    }

    /// Start a value at the current expectation. `in_scalar_reprocess` is
    /// unused today (numbers re-enter structural handling directly); the
    /// parameter keeps the call sites self-documenting about context.
    fn start_value(&mut self, c: char, _in_scalar_reprocess: bool) -> bool {
        match c {
            '{' => {
                self.stack.push(Expect::ObjFirst);
                true
            }
            '[' => {
                self.stack.push(Expect::ArrFirst);
                true
            }
            '"' => {
                self.scalar = Some(Scalar::Str {
                    is_key: false,
                    escape: Escape::None,
                });
                true
            }
            '-' => {
                self.scalar = Some(Scalar::Num {
                    phase: NumPhase::AfterMinus,
                });
                true
            }
            '0' => {
                self.scalar = Some(Scalar::Num {
                    phase: NumPhase::IntZero,
                });
                true
            }
            '1'..='9' => {
                self.scalar = Some(Scalar::Num {
                    phase: NumPhase::Int,
                });
                true
            }
            't' => {
                self.scalar = Some(Scalar::Lit {
                    word: "true",
                    pos: 1,
                });
                true
            }
            'f' => {
                self.scalar = Some(Scalar::Lit {
                    word: "false",
                    pos: 1,
                });
                true
            }
            'n' => {
                self.scalar = Some(Scalar::Lit {
                    word: "null",
                    pos: 1,
                });
                true
            }
            _ => self.die(),
        }
    }

    /// Scalar dispatch. The scalar is **taken** first and every helper
    /// re-assigns it, so no arm holds a borrow across a mutation; the
    /// `None` arm cannot arise ([`Self::feed`] only calls this when a
    /// scalar exists) and fails **closed** rather than panicking — this
    /// runs on the serving path of an engine that forbids panics in
    /// production code.
    fn feed_scalar(&mut self, c: char) -> bool {
        // Copy the scalar out (`Scalar` is `Copy`) rather than taking it:
        // an earlier revision took it by value and re-assigned only on
        // *transitions*, which silently dropped every scalar at its first
        // staying character — `{"a":1}` closed the key string on the `a`.
        // `None` cannot arise ([`Self::feed`] gates on it) and fails closed
        // rather than panicking: this runs on a serving path.
        let Some(scalar) = self.scalar else {
            return self.die();
        };
        match scalar {
            Scalar::Str { is_key, escape } => self.feed_string(c, is_key, escape),
            Scalar::Num { phase } => self.feed_number(c, phase),
            Scalar::Lit { word, pos } => {
                let want = word.as_bytes().get(pos).copied();
                match want {
                    Some(w) if c as u32 == u32::from(w) => {
                        let pos = pos + 1;
                        if pos == word.len() {
                            self.scalar = None;
                            self.complete_value();
                        } else {
                            self.scalar = Some(Scalar::Lit { word, pos });
                        }
                        true
                    }
                    _ => self.die(),
                }
            }
        }
    }

    fn feed_string(&mut self, c: char, is_key: bool, escape: Escape) -> bool {
        match escape {
            Escape::Slash => {
                let next = match c {
                    '"' | '\\' | '/' | 'b' | 'f' | 'n' | 'r' | 't' => Escape::None,
                    'u' => Escape::Unicode(4),
                    _ => return self.die(),
                };
                self.scalar = Some(Scalar::Str {
                    is_key,
                    escape: next,
                });
                true
            }
            Escape::Unicode(0) => {
                // Defensive: Unicode(0) is never constructed (reaching 0
                // completes the escape below); treat as plain string.
                self.feed_string(c, is_key, Escape::None)
            }
            Escape::Unicode(remaining) => {
                if !c.is_ascii_hexdigit() {
                    return self.die();
                }
                let next = if remaining <= 1 {
                    Escape::None
                } else {
                    Escape::Unicode(remaining - 1)
                };
                self.scalar = Some(Scalar::Str {
                    is_key,
                    escape: next,
                });
                true
            }
            Escape::None => match c {
                '"' => {
                    self.scalar = None;
                    if is_key {
                        if let Some(t) = self.stack.last_mut() {
                            *t = Expect::ObjColon;
                        }
                    } else {
                        self.complete_value();
                    }
                    true
                }
                '\\' => {
                    self.scalar = Some(Scalar::Str {
                        is_key,
                        escape: Escape::Slash,
                    });
                    true
                }
                // Raw control characters are illegal inside JSON strings.
                c if (c as u32) < 0x20 => self.die(),
                _ => true,
            },
        }
    }

    fn feed_number(&mut self, c: char, phase: NumPhase) -> bool {
        // A number ends at the first structural delimiter; that character
        // is then processed structurally (it may be `,`, `}`, `]`, ws).
        let ends_number = matches!(c, ',' | '}' | ']' | ' ' | '\t' | '\n' | '\r');
        match phase {
            NumPhase::AfterMinus => match c {
                '0' => {
                    self.scalar = Some(Scalar::Num {
                        phase: NumPhase::IntZero,
                    });
                    true
                }
                '1'..='9' => {
                    self.scalar = Some(Scalar::Num {
                        phase: NumPhase::Int,
                    });
                    true
                }
                _ => self.die(),
            },
            NumPhase::Int => match c {
                '0'..='9' => true,
                '.' => {
                    self.scalar = Some(Scalar::Num {
                        phase: NumPhase::FracStart,
                    });
                    true
                }
                'e' | 'E' => {
                    self.scalar = Some(Scalar::Num {
                        phase: NumPhase::ExpStart,
                    });
                    true
                }
                _ if ends_number => self.end_number(c),
                _ => self.die(),
            },
            NumPhase::IntZero => match c {
                '.' => {
                    self.scalar = Some(Scalar::Num {
                        phase: NumPhase::FracStart,
                    });
                    true
                }
                'e' | 'E' => {
                    self.scalar = Some(Scalar::Num {
                        phase: NumPhase::ExpStart,
                    });
                    true
                }
                _ if ends_number => self.end_number(c),
                // A digit here would be a leading-zero number: dead.
                _ => self.die(),
            },
            NumPhase::FracStart => match c {
                '0'..='9' => {
                    self.scalar = Some(Scalar::Num {
                        phase: NumPhase::Frac,
                    });
                    true
                }
                _ => self.die(),
            },
            NumPhase::Frac => match c {
                '0'..='9' => true,
                'e' | 'E' => {
                    self.scalar = Some(Scalar::Num {
                        phase: NumPhase::ExpStart,
                    });
                    true
                }
                _ if ends_number => self.end_number(c),
                _ => self.die(),
            },
            NumPhase::ExpStart => match c {
                '+' | '-' => {
                    self.scalar = Some(Scalar::Num {
                        phase: NumPhase::ExpSign,
                    });
                    true
                }
                '0'..='9' => {
                    self.scalar = Some(Scalar::Num {
                        phase: NumPhase::Exp,
                    });
                    true
                }
                _ => self.die(),
            },
            NumPhase::ExpSign => match c {
                '0'..='9' => {
                    self.scalar = Some(Scalar::Num {
                        phase: NumPhase::Exp,
                    });
                    true
                }
                _ => self.die(),
            },
            NumPhase::Exp => match c {
                '0'..='9' => true,
                _ if ends_number => self.end_number(c),
                _ => self.die(),
            },
        }
    }

    fn end_number(&mut self, c: char) -> bool {
        self.scalar = None;
        self.complete_value();
        self.feed_structural(c)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn alive(s: &str) -> bool {
        let mut m = JsonObjectMask::new();
        m.feed_str(s)
    }

    #[test]
    fn prefixes_of_valid_objects_are_alive() {
        for s in [
            "",
            " ",
            "{",
            "{\"",
            "{\"a\"",
            "{\"a\":",
            "{\"a\":1",
            "{\"a\":1.",
            "{\"a\":1.5e",
            "{\"a\":1.5e+",
            "{\"a\":tru",
            "{\"a\":[1,",
            "{\"a\":{\"b\":null}",
            "{\"a\":\"x\\u00",
            "{\"a\":-0.5E-2}",
            "{}",
            "{\"a\":{},\"b\":[]}",
        ] {
            assert!(alive(s), "expected alive prefix: {s:?}");
        }
    }

    #[test]
    fn dead_continuations_are_rejected() {
        for s in [
            "[1]",                 // top level must be an object
            "{\"a\":01}",          // leading zero
            "{\"a\":1..2}",        // double fraction point
            "{\"a\":truX}",        // literal corruption
            "{\"a\" 1}",           // missing colon
            "{a:1}",               // unquoted key
            "{\"a\":1 \"b\":2}",   // missing comma
            "{\"a\":\"\\x\"}",     // bad escape
            "{\"a\":\"\\u00xz\"}", // bad hex
            "{\"a\":1}}",          // extra close after Done
            "{\"a\":nulL}",        // literal case
            "{\"a\":+1}",          // leading plus is not JSON
            "{\"a\":1e+}", // exponent needs a digit after sign... via } ends? } is delimiter -> end_number -> } closes, but ExpSign has no digits: feed_number ExpSign on '}' dies. alive check:
        ] {
            assert!(!alive(s), "expected dead: {s:?}");
        }
    }

    #[test]
    fn exponent_without_digits_is_dead_not_complete() {
        // `{"a":1e}` — the `}` arrives while ExpStart still owes a digit;
        // number-end delimiters only end *complete* numbers.
        assert!(!alive("{\"a\":1e}"));
        assert!(!alive("{\"a\":1e+}"));
        assert!(alive("{\"a\":1e5}"));
    }

    #[test]
    fn allows_probes_without_mutating() {
        let mut m = JsonObjectMask::new();
        assert!(m.feed_str("{\"a\":"));
        assert!(m.allows("1"));
        assert!(m.allows(" 12"));
        assert!(!m.allows("x"));
        assert!(!m.allows("}"));
        assert!(m.feed_str("12"));
        assert!(!m.allows("x"));
        assert!(m.allows("}"));
        assert!(!m.is_dead());
    }

    #[test]
    fn completion_is_detected() {
        let mut m = JsonObjectMask::new();
        assert!(m.feed_str("{\"a\":[true,null]}"));
        assert!(m.is_complete());
        assert!(m.feed_str("  "));
        assert!(m.is_complete());
        assert!(!m.feed_str("x"));
        assert!(m.is_dead());
    }

    #[test]
    fn strings_with_escapes_and_unicode() {
        assert!(alive("{\"a\":\"b\\\"c\\\\d\\/e\\b\\f\\n\\r\\t\"}"));
        assert!(alive("{\"\\u0041\":1}"));
        assert!(!alive("{\"a\":\"raw\nnewline\"}"));
    }

    #[test]
    fn token_boundaries_do_not_matter() {
        // Feeding the same document token-by-token (arbitrary splits,
        // including mid-escape and mid-number) must agree with bulk.
        let doc = "{\"key\": [1.5, \"va\\nl\", {\"n\": null}], \"ok\": true}";
        let mut bulk = JsonObjectMask::new();
        assert!(bulk.feed_str(doc));
        assert!(bulk.is_complete());
        let mut piece = JsonObjectMask::new();
        for tok in [
            "{",
            "\"ke",
            "y\": [1",
            ".5, \"va\\",
            "nl\", {\"n\": nul",
            "l}], \"ok\": tru",
            "e}",
        ] {
            assert!(piece.feed_str(tok), "died at token {tok:?}");
        }
        assert!(piece.is_complete());
    }
}
