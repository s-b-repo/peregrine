//! The resource envelope: explicit concurrency and memory budgets enforced at
//! the HTTP door, plus the memory figures an OOM post-mortem needs.
//!
//! `--max-batch` bounds the engine's batch *width* and `COLI_QUEUE_DEPTH` its
//! backlog, but neither says anything about bytes: a burst of long prompts can
//! grow KV until the kernel's OOM killer ends the process, and an OOM-killed
//! server leaves no record of why. This adds two budgets, both off by default:
//!
//! - `--max-concurrent N`: at most N requests in the engine at once. Beyond
//!   it a request waits up to `--admission-wait-ms` for a slot (default 0)
//!   and is then refused with `503 overloaded_error` and `Retry-After`.
//! - `--memory-budget-mb M`: while the process's resident set (`VmRSS`) is at
//!   or above M, new requests are refused with a 503 that names both numbers,
//!   instead of being admitted into an OOM. One request is always admitted
//!   when nothing is in flight — refusing forever is worse than one bounded
//!   overshoot (the same rule `COLI_KV_BUDGET_MB` follows) — and each such
//!   admission is counted.
//!
//! Memo hits never pass through here: they never enter the engine.
//!
//! Every refusal is counted by reason, and [`Envelope::resources_json`]
//! reports them beside current RSS, peak RSS (`VmHWM`) and the cgroup's OOM
//! counters.

use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::Arc;
use std::time::Duration;

use serde_json::{json, Value};
use tokio::sync::{OwnedSemaphorePermit, Semaphore, TryAcquireError};

/// Why a request was turned away.
#[derive(Debug, PartialEq, Eq)]
pub enum Refusal {
    Concurrency { limit: usize, waited_ms: u64 },
    Memory { rss: u64, budget: u64 },
}

impl Refusal {
    pub fn message(&self) -> String {
        match self {
            Refusal::Concurrency { limit, waited_ms } => format!(
                "concurrency budget exhausted: {limit} request(s) already in flight (--max-concurrent {limit}); \
                 waited {waited_ms} ms; retry later"
            ),
            Refusal::Memory { rss, budget } => format!(
                "memory budget exhausted: resident set {:.2} GiB is at or above the {:.2} GiB budget \
                 (--memory-budget-mb {}); retry later",
                *rss as f64 / (1u64 << 30) as f64,
                *budget as f64 / (1u64 << 30) as f64,
                budget >> 20
            ),
        }
    }
}

/// Where the current resident set comes from. Injectable so the memory
/// policy is testable without allocating gigabytes.
pub type RssProbe = fn() -> Option<u64>;

fn proc_rss() -> Option<u64> {
    peregrine_io::mem::proc_memory().rss_bytes
}

/// Admission control and resource accounting for one server.
pub struct Envelope {
    slots: Option<Arc<Semaphore>>,
    max_concurrent: Option<usize>,
    wait: Duration,
    memory_budget: Option<u64>,
    rss: RssProbe,
    in_flight: AtomicUsize,
    peak_in_flight: AtomicUsize,
    admitted: AtomicU64,
    waited: AtomicU64,
    refused_concurrency: AtomicU64,
    refused_memory: AtomicU64,
    admitted_over_memory_budget: AtomicU64,
    /// Refusals decided elsewhere (engine backlog at `COLI_QUEUE_DEPTH`,
    /// tokenizer admission), counted here so every 503 has one ledger.
    pub refused_engine_queue: AtomicU64,
    pub refused_tokenizer: AtomicU64,
}

/// One admitted request's hold on the envelope; released on drop.
pub struct Ticket {
    _permit: Option<OwnedSemaphorePermit>,
    env: Arc<Envelope>,
}

impl Drop for Ticket {
    fn drop(&mut self) {
        let mut cur = self.env.in_flight.load(Relaxed);
        while cur > 0 {
            match self
                .env
                .in_flight
                .compare_exchange_weak(cur, cur - 1, Relaxed, Relaxed)
            {
                Ok(_) => break,
                Err(actual) => cur = actual,
            }
        }
    }
}

impl Envelope {
    /// `max_concurrent` / `memory_budget_mb` of `None` (or `0`) disable that
    /// budget; with both off every request is admitted exactly as before.
    pub fn new(
        max_concurrent: Option<usize>,
        memory_budget_mb: Option<u64>,
        wait_ms: u64,
    ) -> Envelope {
        Self::with_probe(max_concurrent, memory_budget_mb, wait_ms, proc_rss)
    }

    pub fn with_probe(
        max_concurrent: Option<usize>,
        memory_budget_mb: Option<u64>,
        wait_ms: u64,
        rss: RssProbe,
    ) -> Envelope {
        let max_concurrent = max_concurrent.filter(|&n| n > 0);
        Envelope {
            slots: max_concurrent.map(|n| Arc::new(Semaphore::new(n))),
            max_concurrent,
            wait: Duration::from_millis(wait_ms),
            memory_budget: memory_budget_mb
                .filter(|&m| m > 0)
                .map(|m| m.saturating_mul(1 << 20)),
            rss,
            in_flight: AtomicUsize::new(0),
            peak_in_flight: AtomicUsize::new(0),
            admitted: AtomicU64::new(0),
            waited: AtomicU64::new(0),
            refused_concurrency: AtomicU64::new(0),
            refused_memory: AtomicU64::new(0),
            admitted_over_memory_budget: AtomicU64::new(0),
            refused_engine_queue: AtomicU64::new(0),
            refused_tokenizer: AtomicU64::new(0),
        }
    }

    pub fn is_active(&self) -> bool {
        self.max_concurrent.is_some() || self.memory_budget.is_some()
    }

    /// Admit one request or say why not.
    pub async fn admit(self: &Arc<Self>) -> Result<Ticket, Refusal> {
        let limit = self.max_concurrent.unwrap_or(0);
        let permit = match &self.slots {
            None => None,
            Some(sem) => match Arc::clone(sem).try_acquire_owned() {
                Ok(p) => Some(p),
                Err(TryAcquireError::NoPermits) if !self.wait.is_zero() => {
                    self.waited.fetch_add(1, Relaxed);
                    let waited_ms = self.wait.as_millis() as u64;
                    match tokio::time::timeout(self.wait, Arc::clone(sem).acquire_owned()).await {
                        Ok(Ok(p)) => Some(p),
                        Ok(Err(closed)) => {
                            peregrine_io::note_advisory_err("admission semaphore", &closed);
                            self.refused_concurrency.fetch_add(1, Relaxed);
                            return Err(Refusal::Concurrency { limit, waited_ms });
                        }
                        Err(elapsed) => {
                            peregrine_io::note_advisory_err("admission wait", &elapsed);
                            self.refused_concurrency.fetch_add(1, Relaxed);
                            return Err(Refusal::Concurrency { limit, waited_ms });
                        }
                    }
                }
                // No wait budget (or a closed semaphore, which never happens:
                // the envelope owns it): refuse now.
                Err(TryAcquireError::NoPermits | TryAcquireError::Closed) => {
                    self.refused_concurrency.fetch_add(1, Relaxed);
                    return Err(Refusal::Concurrency {
                        limit,
                        waited_ms: 0,
                    });
                }
            },
        };
        if let Some(budget) = self.memory_budget {
            if let Some(rss) = (self.rss)() {
                if rss >= budget {
                    if self.in_flight.load(Relaxed) > 0 {
                        self.refused_memory.fetch_add(1, Relaxed);
                        return Err(Refusal::Memory { rss, budget });
                    }
                    self.admitted_over_memory_budget.fetch_add(1, Relaxed);
                }
            }
        }
        let now = self.in_flight.fetch_add(1, Relaxed) + 1;
        self.peak_in_flight.fetch_max(now, Relaxed);
        self.admitted.fetch_add(1, Relaxed);
        Ok(Ticket {
            _permit: permit,
            env: Arc::clone(self),
        })
    }

    /// Admission counters and budgets.
    pub fn admission_json(&self) -> Value {
        json!({
            "enforced": self.is_active(),
            "max_concurrent": self.max_concurrent,
            "memory_budget_bytes": self.memory_budget,
            "admission_wait_ms": self.wait.as_millis() as u64,
            "in_flight": self.in_flight.load(Relaxed),
            "peak_in_flight": self.peak_in_flight.load(Relaxed),
            "admitted": self.admitted.load(Relaxed),
            "waited_for_slot": self.waited.load(Relaxed),
            "admitted_over_memory_budget": self.admitted_over_memory_budget.load(Relaxed),
            "refused": {
                "concurrency": self.refused_concurrency.load(Relaxed),
                "memory": self.refused_memory.load(Relaxed),
                "engine_queue_full": self.refused_engine_queue.load(Relaxed),
                "tokenizer_busy": self.refused_tokenizer.load(Relaxed),
            },
        })
    }

    /// Process memory, cgroup OOM counters and admission accounting.
    pub fn resources_json(&self) -> Value {
        let mut v = process_resources_json();
        if let Some(o) = v.as_object_mut() {
            o.insert("admission".into(), self.admission_json());
        }
        v
    }
}

/// Current RSS, peak RSS (`VmHWM`), swap and the cgroup's OOM counters.
pub fn process_resources_json() -> Value {
    let m = peregrine_io::mem::proc_memory();
    json!({
        "rss_bytes": m.rss_bytes,
        "peak_rss_bytes": m.peak_rss_bytes,
        "swap_bytes": m.swap_bytes,
        "cgroup_oom": peregrine_io::mem::cgroup_oom().map(|c| json!({"oom": c.oom, "oom_kill": c.oom_kill})),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rt() -> Result<tokio::runtime::Runtime, std::io::Error> {
        tokio::runtime::Builder::new_current_thread()
            .enable_time()
            .build()
    }

    #[test]
    fn with_no_budget_every_request_is_admitted() -> Result<(), std::io::Error> {
        let env = Arc::new(Envelope::with_probe(None, None, 0, || Some(u64::MAX)));
        assert!(!env.is_active());
        rt()?.block_on(async {
            let mut held = Vec::new();
            for _ in 0..100 {
                held.push(
                    env.admit()
                        .await
                        .map_err(|r| std::io::Error::other(r.message()))?,
                );
            }
            assert_eq!(env.admission_json()["in_flight"], json!(100));
            Ok::<_, std::io::Error>(())
        })?;
        assert_eq!(
            env.admission_json()["in_flight"],
            json!(0),
            "tickets release on drop"
        );
        assert_eq!(env.admission_json()["peak_in_flight"], json!(100));
        Ok(())
    }

    #[test]
    fn the_concurrency_budget_refuses_then_recovers() -> Result<(), std::io::Error> {
        let env = Arc::new(Envelope::with_probe(Some(2), None, 0, || None));
        rt()?.block_on(async {
            let a = env.admit().await;
            let b = env.admit().await;
            assert!(a.is_ok() && b.is_ok());
            let c = env.admit().await;
            assert!(
                matches!(
                    c,
                    Err(Refusal::Concurrency {
                        limit: 2,
                        waited_ms: 0
                    })
                ),
                "{c:?}",
                c = c.as_ref().err()
            );
            drop(a);
            assert!(env.admit().await.is_ok(), "a released slot admits again");
        });
        let j = env.admission_json();
        assert_eq!(j["refused"]["concurrency"], json!(1));
        assert_eq!(j["admitted"], json!(3));
        Ok(())
    }

    #[test]
    fn a_bounded_wait_queues_then_admits_or_refuses() -> Result<(), std::io::Error> {
        let env = Arc::new(Envelope::with_probe(Some(1), None, 200, || None));
        rt()?.block_on(async {
            let first = env
                .admit()
                .await
                .map_err(|r| std::io::Error::other(r.message()))?;
            // Released while the second waits: it is queued, then admitted.
            let releaser = async move {
                tokio::time::sleep(Duration::from_millis(20)).await;
                drop(first);
            };
            let (second, ()) = tokio::join!(env.admit(), releaser);
            assert!(second.is_ok(), "queued request admitted once a slot frees");
            // Held for the whole wait: refused after waiting.
            let third = env.admit().await;
            assert!(matches!(
                third,
                Err(Refusal::Concurrency { waited_ms: 200, .. })
            ));
            Ok::<_, std::io::Error>(())
        })?;
        assert_eq!(env.admission_json()["waited_for_slot"], json!(2));
        Ok(())
    }

    #[test]
    fn the_memory_budget_refuses_with_a_clear_status_instead_of_oom() -> Result<(), std::io::Error>
    {
        // RSS 3 GiB against a 2 GiB budget.
        let env = Arc::new(Envelope::with_probe(None, Some(2048), 0, || Some(3 << 30)));
        rt()?.block_on(async {
            // Nothing in flight: one request is admitted (and counted).
            let first = env.admit().await;
            assert!(first.is_ok());
            let second = env.admit().await;
            let Err(refusal) = second else {
                return Err(std::io::Error::other(
                    "over budget with work in flight must refuse",
                ));
            };
            assert_eq!(
                refusal,
                Refusal::Memory {
                    rss: 3 << 30,
                    budget: 2 << 30
                }
            );
            let msg = refusal.message();
            assert!(
                msg.contains("3.00 GiB")
                    && msg.contains("2.00 GiB")
                    && msg.contains("--memory-budget-mb 2048"),
                "{msg}"
            );
            Ok(())
        })?;
        let j = env.admission_json();
        assert_eq!(j["refused"]["memory"], json!(1));
        assert_eq!(j["admitted_over_memory_budget"], json!(1));
        // Under budget admits freely.
        let ok = Arc::new(Envelope::with_probe(None, Some(2048), 0, || Some(1 << 30)));
        rt()?.block_on(async {
            let held = ok.admit().await;
            assert!(held.is_ok() && ok.admit().await.is_ok());
        });
        Ok(())
    }

    #[test]
    fn resources_report_peak_and_current_rss() {
        let env = Envelope::new(Some(4), Some(1024), 0);
        let r = env.resources_json();
        if let (Some(rss), Some(peak)) = (r["rss_bytes"].as_u64(), r["peak_rss_bytes"].as_u64()) {
            assert!(peak >= rss && rss > 0);
        }
        assert_eq!(r["admission"]["max_concurrent"], json!(4));
        assert_eq!(r["admission"]["memory_budget_bytes"], json!(1024u64 << 20));
    }
}
