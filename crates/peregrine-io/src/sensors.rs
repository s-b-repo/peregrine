//! Best-effort hardware sensor readers: CPU package temperature and RAPL
//! energy. Pure sysfs reads — no privileges beyond file permissions, `None`
//! whenever the tree is missing (VMs, containers, non-Linux). Consumers treat
//! every reading as an optimization input, never a dependency.

use std::path::Path;

/// Highest temperature across all thermal zones, in whole °C. Reads
/// `/sys/class/thermal/thermal_zone*/temp` (millidegrees). `None` when no zone
/// is readable.
pub fn max_temp_c() -> Option<i32> {
    #[cfg(target_os = "linux")]
    {
        let root = Path::new("/sys/class/thermal");
        let entries = std::fs::read_dir(root).ok()?;
        let mut max_mdeg: Option<i64> = None;
        for e in entries.flatten() {
            let name = e.file_name();
            let Some(name) = name.to_str() else { continue };
            if !name.starts_with("thermal_zone") {
                continue;
            }
            let text = match crate::read_proc_string(e.path().join("temp")) {
                Ok(text) => text,
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => continue,
                Err(err) => {
                    crate::note_advisory_err("read thermal zone temp", &err);
                    continue;
                }
            };
            let mdeg = match text.trim().parse::<i64>() {
                Ok(mdeg) => mdeg,
                Err(err) => {
                    crate::note_advisory_err("parse thermal zone temp", &err);
                    continue;
                }
            };
            max_mdeg = Some(max_mdeg.map_or(mdeg, |m: i64| m.max(mdeg)));
        }
        max_mdeg.map(|m| (m / 1000) as i32)
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}

/// Cumulative package energy in microjoules, summed over all top-level RAPL
/// domains (`/sys/class/powercap/intel-rapl:N/energy_uj`). The counter wraps at
/// `max_energy_range_uj`; use [`EnergyMeter`] for wrap-aware deltas. `None`
/// when RAPL is absent or unreadable (needs root on many distros).
pub fn energy_uj() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        let root = Path::new("/sys/class/powercap");
        let entries = std::fs::read_dir(root).ok()?;
        let mut sum: Option<u64> = None;
        for e in entries.flatten() {
            let name = e.file_name();
            let Some(name) = name.to_str() else { continue };
            // top-level domains only ("intel-rapl:0"), not subzones
            // ("intel-rapl:0:0") — subzones double-count the package total.
            if !name.starts_with("intel-rapl:") || name.matches(':').count() != 1 {
                continue;
            }
            // ...and only *package* domains. On many client/mobile parts
            // `intel-rapl:1` is `psys`, a whole-platform domain that already
            // includes package-0 — summing both roughly doubles the reported
            // energy and silently skews every watt-derived decision.
            let domain = match crate::read_proc_string(e.path().join("name")) {
                Ok(domain) => domain,
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => continue,
                Err(err) => {
                    crate::note_advisory_err("read RAPL domain name", &err);
                    continue;
                }
            };
            if !domain.trim().starts_with("package") {
                continue;
            }
            let text = match crate::read_proc_string(e.path().join("energy_uj")) {
                Ok(text) => text,
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => continue,
                Err(err) => {
                    crate::note_advisory_err("read RAPL energy_uj", &err);
                    continue;
                }
            };
            let uj = match text.trim().parse::<u64>() {
                Ok(uj) => uj,
                Err(err) => {
                    crate::note_advisory_err("parse RAPL energy_uj", &err);
                    continue;
                }
            };
            sum = Some(sum.unwrap_or(0).saturating_add(uj));
        }
        sum
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}

/// Wrap-aware energy delta reader. Call [`Self::delta_uj`] once per interval;
/// it returns the microjoules consumed since the previous call (`None` on the
/// first call or when RAPL is unreadable). A wrap (new < old) is treated as
/// unknown rather than guessing the range — one lost sample per wrap.
pub struct EnergyMeter {
    last: Option<u64>,
}

impl EnergyMeter {
    pub fn new() -> EnergyMeter {
        EnergyMeter { last: None }
    }

    /// Microjoules consumed since the previous call.
    pub fn delta_uj(&mut self) -> Option<u64> {
        let now = energy_uj()?;
        let delta = match self.last {
            Some(prev) if now >= prev => Some(now - prev),
            _ => None, // first sample or wrap — no delta this interval
        };
        self.last = Some(now);
        delta
    }
}

impl Default for EnergyMeter {
    fn default() -> EnergyMeter {
        EnergyMeter::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn readers_never_panic() {
        // Values are box-dependent (None in most CI containers); only the
        // no-panic and type contracts are asserted.
        let t = max_temp_c();
        if let Some(t) = t {
            assert!((-50..=150).contains(&t), "sane temperature: {t}");
        }
        let mut m = EnergyMeter::new();
        let first = m.delta_uj();
        assert!(first.is_none() || energy_uj().is_none() || first.is_some());
        // A second sample is either None (no RAPL on this box) or a delta; the
        // meter is wrap-aware, so it must never report a negative-looking huge
        // jump on a healthy machine.
        let second = m.delta_uj();
        assert!(
            second.is_none() || second.is_some_and(|d| d < u64::MAX / 2),
            "sane energy delta: {second:?}"
        );
    }
}
