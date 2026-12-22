//! Runtime hardware topology discovery.
//!
//! Best-effort, read-only. Every probe has a portable fallback (`None`, `1`,
//! `logical_cpus`); nothing panics or errors. Consumers use the returned facts to
//! size worker pools, pin threads to NUMA nodes, and pick per-device residency
//! budgets — but every consumer must still tolerate the fallback shape (single
//! NUMA node, single GPU, unknown PCIe link).

use std::path::Path;

/// Number of logical CPUs the OS reports. Falls back to `1` when unknown.
pub fn logical_cpus() -> usize {
    std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
}

/// One NUMA node's CPUs. `id` matches the kernel's node number.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NumaNode {
    pub id: u32,
    /// Logical CPU ids belonging to this node, ascending. Never empty on a
    /// well-formed system.
    pub cpus: Vec<u32>,
}

/// Enumerate NUMA nodes from `/sys/devices/system/node/nodeN/cpulist`.
/// Returns `[NumaNode{0, all-cpus}]` on non-Linux or when the sysfs tree is
/// missing (single-node fallback). Consumers can safely assume `nodes.len() >= 1`.
pub fn numa_nodes() -> Vec<NumaNode> {
    #[cfg(target_os = "linux")]
    {
        let root = Path::new("/sys/devices/system/node");
        let entries = match std::fs::read_dir(root) {
            // Absent sysfs node tree (containers, non-NUMA kernels) → the
            // documented single-node fallback.
            Err(e) => {
                crate::note_advisory_err("NUMA sysfs enumeration (single-node fallback)", &e);
                return vec![NumaNode {
                    id: 0,
                    cpus: (0..logical_cpus() as u32).collect(),
                }];
            }
            Ok(entries) => entries,
        };
        {
            let mut nodes: Vec<NumaNode> = Vec::new();
            for e in entries.flatten() {
                let name = e.file_name();
                let Some(name) = name.to_str() else { continue };
                let Some(rest) = name.strip_prefix("node") else {
                    continue;
                };
                let id = match rest.parse::<u32>() {
                    Ok(id) => id,
                    Err(err) => {
                        crate::note_advisory_err("parse NUMA node id", &err);
                        continue;
                    }
                };
                // read_sysfs_opt: NotFound is expected absence (silent),
                // anything else is reported, both skip this node.
                let Some(text) = read_sysfs_opt(&e.path().join("cpulist")) else {
                    continue;
                };
                let cpus = parse_cpu_list(text.trim());
                if !cpus.is_empty() {
                    nodes.push(NumaNode { id, cpus });
                }
            }
            if !nodes.is_empty() {
                nodes.sort_by_key(|n| n.id);
                return nodes;
            }
        }
    }
    // Fallback: one node with every logical CPU.
    let all: Vec<u32> = (0..logical_cpus() as u32).collect();
    vec![NumaNode { id: 0, cpus: all }]
}

/// Parse a Linux `cpulist` string ("0-3,7,9-11") into ascending CPU ids. Bad
/// tokens are silently skipped — matches the kernel's own leniency.
fn parse_cpu_list(s: &str) -> Vec<u32> {
    let mut out: Vec<u32> = Vec::new();
    for token in s.split(',') {
        let token = token.trim();
        if token.is_empty() {
            continue;
        }
        if let Some((a, b)) = token.split_once('-') {
            let (a, b) = (a.trim().parse::<u32>(), b.trim().parse::<u32>());
            if let (Ok(a), Ok(b)) = (a, b) {
                for c in a.min(b)..=a.max(b) {
                    out.push(c);
                }
            }
        } else {
            match token.parse::<u32>() {
                Ok(c) => out.push(c),
                // cpulist grammar is ranges and numbers; anything else is a
                // malformed sysfs entry — skip the token, keep the rest.
                Err(e) => crate::note_advisory_err("cpulist token parse (token skipped)", &e),
            }
        }
    }
    out.sort_unstable();
    out.dedup();
    out
}

/// PCIe link information for one device.
#[derive(Clone, Debug, PartialEq)]
pub struct PcieLink {
    /// `current_link_speed`, kernel string (e.g. "16 GT/s PCIe" or "8 GT/s"),
    /// verbatim. Rarely worth parsing further; the string is enough to log.
    pub speed: String,
    /// `current_link_width`, lane count (e.g. `16`).
    pub width: u32,
}

/// Reject path separators, parent traversals, empty names, and NUL bytes in a
/// PCI BDF segment before joining it onto `/sys/bus/pci/devices`.
fn is_valid_bdf(bdf: &str) -> bool {
    !bdf.is_empty()
        && bdf != "."
        && !bdf.contains('/')
        && !bdf.contains('\\')
        && !bdf.contains("..")
        && !bdf.contains('\0')
}

/// Hybrid CPU core partition (Intel hybrid PMU sysfs: `cpu_core` vs `cpu_atom`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HybridCores {
    /// Logical CPU ids backed by performance (P) cores, ascending.
    pub p_cores: Vec<u32>,
    /// Logical CPU ids backed by efficiency (E) cores, ascending.
    pub e_cores: Vec<u32>,
}

fn parse_hybrid_cores(core_txt: Option<&str>, atom_txt: Option<&str>) -> Option<HybridCores> {
    let p_cores = parse_cpu_list(core_txt?.trim());
    let e_cores = parse_cpu_list(atom_txt?.trim());
    if p_cores.is_empty() || e_cores.is_empty() {
        return None;
    }
    Some(HybridCores { p_cores, e_cores })
}

/// Discover hybrid P-core / E-core logical CPU sets from
/// `/sys/devices/cpu_core/cpus` and `/sys/devices/cpu_atom/cpus`.
/// Returns `None` on non-hybrid CPUs, non-Linux, or when either sysfs entry is
/// absent/empty.
pub fn hybrid_cores() -> Option<HybridCores> {
    #[cfg(target_os = "linux")]
    {
        let core_txt = read_sysfs_opt(Path::new("/sys/devices/cpu_core/cpus"));
        let atom_txt = read_sysfs_opt(Path::new("/sys/devices/cpu_atom/cpus"));
        parse_hybrid_cores(core_txt.as_deref(), atom_txt.as_deref())
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}

/// Read the PCIe link info for `bdf` (`0000:01:00.0`). `None` on non-Linux,
/// invalid `bdf`, missing sysfs entries, or unparseable values.
#[cfg(target_os = "linux")]
pub fn pcie_link_by_bdf(bdf: &str) -> Option<PcieLink> {
    if !is_valid_bdf(bdf) {
        return None;
    }
    let base = Path::new("/sys/bus/pci/devices").join(bdf);
    // A missing entry means "this device exposes no link info", which is the
    // documented `None`; anything else is worth surfacing under COLI_DEBUG.
    let speed = read_sysfs_opt(&base.join("current_link_speed"))?;
    let width = read_sysfs_opt(&base.join("current_link_width"))?;
    let width: u32 = width.trim().parse().ok()?;
    Some(PcieLink {
        speed: speed.trim().to_string(),
        width,
    })
}

/// PCIe topology comes from sysfs, which does not exist off Linux. The
/// signature is cfg-split (rather than binding the argument away in the body)
/// so the unused parameter is declared as such.
#[cfg(not(target_os = "linux"))]
pub fn pcie_link_by_bdf(_bdf: &str) -> Option<PcieLink> {
    None
}

/// Every display-class PCI device with readable link info, as
/// `(bdf, PcieLink)` in sysfs enumeration order.
///
/// This is what gives [`pcie_link_by_bdf`] a caller. The roadmap has listed
/// "runtime topology discovery (PCIe / NVLink / NUMA)" as shipped since the
/// probe was written, but nothing ever asked it anything — the function existed
/// and no code path could tell you the answer. The GPU lane is the one consumer
/// that cares: an x16 card negotiated down to x4 is the difference between
/// `COLI_PCIE_BUDGET_MB` being a sensible cap and being the bottleneck, and
/// that is invisible without this.
///
/// Class `0x03xxxx` is the PCI "display controller" base class, which covers
/// VGA-compatible (`0x0300`), XGA, 3D and "other display" — matching on the
/// base class rather than on vendor 0x10DE keeps it honest about AMD and Intel
/// devices instead of silently reporting only NVIDIA.
#[cfg(target_os = "linux")]
pub fn gpu_pcie_links() -> Vec<(String, PcieLink)> {
    let mut out: Vec<(String, PcieLink)> = Vec::new();
    let entries = match std::fs::read_dir("/sys/bus/pci/devices") {
        Ok(entries) => entries,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return out,
        Err(err) => {
            crate::note_advisory_err("list PCI devices", &err);
            return out;
        }
    };
    let mut bdfs: Vec<String> = Vec::new();
    for e in entries.flatten() {
        let path = e.path();
        let Some(class) = read_sysfs_opt(&path.join("class")) else {
            continue;
        };
        // "0x030000\n" — base class is the first byte after the 0x.
        if !class.trim().starts_with("0x03") {
            continue;
        }
        if let Some(name) = path.file_name().and_then(|n| n.to_str()) {
            bdfs.push(name.to_string());
        }
    }
    // Deterministic order: sysfs `read_dir` is not sorted, and a banner whose
    // lines reorder between runs is a diff nobody can read.
    bdfs.sort();
    for bdf in bdfs {
        if let Some(link) = pcie_link_by_bdf(&bdf) {
            out.push((bdf, link));
        }
    }
    out
}

/// No sysfs, no PCI enumeration.
#[cfg(not(target_os = "linux"))]
pub fn gpu_pcie_links() -> Vec<(String, PcieLink)> {
    Vec::new()
}

/// Read a sysfs file, treating "not present" as a normal absence and reporting
/// any other failure (permissions, EIO) through the advisory channel instead of
/// silently reading as absent.
#[cfg(target_os = "linux")]
fn read_sysfs_opt(path: &Path) -> Option<String> {
    match crate::read_proc_string(path) {
        Ok(s) => Some(s),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => None,
        Err(e) => {
            crate::note_advisory_err("read sysfs attribute", &e);
            None
        }
    }
}

/// The single-shot topology snapshot every subsystem consults at startup.
///
/// Cached lazily — the first caller pays the sysfs read; subsequent callers
/// see the same numbers. Numbers do not update mid-process (would require an
/// invalidation story); a fresh process reads fresh values.
pub fn snapshot() -> &'static Topology {
    use std::sync::OnceLock;
    static SNAP: OnceLock<Topology> = OnceLock::new();
    SNAP.get_or_init(|| Topology {
        logical_cpus: logical_cpus(),
        numa: numa_nodes(),
    })
}

/// A single snapshot of what we discovered about this box. GPU count is
/// deliberately not included — callers that care depend on `peregrine-cuda`,
/// which owns that probe.
pub struct Topology {
    pub logical_cpus: usize,
    pub numa: Vec<NumaNode>,
}

impl Topology {
    /// Whether the box is multi-NUMA (drives NUMA pinning defaults).
    pub fn multi_numa(&self) -> bool {
        self.numa.len() > 1
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_list_parses_ranges_and_singletons() {
        assert_eq!(parse_cpu_list("0-3,7,9-11"), vec![0, 1, 2, 3, 7, 9, 10, 11]);
        assert_eq!(parse_cpu_list(""), Vec::<u32>::new());
        assert_eq!(parse_cpu_list("5"), vec![5]);
        assert_eq!(parse_cpu_list("garbage,4,x-y,7-8"), vec![4, 7, 8]);
    }

    #[test]
    fn logical_cpus_is_at_least_one() {
        assert!(logical_cpus() >= 1);
    }

    #[test]
    fn numa_nodes_never_empty() {
        let n = numa_nodes();
        assert!(!n.is_empty(), "always at least the single-node fallback");
        assert!(n.iter().all(|node| !node.cpus.is_empty()), "no empty node");
    }

    #[test]
    fn snapshot_is_stable() {
        let a = snapshot();
        let b = snapshot();
        assert_eq!(a.logical_cpus, b.logical_cpus);
        assert_eq!(a.numa.len(), b.numa.len());
    }

    #[test]
    fn bdf_validation_rejects_traversal_and_separators() {
        assert!(is_valid_bdf("0000:01:00.0"));
        assert!(!is_valid_bdf(""));
        assert!(!is_valid_bdf("."));
        assert!(!is_valid_bdf(".."));
        assert!(!is_valid_bdf("../0000:01:00.0"));
        assert!(!is_valid_bdf("0000:01/00.0"));
        assert!(!is_valid_bdf("0000:01\\00.0"));
        assert!(!is_valid_bdf("0000:01:00.0\0"));
        assert_eq!(pcie_link_by_bdf("../bus"), None);
    }

    #[test]
    fn hybrid_core_parser_splits_p_and_e_cores() {
        assert_eq!(
            parse_hybrid_cores(Some("0-3\n"), Some("4-11\n")),
            Some(HybridCores {
                p_cores: vec![0, 1, 2, 3],
                e_cores: vec![4, 5, 6, 7, 8, 9, 10, 11],
            })
        );
        assert_eq!(parse_hybrid_cores(Some("0-3"), None), None);
        assert_eq!(parse_hybrid_cores(Some(""), Some("4-7")), None);
        assert!(hybrid_cores().is_none_or(|h| !h.p_cores.is_empty() && !h.e_cores.is_empty()));
    }
}
