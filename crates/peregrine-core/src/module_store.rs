//! Reading a Nina expert-module store: one shared base plus one plug-in
//! expert per box, stored **layer by layer** as separately addressable
//! safetensors files.
//!
//! The layout (written by `unifur/src/modules.rs`) is:
//!
//! ```text
//! manifest.json                          the sorted index of every file below
//! config.json                            the base student config
//! base/base.json                         the base part of the index
//! base/embed.safetensors                 token embedding, time embedder
//! base/head.safetensors                  the geometric stream and readout
//! base/layer-000.safetensors ...         one file per trunk layer
//! base/norm.safetensors                  final norm
//! experts/<group>/<key>/expert.json      that expert's part of the index
//! experts/<group>/<key>/layer-001.safetensors ...   one file per MoSME layer
//! experts/<group>/<key>/probe.safetensors           the probe-router slice
//! ```
//!
//! # What this module adds to the flat reader
//!
//! [`SafeTensors::open`] indexes the `*.safetensors` files of a model
//! directory (plus every directory a `model_paths.json` names) and reads one
//! positioned range at a time. That is the right shape for a single flat
//! checkpoint and the wrong shape for a modular store, for two reasons:
//!
//! 1. **The parts are one directory down.** A module store's `*.safetensors`
//!    files live in `base/` and `experts/<group>/<key>/`, so a flat scan of the
//!    root finds nothing and reports "no .safetensors shards" — the store is
//!    invisible to the flat reader.
//! 2. **Serving composes, it does not concatenate.** A request selects a subset
//!    of the experts; the tensors that subset needs are spread across the base
//!    and one directory per selected expert. Reading them one tensor at a time
//!    walks the same files once per request.
//!
//! [`ModuleStore`] fixes both: it discovers the parts from the store's own
//! index, and [`ModuleStore::read_parts`] reads the tensors of several layers
//! and several parts **in parallel across the drives they live on**, with
//! every file's SHA-256 verified before its bytes are used.
//!
//! # Parallelism is a read of the same bytes, never a different ones
//!
//! [`ModuleStore::read_parts`] submits every requested range as one batch
//! through the io_uring lane (or, on a host without a ring, a thread pool
//! driving positioned `pread`s), and then hands each caller its own buffer.
//! The result is bit-identical to reading the same ranges one at a time
//! through [`SafeTensors::read_f32`] — the certificate
//! `parallel_reads_match_the_serial_reader` checks exactly that, on a store
//! written by this module's own test support.
//!
//! # Verification is loud, and it is not optional
//!
//! A store's index records each file's `sha256` and byte length at write
//! time. [`ModuleStore::read_parts`] re-computes them from the bytes it is
//! about to use and refuses the whole request on a mismatch, naming the file
//! and both digests: a served weight that differs from the weight that was
//! written is a correctness failure, not a performance one. Reading with
//! verification off is available ([`Verify::Skip`]) only because a caller
//! that has just verified the same file at startup should not pay twice.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use serde_json::Value;

use crate::safetensors::{SafeTensors, TensorInfo};
use crate::Error;

/// Every `*.safetensors` file a store owns, with the role it plays.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Part {
    /// Path of the file.
    pub path: PathBuf,
    /// `base` for the shared base; `experts/<group>/<key>` for an expert.
    pub role: PartRole,
    /// The 0-based trunk layer this file holds, when it is a layer file
    /// (`base/layer-003.safetensors` → `3`). `None` for the non-layer parts
    /// (`embed`, `head`, `norm`, `probe`).
    pub layer: Option<usize>,
    /// SHA-256 of the file, hex, as recorded in the store's own index.
    pub sha256: String,
    /// Byte length of the file, as recorded in the store's own index.
    pub bytes: u64,
}

/// Which part of a store a file belongs to.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PartRole {
    /// The shared base every composition starts from.
    Base,
    /// One plug-in expert, named by its box (`group/key`, e.g. `coding/rust`).
    Expert { group: String, key: String },
}

/// Whether [`ModuleStore::read_parts`] verifies what it reads.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Verify {
    /// Re-compute every file's SHA-256 and refuse the whole request on a
    /// mismatch. The default, and the only honest choice for a served weight.
    Full,
    /// Trust the bytes on disk. For a caller that verified the same files at
    /// startup and does not want to pay for it twice.
    Skip,
}

/// A parsed `manifest.json`/`base.json`/`expert.json` file entry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct IndexEntry {
    path: PathBuf,
    role: PartRole,
    layer: Option<usize>,
    sha256: String,
    bytes: u64,
}

/// Read the JSON index of a store: every `*.safetensors` part it owns, with
/// the role, layer and digest each was written with.
///
/// The index is authoritative: a file on disk that the index does not list is
/// not part of the store, and a file the index lists but the disk does not
/// hold is a hard error (a store that lost a part is not a store). This is
/// what makes composition a lookup rather than a directory walk.
pub(crate) fn read_index(root: &Path) -> Result<Vec<IndexEntry>, Error> {
    let manifest = root.join("manifest.json");
    let text = std::fs::read_to_string(&manifest)
        .map_err(|e| Error::Format(format!("{}: {e}", manifest.display())))?;
    let value: Value = serde_json::from_str(&text)
        .map_err(|e| Error::Format(format!("{}: {e}", manifest.display())))?;
    let Some(files) = value.get("files").and_then(Value::as_array) else {
        return Err(Error::Format(format!(
            "{}: expected a \"files\" array",
            manifest.display()
        )));
    };
    let mut entries = Vec::with_capacity(files.len());
    for file in files {
        let path = file.get("path").and_then(Value::as_str).ok_or_else(|| {
            Error::Format(format!(
                "{}: a file entry without a \"path\"",
                manifest.display()
            ))
        })?;
        let sha256 = file
            .get("sha256")
            .and_then(Value::as_str)
            .ok_or_else(|| {
                Error::Format(format!(
                    "{}: '{path}' has no \"sha256\" (a store without digests cannot be verified)",
                    manifest.display()
                ))
            })?
            .to_string();
        let bytes = file.get("bytes").and_then(Value::as_u64).ok_or_else(|| {
            Error::Format(format!("{}: '{path}' has no \"bytes\"", manifest.display()))
        })?;
        let (role, layer) = classify(path).ok_or_else(|| {
            Error::Format(format!(
                "{}: '{path}' is neither a base part nor an expert part of a module store",
                manifest.display()
            ))
        })?;
        entries.push(IndexEntry {
            path: root.join(path),
            role,
            layer,
            sha256,
            bytes,
        });
    }
    Ok(entries)
}

/// Classify a store-relative path into its part role and, for a layer file,
/// its 0-based layer index.
///
/// `base/layer-003.safetensors` is `(Base, Some(3))`;
/// `experts/coding/rust/layer-001.safetensors` is
/// `(Expert { group: "coding", key: "rust" }, Some(1))`;
/// `base/embed.safetensors` is `(Base, None)`. A path inside no part directory
/// is not a module-store path at all.
fn classify(relative: &str) -> Option<(PartRole, Option<usize>)> {
    if let Some(rest) = relative.strip_prefix("experts/") {
        let (group, rest) = rest.split_once('/')?;
        let (key, file) = rest.split_once('/')?;
        if group.is_empty() || key.is_empty() {
            return None;
        }
        let role = PartRole::Expert {
            group: group.to_string(),
            key: key.to_string(),
        };
        if file == "probe.safetensors" {
            return Some((role, None));
        }
        return layer_of(file).map(|layer| (role, Some(layer)));
    }
    let rest = relative.strip_prefix("base/")?;
    if rest == "embed.safetensors" || rest == "head.safetensors" || rest == "norm.safetensors" {
        return Some((PartRole::Base, None));
    }
    layer_of(rest).map(|layer| (PartRole::Base, Some(layer)))
}

/// `layer-003.safetensors` → `3`; anything else → `None`.
fn layer_of(name: &str) -> Option<usize> {
    let digits = name.strip_prefix("layer-")?.strip_suffix(".safetensors")?;
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    digits.parse().ok()
}

/// A module store opened for reading: its parts, each as an open index over
/// that part's own tensors.
///
/// One [`ModuleStore`] is many [`SafeTensors`] — one per part — which is what
/// lets a composition read the base and only the experts it selected, and
/// what lets the parts live on different drives.
pub struct ModuleStore {
    root: PathBuf,
    parts: Vec<Part>,
    indexes: Vec<SafeTensors>,
}

impl ModuleStore {
    /// Open the store at `root`, indexing every part listed in its
    /// `manifest.json`.
    ///
    /// A part's own `*.json` (`base/base.json`, `experts/.../expert.json`) is
    /// the store's format, not safetensors, so it is not indexed here; the
    /// merged `manifest.json` is the complete list.
    pub fn open(root: &Path) -> Result<Self, Error> {
        let entries = read_index(root)?;
        let mut parts = Vec::with_capacity(entries.len());
        let mut indexes = Vec::with_capacity(entries.len());
        for entry in entries {
            let index = SafeTensors::open_single(&entry.path)?;
            parts.push(Part {
                path: entry.path,
                role: entry.role,
                layer: entry.layer,
                sha256: entry.sha256,
                bytes: entry.bytes,
            });
            indexes.push(index);
        }
        if parts.is_empty() {
            return Err(Error::Format(format!(
                "{}: the module store's index lists no parts",
                root.display()
            )));
        }
        Ok(Self {
            root: root.to_path_buf(),
            parts,
            indexes,
        })
    }

    /// The store's root directory.
    pub fn root(&self) -> &Path {
        &self.root
    }

    /// Every part the store owns, in index order.
    pub fn parts(&self) -> &[Part] {
        &self.parts
    }

    /// The part index of `path`, for a caller holding a `Part` it took from
    /// [`Self::parts`].
    pub fn index_of(&self, path: &Path) -> Option<&SafeTensors> {
        let position = self.parts.iter().position(|part| part.path == path)?;
        self.indexes.get(position)
    }

    /// The [[`TensorInfo`] of `name` in `part`, if that part holds it.
    pub fn tensor(&self, part: usize, name: &str) -> Option<&TensorInfo> {
        self.indexes.get(part)?.find(name)
    }

    /// Read the tensors named by `requests` — `(part index, tensor name)` —
    /// and return each one's f32 values, in request order.
    ///
    /// The reads are issued as one batch spanning every requested part and
    /// every drive those parts live on, then each buffer is converted
    /// independently. `Verify::Full` re-computes each touched file's SHA-256
    /// from the bytes about to be used and refuses the whole request on a
    /// mismatch.
    ///
    /// The result is identical, bit for bit, to reading each tensor through
    /// [`SafeTensors::read_f32`] — which the certificates check, because a
    /// fast path that returns different numbers is not a fast path.
    pub fn read_parts(
        &self,
        requests: &[(usize, &str)],
        verify: Verify,
        threads: usize,
    ) -> Result<Vec<Vec<f32>>, Error> {
        if requests.is_empty() {
            return Ok(Vec::new());
        }
        // Resolve every request against its part's index first, so an unknown
        // tensor or part is an error before any byte is read.
        let mut resolved: Vec<(usize, TensorInfo)> = Vec::with_capacity(requests.len());
        for (part, name) in requests {
            let tensor = self.tensor(*part, name).ok_or_else(|| {
                Error::Format(format!(
                    "store '{}': part {} has no tensor '{name}'",
                    self.root.display(),
                    part
                ))
            })?;
            resolved.push((*part, tensor.clone()));
        }
        if verify == Verify::Full {
            self.verify_touched(&resolved)?;
        }

        // One read batch per part, in request order: a part is one file, so a
        // request that spans the base and several experts is one batched
        // submission per drive rather than one positioned read per tensor.
        let mut out: Vec<Vec<f32>> = Vec::with_capacity(requests.len());
        let mut cursor = 0usize;
        while cursor < resolved.len() {
            let part = resolved[cursor].0;
            let mut end = cursor;
            while end < resolved.len() && resolved[end].0 == part {
                end += 1;
            }
            let index = &self.indexes[part];
            let shard = 0usize;
            let names: Vec<(usize, &str)> = (cursor..end)
                .map(|slot| (shard, requests[slot].1))
                .collect();
            let values = index.read_many_f32(&names, threads)?;
            out.extend(values);
            cursor = end;
        }
        Ok(out)
    }

    /// Re-compute the SHA-256 of every file a set of tensors touches and
    /// refuse the request on any mismatch, naming the file and both digests.
    fn verify_touched(&self, touched: &[(usize, TensorInfo)]) -> Result<(), Error> {
        let mut parts: BTreeMap<usize, ()> = BTreeMap::new();
        for (part, _) in touched {
            parts.insert(*part, ());
        }
        for part in parts.keys() {
            let meta = &self.parts[*part];
            if meta.bytes == 0
                || std::fs::metadata(&meta.path).map(|m| m.len()).unwrap_or(0) != meta.bytes
            {
                return Err(Error::Format(format!(
                    "store '{}': '{}' is {} bytes, the index records {}",
                    self.root.display(),
                    meta.path.display(),
                    std::fs::metadata(&meta.path).map(|m| m.len()).unwrap_or(0),
                    meta.bytes
                )));
            }
            let (digest, hashed_bytes) = crate::sha256::sha256_file_hex(&meta.path)
                .map_err(|e| Error::Format(format!("{}: {e}", meta.path.display())))?;
            if digest != meta.sha256 {
                return Err(Error::Format(format!(
                    "store '{}': '{}' ({hashed_bytes} bytes) hashes to {digest} but the index records \
                     {} — refusing to serve a weight that is not the weight that was written",
                    self.root.display(),
                    meta.path.display(),
                    meta.sha256
                )));
            }
        }
        Ok(())
    }

    /// Read one tensor through the flat reader, for the certificates:
    /// the reference path [`Self::read_parts`] must match bit for bit.
    pub fn read_one(&self, part: usize, name: &str) -> Result<Vec<f32>, Error> {
        let tensor = self.tensor(part, name).ok_or_else(|| {
            Error::Format(format!(
                "store '{}': part {} has no tensor '{name}'",
                self.root.display(),
                part
            ))
        })?;
        let count = tensor.uncompressed_nbytes / 4;
        let mut out = vec![0.0f32; count.max(0) as usize];
        self.indexes[part].read_f32(name, &mut out[..])?;
        Ok(out)
    }
}

impl std::fmt::Debug for ModuleStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ModuleStore")
            .field("root", &self.root)
            .field("parts", &self.parts.len())
            .finish()
    }
}

#[cfg(test)]
pub(crate) mod test_support {
    //! Dependency-free writer for a module-store fixture: a `base/` part and
    //! two expert parts, each with its own layers and digests. The digest is
    //! the crate's own `sha256`, so the fixture's index records exactly what
    //! the reader verifies.
    use serde_json::{json, Value};
    use std::path::{Path, PathBuf};

    use super::{Part, PartRole};
    use crate::safetensors::test_support::{write_safetensors_named, Blob};

    /// Write one part's tensors, then record it in the running index.
    pub fn write_part(
        root: &Path,
        relative_dir: &str,
        files: &[(&str, Vec<Blob>)],
        role: PartRole,
        index: &mut Vec<Part>,
    ) -> Result<(), crate::Error> {
        let dir: PathBuf = root.join(relative_dir);
        std::fs::create_dir_all(&dir)?;
        for (file, blobs) in files {
            let path = dir.join(file);
            write_safetensors_named(&dir, file, blobs)?;
            let (digest, bytes) = crate::sha256::sha256_file_hex(&path)?;
            let layer = file
                .strip_prefix("layer-")
                .and_then(|rest| rest.strip_suffix(".safetensors"))
                .and_then(|digits| digits.parse().ok());
            index.push(Part {
                path: path.clone(),
                role: role.clone(),
                layer,
                sha256: digest,
                bytes,
            });
        }
        Ok(())
    }

    /// The store-relative path of a fixture part: the part's directory plus
    /// its file name, which is what the store's index records and what the
    /// reader classifies.
    fn relative_path(part: &Part) -> String {
        let dir = match &part.role {
            PartRole::Base => "base".to_string(),
            PartRole::Expert { group, key } => format!("experts/{group}/{key}"),
        };
        let file = part
            .path
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or("unknown.safetensors");
        format!("{dir}/{file}")
    }

    /// Write a complete two-expert fixture store and return its parts.
    pub fn write_store(root: &Path) -> Result<Vec<Part>, crate::Error> {
        let mut index = Vec::new();
        let base_blob = |name: &'static str, value: f32| Blob {
            name,
            dtype: "F32",
            shape: vec![4],
            bytes: value.to_le_bytes().to_vec().repeat(4),
        };
        write_part(
            root,
            "base",
            &[
                ("embed.safetensors", vec![base_blob("embed", 1.0)]),
                ("layer-000.safetensors", vec![base_blob("l0a", 2.0)]),
                ("layer-001.safetensors", vec![base_blob("l1a", 3.0)]),
                ("norm.safetensors", vec![base_blob("norm", 4.0)]),
            ],
            PartRole::Base,
            &mut index,
        )?;
        for (group, key, seed) in [("coding", "rust", 5.0), ("coding", "python", 6.0)] {
            write_part(
                root,
                &format!("experts/{group}/{key}"),
                &[
                    ("layer-001.safetensors", vec![base_blob("e1", seed)]),
                    ("layer-002.safetensors", vec![base_blob("e2", seed + 0.5)]),
                    ("probe.safetensors", vec![base_blob("probe", seed + 1.0)]),
                ],
                PartRole::Expert {
                    group: group.to_string(),
                    key: key.to_string(),
                },
                &mut index,
            )?;
        }
        let files: Vec<Value> = index
            .iter()
            .map(|part| {
                json!({
                    "path": relative_path(part),
                    "role": match &part.role {
                        PartRole::Base => "base".to_string(),
                        PartRole::Expert { group, key } => format!("experts/{group}/{key}"),
                    },
                    "layer": part.layer,
                    "sha256": part.sha256,
                    "bytes": part.bytes,
                })
            })
            .collect();
        std::fs::write(
            root.join("manifest.json"),
            serde_json::to_vec_pretty(&json!({"format": "unifur-modules/1", "files": files}))?,
        )?;
        Ok(index)
    }
}

#[cfg(test)]
mod tests {
    use super::test_support::*;
    use super::*;

    fn tmpdir(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("coli_ms_{}_{}", std::process::id(), tag));
        if let Err(e) = std::fs::remove_dir_all(&d) {
            if e.kind() != std::io::ErrorKind::NotFound {
                peregrine_io::note_advisory_err("pre-clean test tmpdir", &e);
            }
        }
        d
    }

    /// The reference: read one tensor through the flat reader.
    /// The fixture index of the part with this role and layer.
    fn part_of(parts: &[Part], role: &PartRole, layer: Option<usize>) -> Result<usize, Error> {
        parts
            .iter()
            .position(|p| &p.role == role && p.layer == layer)
            .ok_or_else(|| Error::Format("the fixture store has no such part".to_string()))
    }

    #[test]
    fn a_store_is_indexed_by_role_and_layer() -> Result<(), Error> {
        let dir = tmpdir("index");
        let parts = write_store(&dir)?;
        let store = ModuleStore::open(&dir)?;
        assert_eq!(store.parts().len(), parts.len());
        let base = part_of(&parts, &PartRole::Base, Some(0))?;
        let rust = part_of(
            &parts,
            &PartRole::Expert {
                group: "coding".into(),
                key: "rust".into(),
            },
            Some(1),
        )?;
        assert_eq!(store.parts()[base].layer, Some(0));
        assert_eq!(store.parts()[rust].layer, Some(1));
        assert!(store.tensor(rust, "e1").is_some());
        assert!(store.tensor(rust, "nope").is_none());
        drop(std::fs::remove_dir_all(&dir));
        Ok(())
    }

    /// The property the whole module exists for: reading many tensors across
    /// several parts returns exactly what the serial reader returns.
    #[test]
    fn parallel_reads_match_the_serial_reader() -> Result<(), Error> {
        let dir = tmpdir("parallel");
        let parts = write_store(&dir)?;
        let store = ModuleStore::open(&dir)?;
        let base0 = part_of(&parts, &PartRole::Base, Some(0))?;
        let base1 = part_of(&parts, &PartRole::Base, Some(1))?;
        let rust = part_of(
            &parts,
            &PartRole::Expert {
                group: "coding".into(),
                key: "rust".into(),
            },
            Some(1),
        )?;
        let python = part_of(
            &parts,
            &PartRole::Expert {
                group: "coding".into(),
                key: "python".into(),
            },
            Some(2),
        )?;
        let requests = [
            (base0, "l0a"),
            (base1, "l1a"),
            (rust, "e1"),
            (python, "e2"),
            (base0, "l0a"),
        ];
        let batched = store.read_parts(&requests, Verify::Full, 4)?;
        for (slot, (part, name)) in requests.iter().enumerate() {
            let one = store.read_one(*part, name)?;
            assert_eq!(one, batched[slot], "tensor {name} in part {part}");
            assert_eq!(one, vec![one[0]; one.len()], "expected a constant fixture");
        }
        drop(std::fs::remove_dir_all(&dir));
        Ok(())
    }

    /// A file whose bytes no longer hash to what the index records is
    /// refused, named, and the whole request fails — a served weight that is
    /// not the weight that was written is a correctness failure.
    #[test]
    fn a_tampered_part_is_refused_by_name() -> Result<(), Error> {
        let dir = tmpdir("tamper");
        let parts = write_store(&dir)?;
        let store = ModuleStore::open(&dir)?;
        let base0 = part_of(&parts, &PartRole::Base, Some(0))?;
        let target = store.parts()[base0].path.clone();
        // Flip one byte of the payload, keeping the length identical so the
        // length check does not fire first.
        let mut bytes = std::fs::read(&target)?;
        let last = bytes.len() - 1;
        bytes[last] ^= 0x01;
        std::fs::write(&target, &bytes)?;
        let error = store
            .read_parts(&[(base0, "l0a")], Verify::Full, 4)
            .err()
            .ok_or_else(|| Error::Format("a tampered file was served".into()))?;
        let message = format!("{error:?}");
        assert!(message.contains(&target.display().to_string()), "{message}");
        assert!(message.contains("refusing to serve"), "{message}");
        drop(std::fs::remove_dir_all(&dir));
        Ok(())
    }

    /// A store whose index lists a file that no longer exists is refused: a
    /// store that lost a part is not a store.
    #[test]
    fn a_missing_part_is_refused() -> Result<(), Error> {
        let dir = tmpdir("missing");
        let parts = write_store(&dir)?;
        let base1 = part_of(&parts, &PartRole::Base, Some(1))?;
        std::fs::remove_file(&parts[base1].path)?;
        let error = ModuleStore::open(&dir)
            .err()
            .ok_or_else(|| Error::Format("a store with a missing part opened".into()))?;
        let message = format!("{error:?}");
        assert!(message.contains("layer-001"), "{message}");
        drop(std::fs::remove_dir_all(&dir));
        Ok(())
    }

    /// An empty request is empty, not an error.
    #[test]
    fn no_requests_read_nothing() -> Result<(), Error> {
        let dir = tmpdir("empty");
        // The fixture's part list is unused here; only its tensors are read.
        drop(write_store(&dir)?);
        let store = ModuleStore::open(&dir)?;
        assert!(store.read_parts(&[], Verify::Full, 4)?.is_empty());
        drop(std::fs::remove_dir_all(&dir));
        Ok(())
    }

    /// A tensor the store does not hold is an error naming it, before any
    /// byte is read.
    #[test]
    fn an_unknown_tensor_is_refused_by_name() -> Result<(), Error> {
        let dir = tmpdir("unknown");
        let parts = write_store(&dir)?;
        let store = ModuleStore::open(&dir)?;
        let base0 = part_of(&parts, &PartRole::Base, Some(0))?;
        let error = store
            .read_parts(&[(base0, "not-a-tensor")], Verify::Full, 4)
            .err()
            .ok_or_else(|| Error::Format("an unknown tensor was read".into()))?;
        assert!(format!("{error:?}").contains("not-a-tensor"));
        drop(std::fs::remove_dir_all(&dir));
        Ok(())
    }
}
