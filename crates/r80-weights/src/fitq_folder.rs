// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.1 — Reader for FITQ 2.0 checkpoints (a folder of safetensors), verified against their own checksums.

//! `fitq_manifest.json` has a record per tensor: how it is coded and under which names its parts stand in the
//! safetensors files. It carries a checksum of itself and one per tensor. Files that are not there only matter when
//! one of their tensors is read, so a folder may hold a part of a model.

use std::collections::BTreeMap;
use std::fmt;
use std::marker::PhantomData;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail, ensure};
use serde::Deserialize;
use serde::de::{Deserializer, MapAccess, Visitor};
use serde_json::Value;
use sha2::{Digest, Sha256};

use crate::st_reader::RawSafetensorsStore;

pub(crate) const MANIFEST: &str = "fitq_manifest.json";
/// The folder in a FITQ 2.0 folder with the tensors that stay as released.
pub(crate) const RELEASED: &str = "released";
const VERSION: u32 = 2;
const TILE_ORDER: &str = "input_major";
const SIGNATURE_KEY: &[u8] = b"\"signature\":\"";

/// A JSON object that must not name a key twice.
struct UniqueMap<T>(BTreeMap<String, T>);

impl<'de, T: Deserialize<'de>> Deserialize<'de> for UniqueMap<T> {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct Entries<T>(PhantomData<T>);
        impl<'de, T: Deserialize<'de>> Visitor<'de> for Entries<T> {
            type Value = UniqueMap<T>;

            fn expecting(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("an object")
            }

            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Self::Value, A::Error> {
                let mut out = BTreeMap::new();
                while let Some((key, value)) = map.next_entry::<String, T>()? {
                    if out.contains_key(&key) {
                        return Err(serde::de::Error::custom(format!(
                            "key '{key}' occurs twice"
                        )));
                    }
                    out.insert(key, value);
                }
                Ok(UniqueMap(out))
            }
        }
        deserializer.deserialize_map(Entries(PhantomData))
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Manifest {
    format: String,
    version: u32,
    tile_order: String,
    meta: Meta,
    tensors: UniqueMap<FolderRecord>,
}

#[derive(Deserialize)]
struct Meta {
    names: Names,
    shards: Vec<Shard>,
    tensor_sha256: UniqueMap<String>,
    weights_sha256: String,
    signature: String,
    /// Set in files that were cut to try an engine out.
    trim: Option<Value>,
    #[serde(default)]
    required_features: Vec<String>,
}

/// The names of a layer's experts: `{layers}{l}.{experts}.{e}.gate_up` and `.down`.
#[derive(Deserialize)]
struct Names {
    layers: String,
    experts: String,
}

#[derive(Deserialize)]
struct Shard {
    file: String,
    bytes: u64,
}

/// How a tensor is stored. Which fields are set depends on `kind` (FORMAT.md §1.3).
#[derive(Deserialize)]
pub(crate) struct FolderRecord {
    pub(crate) kind: String,
    pub(crate) shape: Vec<usize>,
    /// Part to safetensors name.
    parts: BTreeMap<String, String>,
    shard: usize,
    pub(crate) code: Option<String>,
    pub(crate) unit: Option<f64>,
    pub(crate) rot_in: Option<usize>,
    pub(crate) rot_out: Option<usize>,
    pub(crate) sign_in: Option<String>,
    pub(crate) block: Option<usize>,
    tile_order: Option<String>,
}

/// The verified bytes of one tensor, by part.
pub(crate) struct FitqBytes(BTreeMap<String, Vec<u8>>);

impl FitqBytes {
    pub(crate) fn part(&self, name: &str) -> Result<&[u8]> {
        self.0
            .get(name)
            .map(Vec::as_slice)
            .with_context(|| format!("FITQ tensor has no part '{name}'"))
    }
}

pub(crate) struct FitqFolder {
    dir: PathBuf,
    names: Names,
    records: BTreeMap<String, FolderRecord>,
    sha256: BTreeMap<String, String>,
    weights_sha256: String,
    /// The file of each shard, if it is there.
    shards: Vec<(String, Option<RawSafetensorsStore>)>,
}

impl FitqFolder {
    /// Opens a folder and checks its manifest and the sizes of its files. Tensors are checked in [`Self::read`].
    pub(crate) fn open(dir: &Path) -> Result<Self> {
        let path = dir.join(MANIFEST);
        std::fs::read_to_string(&path)
            .map_err(anyhow::Error::from)
            .and_then(|text| Self::parse(dir, &text))
            .with_context(|| format!("FITQ manifest '{}'", path.display()))
    }

    fn parse(dir: &Path, text: &str) -> Result<Self> {
        let manifest: Manifest = serde_json::from_str(text)?;
        let meta = manifest.meta;
        ensure!(
            manifest.format == "FITQ" && manifest.version == VERSION,
            "format {} {}, expected FITQ {VERSION}",
            manifest.format,
            manifest.version
        );
        check_signature(text, &meta.signature)?;
        ensure!(meta.trim.is_none(), "holds a cut model");
        ensure!(
            meta.required_features.is_empty(),
            "needs the unknown features {:?}",
            meta.required_features
        );
        let (UniqueMap(records), UniqueMap(sha256)) = (manifest.tensors, meta.tensor_sha256);
        ensure!(
            records.keys().eq(sha256.keys()),
            "checksums and tensors name different tensors"
        );
        for (name, record) in &records {
            ensure!(
                record.kind != "packed" || record.tile_order.as_deref() == Some(TILE_ORDER),
                "'{name}' has its tiles in the order {:?}, expected {TILE_ORDER}",
                record.tile_order
            );
        }
        ensure!(
            manifest.tile_order == TILE_ORDER,
            "tile order {}",
            manifest.tile_order
        );
        let open = |Shard { file, bytes }: Shard| -> Result<_> {
            ensure!(
                Path::new(&file).components().count() == 1 && file.ends_with(".safetensors"),
                "'{file}' is not the name of a safetensors file"
            );
            let path = dir.join(&file);
            if !path.is_file() {
                return Ok((file, None));
            }
            let size = path.metadata()?.len();
            ensure!(size == bytes, "'{file}' has {size} bytes, not {bytes}");
            Ok((file, Some(RawSafetensorsStore::open(&path)?)))
        };
        Ok(Self {
            dir: dir.to_path_buf(),
            names: meta.names,
            records,
            sha256,
            weights_sha256: meta.weights_sha256,
            shards: meta.shards.into_iter().map(open).collect::<Result<_>>()?,
        })
    }

    /// Identifies the weights, however they are divided into files.
    pub(crate) fn weights_sha256(&self) -> &str {
        &self.weights_sha256
    }

    /// The name of a matrix (`gate_up` or `down`) of a routed expert.
    pub(crate) fn expert_name(&self, layer: usize, expert: usize, matrix: &str) -> String {
        let Names { layers, experts } = &self.names;
        format!("{layers}{layer}.{experts}.{expert}.{matrix}")
    }

    pub(crate) fn record(&self, name: &str) -> Result<&FolderRecord> {
        self.records
            .get(name)
            .with_context(|| format!("'{}' has no tensor '{name}'", self.dir.display()))
    }

    /// Reads one tensor and checks it against its checksum.
    pub(crate) fn read(&self, name: &str) -> Result<FitqBytes> {
        let record = self.record(name)?;
        let (file, store) = self
            .shards
            .get(record.shard)
            .with_context(|| format!("'{name}' stands in file {}", record.shard))?;
        let store = store.as_ref().with_context(|| {
            format!(
                "'{file}', which holds '{name}', is not in '{}'",
                self.dir.display()
            )
        })?;
        let (mut parts, mut sum) = (BTreeMap::new(), Sha256::new());
        for (part, tensor) in &record.parts {
            let bytes = store.read_tensor(tensor)?;
            sum.update(&bytes);
            parts.insert(part.clone(), bytes);
        }
        ensure!(
            Some(&hex(&sum.finalize())) == self.sha256.get(name),
            "'{name}' of '{file}' is damaged: its checksum does not match"
        );
        Ok(FitqBytes(parts))
    }
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// The checksum that the manifest carries of itself: of its text with zeros in the place of the checksum.
fn check_signature(text: &str, signature: &str) -> Result<()> {
    let bytes = text.as_bytes();
    let mut found = bytes
        .windows(SIGNATURE_KEY.len())
        .enumerate()
        .filter(|(_, w)| *w == SIGNATURE_KEY)
        .map(|(at, _)| at + SIGNATURE_KEY.len());
    let (Some(at), None) = (found.next(), found.next()) else {
        bail!("does not carry exactly one signature");
    };
    ensure!(
        signature.len() == 64 && bytes.get(at..at + 64) == Some(signature.as_bytes()),
        "its signature is misplaced"
    );
    let mut sum = Sha256::new();
    sum.update(&bytes[..at]);
    sum.update([b'0'; 64]);
    sum.update(&bytes[at + 64..]);
    ensure!(
        hex(&sum.finalize()) == signature,
        "is damaged: its signature does not match"
    );
    Ok(())
}

#[cfg(test)]
pub(crate) mod tests {
    use serde_json::{Map, json};

    use super::*;

    /// Name, record without parts, parts.
    pub(crate) type Tensor = (String, Value, Vec<(&'static str, Vec<u8>)>);
    /// Name, dtype, shape and bytes.
    pub(crate) type Stored = (String, &'static str, Vec<usize>, Vec<u8>);

    pub(crate) fn write_safetensors(path: &Path, tensors: &[Stored]) {
        let (mut header, mut data) = (Map::new(), Vec::new());
        for (name, dtype, shape, bytes) in tensors {
            let span = [data.len(), data.len() + bytes.len()];
            header.insert(
                name.clone(),
                json!({"dtype": dtype, "shape": shape, "data_offsets": span}),
            );
            data.extend_from_slice(bytes);
        }
        let header = Value::Object(header).to_string();
        let mut out = (header.len() as u64).to_le_bytes().to_vec();
        out.extend(header.into_bytes());
        out.extend(data);
        std::fs::write(path, out).unwrap();
    }

    /// A folder with GLM's names, see [`write_folder_as`].
    pub(crate) fn write_folder(dir: &Path, shards: &[Vec<Tensor>]) {
        write_folder_as(dir, shards, ["model.language_model.layers.", "mlp.experts"]);
    }

    /// Writes a folder with one file per entry of `shards`. Every part is stored as bytes under its own name. The
    /// experts are called `{layers}{l}.{experts}.{e}`.
    pub(crate) fn write_folder_as(
        dir: &Path,
        shards: &[Vec<Tensor>],
        [layers, experts]: [&str; 2],
    ) {
        let (mut records, mut sums, mut files) = (Map::new(), Map::new(), Vec::new());
        for (i, tensors) in shards.iter().enumerate() {
            let file = format!("model-{:05}-of-{:05}.safetensors", i + 1, shards.len());
            let mut stored = Vec::new();
            for (name, record, parts) in tensors {
                let mut parts: Vec<_> = parts.iter().collect();
                parts.sort_by_key(|p| p.0);
                let (mut names, mut sum) = (Map::new(), Sha256::new());
                for (part, bytes) in parts {
                    let own = format!("{name}.{part}");
                    names.insert((*part).into(), json!(own));
                    sum.update(bytes);
                    stored.push((own, "U8", vec![bytes.len()], bytes.clone()));
                }
                let mut record = record.clone();
                record["parts"] = Value::Object(names);
                record["shard"] = json!(i);
                records.insert(name.clone(), record);
                sums.insert(name.clone(), json!(hex(&sum.finalize())));
            }
            let path = dir.join(&file);
            write_safetensors(&path, &stored);
            files.push(json!({"file": file, "bytes": path.metadata().unwrap().len()}));
        }
        let names = json!({"layers": layers, "experts": experts, "embedding": "e", "head": "h"});
        let meta = json!({"names": names, "partial": null, "shards": files, "tensor_sha256": sums,
            "weights_sha256": "1".repeat(64), "signature": "0".repeat(64)});
        let text =
            json!({"format": "FITQ", "version": 2, "tile_order": "input_major", "meta": meta,
            "tensors": records})
            .to_string();
        let signed = text.replace(&"0".repeat(64), &hex(&Sha256::digest(&text)));
        std::fs::write(dir.join(MANIFEST), signed).unwrap();
    }

    struct Temp(PathBuf);

    impl Temp {
        fn new(tag: &str) -> Self {
            let dir = std::env::temp_dir().join(format!("fitq2-{tag}-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            Self(dir)
        }
    }

    impl Drop for Temp {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn sample(tag: &str) -> Temp {
        let dir = Temp::new(tag);
        let packed = json!({"kind": "packed", "shape": [16, 16], "code": "fq2", "tile_order": "input_major"});
        let parts = vec![("streams", vec![7; 64]), ("s_row", vec![1; 64])];
        let signs = json!({"kind": "signs", "shape": [16], "block": 16});
        write_folder(
            &dir.0,
            &[
                vec![("a".into(), packed, parts)],
                vec![("L0.in".into(), signs, vec![("bits", vec![5; 4])])],
            ],
        );
        dir
    }

    #[test]
    fn tensors_come_back_and_a_missing_file_only_matters_when_it_is_read() {
        let dir = sample("read");
        let folder = FitqFolder::open(&dir.0).unwrap();
        let a = folder.read("a").unwrap();
        assert_eq!(
            (a.part("streams").unwrap(), a.part("s_row").unwrap()),
            (&[7; 64][..], &[1; 64][..])
        );
        assert!(a.part("out_signs").is_err() && folder.read("b").is_err());
        assert_eq!(folder.read("L0.in").unwrap().part("bits").unwrap(), [5; 4]);
        std::fs::remove_file(dir.0.join("model-00002-of-00002.safetensors")).unwrap();
        let folder = FitqFolder::open(&dir.0).unwrap();
        assert!(folder.read("a").is_ok());
        let error = folder.read("L0.in").err().unwrap().to_string();
        assert!(
            error.contains("model-00002") && error.contains("is not in"),
            "{error}"
        );
    }

    #[test]
    fn damage_is_found() {
        let dir = sample("damage");
        let path = dir.0.join(MANIFEST);
        let good = std::fs::read(&path).unwrap();
        for at in (0..good.len()).step_by(29) {
            let mut bad = good.clone();
            bad[at] ^= 4;
            std::fs::write(&path, bad).unwrap();
            assert!(FitqFolder::open(&dir.0).is_err(), "byte {at}");
        }
        std::fs::write(&path, &good).unwrap();
        let path = dir.0.join("model-00001-of-00002.safetensors");
        let good = std::fs::read(&path).unwrap();
        let mut bad = good.clone();
        let last = bad.len() - 1;
        bad[last] ^= 1;
        std::fs::write(&path, bad).unwrap();
        let error = FitqFolder::open(&dir.0).unwrap().read("a").err().unwrap();
        assert!(error.to_string().contains("damaged"), "{error}");
        std::fs::write(&path, &good[..good.len() - 1]).unwrap();
        assert!(FitqFolder::open(&dir.0).is_err());
    }

    /// FITQ_VECTORS names `vectors_v2` of the official repository.
    #[test]
    #[ignore = "needs the official example files"]
    fn the_official_examples_read() {
        let root = PathBuf::from(std::env::var("FITQ_VECTORS").unwrap());
        for name in ["single", "sharded", "e2e_256x512"] {
            let folder = FitqFolder::open(&root.join(name)).unwrap();
            for tensor in folder.records.keys() {
                folder.read(tensor).unwrap();
            }
            println!(
                "{name}: {} tensors, weights {}",
                folder.records.len(),
                folder.weights_sha256
            );
        }
    }
}
