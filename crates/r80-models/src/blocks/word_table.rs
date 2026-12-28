// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — A word table in pinned CPU RAM. A drafter looks up a handful of rows per round, so the
// cards read them over the bus and keep their own memory for context.

use std::os::unix::fs::MetadataExt;
use std::path::Path;
use std::sync::{Arc, Mutex, Weak};

use anyhow::{Context, Result, ensure};
use r80_ops::{DevicePtr, PinnedBuf};
use r80_plan::ModelConfig;
use r80_weights::{OnecwFile, WORD_TABLE_FILE, WeightArena};

const TENSOR: &str = "embed_tokens.weight";
const LOAD_THREADS: usize = 8;

/// `[words, hidden]` FP16, readable by every card of the process.
pub struct HostWordTable {
    rows: PinnedBuf<u8>,
}

impl HostWordTable {
    /// The table in `path`. The ranks of a process, and a model and its drafter that link to the same file, share one
    /// copy.
    pub fn open(path: &Path, words: usize, hidden: usize, threads: usize) -> Result<Arc<Self>> {
        static OPEN: Mutex<Vec<([u64; 2], Weak<HostWordTable>)>> = Mutex::new(Vec::new());
        let at = std::fs::metadata(path)
            .with_context(|| format!("no word table in {}", path.display()))?;
        let id = [at.dev(), at.ino()];
        let mut open = OPEN
            .lock()
            .map_err(|_| anyhow::anyhow!("another rank failed to load the word table"))?;
        open.retain(|(_, table)| table.strong_count() > 0);
        let known = open.iter().find(|(known, _)| *known == id);
        if let Some(table) = known.and_then(|(_, table)| table.upgrade()) {
            return Ok(table);
        }
        let file = OnecwFile::open(path)?;
        let bytes = table_bytes(&file, words, hidden)
            .with_context(|| format!("the word table in {}", path.display()))?;
        let mut rows = PinnedBuf::zeroed(bytes).with_context(|| {
            format!(
                "no room to pin {:.1} GB for the word table",
                bytes as f64 / 1e9
            )
        })?;
        file.read_tensor_into(TENSOR, &mut rows, threads)?;
        let table = Arc::new(Self { rows });
        open.push((id, Arc::downgrade(&table)));
        Ok(table)
    }

    pub fn device_ptr(&self) -> DevicePtr {
        self.rows.as_device_ptr()
    }
}

/// Where a model looks up its words: in CPU RAM if the pack has the table as a file of its own, else on the card.
pub struct WordTable {
    /// Null in a stage without a table.
    pub rows: DevicePtr,
    /// So many rows can be read. The model's own number of words may be larger, padded for its output head.
    pub words: i32,
    _host: Option<Arc<HostWordTable>>,
}

impl WordTable {
    pub fn of_pack(arena: &WeightArena, model: &ModelConfig) -> Result<Self> {
        let words = word_count(model.vocab_size, model.unpadded_vocab_size);
        let path = arena.pack_dir().join(WORD_TABLE_FILE);
        let host = if path.is_file() {
            let table = HostWordTable::open(&path, words, model.hidden_size, LOAD_THREADS)?;
            Some(table)
        } else {
            None
        };
        let rows = match &host {
            Some(table) => table.device_ptr(),
            None => arena
                .get_opt(TENSOR)
                .map_or(DevicePtr::null(), |(_, rows)| DevicePtr::from_raw(rows)),
        };
        Ok(Self {
            rows,
            words: i32::try_from(words)?,
            _host: host,
        })
    }
}

/// Words without the padding, for which 0 means that there is none.
fn word_count(padded: usize, unpadded: usize) -> usize {
    match unpadded {
        0 => padded,
        words => words.min(padded),
    }
}

/// Size of the table, if it has a row of `hidden` values for each of `words` words.
fn table_bytes(file: &OnecwFile, words: usize, hidden: usize) -> Result<usize> {
    let meta = file.tensor(TENSOR).context("is missing")?;
    ensure!(
        meta.dtype == "fp16" && meta.shape.len() == 2,
        "is {} {:?}",
        meta.dtype,
        meta.shape
    );
    let (have, width) = (meta.shape[0] as usize, meta.shape[1] as usize);
    ensure!(
        width == hidden && have >= words,
        "has {have} rows of {width}, needed are {words} of {hidden}"
    );
    Ok(have * width * 2)
}

#[cfg(test)]
mod tests {
    use super::*;
    use r80_weights::OnecwWriter;

    #[test]
    fn padding_has_no_rows() {
        assert_eq!(word_count(129_408, 129_280), 129_280);
        assert_eq!(word_count(129_280, 0), 129_280);
    }

    #[test]
    fn a_table_must_cover_the_words() -> Result<()> {
        let path = std::env::temp_dir().join(format!("word_table_{}.1cw", std::process::id()));
        let rows: Vec<u8> = (0..6 * 8 * 2).collect();
        let mut out = OnecwWriter::create(&path, 0, 1, 1, 1, "test", false, false)?;
        let (shape, bytes) = (vec![6, 8], rows.len() as u64);
        out.add_tensor(
            TENSOR,
            Some(&rows),
            "fp16",
            "row_major",
            shape,
            bytes,
            true,
            1.0,
            true,
        )?;
        out.finish()?;
        let file = OnecwFile::open(&path)?;
        // Rows behind the last word come from padding and are kept.
        assert_eq!(table_bytes(&file, 5, 8)?, rows.len());
        assert!(table_bytes(&file, 7, 8).is_err() && table_bytes(&file, 6, 16).is_err());
        for threads in [1, 3, 200] {
            let mut read = vec![0; rows.len()];
            file.read_tensor_into(TENSOR, &mut read, threads)?;
            assert_eq!(read, rows);
        }
        assert!(file.read_tensor_into(TENSOR, &mut [0; 8], 1).is_err());
        std::fs::remove_file(&path)?;
        Ok(())
    }
}
