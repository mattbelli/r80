// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — A word table in pinned CPU RAM. A drafter looks up a handful of rows per round, so the
// cards read them over the bus and keep their own memory for context.

use std::os::unix::fs::MetadataExt;
use std::path::Path;
use std::sync::{Arc, Mutex, Weak};

use anyhow::{Context, Result, ensure};
use r80_ops::{DevicePtr, PinnedBuf};
use r80_weights::OnecwFile;

const TENSOR: &str = "embed_tokens.weight";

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
