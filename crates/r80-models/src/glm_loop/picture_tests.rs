// SPDX-License-Identifier: Apache-2.0
// 1CatRT 2.0.0 — Pictures on real cards: canvases and rows against what the official FP32 code makes of them.
//
//   ONECAT_GLM_PICTURES  folder with a safetensors file per picture: `rgb`, its `canvas` and the `rows` behind the tower
//   ONECAT_GLM_VISION    folder with `config.json` and the released tensors of the picture part, or a pack for as many
//                        cards
//   ONECAT_GLM_RANKS     cards that share the tower (default 1)

use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result, ensure};
use r80_ops::DeviceBuffer;
use r80_ops::DeviceMutPtr;
use r80_ops::mem as ops_mem;
use r80_vision::{GLM_MAX_IMAGE_TOKENS, GlmCanvas, GlmVisionTower, RgbImage};
use r80_weights::gguf_dequant::f16_to_f32;
use r80_weights::{SafetensorsSource, WeightSource, pack_glm_loop_vision, vision_tower_file};

use super::bench::{Card, Report, on_every_card, picture};

/// For the row in the middle. The official code moves it by 1.1 % if it computes in FP16, and by 4.4 % in BF16, the
/// format of the released weights. Single rows of plain background move by up to 50 % in either.
const LIMIT: f64 = 0.015;

fn folder(name: &str) -> Result<PathBuf> {
    let path = std::env::var(name).with_context(|| format!("{name} not set"))?;
    Ok(path.into())
}

struct Sample {
    name: String,
    rgb: RgbImage,
    canvas: RgbImage,
    rows: Vec<f32>,
}

impl Sample {
    fn open(path: &Path) -> Result<Self> {
        let file = SafetensorsSource::open(path)?;
        let rows = file.read_tensor_vec("rows")?;
        let value = |b: &[u8; 4]| f32::from_le_bytes(*b);
        Ok(Self {
            name: path
                .file_stem()
                .unwrap_or_default()
                .to_string_lossy()
                .into(),
            rgb: picture(&file, "rgb")?,
            canvas: picture(&file, "canvas")?,
            rows: rows.as_chunks::<4>().0.iter().map(value).collect(),
        })
    }

    /// All pictures of the folder, small ones first.
    fn all() -> Result<Vec<Self>> {
        let mut samples = std::fs::read_dir(folder("ONECAT_GLM_PICTURES")?)?
            .map(|entry| Self::open(&entry?.path()))
            .collect::<Result<Vec<_>>>()?;
        samples.sort_by_key(|s| s.rows.len());
        ensure!(!samples.is_empty(), "no pictures");
        Ok(samples)
    }

    fn compare_canvas(&self, report: &mut Report) -> Result<()> {
        let plan = GlmCanvas::plan(self.rgb.height, self.rgb.width, GLM_MAX_IMAGE_TOKENS)?;
        let started = Instant::now();
        let ours = plan.draw(&self.rgb)?;
        let ms = started.elapsed().as_secs_f64() * 1e3;
        let same_size = (ours.width, ours.height) == (self.canvas.width, self.canvas.height);
        let off = ours.data.iter().zip(&self.canvas.data);
        let off: Vec<u8> = off.map(|(a, b)| a.abs_diff(*b)).collect();
        let largest = off.iter().max().copied().unwrap_or(0);
        let changed = off.iter().filter(|&&d| d > 0).count() as f64 / off.len() as f64;
        let line = format!(
            "{} canvas {} x {}: {:.2} % of the bytes differ, by {largest} at most, {ms:.0} ms",
            self.name,
            ours.width,
            ours.height,
            changed * 100.0
        );
        report.note(same_size && largest == 0, line);
        Ok(())
    }
}

/// A tower on its card with memory for the largest picture.
struct Bench<'a> {
    card: &'a Card<'a>,
    tower: GlmVisionTower,
    memory: DeviceBuffer,
}

impl Bench<'_> {
    fn encode(&mut self, canvases: &[&RgbImage]) -> Result<Vec<f32>> {
        let (sess, stream) = (&self.card.sess, self.card.sess.compute_stream());
        let borrowed = (DeviceMutPtr::from_buf(&self.memory), self.memory.len());
        let (rows, tokens) =
            self.tower
                .encode(sess, self.card.comm.as_ref(), canvases, borrowed, stream)?;
        let rows: Vec<u16> = ops_mem::read_device_vec(rows, tokens * self.tower.out(), stream)?;
        Ok(rows.into_iter().map(f16_to_f32).collect())
    }

    fn time(&mut self, canvas: &RgbImage) -> Result<f64> {
        let (sess, stream) = (&self.card.sess, self.card.sess.compute_stream());
        let borrowed = (DeviceMutPtr::from_buf(&self.memory), self.memory.len());
        self.card.sync()?;
        let started = Instant::now();
        self.tower
            .encode(sess, self.card.comm.as_ref(), &[canvas], borrowed, stream)?;
        ops_mem::stream_sync(stream)?;
        Ok(started.elapsed().as_secs_f64() * 1e3)
    }
}

#[test]
#[ignore = "needs free cards, the released picture part and reference pictures"]
fn pictures_match_the_reference_gpu() -> Result<()> {
    let ranks = std::env::var("ONECAT_GLM_RANKS").map_or(Ok(1), |r| r.parse::<usize>())?;
    let (samples, vision) = (Sample::all()?, folder("ONECAT_GLM_VISION")?);
    let ready = vision.join(vision_tower_file(ranks - 1)).exists();
    let packed = if ready {
        vision
    } else {
        let packed = std::env::temp_dir().join(format!("glm_towers_{}", std::process::id()));
        std::fs::create_dir_all(&packed)?;
        let bytes = pack_glm_loop_vision(&vision.join("config.json"), &vision, &packed, ranks)?;
        println!("   {ranks} towers, {:.2} GB together", bytes as f64 / 1e9);
        packed
    };
    let result = on_every_card(ranks, |card| {
        let mut report = Report::default();
        let file = packed.join(vision_tower_file(card.rank));
        let tower = GlmVisionTower::open(&card.sess, &file, (card.rank, ranks), 6144)?;
        let largest = samples.iter().map(|s| s.rows.len()).max().unwrap_or(0) / tower.out();
        let memory = DeviceBuffer::alloc(&card.sess, tower.memory_for(largest))?;
        card.say(&format!(
            "   {:.0} MB of memory for {largest} rows",
            memory.len() as f64 / 1e6
        ));
        let width = tower.out();
        let mut bench = Bench {
            card,
            tower,
            memory,
        };
        let mut compare = |what: &str, got: &[f32], want: &[f32]| {
            if card.rank == 0 {
                report.rows(what, got, want, width, LIMIT);
            }
        };
        for s in &samples {
            compare(&s.name, &bench.encode(&[&s.canvas])?, &s.rows);
            let ms = (0..3)
                .map(|_| bench.time(&s.canvas))
                .collect::<Result<Vec<_>>>()?;
            card.say(&format!("   {} takes {:.1} ms", s.name, ms[1].min(ms[2])));
        }
        // The small ones together.
        let few: Vec<_> = samples.iter().take(samples.len().min(4)).collect();
        let canvases: Vec<_> = few.iter().map(|s| &s.canvas).collect();
        let rows = bench.encode(&canvases)?;
        let mut from = 0;
        for s in few {
            let to = from + s.rows.len();
            compare(
                &format!("{} among others", s.name),
                &rows[from..to],
                &s.rows,
            );
            from = to;
        }
        if card.rank == 0 {
            samples
                .iter()
                .try_for_each(|s| s.compare_canvas(&mut report))?;
        }
        ensure!(
            report.failures.is_empty(),
            "{} comparisons failed",
            report.failures.len()
        );
        Ok(())
    });
    if !ready {
        std::fs::remove_dir_all(&packed)?;
    }
    result
}
