// SPDX-License-Identifier: Apache-2.0
// 1Cat-vLLM 2.3.1 — Real-GPU Numerical Parity Dump Test for Muse-Glimmer 1.5 VisionTower.

use super::*;
use r80_ops::Comm;
use r80_weights::{LoadOptions, OnecwFile, parse_muse_glimmer_meta};

/// Real-GPU numerical parity harness against PyTorch FP32 reference on non-square images.
/// Reads raw RGB images from `/tmp/mg_vision_parity/{pack_dir.txt, img_*.rgb}` and writes
/// FP32 projected embeddings to `/tmp/mg_vision_parity/rust_*.f32`.
#[test]
#[ignore = "requires packed Muse-Glimmer vision .1cw and real CUDA GPU"]
fn muse_glimmer_vision_gpu_parity_dump() {
    let base = std::path::Path::new("/tmp/mg_vision_parity");
    let pack_dir = std::fs::read_to_string(base.join("pack_dir.txt"))
        .unwrap()
        .trim()
        .to_string();
    let pack_path = std::path::Path::new(&pack_dir);
    let world_size = OnecwFile::open(&pack_path.join("rank0.1cw"))
        .unwrap()
        .header()
        .world_size as usize;

    let sessions: Vec<Session> = (0..world_size as i32)
        .map(|d| Session::new(d).unwrap())
        .collect();
    let comms: Vec<Comm> = if world_size > 1 {
        Comm::create_local_p2p(&sessions).unwrap()
    } else {
        Vec::new()
    };
    let mut comms_iter = comms.into_iter();
    let loaded: Vec<(Session, Option<Comm>, WeightArena)> = std::thread::scope(|s| {
        let handles: Vec<_> = sessions
            .into_iter()
            .enumerate()
            .map(|(r, sess)| {
                let comm = comms_iter.next();
                s.spawn(move || {
                    let arena = WeightArena::load_rank(
                        &sess,
                        comm.as_ref(),
                        pack_path,
                        r,
                        world_size,
                        &LoadOptions::default(),
                    )
                    .unwrap();
                    (sess, comm, arena)
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    let (sess, _comm, arena) = &loaded[0];
    let stream = sess.compute_stream();
    let (md, mp) = arena.get("muse_glimmer.meta_json").unwrap();
    let mbytes =
        ops_mem::read_device_vec::<u8>(DevicePtr::from_raw(mp), md.shape[0] as usize, stream)
            .unwrap();
    let meta = parse_muse_glimmer_meta(&mbytes).unwrap();
    let tower = MuseGlimmerVisionTower::from_arena(arena, meta.vision.as_ref(), stream)
        .unwrap()
        .expect("vision tower loaded");
    let mut ws = MuseGlimmerVisionWorkspace::default();

    for (tag, w, h) in [("672x336", 672usize, 336usize), ("1008x560", 1008, 560)] {
        let rgb_path = base.join(format!("img_{tag}.rgb"));
        if !rgb_path.is_file() {
            continue;
        }
        let rgb = std::fs::read(&rgb_path).unwrap();
        let img = RgbImage::new(w, h, rgb).unwrap();
        // Warmup + timed run
        let _ = tower.encode_batch(sess, &mut ws, &[&img], stream).unwrap();
        ops_mem::stream_sync(stream).unwrap();
        let t0 = std::time::Instant::now();
        let (out_ptr, n_merged) = tower.encode_batch(sess, &mut ws, &[&img], stream).unwrap();
        ops_mem::stream_sync(stream).unwrap();
        let dt_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let fp16_u16 =
            ops_mem::read_device_vec::<u16>(out_ptr, n_merged * tower.text_hidden_size, stream)
                .unwrap();
        let f32_bytes: Vec<u8> = fp16_u16
            .iter()
            .flat_map(|&b| f16_to_f32(b).to_le_bytes())
            .collect();
        std::fs::write(base.join(format!("rust_{tag}.f32")), &f32_bytes).unwrap();
        eprintln!(
            "[PARITY] {tag}: merged={n_merged}, hidden={}, encode={dt_ms:.2} ms",
            tower.text_hidden_size
        );
    }
}
