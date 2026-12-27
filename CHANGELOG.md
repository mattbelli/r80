# Changelog

All notable changes to **r80** (Pure-Rust 2024 + AOT Ampere `sm_80` & Volta `sm_70` CUDA inference engine) are documented in this file.

---

## [Unreleased]

### Added
- **DeepSeek-V4.1 FITQ 2.0 (`kHidden=5120`)**: Per-expert mixed-bit FITQ 2.0 MoE kernels (`2.0–4.0 bpw`, `fq2`–`fq4`) with `sm_80` native INT8 `m16n8k32` and unit tests.
- **Unified FITQ 2.0 Packer (`pack_fitq2_experts.rs`)**: Shared FITQ 2.0 expert packing with `released/` validation and deterministic cache keys.
- **Host CPU-RAM Word Table (`HostWordTable`)**: `word_table.1cw` host-RAM embedding offload for DeepSeek-V4.1 and DSpark5.
- **8-Bit FP8 Dense Tiles & 8-Bit TP Sums (ABI `20310`)**: Load-time 8-bit FP8 dense tile kernels and 8-bit inter-GPU PCIe chain all-reduce (`sm80_sum8.cu`).

---

## [0.1.0] — 2026-12-26 · Initial `r80` Release

Initial public release of `r80` under the Apache License, Version 2.0.

### Highlights
- **Ampere (`sm_80` / `sm_86`) & Volta (`sm_70`) Dual Backend**: Native `lib1cat_sm80.so` and `lib1cat_sm70.so` AOT libraries verified for `0 B` local/stack register spills (`r80 audit-ptx --strict`).
- **Non-Power-of-Two & Heterogeneous Multi-GPU Topologies**: `TP = 1, 2, 3, 4, 8` (including `TP=3` P2P `RingFID_FP32` and automatic dimension padding), `P2P=0` `HostShmAllreduce` for CMP 170HX rigs, and heterogeneous `V100 + A100` Pipeline Parallelism over `tcp://` or QEMU `vsock://` with uneven per-card MoE splits.
- **FITQ 1.0 / FITQ 2.0, MXFP4 & Sign-Magnitude INT8 LM Head**: Native `sm_80` FITQ trellis MoE (`m16n8k32`), Marlin MXFP4 MoE (`m16n8k16`), SM8 INT8 LM head with 4-bit top-k scan, and 4-bit/8-bit KV cache with CPU RAM HiCache.
- **Model Families & Profiles**: GLM-5.4 (`glm_loop`), DeepSeek-V4.1-Flash (MLA + DSA + Engram + DSpark5), Mistral 5 Flash (GDP + Sparse MQA + LatentMoE + Pixtral ViT + MTP), Muse Glimmer, plus `llama_qwen`, `qwen35_dense`, `qwen4_moe`, `gemma4`, and `inkling2`.
- **Single-Binary Rust Runtime (`r80`)**: OpenAI and Anthropic HTTP/SSE APIs, RadixCache/HiCache scheduler, DFlash2/DSpark5/MTP speculative decoding, coupled stateless Gumbel-Max sampling, `r80 doctor`, `r80 plan`, `r80 pack`, `r80 bench`, `r80 router`, and ready-made multi-card profiles under `profiles/`.
