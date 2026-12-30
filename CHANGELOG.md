# Changelog

All notable changes to **r80** (Pure-Rust 2024 + AOT Ampere `sm_80` & Volta `sm_70` CUDA inference engine) are documented in this file.

---

## [Unreleased]

### Added
- **DeepSeek-V4.1 FITQ 2.0 (`kHidden=5120`)**: Per-expert mixed-bit FITQ 2.0 MoE kernels (`2.0–4.0 bpw`, `fq2`–`fq4`) with `sm_80` native INT8 `m16n8k32` and unit tests.
- **Unified FITQ 2.0 Packer (`pack_fitq2_experts.rs`)**: Shared FITQ 2.0 expert packing with `released/` validation and deterministic cache keys.
- **Host CPU-RAM Word Table (`HostWordTable`)**: `word_table.1cw` host-RAM embedding offload for DeepSeek-V4.1 and DSpark5.
- **8-Bit FP8 Dense Tiles & 8-Bit TP Sums (ABI `20310`)**: Load-time 8-bit FP8 dense tile kernels and 8-bit inter-GPU PCIe chain all-reduce (`sm80_sum8.cu`).
- **Draft certainty for DeepSeek-V4.1**: `r80 pack` keeps the drafter's `confidence_head`, and each round checks only as many drafted tokens as are likely to hold (new kernel `onecat_spec_draft_certainty`, `sm_80` and `sm_70`). +2.2 / +4.4 / +1.1 % writing speed for 1 / 2 / 4 users. Drafters packed without the head work as before.
- **Late-layer drop for DeepSeek-V4.1**: chunks of a long prompt stop before layers 21–39, which remember only the last 128 tokens. The result is exact. Reading is 1.35x as fast at 5.7K tokens, 1.62x at 16K and 1.81x at 64K (8,678 tok/s on 3x A100). `ONECAT_DSV41_LATE_DROP=0` switches it off.
- **Output head of DeepSeek-V4.1 in 8 bits only**: once the 8-bit head is built, the memory of its FP16 rows goes to the RoPE caches and window rings. On 3x A100 80GB that makes room for 938K tokens of context with 8 users, instead of 671K with 4.
- **Longer drafts for DeepSeek-V4.1**: the drafter writes up to 7 tokens instead of 5 (`DSPARK_BLOCK_SIZE`). The first 5 positions see the same keys as before, and rounds of 5 or fewer run on 5 rows.
- **8-bit Markov head for the drafter (`sm_80`)**: `onecat_spec_markov_multi_step_i8` goes over the whole vocabulary with `m16n8k32`, and skips noise draws that cannot win. `ONECAT_DSV41_MARKOV_I8=0` keeps the BF16 head.
- **Faster DeepSeek-V4.1 kernels (`sm_80`)**: prompt attention for 24 heads in one block (`mla_dcp1_h24_sm80.cuh`), one pass over the experts' shared output signs, Engram values sent by the one card that owns them, and mHC mixes computed beside the next sublayer (`ONECAT_DSV41_MIX_BESIDE=0` switches that off; same numbers, bit for bit).

  Together on 3x A100 PCIe, chunks of 2,048: reading 64K tokens 8,811 → 10,280 tok/s, one user 221 → 231 tok/s with mixed text and about 20 % more with JSON, 4 and 8 users within a few percent, 946K tokens of context. `sm_70` compiles and keeps the BF16 head and the transition in one go; the longer drafts have not run on a V100 yet.
- **Time limit for waits between cards**: a card that is gone ends in an error after a minute instead of a hang.

### Fixed
- **DeepSeek-V4.1 packs for 3 cards (`TP=3`)**: `r80 pack` left out `indexer.wq_b` and `indexer.weights_proj` of layers 24, 28, 32 and 36, which have no index keys of their own. Layers 24–39 then attended to the entries that layer 20 had picked, and names could come out wrong at temperature 0 (`/home/m…` → `/home/mr…`). The packer writes them now, and the loader refuses a pack without them: pack the model again. Packs for 1, 2, 4 and 8 cards are not affected.

---

## [0.1.0] — 2026-12-26 · Initial `r80` Release

Initial public release of `r80` under the Apache License, Version 2.0.

### Highlights
- **Ampere (`sm_80` / `sm_86`) & Volta (`sm_70`) Dual Backend**: Native `libr80_sm80.so` and `libr80_sm70.so` AOT libraries verified for `0 B` local/stack register spills (`r80 audit-ptx --strict`).
- **Non-Power-of-Two & Heterogeneous Multi-GPU Topologies**: `TP = 1, 2, 3, 4, 8` (including `TP=3` P2P `RingFID_FP32` and automatic dimension padding), `P2P=0` `HostShmAllreduce` for CMP 170HX rigs, and heterogeneous `V100 + A100` Pipeline Parallelism over `tcp://` or QEMU `vsock://` with uneven per-card MoE splits.
- **FITQ 1.0 / FITQ 2.0, MXFP4 & Sign-Magnitude INT8 LM Head**: Native `sm_80` FITQ trellis MoE (`m16n8k32`), Marlin MXFP4 MoE (`m16n8k16`), SM8 INT8 LM head with 4-bit top-k scan, and 4-bit/8-bit KV cache with CPU RAM HiCache.
- **Model Families & Profiles**: GLM-5.4 (`glm_loop`), DeepSeek-V4.1-Flash (MLA + DSA + Engram + DSpark5), Mistral 5 Flash (GDP + Sparse MQA + LatentMoE + Pixtral ViT + MTP), Muse Glimmer, plus `llama_qwen`, `qwen35_dense`, `qwen4_moe`, `gemma4`, and `inkling2`.
- **Single-Binary Rust Runtime (`r80`)**: OpenAI and Anthropic HTTP/SSE APIs, RadixCache/HiCache scheduler, DFlash2/DSpark5/MTP speculative decoding, coupled stateless Gumbel-Max sampling, `r80 doctor`, `r80 plan`, `r80 pack`, `r80 bench`, `r80 router`, and ready-made multi-card profiles under `profiles/`.
