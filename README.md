# r80

**Pure Rust + AOT CUDA Inference Engine for NVIDIA Ampere (`sm_80`) & Volta (`sm_70`).**

> **Credit & Upstream Attribution:** `r80` is a community fork of [**1CatAI/1CatRT**](https://github.com/1CatAI/1CatRT) (Apache-2.0), extending 1CatRT's zero-Python, zero-PyTorch Rust + AOT CUDA architecture to **NVIDIA Ampere (`sm_80` / `sm_86`)**, **non-power-of-two & uneven Tensor Parallelism (`TP=3`, uneven splits)**, **`P2P=0` Host-SHM collectives** (e.g. CMP 170HX), **heterogeneous multi-arch Pipeline Parallelism** (`V100 + A100`), and **FITQ 1.0 / FITQ 2.0 mixed-bit MoE kernels**.
>
> Full upstream copyright notices and third-party attributions (`1CatAI/1CatRT`, `ggml`/`llama.cpp`, `Morrowmake/fitq`) are preserved in [`NOTICE`](NOTICE) and [`LICENSE`](LICENSE).

---

## Highlights

- **Zero Python, zero PyTorch, zero Triton JIT at serve time:** Single Rust binary (`r80`) linked against AOT-compiled CUDA libraries (`lib1cat_sm80.so` for Ampere, `lib1cat_sm70.so` for Volta), audited for **`0 B` local/stack register spill** (`r80 audit-ptx --strict`).
- **Dual-architecture & heterogeneous serving:** Run pure Ampere (`A100`, `CMP 170HX`, `RTX 3090 / A6000`), pure Volta (`Tesla V100`), or **mixed `V100 + A100` Pipeline Parallelism** over `tcp://` or QEMU `vsock://` with uneven per-card MoE splits.
- **Arbitrary multi-card topologies:**
  - `TP = 1, 2, 3, 4, 8` (including `TP=3` P2P `RingFID_FP32` and automatic dimension padding)
  - `PP = 1, 2, ...` with uneven per-stage TP and custom `--layer-split`
  - `P2P = 0` (`HostShmAllreduce`) for PCIe topologies without peer-to-peer access
- **Low-bit quantization & long-context memory efficiency:**
  - **FITQ 2.0** mixed `2.0 / 2.5 / 3.0 / 3.5 / 4.0 bpw` per-expert MoE kernels (`sm_80` native INT8 `m16n8k32` + `sm_70` `m8n8k4`), FP6 dense / INT8 per-head projections
  - **FITQ 1.0 (`t3`)** and **MXFP4** hybrid MoE, sign-magnitude INT8 LM head (`sm8`)
  - **4-bit + 8-bit boundary KV cache**, `int8` KV cache, and **shared CPU RAM HiCache** (`--hicache-gb`) for `300K–700K+` context windows
  - Built-in speculative decoding (**DFlash2**, **DSpark5**, **MTP**) and OpenAI/Anthropic-compatible HTTP/SSE serving (`/v1/chat/completions`, `/v1/completions`, `/v1/messages`, `/ready`, `/health`, `/metrics`)

---

## Supported Models

| Model Family | Architectures / Features | Quantization & Spec Decode |
|---|---|---|
| **GLM-5.4 (`glm_loop`)** | Loop Transformer (78L, L26–L53 looped), vision, uneven PP+TP | FITQ 2.0 mixed 2–4 bpw experts, FP6 dense, 4-bit/8-bit KV, DFlash2 |
| **DeepSeek-V4.1-Flash** | MLA + DSA indexer, 384E MoE, mHC, Engram sidecars | MXFP4, FITQ `t3` hybrid, DSpark5 (MTP) |
| **Mistral 5 Flash** | Hybrid GDP + DSA Sparse MQA, LatentMoE (512E), Pixtral ViT | MXFP4, FITQ `t3`, SM8 INT8 LM head, MTP |
| **Muse Glimmer** | Hybrid attention + MoE + vision | NVFP4 / MXFP4 / FP16 |
| **Upstream 1CatRT families** | `llama_qwen`, `qwen35_dense`, `qwen4_moe`, `gemma4`, `inkling2` | Inherited from `1CatRT` (SM70 native + SM80 compat/native) |

---

## Quick Start

### 1. Build CUDA Backend & Rust CLI

Requires **Rust 1.95+** (see `rust-toolchain.toml`) and **CUDA 12.8 / 12.9** (`nvcc`, `cmake`, `ninja`).

```bash
# Ampere (sm_80 / sm_86: A100, CMP 170HX, RTX 3090, A6000)
cmake -S csrc/sm80 -B build/sm80 -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=80
cmake --build build/sm80 -j"$(nproc)"

# Build the `r80` binary linked against sm_80
ONECAT_BACKEND=sm80 ONECAT_SM80_LIB_DIR="$PWD/build/sm80" \
  cargo build --manifest-path crates/Cargo.toml --release --locked --bin r80

# Verify zero register spill (0 B local memory)
./crates/target/release/r80 audit-ptx build/sm80/lib1cat_sm80.so --strict

# Probe local GPUs, clocks, ECC, and topology
./crates/target/release/r80 doctor
```

For Volta (`sm_70`, Tesla V100), build `csrc/sm70` with `-DCMAKE_CUDA_ARCHITECTURES=70` and `ONECAT_BACKEND=sm70`.

### 2. Pack & Serve Using a Profile

Pre-configured multi-model and multi-card profiles live in [`profiles/`](profiles/README.md):

```bash
# Dry-run the execution plan (no GPU weights loaded)
MODEL_DIR=/path/to/model ./profiles/run-profile.sh plan profiles/deepseek-v41-3xa100-80gb.conf

# Launch the OpenAI-compatible HTTP server
MODEL_DIR=/path/to/model ./profiles/run-profile.sh serve profiles/deepseek-v41-3xa100-80gb.conf
```

Or invoke `r80` directly:

```bash
r80 serve \
  --model /path/to/model-or-1cw-pack \
  --served-name deepseek-v4.1-flash \
  --tp 3 \
  --kv-codec int8 \
  --max-context 524288 \
  --hicache-gb 24 \
  --host 127.0.0.1 --port 8000
```

---

## Ready-Made Card Configurations

See [`profiles/README.md`](profiles/README.md) for the full table and customization knobs:

| Profile | Hardware Topology | Target Model |
|---|---|---|
| `profiles/glm54-fitq2-2xv100-3xa100.conf` | `2× V100 32GB` (`PP0 TP=2`) + `3× A100 80GB` (`PP1 TP=3`) | GLM-5.4 FITQ 2.0 + DFlash2 (`300K` VRAM / `524K` HiCache) |
| `profiles/glm54-fitq2-4xa100-80gb.conf` | `4× A100 80GB` (`TP=4`) | GLM-5.4 FITQ 2.0 + DFlash2 *(experimental / untested — `TP=4` standard path)* |
| `profiles/deepseek-v41-3xa100-80gb.conf` | `3× A100 80GB` (`TP=3`, P2P Ring) | DeepSeek-V4.1-Flash (MXFP4 / FITQ `t3`) |
| `profiles/deepseek-v41-8xcmp170hx.conf` | `8× CMP 170HX 40GB` (`PP=2 × TP=4`, `P2P=0` HostShm) | DeepSeek-V4.1-Flash |
| `profiles/mistral5-flash-3xa100-80gb.conf` | `3× A100 80GB` (`TP=3`) | Mistral 5 Flash (MXFP4 / FITQ `t3` + vision) |
| `profiles/muse-glimmer-2xv100-32gb.conf` | `2× V100 32GB` (`TP=2`) | Muse Glimmer |
| `profiles/single-gpu-ampere.conf` | `1× A100 / 3090 / A6000` (`TP=1`) | Qwen / Llama / Gemma / single-card models |

---

## CLI Subcommands

- `r80 doctor` — probe GPUs, C ABI version, SM clocks, ECC counters, and P2P/NVLink mesh
- `r80 plan` — print deterministic execution plan & KV budget without loading weights
- `r80 pack` — pack HuggingFace safetensors / GGUF / FITQ checkpoints into `.1cw` rank files
- `r80 rebalance-pp` — re-split existing pipeline stages without re-packing from HF
- `r80 serve` — launch OpenAI / Anthropic HTTP+SSE API server
- `r80 router` — prefix-aware DP / disaggregated PD load balancer
- `r80 bench` — cold/warm prefill, decode tok/s, and greedy determinism benchmarks
- `r80 audit-ptx` — `cuobjdump` verification (`lmem == 0 B`, register budgets)
- `r80 verify` / `r80 cache` / `r80 engram` — CI verification, pack cache management, DeepSeek Engram sidecars

---

## License & Acknowledgments

Licensed under the **Apache License, Version 2.0** ([`LICENSE`](LICENSE)).

- **Upstream engine:** [1CatAI/1CatRT](https://github.com/1CatAI/1CatRT) — `r80` builds directly on 1CatRT's Rust runtime, C ABI (`onecat_*`), RadixCache/HiCache scheduler, and SM70 kernel suite.
- **Quantization:** [Morrowmake/fitq](https://github.com/Morrowmake/fitq) (FITQ / FITQ 2.0 trellis quantization format) and [ggml-org/llama.cpp](https://github.com/ggml-org/llama.cpp) (GGUF/IQ codebooks).
