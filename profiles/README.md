# r80 Multi-Model & Multi-Card Profiles

Each `.conf` file in this directory captures a tested model + GPU topology preset using standard `r80` CLI flags (no hardcoded host paths).

## Usage

```bash
# Inspect the execution plan without loading weights
MODEL_DIR=/path/to/packed-or-hf-model ./profiles/run-profile.sh plan profiles/deepseek-v41-3xa100-80gb.conf

# Start the OpenAI/Anthropic-compatible HTTP server
MODEL_DIR=/path/to/packed-or-hf-model ./profiles/run-profile.sh serve profiles/deepseek-v41-3xa100-80gb.conf

# Override any setting inline
PORT=8080 DEVICES=0,1,2 HICACHE_GB=32 MODEL_DIR=/models/ds41 \
  ./profiles/run-profile.sh serve profiles/deepseek-v41-3xa100-80gb.conf
```

For **2-stage Pipeline Parallel (`PP=2`)** profiles, pass `PP_STAGE=0` on Stage 0 (master) and `PP_STAGE=1` on Stage 1 (worker) with matching `PP_MASTER` (`tcp://<stage0-ip>:29500` or `vsock://<cid>:29500`). Note: if running Stage 1 under `systemd`, use `Restart=always` (not `Restart=on-failure`) because Stage 1 exits cleanly with code `0` when Stage 0 disconnects.

## Included Profiles

| Profile | Cards / Arch | Topology | Target Model | Notes |
|---|---|---|---|---|
| [`glm54-fitq2-2xv100-3xa100.conf`](glm54-fitq2-2xv100-3xa100.conf) | `2× V100 32GB` + `3× A100 80GB` | Heterogeneous `PP=2` (`TP=2` + `TP=3`) | **GLM-5.4 FITQ 2.0** | Uneven splits `1152,896` (V100) + `640,640,768` (A100), DFlash2, 524K ctx |
| [`glm54-fitq2-4xa100-80gb.conf`](glm54-fitq2-4xa100-80gb.conf) | `4× A100 80GB` (`sm_80`) | `TP=4` | **GLM-5.4 FITQ 2.0** | **Experimental / untested** (`TP=4` uses standard path; split-half & 8-bit sum target `TP=3`) |
| [`deepseek-v41-3xa100-80gb.conf`](deepseek-v41-3xa100-80gb.conf) | `3× A100 80GB` (`sm_80`) | `TP=3` (`RingFID_FP32`) | **DeepSeek-V4.1-Flash** | MXFP4 or FITQ `t3` hybrid, `int8` KV, 700K ctx + 24 GiB HiCache |
| [`deepseek-v41-8xcmp170hx.conf`](deepseek-v41-8xcmp170hx.conf) | `8× CMP 170HX 40GB` (`sm_80`) | `PP=2 × TP=4` (`P2P=0`) | **DeepSeek-V4.1-Flash** | `HostShmAllreduce` for no-P2P PCIe rigs |
| [`mistral5-flash-3xa100-80gb.conf`](mistral5-flash-3xa100-80gb.conf) | `3× A100 80GB` (`sm_80`) | `TP=3` | **Mistral 5 Flash** | MXFP4 / FITQ `t3`, SM8 INT8 LM head, Pixtral ViT |
| [`muse-glimmer-2xv100-32gb.conf`](muse-glimmer-2xv100-32gb.conf) | `2× V100 32GB` (`sm_70`) | `TP=2` | **Muse Glimmer** | NVLink `sm_70` build |
| [`single-gpu-ampere.conf`](single-gpu-ampere.conf) | `1× A100 / 3090 / A6000` (`sm_80`/`86`) | `TP=1` | Qwen / Llama / Gemma / small MoE | Starter template |
