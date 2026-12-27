# r80 Build, Packaging & Release Notes

`r80` is a pure-Rust 2024 + ahead-of-time (AOT) CUDA 12.8/12.9 inference engine for **NVIDIA Ampere (`sm_80` / `sm_86`)** and **Volta (`sm_70`)**. It pairs a single native executable (`r80`) with a precompiled backend library (`lib1cat_sm80.so` or `lib1cat_sm70.so`) — zero Python, zero PyTorch, and zero runtime JIT compilation.

---

## Building from Source

> **Always upgrade `r80` and its matching backend shared library together.** Mismatched pairs fail fast at startup when the C ABI version check does not match.

### Ampere (`sm_80` / `sm_86` — A100, CMP 170HX, RTX 3090, A6000)

```bash
cmake -S csrc/sm80 -B build/sm80 -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=80
cmake --build build/sm80 -j"$(nproc)"
ctest --test-dir build/sm80 -R test_abi_layout --output-on-failure

ONECAT_BACKEND=sm80 ONECAT_SM80_LIB_DIR="$PWD/build/sm80" ONECAT_RELEASE_BUILD=1 \
  cargo build --manifest-path crates/Cargo.toml --release --locked --bin r80

LD_LIBRARY_PATH="$PWD/build/sm80:${LD_LIBRARY_PATH:-}" \
  crates/target/release/r80 audit-ptx build/sm80/lib1cat_sm80.so --strict
```

### Volta (`sm_70` — Tesla V100)

```bash
cmake -S csrc/sm70 -B build/sm70 -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=70
cmake --build build/sm70 -j"$(nproc)"
ctest --test-dir build/sm70 -R test_abi_layout --output-on-failure

ONECAT_BACKEND=sm70 ONECAT_SM70_LIB_DIR="$PWD/build/sm70" ONECAT_RELEASE_BUILD=1 \
  cargo build --manifest-path crates/Cargo.toml --release --locked --bin r80

LD_LIBRARY_PATH="$PWD/build/sm70:${LD_LIBRARY_PATH:-}" \
  crates/target/release/r80 audit-ptx build/sm70/lib1cat_sm70.so --strict
```

---

## Pre-Release Verification Checklist

1. **Source & ELF hygiene**:
   - `bash tools/v2/check_v2_hygiene.sh --all --strict-fmt . build/sm80`
   - `bash tools/v2/check_v2_hygiene.sh --check-elf crates/target/release`
2. **ABI & Silicon audit**:
   - `ctest --test-dir build/sm80 --output-on-failure`
   - `r80 audit-ptx build/sm80/lib1cat_sm80.so --strict` (`max_lmem == 0B`)
3. **Rust workspace**:
   - `cargo fmt --manifest-path crates/Cargo.toml --all -- --check`
   - `cargo clippy --manifest-path crates/Cargo.toml --workspace --locked --all-targets -- -D warnings`
   - `cargo test --manifest-path crates/Cargo.toml --workspace --locked`
4. **Live smoke & benchmark**:
   - `r80 doctor --json`
   - `r80 bench --model <pack_or_hf> --tp <N> --concurrency 1 --no-spec-dynamic`
   - `r80 verify --base-url http://127.0.0.1:8000 --model <served-name>`

---

## Known Limitations

- **Local checkpoint paths only**: `--model` takes a local HuggingFace safetensors directory, GGUF file, or `.1cw` pack (no online auto-download).
- **Multi-node PP / PD dependency**: Single-node TP (`TP=1/2/3/4/8`) and two-stage `tcp://` or `vsock://` PP require no NCCL; multi-node InfiniBand PP and disaggregated PD load `libnccl.so.2` lazily via `dlopen`.
- **Audio inference**: `r80-vision` includes a pure-Rust WAV / Log-Mel frontend, while current model runners reject audio inference until an audio encoder is wired.

---

## License & Third-Party Notices

- Project license: [Apache-2.0](LICENSE)
- Third-party attributions and upstream notices: [NOTICE](NOTICE)
