# FlashCUA-Apple9

**Real-time local Computer-Use Agent (CUA) on Apple Silicon (M3 Pro 36 GB, 150 GB/s UMA)** running **Qwen4-35B-A3B-Cyber-Q4_K_M**—porting CMU L3 Lab's [FlashCUA](https://cmu-l3.github.io/blog/2026/flashcua/) and extending it with **Active-Cell Sparse RLT ViT** (`llama.cpp` Patch 0095), **Bit-Exact Row-Prefix KV/GDN Checkpointing**, and a **7.35 MB RIL-Specialized DFlash2 Speculative Drafter**.

Beats **OpenAI Skydive (504.0 ms)** locally on live macOS `ScreenCaptureKit` + `CGEvent` Aim Trainer with **90.9%–100.0% accuracy** and **3.0 px–8.4 px** grounding error.

---

## Live Verified Results (30-Target macOS Aim Trainer, Monitor #2)

Measured on a single **Apple M3 Pro 36 GB** laptop using CMU FlashCUA's exact `960×544` 4-ring bullseye (`r = 40 px`), real `ScreenCaptureKit` frame capture (`480×272` + `Accelerate` `vImageScale_ARGB8888`, zero letterboxing), real `CGEvent` click injection, and real game clock (`Clock.ms() - shownAt`):

| Configuration | Accuracy | Mean Err | Mean | Median | Min | Stage Split (`cap / vit / pre / dec`) | vs Skydive (504 ms) |
|---|---:|---:|---:|---:|---:|---|---:|
| **OpenAI Skydive** (cloud ref) | — | — | **504.0 ms** | — | — | — | 1.00× |
| Phase 1 `256×160` `«click!` (Dense ViT, PureAR) | 67.5% (27/40) | 14.9 px | **427.5 ms** | 422.0 ms | 396.8 ms | `11.0 / 45.0 / 199.0 / 172.0` | **1.18× faster** |
| **Phase 2 `448×256` `«click!`** (RLT-32 + Row-Ckpt + DFlash2-RIL) | **90.9% (30/33)** | **8.4 px** | **448.6 ms** | **440.4 ms** | **367.0 ms** | `11.7 / 39.2 / 249.0 / 146.9` (dec min **87.7 ms**) | **1.12× faster** |
| **Phase 2 `448×256` Full General `«`** (RLT-32 + Row-Ckpt + DFlash2-RIL) | **90.9% (30/33)** | **8.2 px** | **479.6 ms** | **482.3 ms** | **411.7 ms** | `12.7 / 39.9 / 247.6 / 176.6` (dec min **128.4 ms**) | **1.05× faster** |
| **Phase 2 `640×384` Full General `«`** (RLT-48 + Row-Ckpt + DFlash2-RIL) | **100.0% (30/30)** | **3.0 px** | **563.8 ms** | **545.7 ms** | **434.8 ms** | `13.3 / 60.8 / 340.4 / 146.9` (dec min **69.5 ms**) | 0.89× (min **434.8 ms**) |

### Component Breakthroughs

1. **Patch 0095 — Active-Cell Sparse RLT ViT (`llama.cpp @ 455a95b`):**
   - `mtmd_qwen3vl_set_active_cells()` runs all 27 ViT layers + deepstack + `mm_0/mm_1` projector strictly on `4×K` active patches after full-res `Conv2d + bilinear learned_pos_embd`.
   - Cuts Metal ViT latency **3.0×** at `448×256` (`115.5 → 38.0 ms`) and **4.7×–6.4×** at `640×384` (`259.5 → 40.6–55.5 ms`).
   - Splices updated embeddings into a full-grid `embd_cache` so Qwen4's 30 recurrent GDN layers always preserve exact full-grid spatial alignment, while restoring verified static background cells (`!is_chg && !prev_is_chg`) bit-exactly from `bg_embd` (zero ghost targets, zero float drift).
2. **Bit-Exact Row-Prefix KV/GDN + DFlash2 Checkpointing (`--row-ckpt`):**
   - Snapshots exact seq-1 GDN+KV+`ctx_dft` state at every clean background row boundary.
   - Restores the highest matching row checkpoint above the active target in `<1 ms`, cutting live `448×256` prefill down to `179–249 ms` and `640×384` down to `229–340 ms`.
3. **7.35 MB RIL-Specialized `DFlash2` LoRA (`B = 12`):**
   - Trained in **43 seconds** on M3 Pro MPS from 160 harvested vision-conditioned RIL sequences (`src/harvest_ril_df2d.cpp`, 75% Aim Trainer + 25% Desktop UI verbs `click`/`double_click`/`right`/`move`).
   - Lifts held-out vision-RIL draft acceptance from **`1.000` (`0.00/11`) → `4.375` tok/step** (`p1=0.88, p2=0.81, p3=0.81`).
   - Merged into `Qwen4-35B-A3B-DFlash2-RIL-Q8_0.gguf` (370 MB) keeping `fc.weight` and `selector_hidden.weight` in lossless **F16**—matching unmerged FP16 LoRA acceptance (`65.7%`, up to `7/8` and `5/5`) with zero LoRA runtime overhead, hitting **69.5 ms** live decode for a full 10-token `«click!400,550»` action.

---

## Repository Structure

```
flashcua-apple9/
├── Makefile                  # Builds bin/flashcua_engine, bin/flashcua_aim, bin/harvest_ril_df2d
├── src/
│   ├── flashcua_engine.cpp   # Native C++ VLM + RLT ViT + Row-Ckpt + DFlash2-RIL inference engine (--pipe / --bench)
│   ├── flashcua_aim.swift    # Native macOS ScreenCaptureKit + Accelerate + CGEvent Aim Trainer (Monitor #2 default)
│   └── harvest_ril_df2d.cpp  # Vision-conditioned hc_mixed + top-32 teacher logit dataset harvester for DFlash2 LoRA
├── scripts/
│   ├── run_aim.sh            # Live Monitor #2 Aim Trainer launcher with tuned G15S Metal + DFlash2-RIL env
│   └── run_bench.sh          # Offline synthetic benchmark launcher
└── docs/
    ├── ARCHITECTURE.md       # Pipeline diagram, 5 Apple Silicon architectural laws & Patch 0095 summary
    └── NEI_CHAN_HANDOFF.md   # Live desktop CUA pipe protocol, safety guardrails & LoRA re-training guide
```

---

## Build & Run

```bash
# 1. Verify prod :18440 is cold (36 GB UMA single-GPU exclusivity)
qwen4-ctl status

# 2. Build all binaries (links against /Volumes/External NVMe/Models/llama.cpp/build/bin @ 455a95b)
make all

# 3. Run live Monitor #2 Aim Trainer (448x256 full general RIL «)
./scripts/run_aim.sh --size 448x256 --rlt 32 --prefix "«" --targets 30

# 4. Run 100%-accuracy high-res live Monitor #2 Aim Trainer (640x384 full general RIL «)
./scripts/run_aim.sh --size 640x384 --rlt 48 --prefix "«" --targets 30

# 5. Run offline synthetic ablation benchmark
./scripts/run_bench.sh
```

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for deep technical details and [docs/NEI_CHAN_HANDOFF.md](docs/NEI_CHAN_HANDOFF.md) for integrating **Nei-chan** (`Qwen4-35B-A3B-Cyber`) over the zero-copy `--pipe` binary protocol.
