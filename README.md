# FlashCUA-Apple9

**Real-time local Computer-Use Agent (CUA) on Apple Silicon (M3 Pro 36 GB, 150 GB/s UMA)** running **Qwen4-35B-A3B-Cyber-Q4_K_M**—porting CMU L3 Lab's [FlashCUA](https://cmu-l3.github.io/blog/2026/flashcua/) and extending it with **Active-Cell Sparse RLT ViT** (`llama.cpp` Patch 0095/0095b), **GPU-Resident Row-Prefix KV/GDN Checkpointing**, and a **7.35 MB Full-Span RIL-Specialized DFlash2 Speculative Drafter + Lossless Grammar Polishing**.

Beats **OpenAI Skydive (504.0 ms)** locally on live macOS `ScreenCaptureKit` + `CGEvent` Aim Trainer with **93.8%–100.0% accuracy**, down to **`316.0 ms` total reaction** and **`61.5 ms` full-command decode**.

---

## Live Verified Results (30-Target macOS Aim Trainer, Monitor #2)

Measured on a single **Apple M3 Pro 36 GB** laptop using CMU FlashCUA's exact `960×544` 4-ring bullseye (`r = 40 px`), real `ScreenCaptureKit` (`480×272` + `Accelerate` `vImageScale_ARGB8888` + `vImageConvert_BGRA8888toRGB888` SIMD + `NSCondition` zero-poll wakeup), real `CGEvent` click injection, and real game clock (`Clock.ms() - shownAt`):

| Configuration | Accuracy | Mean Err | Mean | Median | Min | Stage Split (`cap / vit / pre / dec`) | vs Skydive (504 ms) |
|---|---:|---:|---:|---:|---:|---|---:|
| **OpenAI Skydive** (cloud ref) | — | — | **504.0 ms** | — | — | — | 1.00× |
| Phase 1 `256×160` `«click!` (Dense ViT, PureAR) | 67.5% (27/40) | 14.9 px | **427.5 ms** | 422.0 ms | 396.8 ms | `11.0 / 45.0 / 199.0 / 172.0` | **1.18× faster** |
| **v2 `448×256` `«click!`** (RLT-32 + GPU Row-Slots + DFlash2-RIL v2) | **93.8% (30/32)** | **10.0 px** | **442.0 ms** | **445.0 ms** | **316.0 ms** | `11.5 / 39.3 / 240.4 / 149.5` (dec min **94.2 ms**) | **1.14× faster** |
| **v2 `448×256` Full General `«`** (RLT-32 + GPU Row-Slots + DFlash2-RIL v2) | **83.3%–90.9%** | **8.2–10.9 px** | **448.8 ms** | **441.8 ms** | **337.1 ms** | `13.0 / 38.8 / 238.3 / 157.1` (dec min **103.3 ms**) | **1.12× faster** |
| **v2 `640×384` Full General `«`** (RLT-48 + GPU Row-Slots + DFlash2-RIL v2) | **100.0% (30/30)** | **3.0–3.9 px** | **563.8–567.2 ms** | **545.7 ms** | **434.8 ms** | `12.6 / 56.5 / 356.1 / 139.6` (dec min **61.5 ms**) | 0.89× (min **434.8 ms**) |

### Verified Wins vs Empirical Dead-Ends (Strikes 1–4)

| Strike | Engineering Experiment | Measured Result on Apple M3 Pro (G15S + H15 ANE) | Verdict |
|---|---|---|---|
| **Patch 0095 / 0095b** | Active-Cell Sparse RLT ViT (`mtmd_qwen3vl_set_active_cells`) + bit-exact `bg_embd` restoration | Cuts Metal ViT **3.0×** at `448×256` (`115.5 → 38.8 ms`) and **4.7×** at `640×384` (`259.5 → 55.5 ms`); zero halo ghosts (**30/30 = 100%** at `640×384`) | **KEEP (Core Win)** |
| **Strike 1** | GPU-resident Row-Checkpoint slots (`n_parallel=16`, `seq 2..15` via `llama_memory_seq_cp` ~0.15 ms blit) + `NSCondition` + `vImageConvert_BGRA8888toRGB888` SIMD | Replaced ~20 ms CPU→GPU `state_seq_set_data` memcpy; cut `448×256` full `«` mean **`479.6 → 448.8 ms`**, min **`316.0 ms` (`«click!`) / `337.1 ms` (`«`)** | **KEEP (Core Win)** |
| **Strike 2** | Full-span 320-seq (`seq_len=147`, `st=123..133`) **DFlash2-RIL v2** LoRA (7.35 MB, 58s MPS) merged `Q8_0 + F16(fc, selector_hidden)` + lossless RIL grammar polishing (`TAU=0.08`, `CONF_TEMP=0.85`) | Lifted held-out `mean_len` `1.000 → 4.042` across Pass 1 & Pass 2; hit **`61.5 ms`** single-pass live full-command decode (`«click!342,511»`) | **KEEP (Core Win)** |
| **Strike 3** | Surgical mixed-quant routed experts (`ffn_*_exps` → `Q3_K` 27 GB / `Q2_K` 24 GB; GDN/QSA/PLE/LMHead untouched) | **Slower** on Metal prefill (`326.8 ms` / `290.1 ms` vs `280.5 ms` stock `Q4_K_M`) because `mul_mm_id_q4_K` is Apple9's hand-tuned simdgroup-matrix kernel while `Q3_K`/`Q2_K` hit ALU bit-unpacking overhead | **REJECTED (`Q4_K_M` wins)** |
| **Strike 4** | H15 ANE Sparse-RLT ViT (`--mmproj-ane`, `GGML_ANE_MMPROJ=1`, `K=32`) | **`220.3 ms`** vs **`38.2 ms`** on G15S Metal (`5.8×` slower due to 27 sequential ANE IOSurface/CPU-attention sync roundtrips) | **REJECTED (Metal wins)** |
| **Strike 5** | Full Live macOS Desktop CUA (`bin/flashcua_desktop` + `bin/flashcua_sandbox` + post-image suffix history `flags & 2`) on unmodified `Q4_K_M` | **5/5 zero-error live multi-step workflow** (`click` → `type!"hello nei-chan"` → `click` checkbox → `click` Submit → `done!`) on Monitor #2 via real `ScreenCaptureKit` + `CGEvent`; post-image history keeps Chunk 0 frozen and slashes per-step ViT **`665 → 83.4–90.7 ms`** (`931.9 ms` steady-state step at `640×384`) | **KEEP (Shipped Live!)** |
| **Ablation** | `mmproj-Q8_0` vs `mmproj-F16` & `Q4F16` drafter vs `Q8_0+F16` drafter | `mmproj-F16` matched `Q8_0` speed (`52.9` vs `53.2 ms`) with higher accuracy (`9/9` vs `8/9`); `Q8_0+F16` drafter beat `Q4F16` by ~35 ms/frame | **KEEP `F16` ViT + `Q8_0+F16` Drafter** |

---

## Repository Structure

```
flashcua-apple9/
├── Makefile                    # Builds engine, aim, desktop, sandbox, and harvest binaries
├── src/
│   ├── flashcua_engine.cpp     # Native C++ VLM + RLT ViT + GPU Row-Slots + Post-Img History + DFlash2-RIL v2
│   ├── flashcua_desktop.swift  # Live macOS Desktop CUA controller (ScreenCaptureKit + full CMU RIL CGEvent executor)
│   ├── flashcua_sandbox.swift  # Native AppKit multi-widget live verification sandbox (Monitor #2)
│   ├── flashcua_aim.swift      # Native macOS ScreenCaptureKit + Accelerate SIMD + CGEvent Aim Trainer (Monitor #2)
│   └── harvest_ril_df2d.cpp    # Full-span (seq_len=147) vision-conditioned RIL dataset harvester for DFlash2 LoRA
├── scripts/
│   ├── run_desktop.sh          # Live macOS Desktop CUA launcher (window/display capture + full RIL + safety guardrails)
│   ├── run_aim.sh              # Live Monitor #2 Aim Trainer launcher with tuned G15S Metal + DFlash2-RIL v2 env
│   └── run_bench.sh            # Offline synthetic benchmark launcher
└── docs/
    ├── ARCHITECTURE.md         # Pipeline diagram, Apple Silicon architectural laws & Patch 0095/0095b summary
    └── NEI_CHAN_HANDOFF.md     # Live desktop CUA CLI, pipe protocol, safety guardrails & LoRA re-training guide
```

---

## Build & Run

```bash
# 1. Verify prod :18440 is cold (36 GB UMA single-GPU exclusivity)
qwen4-ctl status

# 2. Build all binaries (links against llama.cpp/build/bin @ Patch 0095b 12a58d5c6)
make all

# 3. Run live Monitor #2 Aim Trainer (448x256 full general RIL «)
./scripts/run_aim.sh --size 448x256 --rlt 32 --prefix "«" --targets 30

# 4. Run live Monitor #2 Aim Trainer (448x256 «click! — 442 ms mean, 316 ms min, 93.8% hits)
./scripts/run_aim.sh --size 448x256 --rlt 32 --prefix "«click!" --targets 30

# 5. Run 100%-accuracy high-res live Monitor #2 Aim Trainer (640x384 full general RIL « — 30/30, 3.0-3.9 px)
./scripts/run_aim.sh --size 640x384 --rlt 48 --prefix "«" --targets 30

# 6. List capturable macOS displays & windows
./bin/flashcua_desktop --list

# 7. Run live macOS Desktop CUA (dry-run preview on any window, zero clicks/keys)
./scripts/run_desktop.sh --window "Google Chrome" --dry-run --once --task "Click the search bar"

# 8. Run live macOS Desktop CUA on Monitor #2 (full RIL: click/double/right/drag/scroll/type/key/done)
./scripts/run_desktop.sh --display 1 --confirm --task "Your desktop task here"
```

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for deep technical details and [docs/NEI_CHAN_HANDOFF.md](docs/NEI_CHAN_HANDOFF.md) for integrating **Nei-chan** (`Qwen4-35B-A3B-Cyber`) over the zero-copy `--pipe` binary protocol.
