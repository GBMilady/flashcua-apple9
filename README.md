# FlashCUA-Apple9

**Real-time local Computer-Use Agent (CUA) on Apple Silicon (M3 Pro 36 GB, 150 GB/s UMA)** running **Qwen4-35B-A3B-Cyber-Q4_K_M**—porting CMU L3 Lab's [FlashCUA](https://cmu-l3.github.io/blog/2026/flashcua/) and extending it with **Active-Cell Sparse RLT ViT** (`llama.cpp` Patch 0095/0095b), **GPU-Resident Row-Prefix KV/GDN Checkpointing**, and a **7.35 MB Full-Span RIL-Specialized DFlash2 Speculative Drafter + Lossless Grammar Polishing**.

Beats **OpenAI Skydive (504.0 ms)** locally on live macOS `ScreenCaptureKit` + `CGEvent` Aim Trainer with **93.8%–100.0% accuracy**, down to **`316.0 ms` total reaction** and **`61.5 ms` full-command decode**, and drives full multi-step macOS desktop workflows down to **`582.6 ms` / step** (`709.5 ms` mean `--adaptive-res`, `745.2 ms` steady-state at full `640×384`).

**Pre-trained DFlash2-RIL LoRAs & Merged Drafters (MIT):** [`Kirtaner/FlashCUA-Apple9-DFlash2-RIL`](https://huggingface.co/Kirtaner/FlashCUA-Apple9-DFlash2-RIL) on Hugging Face (`dflash2_ril_v2_lora.gguf`, `dflash2_ril_v3_lora.gguf`, and zero-overhead merged `Q8_0+F16` drafters).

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
| **Strike 4** | H15 ANE Sparse-RLT ViT (`--mmproj-ane`, `GGML_ANE_MMPROJ=1`, re-tested with Patch 0096 `GGML_ANE_ASYNC_PIPE=1`) | **`220.3 ms`** (`K=32`) / **`331.7–384.5 ms`** (`K=48` w/ Patch 0096) vs **`38.2–56.1 ms`** on G15S Metal (`6×–8×` slower) | **REJECTED (Metal wins)** |
| **Strike 5** | Full Live macOS Desktop CUA (`bin/flashcua_desktop` + `bin/flashcua_sandbox` + post-image suffix history `flags & 2`) on unmodified `Q4_K_M` | **5/5 zero-error live multi-step workflow** (`click` → `type!"hello nei-chan"` → `click` checkbox → `click` Submit → `done!`) on Monitor #2 via real `ScreenCaptureKit` + `CGEvent`; post-image history keeps Chunk 0 frozen (`vit` `665 → 83.4–90.7 ms`) | **KEEP (Shipped Live!)** |
| **Strike 6** | Desktop Overdrive: Frame-0 incremental GPU top-row checkpoints (`r03`–`r11`), compact post-image history, extended lossless grammar polishing (`!"`/`!»`/`»`), **Multi-Verb `DFlash2-RIL v3`** (`mean_len` `1.000 → 3.542`), change-triggered `NSCondition` repaint settle (`300 → 82–87 ms`), & `--adaptive-res` | **`640×384`:** **`963.9–977.0 ms` mean** (**`745.2 ms` steady**, `pre=182.3 ms` on `[r11]`, `vit=56.1 ms`) + **`87.1 ms` settle** (5/5 zero-error!). **`--adaptive-res` (`448×256`):** **`709.5 ms` mean / `582.6 ms` min** (`39.9 ms` ViT) + **`82.2 ms` settle** (`1.83×` faster wall-clock!) | **KEEP (Core Win)** |
| **Real-App Hardening** | Auto aspect-preserving VLM grid (`240`-tok budget), `CGWarpMouseCursorPosition` cross-monitor click/double-click fidelity, `[NO_CHANGE]` greedy loop-breaker, repaint-stabilization settle for `Return`/`double!`, and `+`-chord key normalization (`cmd+b` == `cmd,b`) | **Live 6-App macOS Battery (Monitor #2):** **TextEdit** 5/5 (`900.5 ms`, `Helvetica-Bold`), **Terminal** 4/4 (`925.7 ms`, `606.7 ms` `[r10]`), **Finder** 2/2 (`double!` → `FOUND_ME_42.txt`), **Safari Wikipedia** 5/5 (`click`→`type`→`Return`→`scroll!`→`October 2023`), **Safari `humanbenchmark.com/tests/aim`** (`499.1 ms` min, `695.0 ms` mean), **Calculator** (native portrait `416×576`) | **KEEP (Shipped Live!)** |
| **Silicon Visual Cortex & Hybrid AX** | Stock userspace **`MSR_ASE_CORE` (`0x09b`)** zero-GPU anti-ringing scaler (`DirectionalScalingEnable`) + **`IosaColorManager`** 3×128-bin hardware post-scaler ROI histogram (`src/flashcua_msr.mm`, `--roi`), zero-popup pure-AX harness (`bin/flashcua_ax`, 0 `osascript`), task-filtered **`LiveAXGrounder`** (`--ax`), & budget-forced **`--think <N>`** / **`--auto-think <N>`** two-gear micro-CoT | **Zero TCC popups** across all 5 apps; **Finder** 2/2 consecutive passes, **TextEdit** 5/5, **Terminal** 4/4, **Safari Wikipedia** 5/5; **Calculator** 6/6 exact button hits (`4,2,×,1,3,=` → `main display="546"`). Patch 0102/0103 A/B: G15S Metal (`54–58 ms` ViT, `2.47 s` load) beats ANECIR `INT8_W8A16` (`322–422 ms`) & `MTLIO` (`10.4 s` warm load) | **KEEP (Core Win)** |
| **Next-Tier CUA + Fairy Orb Virtual Cursor** | Zero-interference background execution (`--background`, default ON for `--window`: AX-first `AXPress` + `AXSelectedText` + `AXMenuBar` shortcut dispatch + window-stamped `CGEvent.postToPid` — never moves user cursor or steals focus!), 60 FPS CoreAnimation **Glowing Fairy Orb** virtual second cursor + stardust trail ([src/flashcua_cursor.swift](src/flashcua_cursor.swift), `sharingType = .none` so 100% invisible to `ScreenCaptureKit`!), **PID-inclusive `SCContentFilter`** + AX menu/sheet/dialog traversal, **closed-loop `AXUIElementCopyElementAtPosition` hit verification**, & hardware **`MSR_ASE_CORE` 2×–4× foveated `«zoom!X1,Y1,X2,Y2»`** (`fcua_msr_crop_scale_bgra_to_rgb_and_hist`) | Compile-verified (`0` warnings, linked against `llama.cpp @ p0105-9df01a9d0`); live `N=3` reliability scorecard queued | **READY FOR `N=3` EVAL** |
| **Apple Silicon Offload Suite (Probes 55–107)** | **Probe 55** `DisablePseudoLinearScaling = @YES` (`0.00 ms`), **Probe 57** 0%-GPU `IosaColorManagerMSR16` HDR10/EDR→SDR (`--hdr`, `1.92 ms`), **Probe 69** 0%-GPU `LiveOCRGrounder` (`--ocr auto`, `6.20 ms` 720p), **Probe 71** `1.43 ms` `H15` ANE saliency (`--saliency auto`), **Probe 74** `1.60 ms` `AppleJPEGHalV8` HW JPEG + `trajectory.jsonl` (`--save-frames`), **Probes 81/83** `BNNSGraph` AMX (`0.024 ms` `M=1`, `M∈[5..15]→16` pad) + steered `MPSGraph→H15 ANE`, **Probe 95** `0.53 ms` (`1,893 FPS`) zero-copy 48B `IOSATransformRects` ASE crop, **Probe 105** `0.84 ms` (`1,192 FPS`, `0` CPU copies, `0` GPU) zero-copy `MSR17 RGhA → H15 ANE` 5-layer vision backbone, & **Probe 107** `Transform`/`ColorRemapMode`/`PixelAveraging` (`--rotate`, `--color-remap`, `--pixel-avg`) | `make test-ocr` + `make test-silicon` (7/7 suites) **100% PASS (0 failures, 0 warnings)** on M3 Pro | **SILICON VERIFIED** |
| **Ablation** | `mmproj-Q8_0` vs `mmproj-F16` & `Q4F16` drafter vs `Q8_0+F16` drafter | `mmproj-F16` matched `Q8_0` speed (`52.9` vs `53.2 ms`) with higher accuracy (`9/9` vs `8/9`); `Q8_0+F16` drafter beat `Q4F16` by ~35 ms/frame | **KEEP `F16` ViT + `Q8_0+F16` Drafter** |

---

## Repository Structure

```
flashcua-apple9/
├── Makefile                    # Builds engine, aim, desktop, sandbox, and harvest binaries
├── src/
│   ├── flashcua_engine.cpp     # Native C++ VLM + RLT ViT + GPU Row-Slots + Post-Img History + --think + DFlash2-RIL
│   ├── flashcua_desktop.swift  # Live macOS Desktop CUA (PID-inclusive SCK + MSR_ASE_CORE zoom + Closed-Loop AX + BG input)
│   ├── flashcua_cursor.swift   # 60 FPS CoreAnimation Glowing Fairy Orb virtual second cursor + stardust trail (VLM-invisible)
│   ├── flashcua_ocr.swift      # Probe 69 0%-GPU Vision Rev 3 OCR fallback + LiveAXGrounder fusion & multi-button splitting
│   ├── flashcua_msr.mm / .h    # MSR_ASE_CORE (0x09b) scaler, IosaColorManager ROI hist, & Probe 57 HDR10/EDR->SDR TLV
│   ├── flashcua_silicon_media.mm # Probe 74 AppleJPEGHalV8 CMPhoto HW JPEG + Probe 71 H15 ANE VCPImageSaliencyAnalyzer
│   ├── flashcua_silicon_compute.mm / .h # Probe 83 BNNSGraph AMX (M=5..15->16 pad) & Probe 81 steered MPSGraph->H15 ANE
│   ├── flashcua_ax.swift       # Zero-popup pure Accessibility (AXUIElement + NSWorkspace) window & ground-truth helper
│   ├── flashcua_sandbox.swift  # Native AppKit multi-widget live verification sandbox (Monitor #2)
│   ├── flashcua_aim.swift      # Native macOS ScreenCaptureKit + Accelerate SIMD + CGEvent Aim Trainer (Monitor #2)
│   └── harvest_ril_df2d.cpp    # Full-span (seq_len=147) vision-conditioned RIL dataset harvester for DFlash2 LoRA
├── tests/
│   ├── test_ocr_grounder.swift # Live-silicon unit test for Probe 69 0%-GPU OCR, ROI zoom & AX dedup (`make test-ocr`)
│   └── test_silicon_stack.mm   # Live-silicon test suite for Probes 57, 71, 74, 81 & 83 (`make test-silicon`)
├── scripts/
│   ├── run_desktop.sh          # Live macOS Desktop CUA launcher (auto-aspect, full RIL, UMA exclusivity guard)
│   ├── run_reliability_eval.sh # Strict OS-ground-truth N=3 x 6-app automated reliability eval harness (Monitor #2)
│   ├── run_real_battery.sh     # Live 6-app real-world macOS CUA smoke battery on Monitor #2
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

# 8. Run live macOS Desktop CUA on Monitor #2 (full RIL + DFlash2-RIL v3 + adaptive repaint settle)
./scripts/run_desktop.sh --display 1 --confirm --task "Your desktop task here"

# 9. Ultra-fast adaptive resolution mode (starts at 448x256 RLT=32 -> 582-709 ms/step, auto-zooms to 640x384 on noop/retry)
./scripts/run_desktop.sh --window "Notes" --adaptive-res --confirm --task "Your desktop task here"
```

### Download Pre-Trained DFlash2-RIL Weights (Hugging Face)
```bash
hf download Kirtaner/FlashCUA-Apple9-DFlash2-RIL \
  Qwen4-35B-A3B-DFlash2-RIL-v3-Q8_0.gguf \
  dflash2_ril_v3_lora.gguf \
  --local-dir "/Volumes/External NVMe/Models"
```

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for deep technical details, [docs/NEI_CHAN_HANDOFF.md](docs/NEI_CHAN_HANDOFF.md) for integrating **Nei-chan** (`Qwen4-35B-A3B-Cyber`), and [LICENSE](LICENSE) (MIT).
