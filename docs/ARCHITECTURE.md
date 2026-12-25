# FlashCUA-Apple9 Architecture

**FlashCUA-Apple9** ports CMU L3 Lab's [FlashCUA](https://cmu-l3.github.io/blog/2026/flashcua/) architecture from a 1× NVIDIA B300 datacenter GPU (8 TB/s HBM3e) onto a single **Apple M3 Pro 36 GB laptop (150 GB/s UMA)** running **Qwen4-35B-A3B-Cyber-Q4_K_M**, beating OpenAI Skydive's 504 ms Aim Trainer baseline locally while preserving pixel-level visual grounding.

---

## End-to-End Pipeline

```
macOS Window / Display
  │  ScreenCaptureKit (32BGRA CVPixelBuffer, hardware-scaled 480×272)
  │  + Accelerate vImageScale_ARGB8888 (edge-to-edge, 0 letterboxing, <0.1 ms)
  ▼
Binary IPC Pipe ('FCUA' 20-byte header + raw RGB24 bytes — 0 HTTP, 0 JPEG, 0 base64)
  ▼
┌────────────────────────────────────────────────────────────────────────────┐
│ flashcua_engine (Native C++ / Qwen4-Hyperopt Metal G15S)                   │
│                                                                            │
│ 1. Chunk-0 Prefix State Reuse:                                             │
│    llama_memory_seq_cp(seq 0 → seq 1) restores frozen system + task GDN+KV │
│    in <0.2 ms.                                                             │
│                                                                            │
│ 2. Patch-Delta Sparse ViT (Patch 0095 in libmtmd / qwen3vl.cpp):           │
│    - Diff 32×32 cells against verified static background (bg_rgb)          │
│    - Restore matching clean cells bit-exactly from bg_embd (0 float drift) │
│    - Run full-res Conv2d + bilinear learned_pos_embd, then gather ONLY 4×K │
│      active patches (K=32 at 448×256, K=48 at 640×384) through all 27 ViT  │
│      layers + deepstack + mm_0/mm_1 projector with exact 2D M-RoPE pos     │
│    - Splice active cells + 1-cell halo back into full-grid embd_cache so   │
│      Qwen4's 30 recurrent GDN layers always see the exact full token grid  │
│                                                                            │
│ 3. Bit-Exact Row-Prefix KV/GDN + DFlash2 Checkpointing (--row-ckpt):       │
│    - Hash each row of embd_cache against verified clean background rows    │
│    - Restore highest matching row checkpoint (exact GDN + KV + ctx_dft)    │
│    - Prefill ONLY rows below first_dirty + 11 suffix tokens in ONE fused   │
│      mixed-batch dispatch (2D M-RoPE image + explicit 1D M-RoPE suffix)    │
│                                                                            │
│ 4. RIL-Specialized DFlash2 Speculative Decoding (B=12):                    │
│    - Inject target hc_mixed features directly on-GPU via pure-token view   │
│      at strictly consecutive 1D positions [start_img_tok .. n_total-1]     │
│    - Draft up to 11 RIL tokens per step using 7.35 MB RIL-retuned LoRA     │
│      merged into Q8_0 + F16(fc.weight, selector_hidden.weight)             │
│    - Early-stop instantly on '»' or completed 3-digit Y coordinate         │
└────────────────────────────────────────────────────────────────────────────┘
  │  JSON response line: {"ril":"«click!310,710»","vit_ms":...}
  ▼
CGEvent mouse/keyboard dispatch (postToPid for sandboxed target, HID for live desktop)
```

---

## Nine Architectural Laws Discovered on Apple Silicon

1. **Hybrid GDN + QSA Token-Count Invariance Law:**
   30 of 40 layers in Qwen4-35B-A3B are recurrent Gated Delta Net (GDN) layers with no 2D M-RoPE—they infer spatial row/column structure from sequential token count. Dropping visual tokens before the LLM collapses grounding to 0% (snapping to `1/3` and `1/2`). Running Sparse ViT on `K` active cells and splicing into a full-grid `embd_cache` preserves 100% GDN token count and delivers **~2–3 px** grounding precision while cutting ViT cost by **3×–6.4×**.

2. **Bit-Exact Static Background Restoration Eliminates ViT Halo Ghosts & Row-Hash Drift:**
   Re-encoding an erased region with Sparse ViT produces tiny floating-point differences vs Dense ViT, which both leaves subtle 1–2 cell attention ghosts and breaks bitwise row hashes for Row-Prefix Checkpointing. Tracking verified static cells (`bg_rgb` + `bg_embd`) and restoring unchanged cells via `memcpy` eliminates ghost targets, halves Sparse ViT cell pressure, and unlocks 100% bit-exact Row-Prefix KV/GDN checkpoint reuse.

3. **Explicit 1D M-RoPE Suffix Positions in Mixed Multimodal Batches:**
   `common_batch::add()` initializes `pos = {p, 0, 0, 0}`, whereas separate text prefill under Qwen3VL/Qwen4VL M-RoPE uses `{p, p, p, 0}`. Setting `fused.tokens[idx].pos = {sp, sp, sp, 0}` makes fused single-dispatch `[image + suffix]` prefill bit-exact with split prefill.

4. **DFlash2 On-GPU Vision Feature Injection Requires a Pure-Token View + Post-Draft Noise-Block KV Trim:**
   `common_speculative_impl_draft_dflash::process()` rejects mixed batches where `has_token() == has_embd()`, even though `use_dev_features == true` only reads row indices and `pos[0]` from `ctx_tgt`'s GPU device feature buffer. Passing a pure-token `dft_view` (per sub-batch, with consecutive 1D `pos[0] = start_img_tok + off + i`) **before** `common_speculative_begin()` injects all vision + suffix `hc_mixed` features zero-copy on GPU. Immediately after `common_speculative_draft()`, trimming `ctx_dft` at `dft_pos` (`llama_memory_seq_rm(..., 1, dft_pos, -1)`) removes temporary noise-block KV cells so subsequent `process()` calls never trigger a full `ctx_dft` KV wipe.

5. **Preserve FP16 Precision on `fc.weight` and `selector_hidden.weight` When Merging DFlash2 LoRAs:**
   Stock text-trained DFlash2 has **0.000/11** acceptance on vision-conditioned RIL (`mean_len = 1.000`). A 7.35 MB LoRA trained in 43s on M3 Pro MPS lifts held-out `mean_len` to **4.375** (`p1=0.88, p2=0.81, p3=0.81`). Naive `Q4_K_M` re-quantization of the merged drafter corrupts the rank-16/32 vision-coordinate projections (`fc.weight` and `selector_hidden.weight`), whereas keeping those two tensors in **F16** inside a **Q8_0** merged drafter (`Qwen4-35B-A3B-DFlash2-RIL-Q8_0.gguf`, 370 MB) matches full FP16 LoRA acceptance (`65.7%`, up to `7/8` and `5/5` exact matches) with zero LoRA runtime matmul overhead.

6. **Non-Preemptive `G15S` Compute Queues Mandate 0%-GPU CUA Vision Offload & Idle-Sleeping Overlays (Probes 60 & 80):**
   Apple M3 Pro `G15S` compute queues do not preempt long kernels: even a tiny `0.255 ms` Metal command on a second `MTLCommandQueue` stalls `+87.33 ms` behind an active `llama.cpp` prefill kernel, and a continuous 60 Hz full-screen CoreAnimation overlay forces `WindowServer` to contend on the same G15S GPU every 16 ms. Conversely, Ring-0 6-engine simultaneous die-saturation testing (Probe 80) proved `MSR17` + `MSR_ASE_CORE` 4K (`294.3 FPS`, **`104.1%` retention** @ `0.19 W`) suffers **zero slowdown** even while `G15S` GPU + `H15` ANE + `AMX` simultaneously pull `21.62 TFLOPS` (`92.9%` mean 6-engine retention @ `38.1 W` total). Offloading screen scaling, foveated crop-zoom, and hardware ROI change histograms to `MSR17` / `MSR_ASE_CORE` (`src/flashcua_msr.mm`) and sleeping `FairyCursorOverlay` (`src/flashcua_cursor.swift`) when stationary keeps G15S 100% dedicated to VLM inference.

7. **Coded-Space UI Downscaling Parity via `DisablePseudoLinearScaling = @YES` (Probe 55, `MMIO 0x480`):**
   Default macOS `IOSurfaceAccelerator` scales RGB in sRGB pseudo-linear light space, washing 1 px dark-on-light macOS UI hairlines and 9 px text from coded `(127,127,127)` up to `(187,187,187)` (`14.46 dB` PSNR delta vs PyTorch/PIL training preprocessors). Enabling `DisablePseudoLinearScaling = @YES` in `src/flashcua_msr.mm` restores exact coded-value averaging at `0.00 ms` / `0.00 W` overhead (`1,179 FPS` `1080p→540p` @ `0.035 W`).

8. **Post-Scaler `IosaColorManager` ROI Coordinates & Zero-Ringing `MSR_ASE_CORE` Foveation (Probes 52 & Patch 0105):**
   `IosaColorManager`'s `HistogramOffsetX/Y/Width/Height` (`HistogramBinMode = @1`, `uint32_t hbuf[4096]`, 3×128 bins at `hbuf[1..384]`) operate in **post-scaler output (`dst_w × dst_h`) coordinates**, not `src_w × src_h`. On foveated `«zoom!X1,Y1,X2,Y2»` crops (`>= 32×32` source), `DirectionalScalingEnable = @YES` engages `MSR_ASE_CORE` (`0x09b`) to eliminate polyphase sinc's `15.0` LSB ringing halo down to `0.0` LSB undershoot/overshoot.

9. **Zero-GPU Non-AX Optical Grounding via `VNRecognizeTextRequest` Rev 3 Fast + `H15` ANE Escalation (Probe 69 — LIVE in `src/flashcua_ocr.swift`):**
   Ring-0 DTrace FBT proved `VNRecognizeTextRequest` Revision 3 (`.fast`, `usesLanguageCorrection = false`) emits **exact `0` `AGXG15S` GPU calls and `0` `H11ANEIn` ANE calls** (pure CPU + `MSR17`), scanning a `1280×720` dark canvas UI in **`6.91 ms`** (`4.57 ms` on foveated `regionOfInterest`, `5.45 ms` / `0` false positives on blank screen) with per-button substring bounding boxes (`VNRecognizedText.boundingBox(for:)`). `LiveOCRGrounder` triggers automatically (`--ocr auto`, `0.0 ms` overhead when AX is already rich) on sparse-AX surfaces (Electron/WebGL/canvas/games/`--display`), foveated `«zoom!...»`, or stalled steps, fusing deduplicated OCR targets straight into `LiveAXGrounder`'s `UI[...]` map and `State: ocr="..."` readout.

---

## Future Zero-Copy Silicon Roadmap (Probes 55–89)

- **In-Process Zero-Copy `MSR17 ↔ G15S` Metal ViT Path:** Eliminate the `'FCUA'` CPU RGB24 pipe by binding adaptive lossless-first compressed `IOSurface` targets (`-BGA` `0.77×` / `-RhA` `0.76×` RAM — `MaxDiff = 0.00` bit-exact lossless on UI/desktop tiles!) directly as `MTLTexture` on `G15S`, synchronized via zero-CPU hardware `MTLSharedEvent` (`SharedEventSrcRef`/`Wait`/`Signal`, `0.04 ms` overhead — mandatory since Probe 89 proved `MTLResourceStorageModeShared` is non-coherent mid-dispatch; keep any custom Metal kernels `≤ 80` live FP32 registers).
- **0%-GPU HDR10 / EDR Display Normalization:** For HDR/EDR captures (`'L10r'`/`'RGhA'`), pass `HDREnable = @YES` + `HDRProcessing.framework` MSR TLV (`394.7 FPS` 1080p @ `+31–98 mW` MSR) to normalize HDR desktop pixels to SDR before ViT encoding without touching the GPU.
- **Programmable `MSR_ASE_CORE` Peaking & Outbound Register Stats (Probe 63):** Drive `ASEProcessing.framework` `CommApi in_type=4` (`988`-byte 5-chunk `MSRHcu` TLV `'fram'..'fraq'`, `160–171 FPS` 1080p→4K NV12) for tunable small-font edge peaking and hardware register stats readback (`getOutboundASEStatsFromRegisters`) when operating natively on `ScreenCaptureKit` `NV12` (`420v`) frames.
- **Sub-2 ms `H15` ANE Saliency, Dual-Engine `370.6 FPS` HW JPEG, Steered `MPSGraph→ANE` & `BNNSGraph` AMX (Probes 70, 71, 74–89):** `MediaAnalysis.framework` `VCPImageSaliencyAnalyzer` (`1.56 ms` / `639.9 FPS` quiet-die on `H15` ANE + `MSR17`, `0` GPU) supplies sub-2 ms attention ROIs; multi-threaded `CMPhotoCompressionSession` (`jpeg0 + jpeg1`, `370.64 FPS` standalone / `234.4 FPS` under full 6-engine saturation, `QualityControllerType = @3`, `0%` GPU) accelerates frame recording; public `MPSGraph` supports bi-directional ANE/GPU steering (`optimizationProfile = 1` steers `M=64` onto `H15` ANE up to `11.99 TFLOPS` 2T, while `allowedComputeDevices = 1` / `optimizationLevel = 0` locks to `G15S` GPU with `0.00 W` ANE); and `libBNNS.dylib` `BNNSGraph` (`20 µs` / `624.6 GFLOPS` at `M=1`, `2.54 TFLOPS` AMX, `195 µs/layer` Qwen block, zero-pad `M ∈ [5..15] → 16` to avoid the `5.0×` L1D-miss cliff) enables zero-GPU local sidecar action/draft MLPs.
- **Zero-Dep Perceptual Diff & Zero-Capture Telemetry (Probes 59, 61, 67):** Use stock macOS `AppleJPEGXL.framework`'s native `JxlButteraugli` C API for perceptual settle/regression scoring in evals, alongside unprivileged `24.0 MHz` `PMGR` duty-cycle counters (`DEV130` ANE, `DEV144` MSR, `DEV155` `MSR_ASE_CORE`) and live `DCP` `[display stats]` (`frame_count`, `apl_sum`) for near-zero-milliwatt idle wake gating.

---

## Companion `llama.cpp` Patches (`m3pro-hyperopt` @ `p0105-9df01a9d0`)

The Active-Cell Sparse RLT ViT API lives in `/Volumes/External NVMe/Models/llama.cpp` (`m3pro-hyperopt`):
- `tools/mtmd/mtmd.h`: exports `mtmd_qwen3vl_set_active_cells` / `mtmd_qwen3vl_get_active_cells`
- `tools/mtmd/mtmd-subcontext.cpp`: thread-local active cell list, exact full-grid 2D M-RoPE position extraction for the `4*K` active patches, and dynamic `out_batch_embd` sizing
- `tools/mtmd/models/qwen3vl.cpp`: gathers `4*K` active patches via `ggml_get_rows` right after full-resolution `Conv2d + bias + bilinear learned_pos_embd`, running all 27 ViT layers + deepstack + projector only on active patches
