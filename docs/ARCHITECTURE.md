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

## Thirteen Architectural Laws Discovered on Apple Silicon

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

8. **Post-Scaler `IosaColorManager` ROI Coordinates & Zero-Copy 48-Byte `IOSATransformRects` `MSR_ASE_CORE` Foveation (Probes 52, 95 & Patch 0105 — LIVE in `src/flashcua_msr.mm`):**
   `IosaColorManager`'s `HistogramOffsetX/Y/Width/Height` (`HistogramBinMode = @1`, `uint32_t hbuf[4096]`, 3×128 bins at `hbuf[1..384]`) operate in **post-scaler output (`dst_w × dst_h`) coordinates**, not `src_w × src_h`. On foveated `«zoom!X1,Y1,X2,Y2»` crops (`>= 32×32` source), `IOSurfaceAcceleratorTransformSurface` accepts the ARM64-verified 48-byte `IOSATransformRects` struct (`uint64_t src_x/y/w/h` in 16.16 fixed-point `px << 16`, `uint32_t dst_x/y/w/h` in integer pixels) alongside `DirectionalScalingEnable = @YES` (`MSR_ASE_CORE` `0x09b`), executing zero-copy hardware crop + 0.0-LSB anti-ringing 2× upscale + RGB24 convert + 3×128 histogram in **`0.55 ms` (`1,817.1 FPS`, exact `(20,230,40)` pixel match, `0%` GPU)**!

9. **Zero-GPU Non-AX Optical Grounding via `VNRecognizeTextRequest` Rev 3 Fast + `H15` ANE Escalation (Probe 69 — LIVE in `src/flashcua_ocr.swift`):**
   Ring-0 DTrace FBT proved `VNRecognizeTextRequest` Revision 3 (`.fast`, `usesLanguageCorrection = false`) emits **exact `0` `AGXG15S` GPU calls and `0` `H11ANEIn` ANE calls** (pure CPU + `MSR17`), scanning a `1280×720` dark canvas UI in **`6.29 ms`** (`3.55 ms` on foveated `regionOfInterest`, `4.93 ms` / `0` false positives on blank screen) with per-button substring bounding boxes (`VNRecognizedText.boundingBox(for:)`). `LiveOCRGrounder` triggers automatically (`--ocr auto`, `0.0 ms` overhead when AX is already rich) on sparse-AX surfaces (Electron/WebGL/canvas/games/`--display`), foveated `«zoom!...»`, or stalled steps, fusing deduplicated OCR targets straight into `LiveAXGrounder`'s `UI[...]` map and `State: ocr="..."` readout.

10. **0%-GPU `IosaColorManagerMSR16` HDR10/EDR → SDR Normalization (Probe 57 — LIVE in `src/flashcua_msr.mm`):**
    Enabled via `--hdr` (`64RGBAHalf` extendedLinearDisplayP3 capture) or automatically on `P010` (`'x420'`) HDR surfaces: `HDRProcessor` (`hw_type = 1 [MSR]`) generates a `48,384`-byte MSR TLV passed via `IOSurfaceAcceleratorCommApi` (`in_type = 3`, `HDREnable = @YES`), tone-mapping 1080p BT.2020 PQ → SDR in **`1.82 ms` (`550.9 FPS`)** with exact post-scaler 3×128-bin hardware histogram (`0%` GPU).

11. **0%-GPU `AppleJPEGHalV8` Trajectory Recording & `1.61 ms` `H15` ANE Saliency Foveation Hints (Probes 71 & 74 — LIVE in `src/flashcua_silicon_media.mm`):**
    `--save-frames <dir>` converts `32BGRA → 420f NV12` on `MSR17` and encodes via `CMPhotoCompressionSession` (`QualityControllerType = @3`, `RequireHardwareCodec = @YES`, `2.60 ms` @ `1280×720`, `23.3 KB` Q85 vs `17.3 KB` Q25, `0%` GPU) alongside `trajectory.jsonl` for DFlash2-RIL v4 harvesting. `--saliency auto` invokes `MediaAnalysis.framework` `VCPImageSaliencyAnalyzer` on `H15` ANE (`1.61 ms`, `0%` GPU) on stalled steps or empty AX+OCR screens to inject `Focus[(X1,Y1)-(X2,Y2)]` foveation hints.

12. **Zero-Contention `BNNSGraph` AMX (`M ∈ [5..15] → 16` Pad Law) & Steered Public `MPSGraph → H15 ANE` Sidecar Compute (Probes 81 & 83 — LIVE in `src/flashcua_silicon_compute.mm`):**
    `fcua_bnns_swiglu_*` compiles dynamic-batch MIL 1.3 FP16 SwiGLU on `libBNNS.dylib` (`0%` GPU / `0%` ANE; `0.024 ms` @ `M=1` `1024×2048`) and automatically zero-pads `M ∈ [5..15] → 16` to dodge Apple's `30.1×` L1D-miss AMX-repack cliff (`0.363 ms → 0.216 ms` on `M=8`, `1.68×` speedup, `maxDiff = 3e-5`). `fcua_mps_swiglu_*` steers 100% public `MPSGraph` onto physical `H15` ANE via `optimizationProfile = PowerEfficiency` (`0.445 ms` @ `M=64`, `maxDiff = 6.4e-4`, zero private ANE framework!).

13. **Zero-Copy `MSR17 (RGhA FP16) → H15 ANE` Vision Backbone & Hardware Pre-Processing (`Probes 105 & 107` — LIVE in `src/flashcua_silicon_compute.mm` & `src/flashcua_msr.mm`):**
    `fcua_ane_vision_*` uses 48-byte `IOSATransformRects` on `MSR17` to crop/resize live `32BGRA` desktop frames directly into a `CVPixelBufferCreate` `kCVPixelFormatType_64RGBAHalf` (`RGhA`, FP16) `IOSurface`, mapped **zero-copy** straight into `_ANEInMemoryModel` as `tensor<fp16, [1, 1, H, W*4]>` with on-chip `reshape → transpose` and 64-byte spatial-row output alignment (`[1, 1, 1, 1024]`). Verified on a real 5-layer `646k`-param Conv2D vision backbone at **`0.84 ms/frame` (`1,192.2 FPS` | `msr=0.52 ms`, `ane=0.32 ms`, `0` CPU copies, `0` GPU calls)** with real input sensitivity (`L2=1.1310`, `max|A-B|=0.12482`, `cosDiff=0.11809`). `fcua_msr_set_preprocess` also exposes 0%-GPU hardware `Transform` (`0..7`, `--transform`/`--rotate`), `ColorRemapMode` (`1..4` invert/grayscale on `NV12→BGRA`, `--color-remap`), and `PixelAveraging=@YES` (`--pixel-avg`).

---

## Future Zero-Copy Silicon Roadmap (Probes 55–107)

- **In-Process Zero-Copy `MSR17 ↔ G15S` Metal ViT Path (`Probes 55, 57, 89, 95`):** Eliminate the `'FCUA'` CPU RGB24 pipe by binding adaptive lossless-first compressed `IOSurface` targets (`-BGA` `0.77×` / `-RhA` `0.76×` RAM — `MaxDiff = 0.00` bit-exact lossless on UI/desktop tiles; **always allocate compressed surfaces via `CVPixelBufferCreate`, never bare `IOSurfaceCreate`**, to preserve HTPC tile planes and avoid `dart-scaler` write faults!) directly as `MTLTexture` on `G15S`, synchronized via zero-CPU hardware `MTLSharedEvent` (`SharedEventSrcRef`/`Wait`/`Signal`, `0.04 ms` overhead — mandatory since Probe 89 proved `MTLResourceStorageModeShared` is non-coherent mid-dispatch; keep any custom Metal kernels `≤ 80` live FP32 registers).
- **Interactive GPU QoS Preemption & Multi-Process ANE Coexistence (`Probes 90, 91, 94`):** Set `MTLIOAccelCommandQueue::setGPUPriority:0` (`HIGH`) on interactive UI/overlay Metal queues to preempt `LOW` (`prio=2`) background GPU work at `p50 = 0.084 ms` (`11,964×` speedup); two competing OS processes (`FlashCUA` + `llama-server`) share `H15` ANE Cached at `Jain = 0.99999` fairness (`0.3%` skew) with zero starvation, and mixed 4K HW JPEG decode+encode + `MSR17` sustains `591.4` 4K FPS at `0.00 W` GPU.
- **Programmable `MSR_ASE_CORE` Peaking & Outbound Register Stats (`Probe 63`):** Drive `ASEProcessing.framework` `CommApi in_type=4` (`988`-byte 5-chunk `MSRHcu` TLV `'fram'..'fraq'`, `160–171 FPS` 1080p→4K NV12) for tunable small-font edge peaking and hardware register stats readback (`getOutboundASEStatsFromRegisters`) when operating natively on `ScreenCaptureKit` `NV12` (`420v`) frames.
- **Zero-Dep Perceptual Diff & Zero-Capture Telemetry (`Probes 59, 61, 67`):** Use stock macOS `AppleJPEGXL.framework`'s native `JxlButteraugli` C API for perceptual settle/regression scoring in evals, alongside unprivileged `24.0 MHz` `PMGR` duty-cycle counters (`DEV130` ANE, `DEV144` MSR, `DEV155` `MSR_ASE_CORE`) and live `DCP` `[display stats]` (`frame_count`, `apl_sum`) for near-zero-milliwatt idle wake gating.

---

## Companion `llama.cpp` Patches (`m3pro-hyperopt` @ `p0105-9df01a9d0`)

The Active-Cell Sparse RLT ViT API lives in `/Volumes/External NVMe/Models/llama.cpp` (`m3pro-hyperopt`):
- `tools/mtmd/mtmd.h`: exports `mtmd_qwen3vl_set_active_cells` / `mtmd_qwen3vl_get_active_cells`
- `tools/mtmd/mtmd-subcontext.cpp`: thread-local active cell list, exact full-grid 2D M-RoPE position extraction for the `4*K` active patches, and dynamic `out_batch_embd` sizing
- `tools/mtmd/models/qwen3vl.cpp`: gathers `4*K` active patches via `ggml_get_rows` right after full-resolution `Conv2d + bias + bilinear learned_pos_embd`, running all 27 ViT layers + deepstack + projector only on active patches
