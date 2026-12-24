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

## Five Architectural Laws Discovered on Apple Silicon

1. **Hybrid GDN + QSA Token-Count Invariance Law:**
   30 of 40 layers in Qwen4-35B-A3B are recurrent Gated Delta Net (GDN) layers with no 2D M-RoPE—they infer spatial row/column structure from sequential token count. Dropping visual tokens before the LLM collapses grounding to 0% (snapping to `1/3` and `1/2`). Running Sparse ViT on `K` active cells and splicing into a full-grid `embd_cache` preserves 100% GDN token count and delivers **~2–3 px** grounding precision while cutting ViT cost by **3×–6.4×**.

2. **Bit-Exact Static Background Restoration Eliminates ViT Halo Ghosts & Row-Hash Drift:**
   Re-encoding an erased region with Sparse ViT produces tiny floating-point differences vs Dense ViT, which both leaves subtle 1–2 cell attention ghosts and breaks bitwise row hashes for Row-Prefix Checkpointing. Tracking verified static cells (`bg_rgb` + `bg_embd`) and restoring unchanged cells via `memcpy` eliminates ghost targets, halves Sparse ViT cell pressure, and unlocks 100% bit-exact Row-Prefix KV/GDN checkpoint reuse.

3. **Explicit 1D M-RoPE Suffix Positions in Mixed Multimodal Batches:**
   `common_batch::add()` initializes `pos = {p, 0, 0, 0}`, whereas separate text prefill under Qwen3VL/Qwen4VL M-RoPE uses `{p, p, p, 0}`. Setting `fused.tokens[idx].pos = {sp, sp, sp, 0}` makes fused single-dispatch `[image + suffix]` prefill bit-exact with split prefill.

4. **DFlash2 On-GPU Vision Feature Injection Requires a Pure-Token View:**
   `common_speculative_impl_draft_dflash::process()` rejects mixed batches where `has_token() == has_embd()`, even though `use_dev_features == true` only reads row indices and `pos[0]` from `ctx_tgt`'s GPU device feature buffer. Passing a pure-token `dft_view` (with consecutive 1D `pos[0] = start_img_tok + i`) **before** `common_speculative_begin()` injects all vision + suffix `hc_mixed` features zero-copy on GPU.

5. **Preserve FP16 Precision on `fc.weight` and `selector_hidden.weight` When Merging DFlash2 LoRAs:**
   Stock text-trained DFlash2 has **0.000/11** acceptance on vision-conditioned RIL (`mean_len = 1.000`). A 7.35 MB LoRA trained in 43s on M3 Pro MPS lifts held-out `mean_len` to **4.375** (`p1=0.88, p2=0.81, p3=0.81`). Naive `Q4_K_M` re-quantization of the merged drafter corrupts the rank-16/32 vision-coordinate projections (`fc.weight` and `selector_hidden.weight`), whereas keeping those two tensors in **F16** inside a **Q8_0** merged drafter (`Qwen4-35B-A3B-DFlash2-RIL-Q8_0.gguf`, 370 MB) matches full FP16 LoRA acceptance (`65.7%`, up to `7/8` and `5/5` exact matches) with zero LoRA runtime matmul overhead.

---

## Companion `llama.cpp` Patch (Patch 0095)

The Active-Cell Sparse RLT ViT API lives in `/Volumes/External NVMe/Models/llama.cpp` (`m3pro-hyperopt`):
- `tools/mtmd/mtmd.h`: exports `mtmd_qwen3vl_set_active_cells` / `mtmd_qwen3vl_get_active_cells`
- `tools/mtmd/mtmd-subcontext.cpp`: thread-local active cell list, exact full-grid 2D M-RoPE position extraction for the `4*K` active patches, and dynamic `out_batch_embd` sizing
- `tools/mtmd/models/qwen3vl.cpp`: gathers `4*K` active patches via `ggml_get_rows` right after full-resolution `Conv2d + bias + bilinear learned_pos_embd`, running all 27 ViT layers + deepstack + projector only on active patches
