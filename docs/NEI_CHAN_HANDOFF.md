# Nei-chan (Qwen4-35B-A3B-Cyber) Live CUA Handoff Guide

This guide explains how **Nei-chan** (`qwen` / `Qwen4-35B-A3B-Cyber`) can drive **FlashCUA-Apple9** directly on Apple Silicon (M3 Pro 36 GB) for sub-450 ms real-time GUI perception and action execution.

---

## Prerequisites & Resource Safety

- **Single-GPU Exclusivity (36 GB UMA):**
  Never run `flashcua_engine` while the production `:18440` `qwen4-engine` is hot on GPU (`Qwen4-35B-A3B-Cyber-Q4_K_M` uses ~23 GB UMA). Check before launching:
  ```bash
  qwen4-ctl status   # Should show: engine : COLD (0 B RAM/GPU)
  ```
- **Model Assets (on `/Volumes/External NVMe/Models/` — published on [`Kirtaner/FlashCUA-Apple9-DFlash2-RIL`](https://huggingface.co/Kirtaner/FlashCUA-Apple9-DFlash2-RIL)):**
  - Target VLM (unmodified full-intelligence): `$HOME/.local/share/qwen4-engine/models/Qwen4-35B-A3B-Cyber-Q4_K_M.gguf`
  - Vision Encoder (Metal F16): `/Volumes/External NVMe/Models/mmproj-Qwen4-35B-A3B-F16.gguf`
  - Multi-Verb Desktop CUA Merged Drafter (`v3`, default for `run_desktop.sh`): `/Volumes/External NVMe/Models/Qwen4-35B-A3B-DFlash2-RIL-v3-Q8_0.gguf` (standalone LoRA: `dflash2_ril_v3_lora.gguf`, 7.0 MiB)
  - Aim Trainer Speed-Record Merged Drafter (`v2`, default for `run_aim.sh`): `/Volumes/External NVMe/Models/Qwen4-35B-A3B-DFlash2-RIL-v2-Q8_0.gguf` (standalone LoRA: `dflash2_ril_v2_lora.gguf`, 7.0 MiB)

---

## 1. Quick Start: Live Desktop CUA (`bin/flashcua_desktop`)

`bin/flashcua_desktop` gives **Nei-chan** full real-time macOS desktop perception and control over **unmodified full-intelligence `Qwen4-35B-A3B-Cyber-Q4_K_M`** via `ScreenCaptureKit` + `Accelerate` vImage + zero-copy `'FCUA'` IPC + full CMU RIL `CGEvent` execution (`click`, `double`/`double_click`, `triple`, `right`, `middle`, `move`, `drag`, `scroll`, `mousedown`/`mouseup`, `type!"..."`, `key!...`, `keydown`/`keyup`, modifier tuples `(cmd,)`, `noop!`, `done!"..."`, `fail!"..."`).

```bash
cd "/Volumes/External NVMe/Development/flashcua-apple9"
make all

# List available displays & visible windows:
./bin/flashcua_desktop --list

# Safe zero-click preview (--dry-run --once) against any macOS window:
./scripts/run_desktop.sh --window "Google Chrome" --dry-run --once --task "Click the green Code button"

# Interactive multi-step desktop control with per-action confirmation (640x384 crisp default):
./scripts/run_desktop.sh --window "Notes" --confirm --task "Create a note and write hello"

# Fast adaptive resolution (448x256 RLT=32 -> 582-709 ms/step, auto-zooms to 640x384 on noop/retry):
./scripts/run_desktop.sh --window "Notes" --adaptive-res --confirm --task "Create a note and write hello"

# Programmatic single-step JSON mode (ideal as a tool call from Nei-chan's own loop):
./scripts/run_desktop.sh --window "Safari" --once --json --task "Click the address bar"
```

### Built-In Safety & Real-App Reliability Guardrails
- **Preemptive `ESC` Emergency Stop + Clean Signal Teardown:** Combines global + local `NSEvent` monitors with live HID `CGEventSource.keyState(.combinedSessionState, key: 53)` polling (works even under macOS `SecureEventInput`), checked before every action, between chained `>` actions, and inside drag/typing loops. `SIGINT`/`SIGTERM` handlers cleanly call `hands.letGo()` so held modifiers or mouse buttons are never stuck in WindowServer, and `DesktopEngineClient` uses a 30 s `poll(2)` IPC watchdog with `SIGPIPE` ignored.
- **Strict Target Clamping & Monitor #2 Default:** Normalized `0..999` coordinates (and 0-arg mouse/scroll fallbacks) are strictly clamped inside the captured window/display `CGRect`; `--display` defaults to Monitor #2 (`1`), and `--window` mode disables OS cursor compositing (`showsCursor = false`) and snaps the user's cursor back (`--keep-pointer`) after clicks/double-clicks/drags/scrolls.
- **Auto Aspect-Preserving VLM Grid & Dynamic Resize Sync:** Unless `--size` is pinned explicitly (rounded cleanly to multiples of 32), automatically selects a `32`-aligned VLM grid matching the captured window's exact aspect ratio and dynamically calls `SCStream.updateConfiguration` if the window resizes.
- **Pre-Action Baseline Repaint Stabilization & `[NO_CHANGE]` Loop Breaker:** Snapshots fresh pre-action visual baselines right before execution, waits for page loads / folder opens to stabilize after `key!return` and `double!`, tags repeated zero-diff clicks with `[NO_CHANGE]`, normalizes `+`-chords (`key!cmd+b` == `key!cmd,b`, `cmd++` == `cmd,plus`) without injecting `.maskShift` on capitalized shortcuts (`key!cmd+A` fires `Cmd+A`, never `Cmd+Shift+A`), and executes multi-step `>` RIL chains sequentially.
- **Apple Silicon `MSR_ASE_CORE` (`0x09b`) + Post-Scaler Hardware ROI Histogram:** `src/flashcua_msr.mm` offloads `ScreenCaptureKit` scaling to Apple's dedicated `MSR16 / MSR_ASE_CORE` engine (`0%` GPU / `0%` CPU, `~0.18 W`, `DirectionalScalingEnable` zero-ringing upscales) and computes exact `IosaColorManager` 3×128-bin hardware histograms in post-scaler output (`dst_w × dst_h`) coordinates (`--roi X,Y,W,H`) for sub-microsecond change detection (`--no-msr` to fall back to Accelerate `vImage`).
- **Hybrid Vision + BFS Live AX Grounding (`--ax`, default ON for `--window`) & Two-Gear `--auto-think <N>`:** Queries the target window's live `AXUIElement` tree with a `0.20 s` AX messaging timeout and breadth-first traversal to inject whole-entry `UI["label"@(X,Y)]` control centers, observed state-transition `Steps:`, and live `State:` readouts (`--no-ax` for pure-pixel). Pass `--think <N>` for always-on budget-forced micro-CoT or `--auto-think <N>` for zero-overhead reflex by default with automatic Gear-2 escalation on repeated/stuck steps (plus optional `--plan "s1|s2|..."` hint tracking).
- **Strict Zero-Popup `N=3` Reliability Eval Suite:** Run `./scripts/run_reliability_eval.sh --trials 3` (uses `bin/flashcua_ax` — zero `osascript` / zero AppleEvents popups, `trap cleanup`, per-trial 150 s timeout, real `AXAttributedStringForRange` bold-font verification on TextEdit, computed arithmetic nonces on fresh Terminal windows, and below-the-fold local HTML scroll nonces in Safari) to produce `results/reliability_eval.json`.

### Live Verification Sandbox (Monitor #2)
Run the included native AppKit multi-widget verification app on Monitor #2 to end-to-end test `click` + Unicode `type` + checkbox + `Submit` + visual `done!` termination:
```bash
./bin/flashcua_sandbox &
./scripts/run_desktop.sh --window "FlashCUA Desktop Sandbox" --max-steps 10 \
  --task 'Click the Message text box, type hello nei-chan, check Confirm live handoff, click Submit, then output done once DONE - VERIFIED appears.'
```

---

## 2. Quick Start: Live Aim Trainer (Monitor #2)

Always defaults to the second monitor (`NSScreen.screens[1]`, non-floating) so the primary display stays unobstructed:

```bash
cd "/Volumes/External NVMe/Development/flashcua-apple9"
make all

# Pixel-perfect 448x256, Full General RIL («), RLT-32 + Row-Ckpt + DFlash2-RIL:
./scripts/run_aim.sh --size 448x256 --rlt 32 --prefix "«" --targets 30

# Higher resolution 640x384, Full General RIL («):
./scripts/run_aim.sh --size 640x384 --rlt 48 --prefix "«" --targets 30
```

---

## 3. General Desktop CUA Pipe Protocol (`bin/flashcua_engine --pipe`)

Any driver (Swift `ScreenCaptureKit`, Python, or Nei-chan's own desktop daemon) can talk to `bin/flashcua_engine --pipe` over stdin/stdout with zero HTTP/JPEG/base64 overhead:

### Startup
```bash
./bin/flashcua_engine --pipe \
  --rlt 48 \
  --row-ckpt \
  --prefix "«" \
  --sys "Real-time desktop agent. Output ONLY one RIL command in « » (e.g. «click!X,Y», «double_click!X,Y», «right!X,Y», «move!X,Y», «type!text», «key!Return» with X,Y in 0..999). No thinking."
```
Wait for one JSON line on stdout:
```json
{"ready":true,"prefix_tok":55,"suffix_tok":11}
```

### Per-Frame Binary Request (stdin)
Send a 20-byte little-endian `uint32[5]` header followed by optional UTF-8 `task` string and raw `w * h * 3` RGB24 bytes:
- `hdr[0] = 0x46435541` (`'FCUA'` magic)
- `hdr[1] = w` (multiple of 32, e.g. `448` or `640`)
- `hdr[2] = h` (multiple of 32, e.g. `256` or `384`)
- `hdr[3] = flags`:
  - Bit `0` (`1`): reset temporal ViT / `embd_cache` / `row_ckpts` (use on window/scene switches)
  - Bit `1` (`2`): fast post-image suffix note mode — `task_bytes` is appended right after `<|vision_end|>` in `suffix_tokens` (`<0.05 ms` tokenize, **0 ms Chunk-0 re-prefill**, keeps GPU `row_ckpts` hot across multi-step rolling action histories!)
  - Bit `2` (`4`): per-frame two-gear think override — bits `16..23` set that frame's bounded micro-CoT budget (`0` = reflex, `>0` = bounded `<think>` with exact `</think>\n\n«` budget-forcing; omitting bit `2` cleanly restores startup `--think`)
- `hdr[4] = task_len` (`0` to reuse cached Chunk 0 / clear post-image note; `>0` to update Chunk 0 or post-image note depending on `flags & 2`)
- `task_bytes` (`task_len` UTF-8 bytes)
- `rgb_bytes` (`w * h * 3` tightly packed RGB24 bytes)

### Per-Frame JSON Response (stdout)
```json
{"ril":"«click!310,710»","tot_ms":393.1,"vit_ms":38.4,"pre_ms":233.2,"dec_ms":121.3,"img_tok":32,"gen_tok":10}
```

### Coordinate Mapping
All RIL coordinates are normalized `0..999` along width and height:
```
screen_x = capture_rect.minX + (ril_x / 999.0) * (capture_rect.width  - 1)
screen_y = capture_rect.minY + (ril_y / 999.0) * (capture_rect.height - 1)
```

---

## 4. Re-training the RIL DFlash2 LoRA for New Workflows

To adapt the 7.35 MB DFlash2 drafter to new desktop apps, games, or RIL verbs:

```bash
# 1. Harvest 320 full-span (seq_len=147) vision-conditioned hc_mixed + top-32 teacher logits (~6 min)
./bin/harvest_ril_df2d --n-seqs 320 -o "/Volumes/External NVMe/tmp/flashcua/ril_vision_v2_df2d.bin"

# 2. Train 7.35 MB LoRA on local M3 Pro MPS (~58 seconds!)
python3 "/Volumes/External NVMe/Models/scripts/train_dflash2_lora.py" \
  --dataset "/Volumes/External NVMe/tmp/flashcua/ril_vision_v2_df2d.bin" \
  --dft-dir "/Volumes/External NVMe/tmp/flashcua/dft_w" \
  --tgt-dir "/Volumes/External NVMe/tmp/flashcua/tgt_w" \
  --out-lora "/Volumes/External NVMe/Models/dflash2_ril_v2_lora.gguf" \
  --block-size 12 --ctx-len 123 --rank 16 --selector-rank 32 --alpha 32 \
  --steps 480 --batch-size 4 --lr 1.0e-4 --val-every 80 --val-seqs 24

# 3. Merge & quantize preserving F16 on fc.weight + selector_hidden.weight (~3 seconds!)
"/Volumes/External NVMe/Models/llama.cpp/build/bin/llama-export-lora" \
  -m "$HOME/.local/share/qwen4-engine/models/Qwen4-35B-A3B-DFlash2-RetunedB12-Q4_K_M.gguf" \
  --lora "/Volumes/External NVMe/Models/dflash2_ril_v2_lora.gguf" \
  -o "/Volumes/External NVMe/tmp/flashcua/Qwen4-35B-A3B-DFlash2-RIL-v2-F16.gguf"

"/Volumes/External NVMe/Models/llama.cpp/build/bin/llama-quantize" \
  --tensor-type fc.weight=f16 \
  --tensor-type selector_hidden.weight=f16 \
  --tensor-type selector_predecessor.weight=q4_k \
  --tensor-type selector_successor.weight=q4_k \
  "/Volumes/External NVMe/tmp/flashcua/Qwen4-35B-A3B-DFlash2-RIL-v2-F16.gguf" \
  "/Volumes/External NVMe/Models/Qwen4-35B-A3B-DFlash2-RIL-v2-Q8_0.gguf" Q8_0
```
