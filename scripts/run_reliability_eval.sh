#!/usr/bin/env bash
# run_reliability_eval.sh — Multi-Trial (N=3) Automated Reliability Eval Suite on Monitor #2
#
# Runs N independent trials across 6 real macOS workflows (Sandbox, Calculator, Finder, TextEdit,
# Terminal, Safari->Wikipedia) using zero-popup pure Accessibility (bin/flashcua_ax — 0 osascript,
# 0 TCC prompts), enforces strict OS-level ground-truth assertions on every trial, and writes a
# machine-readable scorecard to results/reliability_eval.json.
#
# Usage:
#   ./scripts/run_reliability_eval.sh [--trials 3] [--out results/reliability_eval.json]
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

TRIALS=3
TRIAL_TIMEOUT_S=150
OUT_JSON="$ROOT/results/reliability_eval.json"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --trials)  TRIALS="$2"; shift 2 ;;
    --timeout) TRIAL_TIMEOUT_S="$2"; shift 2 ;;
    --out)     OUT_JSON="$2"; shift 2 ;;
    *) echo "Unknown arg: $1" >&2; exit 1 ;;
  esac
done

mkdir -p "$(dirname "$OUT_JSON")" "$ROOT/results/logs"

SB_PID=""
ACTIVE_APP=""
ACTIVE_WID=""
cleanup() {
  if [[ -n "$SB_PID" ]]; then
    kill "$SB_PID" 2>/dev/null || true
    wait "$SB_PID" 2>/dev/null || true
    SB_PID=""
  fi
  if [[ -n "$ACTIVE_APP" && -n "$ACTIVE_WID" ]]; then
    "$ROOT/bin/flashcua_ax" close "$ACTIVE_APP" --window-id "$ACTIVE_WID" --discard-unsaved 2>/dev/null || true
    ACTIVE_APP=""; ACTIVE_WID=""
  fi
  rm -rf /tmp/flashcua_finder_test /tmp/flashcua_textedit_test_*.rtf /tmp/flashcua_safari_eval_t*.html 2>/dev/null || true
}
trap cleanup EXIT INT TERM

run_with_timeout() {
  local secs="$1"; shift
  perl -e '
    my $t = shift @ARGV;
    my $pid = fork();
    die "fork failed" unless defined $pid;
    if ($pid == 0) { exec @ARGV; exit 127; }
    local $SIG{ALRM} = sub { kill "TERM", $pid; select(undef, undef, undef, 1.0); kill "KILL", $pid; exit 124; };
    alarm $t;
    waitpid($pid, 0);
    alarm 0;
    exit($? >> 8);
  ' "$secs" "$@"
}

# Single-GPU exclusivity guard
if command -v qwen4-ctl >/dev/null 2>&1; then
  ST="$(qwen4-ctl status 2>&1 || true)"
  if echo "$ST" | grep -q "active_reqs=[1-9]"; then
    echo "ERROR: prod :18440 has active_reqs > 0; aborting eval to preserve single-GPU exclusivity." >&2
    exit 1
  fi
  if echo "$ST" | grep -q "engine   : WARM"; then
    qwen4-ctl sleep >/dev/null
  fi
fi

extract_wid() {
  echo "$1" | sed -n 's/^id=\([0-9]*\).*/\1/p'
}

RESULTS_TSV="$ROOT/results/reliability_trials.tsv"
printf "app\ttrial\tpass\tsteps\tmean_infer_ms\tmean_settle_ms\tstatus\tdetail\n" > "$RESULTS_TSV"

record_trial() {
  local app="$1" trial="$2" pass="$3" logf="$4" detail="$5"
  local steps mean_inf mean_set status
  steps="$(sed -n 's/.*Steps    : \([0-9]*\).*/\1/p' "$logf" | tail -n 1)"
  mean_inf="$(sed -n 's/.*Mean infer: \([0-9.]*\) ms.*/\1/p' "$logf" | tail -n 1)"
  mean_set="$(sed -n 's/.*Mean repaint settle: \([0-9.]*\) ms.*/\1/p' "$logf" | tail -n 1)"
  status="$(sed -n 's/.*Status   : \(.*\)/\1/p' "$logf" | tail -n 1 | tr '\t\r\n' '   ')"
  printf "%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n" \
    "$app" "$trial" "$pass" "${steps:-0}" "${mean_inf:-0}" "${mean_set:-0}" "${status:-unknown}" "${detail}" >> "$RESULTS_TSV"
  local tag="FAIL"
  [[ "$pass" == "1" ]] && tag="PASS"
  printf "  [%-10s #%d] %s | steps=%-2s infer=%6sms settle=%5sms | %s\n" \
    "$app" "$trial" "$tag" "${steps:-0}" "${mean_inf:-0}" "${mean_set:-0}" "$detail"
}

echo "=== FlashCUA-Apple9 Multi-Trial Reliability Eval (N=$TRIALS trials x 6 apps = $((TRIALS * 6)) runs, timeout=${TRIAL_TIMEOUT_S}s) ==="

for t in $(seq 1 "$TRIALS"); do
  echo ""
  echo "--- Trial $t / $TRIALS ---"

  # 1. Monitor #2 AppKit Sandbox (strict OS callback verification)
  LOGF="$ROOT/results/logs/sandbox_t${t}.log"
  SBLOG="$ROOT/results/logs/sandbox_app_t${t}.log"
  ./bin/flashcua_sandbox --background > "$SBLOG" 2>&1 &
  SB_PID=$!
  sleep 1.1
  run_with_timeout "$TRIAL_TIMEOUT_S" ./scripts/run_desktop.sh \
    --window "FlashCUA Desktop Sandbox" --auto-think 64 \
    --save-frames "$ROOT/results/trajectories/sandbox_t${t}" \
    --max-steps 10 --step-delay-ms 250 \
    --task 'Click the Message text box, type hello nei-chan, check Confirm live handoff, click Submit, then output done once DONE - VERIFIED appears.' \
    > "$LOGF" 2>&1 || true
  kill "$SB_PID" 2>/dev/null || true; wait "$SB_PID" 2>/dev/null || true; SB_PID=""
  PASS=0; DETAIL="incomplete"
  if grep -q 'SUBMITTED OK msg="hello nei-chan" checked=true' "$SBLOG" && grep -q 'Status   : done' "$LOGF"; then
    PASS=1; DETAIL="SUBMITTED OK + done"
  fi
  record_trial "sandbox" "$t" "$PASS" "$LOGF" "$DETAIL"

  # 2. Apple Calculator (autonomous multi-step, zero answer leakage, zero hand-authored --plan)
  LOGF="$ROOT/results/logs/calc_t${t}.log"
  INFO="$(./bin/flashcua_ax open Calculator --background --x 300 --y -860 || true)"
  WID="$(extract_wid "$INFO")"
  PASS=0; DETAIL="open_failed"
  if [[ -n "$WID" ]]; then
    ACTIVE_APP="Calculator"; ACTIVE_WID="$WID"
    run_with_timeout "$TRIAL_TIMEOUT_S" ./scripts/run_desktop.sh \
      --window-id "$WID" --auto-think 64 \
      --save-frames "$ROOT/results/trajectories/calc_t${t}" \
      --max-steps 14 --step-delay-ms 250 \
      --task 'Compute 42 * 13 by clicking the Calculator buttons in sequence (4, 2, multiply, 1, 3, equals). Once the final product appears on main display, call done with that result.' \
      > "$LOGF" 2>&1 || true
    AX_OUT="$(./bin/flashcua_ax read Calculator --window-id "$WID" --max-depth 6 | grep 'main display' | head -n 1 || true)"
    ./bin/flashcua_ax close Calculator --quit || true
    ACTIVE_APP=""; ACTIVE_WID=""
    DETAIL="$AX_OUT"
    if echo "$AX_OUT" | grep -q 'val="546"' && grep -q 'Status   : done' "$LOGF"; then
      PASS=1; DETAIL="display=546 + done"
    fi
  fi
  record_trial "calculator" "$t" "$PASS" "$LOGF" "$DETAIL"
  sleep 0.4

  # 3. Apple Finder (Double-Click Folder Navigation, strict AX window title + file verification)
  LOGF="$ROOT/results/logs/finder_t${t}.log"
  rm -rf /tmp/flashcua_finder_test
  mkdir -p /tmp/flashcua_finder_test/alpha /tmp/flashcua_finder_test/beta /tmp/flashcua_finder_test/nei-chan-target
  FNAME="FOUND_ME_${t}42.txt"
  echo "NEI_CHAN_WAS_HERE_${t}" > "/tmp/flashcua_finder_test/nei-chan-target/${FNAME}"
  INFO="$(./bin/flashcua_ax open Finder --background --arg /tmp/flashcua_finder_test --x 140 --y -960 --w 940 --h 660 || true)"
  WID="$(extract_wid "$INFO")"
  PASS=0; DETAIL="open_failed"
  if [[ -n "$WID" ]]; then
    ACTIVE_APP="Finder"; ACTIVE_WID="$WID"
    run_with_timeout "$TRIAL_TIMEOUT_S" ./scripts/run_desktop.sh \
      --window-id "$WID" --auto-think 64 \
      --save-frames "$ROOT/results/trajectories/finder_t${t}" \
      --max-steps 8 --step-delay-ms 300 \
      --task 'Double-click the folder named "nei-chan-target" to open it. Once inside nei-chan-target and you see the .txt file, output done with that exact .txt filename.' \
      > "$LOGF" 2>&1 || true
    AX_OUT="$(./bin/flashcua_ax read Finder --window-id "$WID" --max-depth 3 | head -n 3 || true)"
    ./bin/flashcua_ax close Finder --window-id "$WID" || true
    ACTIVE_APP=""; ACTIVE_WID=""
    DETAIL="$(echo "$AX_OUT" | head -n 1)"
    if echo "$AX_OUT" | grep -q 'title="nei-chan-target"' && grep -q "$FNAME" "$LOGF" && grep -q 'Status   : done' "$LOGF"; then
      PASS=1; DETAIL="opened nei-chan-target + $FNAME"
    fi
  fi
  rm -rf /tmp/flashcua_finder_test
  record_trial "finder" "$t" "$PASS" "$LOGF" "$DETAIL"
  sleep 0.4

  # 4. Apple TextEdit (Click + Type + Cmd+A + Cmd+B, verified via REAL OS AXAttributedStringForRange bold font traits!)
  LOGF="$ROOT/results/logs/textedit_t${t}.log"
  RTF_FILE="/tmp/flashcua_textedit_test_${t}.rtf"
  printf '{\\rtf1\\ansi\\deff0 }' > "$RTF_FILE"
  INFO="$(./bin/flashcua_ax open TextEdit --background --arg "$RTF_FILE" --x 140 --y -960 --w 900 --h 620 || true)"
  WID="$(extract_wid "$INFO")"
  PASS=0; DETAIL="open_failed"
  if [[ -n "$WID" ]]; then
    ACTIVE_APP="TextEdit"; ACTIVE_WID="$WID"
    run_with_timeout "$TRIAL_TIMEOUT_S" ./scripts/run_desktop.sh \
      --window-id "$WID" --auto-think 64 \
      --save-frames "$ROOT/results/trajectories/textedit_t${t}" \
      --max-steps 10 --step-delay-ms 250 \
      --task 'Click in the blank white document area, type "Hello from Nei-chan on FlashCUA!", press Command+A to select all, press Command+B to make it bold, then output done!"Typed and bolded".' \
      > "$LOGF" 2>&1 || true
    BOLD_OUT="$(./bin/flashcua_ax read TextEdit --window-id "$WID" --max-depth 6 --check-bold || true)"
    ./bin/flashcua_ax close TextEdit --window-id "$WID" --discard-unsaved || true
    ACTIVE_APP=""; ACTIVE_WID=""
    DETAIL="$BOLD_OUT"
    if echo "$BOLD_OUT" | grep -q 'bold=true' && echo "$BOLD_OUT" | grep -q 'Hello from Nei-chan on FlashCUA!' && grep -q 'Status   : done' "$LOGF"; then
      PASS=1; DETAIL="AX text + REAL bold font verified + done"
    fi
  fi
  rm -f "$RTF_FILE"
  record_trial "textedit" "$t" "$PASS" "$LOGF" "$DETAIL"
  sleep 0.4

  # 5. Apple Terminal (Fresh window + per-trial computed arithmetic nonce — impossible to match from typed command!)
  LOGF="$ROOT/results/logs/terminal_t${t}.log"
  EXPECTED_NUM=$((193 * 37 + t))
  INFO="$(./bin/flashcua_ax open Terminal --background --arg /tmp --new-window --x 140 --y -960 --w 940 --h 620 || true)"
  WID="$(extract_wid "$INFO")"
  PASS=0; DETAIL="open_failed"
  if [[ -n "$WID" ]]; then
    ACTIVE_APP="Terminal"; ACTIVE_WID="$WID"
    run_with_timeout "$TRIAL_TIMEOUT_S" ./scripts/run_desktop.sh \
      --window-id "$WID" --auto-think 64 \
      --save-frames "$ROOT/results/trajectories/terminal_t${t}" \
      --max-steps 8 --step-delay-ms 300 \
      --task "Click inside the Terminal window, type \"uname -m && echo \$((193*37+${t}))\", press Return, wait until the output appears, then output done with the architecture and computed number shown." \
      > "$LOGF" 2>&1 || true
    AX_OUT="$(./bin/flashcua_ax read Terminal --window-id "$WID" --tail --max-depth 6 | grep 'AXTextArea' | head -n 1 || true)"
    ./bin/flashcua_ax close Terminal --window-id "$WID" --discard-unsaved || true
    ACTIVE_APP=""; ACTIVE_WID=""
    DETAIL="missing arm64/$EXPECTED_NUM"
    if echo "$AX_OUT" | grep -q 'arm64' && echo "$AX_OUT" | grep -q "$EXPECTED_NUM" && grep -q 'Status   : done' "$LOGF" && grep -q "$EXPECTED_NUM" "$LOGF"; then
      PASS=1; DETAIL="fresh window arm64 + computed $EXPECTED_NUM verified"
    fi
  fi
  record_trial "terminal" "$t" "$PASS" "$LOGF" "$DETAIL"
  sleep 0.4

  # 6. Safari -> Deterministic Local HTML Fixture with Below-the-Fold Synthetic Nonce (zero pretraining leakage!)
  LOGF="$ROOT/results/logs/safari_t${t}.log"
  NONCE="NEI_SCROLL_TOKEN_${t}847"
  HTML_FILE="/tmp/flashcua_safari_eval_t${t}.html"
  cat > "$HTML_FILE" <<EOF
<!doctype html><html><head><meta charset="utf-8"><title>FlashCUA Scroll Verification #${t}</title>
<style>body{font-family:-apple-system,sans-serif;padding:48px;background:#111;color:#eee;} .spacer{height:1100px;background:linear-gradient(#1b1f2a,#111);border-radius:12px;margin:24px 0;padding:24px;} .target{font-size:36px;font-weight:700;color:#4ef29c;padding:24px;border:2px solid #4ef29c;border-radius:10px;}</style>
</head><body><h1>FlashCUA Scroll Verification #${t}</h1><p>Scroll down to find the secret verification token below the fold.</p>
<div class="spacer">Scroll down...</div>
<div class="target" id="secret">SECRET TOKEN: ${NONCE}</div>
</body></html>
EOF
  INFO="$(./bin/flashcua_ax open Safari --background --arg "file://${HTML_FILE}" --x 140 --y -1000 --w 1100 --h 760 || true)"
  WID="$(extract_wid "$INFO")"
  PASS=0; DETAIL="open_failed"
  if [[ -n "$WID" ]]; then
    ACTIVE_APP="Safari"; ACTIVE_WID="$WID"
    sleep 1.2
    run_with_timeout "$TRIAL_TIMEOUT_S" ./scripts/run_desktop.sh \
      --window-id "$WID" --auto-think 64 \
      --save-frames "$ROOT/results/trajectories/safari_t${t}" \
      --max-steps 10 --step-delay-ms 300 \
      --task 'Scroll down inside this page using scroll!-8,500,500 until the green SECRET TOKEN box is visible, then output done with the exact SECRET TOKEN value.' \
      > "$LOGF" 2>&1 || true
    AX_OUT="$(./bin/flashcua_ax read Safari --window-id "$WID" --max-depth 14 | grep -E 'AXWebArea|AXStaticText|AXHeading|AXWindow' | head -n 40 || true)"
    ./bin/flashcua_ax close Safari --window-id "$WID" || true
    ACTIVE_APP=""; ACTIVE_WID=""
    DETAIL="$(echo "$AX_OUT" | grep -m1 'SECRET TOKEN' || echo 'no_webarea_token')"
    if echo "$AX_OUT" | grep -q "$NONCE" && grep -q 'scroll!' "$LOGF" && grep -E "Status   : done.*${NONCE}" "$LOGF" >/dev/null; then
      PASS=1; DETAIL="AXWebArea + scroll + synthetic $NONCE verified"
    fi
  fi
  rm -f "$HTML_FILE"
  record_trial "safari_scroll" "$t" "$PASS" "$LOGF" "$DETAIL"
  sleep 0.4
done

# Aggregate TSV -> JSON & Summary Scorecard
python3 - "$RESULTS_TSV" "$OUT_JSON" <<'PY'
import csv, json, sys
from collections import defaultdict

tsv_path, out_path = sys.argv[1], sys.argv[2]
rows = list(csv.DictReader(open(tsv_path), delimiter="\t"))
by_app = defaultdict(list)
for r in rows:
    r["trial"] = int(r["trial"])
    r["pass"] = int(r["pass"])
    r["steps"] = int(r["steps"])
    r["mean_infer_ms"] = float(r["mean_infer_ms"])
    r["mean_settle_ms"] = float(r["mean_settle_ms"])
    by_app[r["app"]].append(r)

summary = {"total_trials": len(rows), "total_pass": sum(r["pass"] for r in rows), "apps": {}, "trials": rows}
print("\n================ FLASHCUA-APPLE9 RELIABILITY SCORECARD ================")
for app, rs in by_app.items():
    n = len(rs)
    p = sum(r["pass"] for r in rs)
    mi = sum(r["mean_infer_ms"] for r in rs) / max(1, n)
    ms = sum(r["mean_settle_ms"] for r in rs) / max(1, n)
    summary["apps"][app] = {"pass": p, "trials": n, "rate": round(p / max(1, n), 4), "mean_infer_ms": round(mi, 1), "mean_settle_ms": round(ms, 1)}
    print(f"  {app:12s} | {p}/{n} ({100.0*p/max(1,n):5.1f}%) | mean infer {mi:6.1f} ms | mean settle {ms:5.1f} ms")
tot_rate = 100.0 * summary["total_pass"] / max(1, summary["total_trials"])
print(f"  OVERALL      | {summary['total_pass']}/{summary['total_trials']} ({tot_rate:5.1f}%)")
print("=======================================================================")
with open(out_path, "w") as f:
    json.dump(summary, f, indent=2)
print(f"Wrote {out_path}")
PY
