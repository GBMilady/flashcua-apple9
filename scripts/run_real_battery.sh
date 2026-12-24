#!/usr/bin/env bash
# run_real_battery.sh — Live 6-App Real-World macOS Desktop CUA Battery on Monitor #2
#
# Parks every test window strictly on Monitor #2 (negative-Y global coords), isolates each app
# by exact CGWindowID so Monitor #1 is never touched, verifies OS-level ground truth, and cleans up.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

find_mon2_wid() {
  local app_pat="$1"
  ./bin/flashcua_desktop --list | awk -v pat="$app_pat" '
    $0 ~ pat && $0 ~ /frame=\([^,]+,-/ {
      for (i=1; i<=NF; i++) if ($i ~ /^id=/) { sub(/^id=/, "", $i); print $i; exit }
    }'
}

echo "================================================================"
echo "TEST 1/6: APPLE CALCULATOR (Auto Portrait Grid, Monitor #2)"
echo "================================================================"
open -a Calculator
sleep 1.0
osascript -e 'tell application "System Events" to tell process "Calculator" to set position of window 1 to {300, -860}'
sleep 0.5
CALC_WID="$(find_mon2_wid 'app="Calculator"')"
echo "Calculator Monitor #2 windowID=$CALC_WID"
./scripts/run_desktop.sh \
  --window-id "$CALC_WID" \
  --max-steps 12 --step-delay-ms 250 \
  --task 'Calculate 42 * 13 using Calculator button clicks: click 4, then 2, then multiply (×), then 1, then 3, then equals (=). Do NOT call done until the final answer 546 is visible on the display, then call done!"546".' || true
osascript -e 'tell application "Calculator" to quit' 2>/dev/null || true
sleep 0.5

echo ""
echo "================================================================"
echo "TEST 2/6: APPLE FINDER (Double-Click Folder Navigation, Monitor #2)"
echo "================================================================"
rm -rf /tmp/flashcua_finder_test
mkdir -p /tmp/flashcua_finder_test/alpha /tmp/flashcua_finder_test/beta /tmp/flashcua_finder_test/nei-chan-target
echo "NEI_CHAN_WAS_HERE" > /tmp/flashcua_finder_test/nei-chan-target/FOUND_ME_42.txt
osascript <<'APPLESCRIPT'
tell application "Finder"
  activate
  set w to make new Finder window to (POSIX file "/tmp/flashcua_finder_test" as alias)
  set current view of w to list view
  set bounds of w to {140, -960, 1080, -300}
end tell
APPLESCRIPT
sleep 1.0
FINDER_WID="$(find_mon2_wid 'app="Finder" title="flashcua_finder_test"')"
echo "Finder Monitor #2 windowID=$FINDER_WID"
./scripts/run_desktop.sh \
  --window-id "$FINDER_WID" \
  --max-steps 8 --step-delay-ms 300 \
  --task 'Double-click the folder named "nei-chan-target" (aim at the center of the text "nei-chan-target") to open it. Do NOT call done while still in flashcua_finder_test; wait until you are inside nei-chan-target and see the .txt file inside, then output done with that exact .txt filename.' || true
echo "Finder Ground Truth window name:"
osascript -e 'tell application "Finder" to get name of front Finder window' 2>&1 || true
osascript -e 'tell application "Finder" to close front Finder window' 2>/dev/null || true
rm -rf /tmp/flashcua_finder_test
sleep 0.5

echo ""
echo "================================================================"
echo "TEST 3/6: APPLE TEXTEDIT (Click + Type + Cmd+A + Cmd+B, Monitor #2)"
echo "================================================================"
osascript <<'APPLESCRIPT'
tell application "TextEdit"
  activate
  set d to make new document
  set bounds of front window to {140, -960, 1040, -340}
end tell
APPLESCRIPT
sleep 0.8
TE_WID="$(find_mon2_wid 'app="TextEdit"')"
echo "TextEdit Monitor #2 windowID=$TE_WID"
./scripts/run_desktop.sh \
  --window-id "$TE_WID" \
  --max-steps 10 --step-delay-ms 250 \
  --task 'Click in the blank white document area, type "Hello from Nei-chan on FlashCUA!", press Command+A to select all, press Command+B to make it bold, then output done!"Typed and bolded".' || true
echo "TextEdit Ground Truth:"
osascript -e 'tell application "TextEdit" to get {text of front document, font of character 1 of front document}' 2>&1 || true
osascript -e 'tell application "TextEdit" to close front window saving no' 2>/dev/null || true
sleep 0.5

echo ""
echo "================================================================"
echo "TEST 4/6: APPLE TERMINAL (Click + Shell Command + Return + OCR)"
echo "================================================================"
osascript <<'APPLESCRIPT'
tell application "Terminal"
  activate
  do script ""
  set bounds of front window to {140, -960, 1080, -340}
end tell
APPLESCRIPT
sleep 1.0
TERM_WID="$(find_mon2_wid 'app="Terminal"')"
echo "Terminal Monitor #2 windowID=$TERM_WID"
./scripts/run_desktop.sh \
  --window-id "$TERM_WID" \
  --max-steps 8 --step-delay-ms 300 \
  --task 'Click inside the Terminal window, type "uname -m && echo FLASHCUA_OK", press Return, wait until the output appears, then output done with the two output lines you see on screen.' || true
echo "Terminal Ground Truth (last 6 lines):"
osascript -e 'tell application "Terminal" to get contents of selected tab of front window' 2>/dev/null | tail -n 6 || true
osascript -e 'tell application "Terminal" to close front window saving no' 2>/dev/null || true
sleep 0.5

echo ""
echo "================================================================"
echo "TEST 5/6: SAFARI -> LIVE WIKIPEDIA (Click + Type + Return + Scroll)"
echo "================================================================"
osascript <<'APPLESCRIPT'
tell application "Safari"
  activate
  make new document with properties {URL:"https://en.wikipedia.org/wiki/Main_Page"}
  set bounds of front window to {140, -1000, 1340, -140}
end tell
APPLESCRIPT
sleep 2.5
SAFARI_WID="$(find_mon2_wid 'app="Safari"')"
echo "Safari Monitor #2 windowID=$SAFARI_WID"
./scripts/run_desktop.sh \
  --window-id "$SAFARI_WID" \
  --max-steps 10 --step-delay-ms 350 \
  --task 'Click the Search Wikipedia input box, type "Apple M3", press Return to open the Apple M3 Wikipedia article, scroll down once using scroll!-5,500,500, then output done with the release year/month of Apple M3 shown on the page.' || true
echo "Safari Wikipedia Ground Truth:"
osascript -e 'tell application "Safari" to get {URL of current tab of front window, name of current tab of front window}' 2>&1 || true

echo ""
echo "================================================================"
echo "TEST 6/6: SAFARI -> LIVE HUMANBENCHMARK.COM/TESTS/AIM (Monitor #2)"
echo "================================================================"
osascript <<'APPLESCRIPT'
tell application "Safari"
  activate
  set URL of current tab of front window to "https://humanbenchmark.com/tests/aim"
end tell
APPLESCRIPT
sleep 3.0
./scripts/run_desktop.sh \
  --window-id "$SAFARI_WID" \
  --adaptive-res --max-steps 10 --step-delay-ms 150 --no-keep-pointer \
  --task 'Click the center of the white circular bullseye target on the blue Human Benchmark Aim Trainer playfield. Each click spawns a new target at a different position; keep clicking each new target.' || true
osascript -e 'tell application "Safari" to close front window' 2>/dev/null || true
