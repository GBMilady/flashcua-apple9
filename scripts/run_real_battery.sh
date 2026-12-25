#!/usr/bin/env bash
# run_real_battery.sh — Zero-Popup Live Real-World macOS Desktop CUA Battery on Monitor #2
#
# Uses 100% pure Accessibility (bin/flashcua_ax: NSWorkspace + AXUIElement) with ZERO osascript
# and ZERO AppleEvents — eliminating macOS per-app "wants to control <App>" TCC popups!
# Parks every test window strictly on Monitor #2 and isolates each app by exact CGWindowID.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

extract_wid() {
  echo "$1" | sed -n 's/^id=\([0-9]*\).*/\1/p'
}

echo "================================================================"
echo "TEST 1/5: APPLE CALCULATOR (Zero-Popup AX, Auto Portrait Grid)"
echo "================================================================"
CALC_INFO="$(./bin/flashcua_ax open Calculator --x 300 --y -860)"
CALC_WID="$(extract_wid "$CALC_INFO")"
echo "Calculator Monitor #2: $CALC_INFO"
./scripts/run_desktop.sh \
  --window-id "$CALC_WID" \
  --max-steps 12 --step-delay-ms 250 \
  --task 'Calculate 42 * 13 using Calculator button clicks: click 4, then 2, then multiply (×), then 1, then 3, then equals (=). Do NOT call done until the final answer 546 is visible on the display, then call done!"546".' || true
echo "Calculator AX Ground Truth:"
./bin/flashcua_ax read Calculator --window-id "$CALC_WID" --max-depth 6 | grep -E "AXStaticText|AXWindow" | head -n 5 || true
./bin/flashcua_ax close Calculator --quit || true
sleep 0.4

echo ""
echo "================================================================"
echo "TEST 2/5: APPLE FINDER (Zero-Popup AX, Double-Click Navigation)"
echo "================================================================"
rm -rf /tmp/flashcua_finder_test
mkdir -p /tmp/flashcua_finder_test/alpha /tmp/flashcua_finder_test/beta /tmp/flashcua_finder_test/nei-chan-target
echo "NEI_CHAN_WAS_HERE" > /tmp/flashcua_finder_test/nei-chan-target/FOUND_ME_42.txt
FINDER_INFO="$(./bin/flashcua_ax open Finder --arg /tmp/flashcua_finder_test --x 140 --y -960 --w 940 --h 660)"
FINDER_WID="$(extract_wid "$FINDER_INFO")"
echo "Finder Monitor #2: $FINDER_INFO"
./scripts/run_desktop.sh \
  --window-id "$FINDER_WID" \
  --max-steps 8 --step-delay-ms 300 \
  --task 'Double-click the folder named "nei-chan-target" to open it. Do NOT call done while still in flashcua_finder_test; wait until you are inside nei-chan-target and see the .txt file inside, then output done with that exact .txt filename.' || true
echo "Finder AX Ground Truth:"
./bin/flashcua_ax read Finder --window-id "$FINDER_WID" --max-depth 4 | head -n 6 || true
./bin/flashcua_ax close Finder --window-id "$FINDER_WID" || true
rm -rf /tmp/flashcua_finder_test
sleep 0.4

echo ""
echo "================================================================"
echo "TEST 3/5: APPLE TEXTEDIT (Zero-Popup AX, Type + Cmd+A + Cmd+B)"
echo "================================================================"
printf '{\\rtf1\\ansi\\deff0 }' > /tmp/flashcua_textedit_test.rtf
TE_INFO="$(./bin/flashcua_ax open TextEdit --arg /tmp/flashcua_textedit_test.rtf --x 140 --y -960 --w 900 --h 620)"
TE_WID="$(extract_wid "$TE_INFO")"
echo "TextEdit Monitor #2: $TE_INFO"
./scripts/run_desktop.sh \
  --window-id "$TE_WID" \
  --max-steps 10 --step-delay-ms 250 \
  --task 'Click in the blank white document area, type "Hello from Nei-chan on FlashCUA!", press Command+A to select all, press Command+B to make it bold, then output done!"Typed and bolded".' || true
echo "TextEdit AX Ground Truth:"
./bin/flashcua_ax read TextEdit --window-id "$TE_WID" --max-depth 6 | grep -E "AXTextArea|AXWindow" | head -n 5 || true
./bin/flashcua_ax close TextEdit --window-id "$TE_WID" || true
rm -f /tmp/flashcua_textedit_test.rtf
sleep 0.4

echo ""
echo "================================================================"
echo "TEST 4/5: APPLE TERMINAL (Zero-Popup AX, Shell + Return + OCR)"
echo "================================================================"
TERM_INFO="$(./bin/flashcua_ax open Terminal --arg /tmp --x 140 --y -960 --w 940 --h 620)"
TERM_WID="$(extract_wid "$TERM_INFO")"
echo "Terminal Monitor #2: $TERM_INFO"
./scripts/run_desktop.sh \
  --window-id "$TERM_WID" \
  --max-steps 8 --step-delay-ms 300 \
  --task 'Click inside the Terminal window, type "uname -m && echo FLASHCUA_OK", press Return, wait until the output appears, then output done with the two output lines you see on screen.' || true
echo "Terminal AX Ground Truth:"
./bin/flashcua_ax read Terminal --window-id "$TERM_WID" --max-depth 6 | grep -E "AXTextArea|AXWindow" | head -n 5 || true
./bin/flashcua_ax close Terminal --window-id "$TERM_WID" || true
sleep 0.4

echo ""
echo "================================================================"
echo "TEST 5/5: SAFARI -> LIVE WIKIPEDIA (Zero-Popup AX, Search+Scroll)"
echo "================================================================"
SAFARI_INFO="$(./bin/flashcua_ax open Safari --arg "https://en.wikipedia.org/wiki/Main_Page" --x 140 --y -1000 --w 1200 --h 860)"
SAFARI_WID="$(extract_wid "$SAFARI_INFO")"
echo "Safari Monitor #2: $SAFARI_INFO"
sleep 2.0
./scripts/run_desktop.sh \
  --window-id "$SAFARI_WID" \
  --max-steps 10 --step-delay-ms 350 \
  --task 'Click the Search Wikipedia input box, type "Apple M3", press Return to open the Apple M3 Wikipedia article, scroll down once using scroll!-5,500,500, then output done with the release year/month of Apple M3 shown on the page.' || true
echo "Safari AX Ground Truth:"
./bin/flashcua_ax read Safari --window-id "$SAFARI_WID" --max-depth 5 | grep -E "AXWindow|AXTextField|AXWebArea" | head -n 6 || true
./bin/flashcua_ax close Safari --window-id "$SAFARI_WID" || true
