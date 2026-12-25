LLAMA_DIR ?= /Volumes/External NVMe/Models/llama.cpp
LLAMA_LIB ?= $(LLAMA_DIR)/build/bin
METALLIB  ?= $(HOME)/.local/share/qwen4-engine/current/bin/default.metallib

CXX       := clang++
CXXFLAGS  := -O3 -std=c++17 -Wall -Wextra -Wno-unused-parameter
INCLUDES  := -I"$(LLAMA_DIR)/include" -I"$(LLAMA_DIR)/src" -I"$(LLAMA_DIR)/ggml/include" -I"$(LLAMA_DIR)/common" -I"$(LLAMA_DIR)/tools/mtmd"
LDFLAGS   := -L"$(LLAMA_LIB)" -Wl,-rpath,"$(LLAMA_LIB)" -lllama -lllama-common -lmtmd -lggml -lggml-base

SWIFTC    := swiftc
SWIFTFLAGS := -O -framework AppKit -framework Carbon -framework CoreGraphics -framework ScreenCaptureKit -framework CoreMedia -framework CoreVideo -framework Accelerate -framework IOSurface -framework QuartzCore -framework Vision

.PHONY: all clean engine aim desktop sandbox ax harvest metallib test-ocr test-silicon

all: metallib engine aim desktop sandbox ax harvest

bin:
	@mkdir -p bin

bin/flashcua_msr.o: src/flashcua_msr.mm src/flashcua_msr.h | bin
	$(CXX) -O3 -std=c++17 -ObjC++ -fobjc-arc -Wall -Wextra -c $< -o $@

bin/flashcua_silicon_media.o: src/flashcua_silicon_media.mm src/flashcua_msr.h | bin
	$(CXX) -O3 -std=c++17 -ObjC++ -fobjc-arc -Wall -Wextra -c $< -o $@

bin/flashcua_silicon_compute.o: src/flashcua_silicon_compute.mm src/flashcua_silicon_compute.h | bin
	$(CXX) -O3 -std=c++17 -ObjC++ -fobjc-arc -Wall -Wextra -c $< -o $@

metallib: bin
	@test -e "$(METALLIB)" || { echo "ERROR: METALLIB not found at $(METALLIB)" >&2; exit 1; }
	@ln -sfn "$(METALLIB)" bin/default.metallib

engine: bin/flashcua_engine
bin/flashcua_engine: src/flashcua_engine.cpp | bin metallib
	$(CXX) $(CXXFLAGS) $(INCLUDES) $< $(LDFLAGS) -o $@

aim: bin/flashcua_aim
bin/flashcua_aim: src/flashcua_aim.swift | bin
	$(SWIFTC) $(SWIFTFLAGS) $< -o $@

desktop: bin/flashcua_desktop
bin/flashcua_desktop: src/flashcua_desktop.swift src/flashcua_cursor.swift src/flashcua_ocr.swift bin/flashcua_msr.o bin/flashcua_silicon_media.o src/flashcua_msr.h | bin
	$(SWIFTC) $(SWIFTFLAGS) -import-objc-header src/flashcua_msr.h src/flashcua_desktop.swift src/flashcua_cursor.swift src/flashcua_ocr.swift bin/flashcua_msr.o bin/flashcua_silicon_media.o -lc++ -o $@

test-ocr: bin/test_ocr_grounder
	./bin/test_ocr_grounder

bin/test_ocr_grounder: tests/test_ocr_grounder.swift src/flashcua_ocr.swift | bin
	$(SWIFTC) -O -framework Foundation -framework CoreGraphics -framework CoreText -framework CoreVideo -framework Vision tests/test_ocr_grounder.swift src/flashcua_ocr.swift -o $@

test-silicon: bin/test_silicon_stack
	./bin/test_silicon_stack

bin/test_silicon_stack: tests/test_silicon_stack.mm bin/flashcua_msr.o bin/flashcua_silicon_media.o bin/flashcua_silicon_compute.o src/flashcua_msr.h src/flashcua_silicon_compute.h | bin
	$(CXX) -O3 -std=c++17 -ObjC++ -fobjc-arc -Wall -Wextra -Isrc tests/test_silicon_stack.mm bin/flashcua_msr.o bin/flashcua_silicon_media.o bin/flashcua_silicon_compute.o -framework Foundation -framework CoreGraphics -framework CoreVideo -framework IOSurface -framework Accelerate -framework ImageIO -framework Metal -framework MetalPerformanceShadersGraph -o $@

sandbox: bin/flashcua_sandbox
bin/flashcua_sandbox: src/flashcua_sandbox.swift | bin
	$(SWIFTC) -O -framework AppKit $< -o $@

ax: bin/flashcua_ax
bin/flashcua_ax: src/flashcua_ax.swift | bin
	$(SWIFTC) -O -framework AppKit -framework ApplicationServices -framework CoreGraphics $< -o $@

harvest: bin/harvest_ril_df2d
bin/harvest_ril_df2d: src/harvest_ril_df2d.cpp | bin metallib
	$(CXX) $(CXXFLAGS) $(INCLUDES) $< $(LDFLAGS) -o $@

clean:
	rm -rf bin
