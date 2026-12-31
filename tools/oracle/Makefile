# Builds the llama.cpp reference-tensor capture program.
#
# This is the generator for the golden data that `crates/llmcuda-engine/tests/`
# gates the forward pass against. It builds OUT OF TREE against llama.cpp's
# installed headers and shared objects — no llama.cpp source is modified, and
# it registers the same public `llama_context_params::cb_eval` hook that
# `llama-eval-callback` uses, with a binary sink instead of a printer.
#
# See ../../docs/ORACLE.md for the full procedure, the prompt, and the
# fidelity controls.

LLAMA ?= /home/nixabe/llama.cpp
LLAMA_BUILD ?= $(LLAMA)/build
OUT   ?= capture
BENCH_OUT ?= bench_decode
VISION_OUT ?= capture_inkling2v
MUSE_VISION_OUT ?= capture_muse_vision
HY4_VISION_OUT ?= capture_hy4_vision
PIXTRAL_OUT ?= capture_pixtral
QWEN_VIDEO_OUT ?= capture_qwen_video
WIDEN_OUT ?= widen_gguf

$(OUT): capture.cpp
	g++ -O2 -std=c++17 capture.cpp -o $(OUT) \
	    -I$(LLAMA)/include -I$(LLAMA)/ggml/include \
	    -L$(LLAMA_BUILD)/bin -lllama -lggml-base -lggml \
	    -Wl,-rpath,$(LLAMA_BUILD)/bin

$(BENCH_OUT): bench_decode.cpp
	g++ -O2 -std=c++17 bench_decode.cpp -o $(BENCH_OUT) \
	    -I$(LLAMA)/include -I$(LLAMA)/ggml/include \
	    -L$(LLAMA_BUILD)/bin -lllama -lggml-base -lggml \
	    -Wl,-rpath,$(LLAMA_BUILD)/bin

# The vision-tower capture for Inkling 2 Mini (`inkling2v`). It goes through
# libmtmd's public API, so it needs that library and its header. libggml pulls
# in the CUDA backend's shared objects at link time; export
# LD_LIBRARY_PATH to wherever those live (e.g. ~/cuda-12.8/lib) before `make`.
$(VISION_OUT): capture_inkling2v.cpp
	g++ -O2 -std=c++17 -Wno-deprecated-declarations capture_inkling2v.cpp -o $(VISION_OUT) \
	    -I$(LLAMA)/include -I$(LLAMA)/ggml/include -I$(LLAMA)/tools/mtmd \
	    -L$(LLAMA_BUILD)/bin -lmtmd -lllama -lggml-base -lggml \
	    -Wl,-rpath,$(LLAMA_BUILD)/bin

# The same for Muse Glimmer 1.5's encoder (`muse-glimmer-1.5`).
$(MUSE_VISION_OUT): capture_muse_vision.cpp
	g++ -O2 -std=c++17 -Wno-deprecated-declarations capture_muse_vision.cpp -o $(MUSE_VISION_OUT) \
	    -I$(LLAMA)/include -I$(LLAMA)/ggml/include -I$(LLAMA)/tools/mtmd \
	    -L$(LLAMA_BUILD)/bin -lmtmd -lllama -lggml-base -lggml \
	    -Wl,-rpath,$(LLAMA_BUILD)/bin

# The same for Hy4.1-flash's tower (`hy_v4_flash`).
$(HY4_VISION_OUT): capture_hy4_vision.cpp
	g++ -O2 -std=c++17 -Wno-deprecated-declarations capture_hy4_vision.cpp -o $(HY4_VISION_OUT) \
	    -I$(LLAMA)/include -I$(LLAMA)/ggml/include -I$(LLAMA)/tools/mtmd \
	    -L$(LLAMA_BUILD)/bin -lmtmd -lllama -lggml-base -lggml \
	    -Wl,-rpath,$(LLAMA_BUILD)/bin

# The same for the Pixtral tower of NemoChonk Nano (`pixtral`).
$(PIXTRAL_OUT): capture_pixtral.cpp
	g++ -O2 -std=c++17 -Wno-deprecated-declarations capture_pixtral.cpp -o $(PIXTRAL_OUT) \
	    -I$(LLAMA)/include -I$(LLAMA)/ggml/include -I$(LLAMA)/tools/mtmd \
	    -L$(LLAMA_BUILD)/bin -lmtmd -lllama -lggml-base -lggml \
	    -Wl,-rpath,$(LLAMA_BUILD)/bin

# Video on the Qwen tower (`qwen3vl_merger`), from the clip on. Needs a
# llama.cpp as new as 79513e8; a build without CUDA is enough.
$(QWEN_VIDEO_OUT): capture_qwen_video.cpp
	g++ -O2 -std=c++17 -Wno-deprecated-declarations capture_qwen_video.cpp -o $(QWEN_VIDEO_OUT) \
	    -I$(LLAMA)/include -I$(LLAMA)/ggml/include -I$(LLAMA)/tools/mtmd \
	    -L$(LLAMA_BUILD)/bin -lmtmd -lllama -lggml-base -lggml \
	    -Wl,-rpath,$(LLAMA_BUILD)/bin

$(WIDEN_OUT): widen_gguf.cpp
	g++ -O2 -std=c++17 widen_gguf.cpp -o $(WIDEN_OUT) \
	    -I$(LLAMA)/ggml/include \
	    -L$(LLAMA_BUILD)/bin -lggml-base \
	    -Wl,-rpath,$(LLAMA_BUILD)/bin

clean:
	rm -f $(OUT) $(BENCH_OUT) $(VISION_OUT) $(MUSE_VISION_OUT) $(HY4_VISION_OUT) $(PIXTRAL_OUT) $(QWEN_VIDEO_OUT) $(WIDEN_OUT)

.PHONY: clean
