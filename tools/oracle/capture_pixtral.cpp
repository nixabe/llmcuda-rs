// Golden-oracle capture for the Pixtral tower NemoChonk ships (`pixtral`).
//
// Runs llama.cpp's own preprocessing and vision graph over a few synthetic
// images, and writes, per case, the input pixels, the preprocessed graph
// input, selected intermediate graph tensors and the final embeddings to one
// binary container. `crates/llmcuda-kernels/tests/pixtral_vision_golden.rs`
// holds the CPU reference to these files. A second output, `sizes.txt`, lists
// the grid llama.cpp assigns to a sweep of image sizes.
//
// It is `capture_muse_vision.cpp` for another projector: the images are made
// here from integer arithmetic, everything goes through libmtmd's public API,
// intermediates come from the `cb_eval` hook, and no llama.cpp source is
// modified. The language model is opened `vocab_only` and the tower runs on
// the CPU backend; run with `CUDA_VISIBLE_DEVICES=""`.
//
// Build:   make capture_pixtral LLAMA=<a llama.cpp with nemochonk>
// Usage:   capture_pixtral <model.gguf> <mmproj.gguf> <out-dir> [threads]

#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "mtmd.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

[[noreturn]] static void fail(const std::string & why) {
    fprintf(stderr, "%s\n", why.c_str());
    exit(1);
}

// The `LLMCGOLD` container of capture.cpp, version 1. Records, in order:
//   image_rgb        i32 [3, width, height]   the input bytes, one per element
//   image_max_tokens i32 [1]                  the ceiling the context ran with
//   inp_raw          f32 [nx, ny, 3]          the preprocessed graph input
//   <graph nodes>    f32                      by llama.cpp node name
//   output           f32 [n_embd, n_tokens]   mtmd_get_output_embd
struct writer {
    FILE * f;
    uint32_t n_records = 0;

    explicit writer(const std::string & path) : f(fopen(path.c_str(), "wb")) {
        if (!f) fail("cannot open " + path);
        const uint32_t version = 1;
        fwrite("LLMCGOLD", 1, 8, f);
        fwrite(&version, 4, 1, f);
        fwrite(&n_records, 4, 1, f); // patched at the end
    }
    ~writer() {
        fseek(f, 12, SEEK_SET);
        fwrite(&n_records, 4, 1, f);
        fclose(f);
    }
    void record(const std::string & name, uint32_t dtype, std::vector<int64_t> ne, const void * data) {
        ne.resize(4, 1);
        const uint64_t n = (uint64_t) ne[0] * ne[1] * ne[2] * ne[3];
        const uint32_t len = (uint32_t) name.size();
        fwrite(&len, 4, 1, f);
        fwrite(name.data(), 1, len, f);
        fwrite(&dtype, 4, 1, f);
        fwrite(ne.data(), 8, 4, f);
        fwrite(&n, 8, 1, f);
        fwrite(data, 4, n, f);
        n_records++;
    }
};

// Which graph nodes are kept: a block's own only of the first `detail`
// blocks, its output of every one with `layers`.
struct cb_state {
    writer * w = nullptr; // null: not capturing
    int  detail    = 0;
    bool layers    = true;
    bool saw_input = false;
    int64_t n_embd = 0; // width of the adapter's inner rows, and of its output
    std::vector<uint8_t> raw;
};

static bool wanted(const cb_state * st, const std::string & name) {
    // The adapter's, whose nodes carry no block number.
    if (name == "pre_ln" || name == "ffn_up" || name == "ffn_gelu") return true;
    const size_t dash = name.rfind('-');
    if (dash == std::string::npos || dash + 1 == name.size() ||
        name.find_first_not_of("0123456789", dash + 1) != std::string::npos) {
        return false;
    }
    const std::string base = name.substr(0, dash);
    if (base == "layer_out") return st->layers;
    if (atoi(name.c_str() + dash + 1) >= st->detail) return false;
    for (const char * node : { "layer_inp_normed", "Qcur_pos", "Kcur_pos", "Vcur", "kqv_out",
                               "attn_out", "ffn_inp", "ffn_out" }) {
        if (base == node) return true;
    }
    return false;
}

static void dump(cb_state * st, const std::string & name, const ggml_tensor * t) {
    if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t)) {
        fail(name + " is " + ggml_type_name(t->type) + (ggml_is_contiguous(t) ? "" : ", not contiguous"));
    }
    st->raw.resize(ggml_nbytes(t));
    ggml_backend_tensor_get(t, st->raw.data(), 0, st->raw.size());
    st->w->record(name, 0, { t->ne[0], t->ne[1], t->ne[2], t->ne[3] }, st->raw.data());
    if (name == "ffn_gelu") st->n_embd = t->ne[0];
}

static bool cb_eval(ggml_tensor * t, bool ask, void * user_data) {
    cb_state * st = (cb_state *) user_data;
    if (!st->w) return !ask;
    // The graph input is not a node, so it is taken from the first operator
    // that reads it: the im2col of the patch convolution.
    const bool reads_input = t->op == GGML_OP_IM2COL && !st->saw_input;
    if (ask) return reads_input || wanted(st, t->name);
    if (reads_input) {
        for (const ggml_tensor * src : t->src) {
            if (src && strcmp(src->name, "inp_raw") == 0) {
                dump(st, "inp_raw", src);
                st->saw_input = true;
            }
        }
    }
    if (wanted(st, t->name)) dump(st, t->name, t);
    return true;
}

// Synthetic images: the same bytes on every host and compiler.
static uint8_t noise(int x, int y, int c) {
    uint32_t v = (uint32_t) x * 73856093U ^ (uint32_t) y * 19349663U ^ (uint32_t) c * 83492791U;
    v ^= v >> 16; v *= 0x7feb352dU;
    v ^= v >> 15; v *= 0x846ca68bU;
    v ^= v >> 16;
    return (uint8_t) (v >> 24);
}

enum pattern { CHECKER, GRADIENT, NOISE };

static std::vector<uint8_t> make_image(pattern p, int w, int h) {
    std::vector<uint8_t> rgb;
    rgb.reserve((size_t) w * h * 3);
    for (int y = 0; y < h; y++) {
        for (int x = 0; x < w; x++) {
            int px[3];
            if (p == CHECKER) { // 8-pixel squares in two saturated colours
                const bool on = ((x / 8) + (y / 8)) & 1;
                px[0] = on ? 255 : 10; px[1] = on ? 230 : 40; px[2] = on ? 20 : 200;
            } else if (p == GRADIENT) { // ramps with four bits of texture
                px[0] = x * 255 / (w > 1 ? w - 1 : 1);
                px[1] = y * 255 / (h > 1 ? h - 1 : 1);
                px[2] = ((x + y) * 255 / (w + h - 1)) ^ (noise(x, y, 0) & 15);
            } else {
                for (int c = 0; c < 3; c++) px[c] = noise(x, y, c);
            }
            for (int v : px) rgb.push_back((uint8_t) v);
        }
    }
    return rgb;
}

static mtmd_context * open_context(const char * mmproj, const llama_model * model, int max_tokens,
                                   int threads, cb_state * st) {
    mtmd_context_params mp = mtmd_context_params_default();
    mp.use_gpu          = false;
    mp.print_timings    = false;
    mp.n_threads        = threads;
    mp.warmup           = false;
    mp.flash_attn_type  = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    mp.image_max_tokens = max_tokens;
    mp.cb_eval           = cb_eval;
    mp.cb_eval_user_data = st;
    mtmd_context * ctx = mtmd_init_from_file(mmproj, model, mp);
    if (!ctx) fail(std::string("failed to load ") + mmproj);
    return ctx;
}

// The image chunk of a prompt that is one image, owned by `chunks`.
static const mtmd_input_chunk * tokenize(mtmd_context * ctx, mtmd_input_chunks * chunks,
                                         const std::vector<uint8_t> & rgb, int w, int h) {
    mtmd_bitmap * bitmap = mtmd_bitmap_init((uint32_t) w, (uint32_t) h, rgb.data());
    const std::string marker = mtmd_default_marker();
    mtmd_input_text text;
    text.text          = marker.c_str();
    text.text_len      = marker.size();
    text.add_special   = false;
    text.parse_special = true;
    const mtmd_bitmap * bitmaps[] = { bitmap };
    const int32_t rc = mtmd_tokenize(ctx, chunks, &text, bitmaps, 1);
    mtmd_bitmap_free(bitmap);
    if (rc != 0) fail("tokenizing " + std::to_string(w) + "x" + std::to_string(h) + " failed");
    for (size_t i = 0; i < mtmd_input_chunks_size(chunks); i++) {
        const mtmd_input_chunk * c = mtmd_input_chunks_get(chunks, i);
        if (mtmd_input_chunk_get_type(c) == MTMD_INPUT_CHUNK_TYPE_IMAGE) return c;
    }
    fail("the prompt has no image chunk");
}

struct image_case {
    const char * name;
    pattern pat;
    int w, h;
    int detail;
    bool layers;
};

static void capture(mtmd_context * ctx, cb_state * st, int max_tokens, const image_case & ic,
                    const std::string & out_dir) {
    const std::vector<uint8_t> rgb = make_image(ic.pat, ic.w, ic.h);
    writer w(out_dir + "/" + ic.name + "-max" + std::to_string(max_tokens) + ".bin");
    const std::vector<int32_t> wide(rgb.begin(), rgb.end());
    w.record("image_rgb", 1, { 3, ic.w, ic.h }, wide.data());
    w.record("image_max_tokens", 1, { 1 }, &max_tokens);

    mtmd_input_chunks * chunks = mtmd_input_chunks_init();
    const mtmd_input_chunk * chunk = tokenize(ctx, chunks, rgb, ic.w, ic.h);
    st->w         = &w;
    st->detail    = ic.detail;
    st->layers    = ic.layers;
    st->saw_input = false;
    st->n_embd    = 0;
    if (mtmd_encode_chunk(ctx, chunk) != 0) fail(std::string(ic.name) + ": encode failed");
    st->w = nullptr;
    if (!st->saw_input || st->n_embd == 0) fail(std::string(ic.name) + ": a node was not seen");

    // The vocab-only language model cannot say how wide a row is.
    const int64_t n_tokens = (int64_t) mtmd_input_chunk_get_n_tokens(chunk);
    w.record("output", 0, { st->n_embd, n_tokens }, mtmd_get_output_embd(ctx));
    fprintf(stderr, "%s: %lld rows, %u records\n", ic.name, (long long) n_tokens, w.n_records);
    mtmd_input_chunks_free(chunks);
}

int main(int argc, char ** argv) {
    if (argc < 4) fail("usage: capture_pixtral <model.gguf> <mmproj.gguf> <out-dir> [threads]");
    const std::string out_dir = argv[3];
    const int threads = argc > 4 ? atoi(argv[4]) : 8;

    llama_backend_init();
    llama_model_params mparams = llama_model_default_params();
    mparams.vocab_only   = true;
    mparams.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(argv[1], mparams);
    if (!model) fail(std::string("failed to load ") + argv[1]);
    FILE * sizes = fopen((out_dir + "/sizes.txt").c_str(), "w");
    if (!sizes) fail("cannot write to " + out_dir);

    const std::vector<std::pair<int, std::vector<image_case>>> runs = {
        { 1024, {
            { "checker-64x48",      CHECKER,    64,  48, 30, true  }, //  3 x  2 cells
            { "gradient-333x207",   GRADIENT,  333, 207,  4, true  }, // 12 x  8
            { "noise-1000x600",     NOISE,    1000, 600,  1, false }, // 36 x 22
            { "gradient-2000x500",  GRADIENT, 2000, 500,  0, false }, // past the longest edge
        } },
        { 20, { { "gradient-500x380", GRADIENT, 500, 380, 1, true } } }, // past the ceiling
        { 3025, {} },
        { 256, {} },
    };
    cb_state st;
    for (const auto & run : runs) {
        mtmd_context * ctx = open_context(argv[2], model, run.first, threads, &st);
        for (const image_case & ic : run.second) capture(ctx, &st, run.first, ic, out_dir);
        // One line a size: `width height max_tokens cells_x cells_y rows`.
        for (const auto & s : std::vector<std::pair<int, int>> {
                 { 1, 1 }, { 27, 29 }, { 28, 28 }, { 29, 28 }, { 64, 48 }, { 200, 160 },
                 { 333, 207 }, { 640, 480 }, { 897, 896 }, { 1000, 600 }, { 1280, 720 },
                 { 1540, 1540 }, { 1541, 1000 }, { 1920, 1080 }, { 2560, 2560 }, { 3840, 2160 },
                 { 4000, 3000 }, { 3000, 4000 }, { 5000, 1300 }, { 1300, 5000 }, { 8000, 500 },
                 { 500, 8000 }, { 6553, 1001 }, { 9000, 9 }, { 9, 9000 }, { 1000, 30 },
             }) {
            const std::vector<uint8_t> rgb((size_t) s.first * s.second * 3, 0);
            mtmd_input_chunks * chunks = mtmd_input_chunks_init();
            const mtmd_input_chunk * chunk = tokenize(ctx, chunks, rgb, s.first, s.second);
            const mtmd_image_tokens * tokens = mtmd_input_chunk_get_tokens_image(chunk);
            fprintf(sizes, "%d %d %d %zu %zu %zu\n", s.first, s.second, run.first,
                    mtmd_image_tokens_get_nx(tokens), mtmd_image_tokens_get_ny(tokens),
                    mtmd_input_chunk_get_n_tokens(chunk));
            mtmd_input_chunks_free(chunks);
        }
        mtmd_free(ctx);
    }
    fclose(sizes);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
