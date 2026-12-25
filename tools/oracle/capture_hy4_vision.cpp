// Golden-oracle capture for Hy4.1-flash's vision tower (`hy_v4_flash`).
//
// Runs llama.cpp's own preprocessing and vision graph over a fixed set of
// synthetic images, and writes, per case, the input pixels, the preprocessed
// graph input, the blocks' outputs and the final embeddings to one binary
// container. `crates/llmcuda-kernels/tests/hy4_vision_golden.rs` holds the
// CPU reference to these files.
//
// The images are generated here, from integer arithmetic only, and stored in
// the container. A second output, `sizes.txt`, lists the token grid
// llama.cpp assigns to a sweep of image sizes.
//
// Everything goes through libmtmd's public API; intermediates come from the
// `cb_eval` hook that `mtmd_context_params` forwards to the graph scheduler.
// No llama.cpp source is modified. The language model is opened without its
// weights (`no_alloc`; the projector asks for its rotary sections, which
// `vocab_only` does not read). The tower runs on a GPU if the process sees
// one.
//
// Give it the projector widened to F32 (`widen_gguf`): llama.cpp rounds what
// it multiplies a Q8_0 or an F16 matrix with, and the test's bounds leave no
// room for that.
//
// llama.cpp shrinks an image to 46 by 46 cells unless told otherwise. Told
// anything, it takes the file's own bound, 64 by 64, which is what this does.
//
// Build:   make capture_hy4_vision
// Usage:   capture_hy4_vision <model.gguf> <mmproj-f32.gguf> <out-dir> [threads]

#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "mtmd.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

// The `LLMCGOLD` container of capture.cpp, version 1, little-endian. Records:
//   image_rgb        i32 [3, width, height]   the input bytes, one per element
//   inp_raw          f32 [nx, ny, 3, 1]       the preprocessed graph input
//   <graph nodes>    f32                      by llama.cpp node name
//   output           f32 [3072, n_tokens]     mtmd_get_output_embd
struct writer {
    FILE * f = nullptr;
    uint32_t n_records = 0;

    explicit writer(const std::string & path) {
        f = fopen(path.c_str(), "wb");
        if (!f) { fprintf(stderr, "cannot open %s\n", path.c_str()); exit(1); }
        const uint32_t v = 1;
        fwrite("LLMCGOLD", 1, 8, f);
        fwrite(&v, 4, 1, f);
        fwrite(&n_records, 4, 1, f); // patched on close
    }

    void record(const std::string & name, uint32_t dtype, const int64_t ne[4], const void * data) {
        const uint64_t n_elem = (uint64_t) ne[0] * ne[1] * ne[2] * ne[3];
        const uint32_t nl = (uint32_t) name.size();
        fwrite(&nl, 4, 1, f);
        fwrite(name.data(), 1, nl, f);
        fwrite(&dtype, 4, 1, f);
        fwrite(ne, 8, 4, f);
        fwrite(&n_elem, 8, 1, f);
        fwrite(data, 4, n_elem, f);
        n_records++;
    }

    ~writer() {
        fseek(f, 12, SEEK_SET);
        fwrite(&n_records, 4, 1, f);
        fclose(f);
    }
};

struct cb_state {
    writer * w = nullptr; // null: not capturing
    bool saw_input = false;
    std::vector<uint8_t> raw;
};

// Every block's output, and what the first is given.
static bool wanted(const char * name) {
    if (strcmp(name, "pos_embed") == 0 || strcmp(name, "inp_pos_emb") == 0) return true;
    const char * dash = strrchr(name, '-');
    if (!dash || dash[1] == '\0' || strspn(dash + 1, "0123456789") != strlen(dash + 1)) return false;
    return std::string(name, dash - name) == "layer_out";
}

static void dump(cb_state * st, const char * name, const ggml_tensor * t) {
    if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t)) return;
    st->raw.resize(ggml_nbytes(t));
    ggml_backend_tensor_get(t, st->raw.data(), 0, st->raw.size());
    st->w->record(name, 0, t->ne, st->raw.data());
}

static bool cb_eval(ggml_tensor * t, bool ask, void * user_data) {
    cb_state * st = (cb_state *) user_data;
    if (!st->w) return !ask;
    // The graph input is not a node, so it is taken from the first operator
    // that reads it, or that reads a GPU's copy of it, `CUDA0#inp_raw#0`.
    const ggml_tensor * input = nullptr;
    for (int i = 0; i < GGML_MAX_SRC && !st->saw_input; i++) {
        if (t->src[i] && strstr(t->src[i]->name, "inp_raw")) input = t->src[i];
    }
    if (ask) return input != nullptr || wanted(t->name);
    if (input) {
        dump(st, "inp_raw", input);
        st->saw_input = true;
    }
    if (wanted(t->name)) dump(st, t->name, t);
    return true;
}

// ---------------------------------------------------------------------------
// Synthetic images: integer arithmetic only, so they are the same bytes on
// every host and compiler.
// ---------------------------------------------------------------------------

static uint8_t noise(int x, int y, int c) {
    uint32_t v = (uint32_t) x * 73856093U ^ (uint32_t) y * 19349663U ^ (uint32_t) c * 83492791U;
    v ^= v >> 16; v *= 0x7feb352dU;
    v ^= v >> 15; v *= 0x846ca68bU;
    v ^= v >> 16;
    return (uint8_t) (v >> 24);
}

enum pattern { CHECKER, GRADIENT, NOISE };

static std::vector<uint8_t> make_image(pattern p, int w, int h) {
    std::vector<uint8_t> rgb((size_t) w * h * 3);
    for (int y = 0; y < h; y++) {
        for (int x = 0; x < w; x++) {
            uint8_t * px = &rgb[((size_t) y * w + x) * 3];
            const bool on = ((x / 8) + (y / 8)) & 1;
            switch (p) {
                case CHECKER:
                    px[0] = on ? 255 : 10;
                    px[1] = on ? 230 : 40;
                    px[2] = on ? 20 : 200;
                    break;
                case GRADIENT:
                    px[0] = (uint8_t) ((x * 255) / (w > 1 ? w - 1 : 1));
                    px[1] = (uint8_t) ((y * 255) / (h > 1 ? h - 1 : 1));
                    px[2] = (uint8_t) ((((x + y) * 255) / (w + h - 1)) ^ (noise(x, y, 0) & 15));
                    break;
                case NOISE:
                    for (int c = 0; c < 3; c++) px[c] = noise(x, y, c);
                    break;
            }
        }
    }
    return rgb;
}

// ---------------------------------------------------------------------------

static mtmd_context * open_context(const char * mmproj, const llama_model * model, int threads,
                                   cb_state * st) {
    mtmd_context_params mp = mtmd_context_params_default();
    mp.use_gpu           = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU) != nullptr;
    mp.print_timings     = false;
    mp.n_threads         = threads;
    mp.warmup            = false;
    mp.flash_attn_type   = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    mp.image_max_tokens  = 4096;
    mp.cb_eval           = cb_eval;
    mp.cb_eval_user_data = st;
    mtmd_context * ctx = mtmd_init_from_file(mmproj, model, mp);
    if (!ctx) { fprintf(stderr, "failed to load %s\n", mmproj); exit(1); }
    return ctx;
}

// The image's chunk, owned by `chunks`; null when llama.cpp refuses it.
static const mtmd_input_chunk * tokenize(mtmd_context * ctx, mtmd_input_chunks * chunks,
                                         const std::vector<uint8_t> & rgb, int w, int h) {
    mtmd_bitmap * bmp = mtmd_bitmap_init((uint32_t) w, (uint32_t) h, rgb.data());
    const std::string marker = mtmd_default_marker();
    mtmd_input_text text;
    text.text          = marker.c_str();
    text.text_len      = marker.size();
    text.add_special   = false;
    text.parse_special = true;
    const mtmd_bitmap * bitmaps[1] = { bmp };
    int32_t rc = 2;
    try {
        rc = mtmd_tokenize(ctx, chunks, &text, bitmaps, 1);
    } catch (const std::exception & e) {
        fprintf(stderr, "tokenize %dx%d threw: %s\n", w, h, e.what());
    }
    mtmd_bitmap_free(bmp);
    if (rc != 0) return nullptr;
    for (size_t i = 0; i < mtmd_input_chunks_size(chunks); i++) {
        const mtmd_input_chunk * c = mtmd_input_chunks_get(chunks, i);
        if (mtmd_input_chunk_get_type(c) == MTMD_INPUT_CHUNK_TYPE_IMAGE) return c;
    }
    return nullptr;
}

static void capture(mtmd_context * ctx, cb_state * st, const char * name, pattern pat, int w, int h,
                    const std::string & out_dir) {
    const std::vector<uint8_t> rgb = make_image(pat, w, h);
    const std::string path = out_dir + "/" + name + ".bin";
    writer out(path);
    const std::vector<int32_t> wide(rgb.begin(), rgb.end());
    const int64_t shape[4] = { 3, w, h, 1 };
    out.record("image_rgb", 1, shape, wide.data());

    mtmd_input_chunks * chunks = mtmd_input_chunks_init();
    const mtmd_input_chunk * chunk = tokenize(ctx, chunks, rgb, w, h);
    if (!chunk) { fprintf(stderr, "%s: tokenize failed\n", name); exit(1); }
    st->w = &out;
    st->saw_input = false;
    if (mtmd_encode_chunk(ctx, chunk) != 0) { fprintf(stderr, "%s: encode failed\n", name); exit(1); }
    st->w = nullptr;
    if (!st->saw_input) { fprintf(stderr, "%s: the graph input was not seen\n", name); exit(1); }
    // The width is this projector's; a model without weights is not asked.
    const int64_t n_tokens = (int64_t) mtmd_input_chunk_get_n_tokens(chunk);
    const int64_t ne[4] = { 3072, n_tokens, 1, 1 };
    out.record("output", 0, ne, mtmd_get_output_embd(ctx));
    fprintf(stderr, "%s: %lld tokens, %u records\n", path.c_str(), (long long) n_tokens, out.n_records);
    mtmd_input_chunks_free(chunks);
}

int main(int argc, char ** argv) {
    if (argc < 4) {
        fprintf(stderr, "usage: %s <model.gguf> <mmproj.gguf> <out-dir> [threads]\n", argv[0]);
        return 1;
    }
    const std::string out_dir = argv[3];
    const int threads = argc > 4 ? atoi(argv[4]) : 8;
    llama_backend_init();
    llama_model_params mparams = llama_model_default_params();
    mparams.no_alloc     = true;
    mparams.load_mode    = LLAMA_LOAD_MODE_NONE;
    mparams.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(argv[1], mparams);
    if (!model) { fprintf(stderr, "failed to load %s\n", argv[1]); return 1; }
    FILE * sizes = fopen((out_dir + "/sizes.txt").c_str(), "w");
    if (!sizes) { fprintf(stderr, "cannot write to %s\n", out_dir.c_str()); return 1; }

    cb_state st;
    mtmd_context * ctx = open_context(argv[2], model, threads, &st);
    capture(ctx, &st, "checker-64x96",    CHECKER,  64,  96, out_dir);
    capture(ctx, &st, "noise-50x150",     NOISE,    50, 150, out_dir);
    capture(ctx, &st, "gradient-333x207", GRADIENT, 333, 207, out_dir);
    const int sweep[][2] = {
        { 1, 1 }, { 31, 33 }, { 48, 48 }, { 80, 112 }, { 64, 64 }, { 333, 207 }, { 640, 480 },
        { 1000, 600 }, { 1280, 720 }, { 1920, 1080 }, { 2048, 2048 }, { 2049, 2048 },
        { 3840, 2160 }, { 4000, 3000 }, { 3000, 4000 }, { 6000, 100 }, { 100, 6000 }, { 1600, 32 },
    };
    for (const auto & s : sweep) {
        const std::vector<uint8_t> rgb((size_t) s[0] * s[1] * 3, 0);
        mtmd_input_chunks * chunks = mtmd_input_chunks_init();
        const mtmd_input_chunk * chunk = tokenize(ctx, chunks, rgb, s[0], s[1]);
        size_t nx = 0, ny = 0;
        if (chunk) {
            const mtmd_image_tokens * tokens = mtmd_input_chunk_get_tokens_image(chunk);
            nx = mtmd_image_tokens_get_nx(tokens);
            ny = mtmd_image_tokens_get_ny(tokens);
        }
        // The token grid, its newline column with it; zeros if refused.
        fprintf(sizes, "%d %d %zu %zu\n", s[0], s[1], nx, ny);
        mtmd_input_chunks_free(chunks);
    }
    mtmd_free(ctx);
    fclose(sizes);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
