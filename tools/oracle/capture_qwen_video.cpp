// Golden-oracle capture for video on the Qwen tower (`qwen3vl_merger`).
//
// Runs llama.cpp's whole path over a clip: its own ffprobe and ffmpeg
// subprocesses, sampling, sizing, stamps, tokenization, and the vision graph
// over each pair of frames. Writes one binary container a clip, beside a copy
// of the clip, which is what `crates/llmcuda-server`'s `video` tests and
// `crates/llmcuda-engine`'s `qwen_video` test hold this engine to.
//
// Everything goes through libmtmd's public API; the graph's input comes from
// the `cb_eval` hook that `mtmd_context_params` forwards to the scheduler. No
// llama.cpp source is modified. The language model is opened `vocab_only`,
// and the tower runs on the CPU backend, flash attention off.
//
// Needs a llama.cpp with MTMD_VIDEO_TEMPLATE_QWEN3VL (79513e8 has it), and
// ffmpeg and ffprobe on PATH.
//
// Build:   make capture_qwen_video       (see the Makefile for the link line)
// Usage:   capture_qwen_video <model.gguf> <mmproj.gguf> <out-dir> <encode> <clip>...
//          where <encode> is how many pairs of each clip go through the tower

#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "mtmd.h"
#include "mtmd-helper.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

// ---------------------------------------------------------------------------
// Container: the `LLMCGOLD` format of capture.cpp, version 1. Records:
//   tokens         i32 [n]             the prompt the clip becomes, -1 where a
//                                      row of the tower goes
//   grids          i32 [2, pairs]      each pair's columns and rows of tokens
//   positions      i32 [pairs]         how far each pair moves the text after it
//   inp_raw.<p>    f32 [nx, ny, 3, frames]   pair p as the graph is given it
//   output.<p>     f32 [n_embd, tokens]      and its rows
// ---------------------------------------------------------------------------

struct writer {
    FILE * f = nullptr;
    uint32_t n_records = 0;

    void open(const std::string & path) {
        f = fopen(path.c_str(), "wb");
        if (!f) { fprintf(stderr, "cannot open %s\n", path.c_str()); exit(1); }
        n_records = 0;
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

    void close() {
        fseek(f, 12, SEEK_SET);
        fwrite(&n_records, 4, 1, f);
        fclose(f);
        f = nullptr;
    }
};

struct cb_state {
    writer * w = nullptr; // null: not capturing
    std::string name;
    std::vector<uint8_t> raw;
};

// The graph input is not a node, so it is taken from the first operator that
// reads it: the im2col of a patch convolution, whose source is the input or a
// view of one of its two frames.
static bool cb_eval(struct ggml_tensor * t, bool ask, void * user_data) {
    cb_state * st = (cb_state *) user_data;
    const bool reads = st->w && !st->name.empty() && t->op == GGML_OP_IM2COL;
    if (ask) return reads;
    if (!reads) return true;
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        const struct ggml_tensor * src = t->src[i];
        while (src && src->view_src) src = src->view_src;
        if (src && strcmp(src->name, "inp_raw") == 0) {
            st->raw.resize(ggml_nbytes(src));
            ggml_backend_tensor_get(src, st->raw.data(), 0, st->raw.size());
            st->w->record(st->name, 0, src->ne, st->raw.data());
            st->name.clear();
            break;
        }
    }
    return true;
}

static void capture(mtmd_context * ctx, int n_embd, cb_state & st, const std::string & clip,
                    const std::string & out_dir, size_t encode) {
    const std::string name = clip.substr(clip.find_last_of('/') + 1);
    {
        std::ifstream from(clip, std::ios::binary);
        std::ofstream to(out_dir + "/" + name, std::ios::binary);
        to << from.rdbuf();
    }
    mtmd_helper_bitmap_wrapper media =
        mtmd_helper_bitmap_init_from_file(ctx, clip.c_str(), false, mtmd_helper_init_opt_default());
    if (!media.bitmap || !media.video_ctx) { fprintf(stderr, "%s is no clip\n", clip.c_str()); exit(1); }

    const std::string marker = mtmd_default_marker();
    mtmd_input_text text;
    text.text          = marker.c_str();
    text.text_len      = marker.size();
    text.add_special   = false;
    text.parse_special = true;
    mtmd_input_chunks * chunks = mtmd_input_chunks_init();
    const mtmd_bitmap * bitmaps[1] = { media.bitmap };
    if (mtmd_tokenize(ctx, chunks, &text, bitmaps, 1) != 0) {
        fprintf(stderr, "%s: tokenize failed\n", name.c_str());
        exit(1);
    }

    writer w;
    w.open(out_dir + "/" + name + ".bin");
    std::vector<int32_t> tokens, grids, positions;
    for (size_t i = 0; i < mtmd_input_chunks_size(chunks); i++) {
        const mtmd_input_chunk * chunk = mtmd_input_chunks_get(chunks, i);
        size_t n = 0;
        if (mtmd_input_chunk_get_type(chunk) == MTMD_INPUT_CHUNK_TYPE_TEXT) {
            const llama_token * ids = mtmd_input_chunk_get_tokens_text(chunk, &n);
            tokens.insert(tokens.end(), ids, ids + n);
            continue;
        }
        n = mtmd_input_chunk_get_n_tokens(chunk);
        tokens.insert(tokens.end(), n, -1);
        const mtmd_image_tokens * grid = mtmd_input_chunk_get_tokens_image(chunk);
        const size_t p = positions.size();
        grids.push_back((int32_t) mtmd_image_tokens_get_nx(grid));
        grids.push_back((int32_t) mtmd_image_tokens_get_ny(grid));
        positions.push_back(mtmd_input_chunk_get_n_pos(chunk));
        if (p >= encode) continue;
        st.w    = &w;
        st.name = "inp_raw." + std::to_string(p);
        if (mtmd_encode_chunk(ctx, chunk) != 0 || !st.name.empty()) {
            fprintf(stderr, "%s: pair %zu was not encoded, or its input not seen\n", name.c_str(), p);
            exit(1);
        }
        st.w = nullptr;
        const int64_t ne[4] = { n_embd, (int64_t) n, 1, 1 };
        w.record("output." + std::to_string(p), 0, ne, mtmd_get_output_embd(ctx));
    }
    const int64_t pairs = (int64_t) positions.size();
    const int64_t ne_tokens[4] = { (int64_t) tokens.size(), 1, 1, 1 };
    const int64_t ne_grids[4]  = { 2, pairs, 1, 1 };
    const int64_t ne_pos[4]    = { pairs, 1, 1, 1 };
    w.record("tokens", 1, ne_tokens, tokens.data());
    w.record("grids", 1, ne_grids, grids.data());
    w.record("positions", 1, ne_pos, positions.data());
    fprintf(stderr, "%s: %zu tokens, %lld pairs of %dx%d, %u records\n", name.c_str(), tokens.size(),
            (long long) pairs, grids[0], grids[1], w.n_records);
    w.close();
    mtmd_input_chunks_free(chunks);
    mtmd_bitmap_free(media.bitmap);
    mtmd_helper_video_free(media.video_ctx);
}

// The width of a row, out of the file's metadata: a model of which only the
// vocabulary is loaded says 0.
static int row_width(const llama_model * model) {
    char value[64];
    if (llama_model_meta_val_str(model, "general.architecture", value, sizeof value) < 0) return 0;
    const std::string key = std::string(value) + ".embedding_length";
    if (llama_model_meta_val_str(model, key.c_str(), value, sizeof value) < 0) return 0;
    return atoi(value);
}

int main(int argc, char ** argv) {
    if (argc < 6) {
        fprintf(stderr, "usage: %s <model.gguf> <mmproj.gguf> <out-dir> <encode> <clip>...\n", argv[0]);
        return 1;
    }
    llama_backend_init();
    llama_model_params mparams = llama_model_default_params();
    mparams.vocab_only   = true;
    mparams.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(argv[1], mparams);
    if (!model) { fprintf(stderr, "failed to load %s\n", argv[1]); return 1; }
    const int n_embd = row_width(model);
    if (n_embd <= 0) { fprintf(stderr, "%s does not say its width\n", argv[1]); return 1; }

    cb_state st;
    mtmd_context_params mp = mtmd_context_params_default();
    mp.use_gpu           = false;
    mp.print_timings     = false;
    mp.warmup            = false;
    mp.n_threads         = 8;
    mp.flash_attn_type   = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    mp.cb_eval           = cb_eval;
    mp.cb_eval_user_data = &st;
    mtmd_context * ctx = mtmd_init_from_file(argv[2], model, mp);
    if (!ctx) { fprintf(stderr, "failed to load %s\n", argv[2]); return 1; }
    for (int i = 5; i < argc; i++) {
        capture(ctx, n_embd, st, argv[i], argv[3], (size_t) atoi(argv[4]));
    }
    mtmd_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
