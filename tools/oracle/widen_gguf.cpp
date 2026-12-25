// Copies a GGUF with every tensor widened to F32, exactly, or to F16.
//
// llama.cpp rounds what a matrix is multiplied with as the matrix is stored:
// to eight bits for a Q8_0 one, on its CPU and on its CUDA backend alike,
// and to binary16 for an F16 one. That is 1e-5 of cosine a block of a vision
// tower, and hides whatever else its execution and a reference's differ by.
// With F32 matrices of the same values it rounds nothing. F16 is for a host
// without the memory for that: it rounds the matrices once and what they are
// multiplied with, a thousandth of what eight bits do to the cosine.
//
// A tensor at a time is held in memory.
//
// Build:   make widen_gguf
// Usage:   widen_gguf <in.gguf> <out.gguf> [f16]

#include "ggml.h"
#include "gguf.h"

#include <cstdio>
#include <cstring>
#include <vector>

int main(int argc, char ** argv) {
    const bool half = argc == 4 && !strcmp(argv[3], "f16");
    if (argc != 3 && !half) {
        fprintf(stderr, "usage: %s <in.gguf> <out.gguf> [f16]\n", argv[0]);
        return 1;
    }
    const ggml_type to = half ? GGML_TYPE_F16 : GGML_TYPE_F32;
    ggml_context * meta = nullptr;
    gguf_context * in = gguf_init_from_file(argv[1], { /*.no_alloc =*/ true, /*.ctx =*/ &meta });
    FILE * from = fopen(argv[1], "rb");
    if (!in || !from) { fprintf(stderr, "failed to read %s\n", argv[1]); return 1; }
    const int64_t n = gguf_get_n_tensors(in);
    // What is narrower than fp32 and not what is asked for already.
    const auto widens = [&](const ggml_tensor * t) { return t->type != GGML_TYPE_F32 && t->type != to; };
    gguf_context * out = gguf_init_empty();
    gguf_set_kv(out, in);
    for (int64_t i = 0; i < n; i++) {
        ggml_tensor * t = ggml_get_tensor(meta, gguf_get_tensor_name(in, i));
        gguf_add_tensor(out, t);
        if (widens(t)) gguf_set_tensor_type(out, t->name, to);
    }
    // The header, padded to where the first tensor starts, and then each.
    if (!gguf_write_to_file(out, argv[2], /*only_meta =*/ true)) {
        fprintf(stderr, "failed to write %s\n", argv[2]);
        return 1;
    }
    FILE * file = fopen(argv[2], "ab");
    const size_t align = gguf_get_alignment(out);
    int widened = 0;
    for (int64_t i = 0; i < n; i++) {
        const ggml_tensor * t = ggml_get_tensor(meta, gguf_get_tensor_name(in, i));
        const int64_t values = ggml_nelements(t);
        std::vector<char> data(ggml_nbytes(t));
        fseek(from, (long) (gguf_get_data_offset(in) + gguf_get_tensor_offset(in, i)), SEEK_SET);
        if (fread(data.data(), 1, data.size(), from) != data.size()) {
            fprintf(stderr, "%s ends early\n", argv[1]);
            return 1;
        }
        if (widens(t)) {
            std::vector<float> wide(values);
            ggml_get_type_traits(t->type)->to_float(data.data(), wide.data(), values);
            data.resize(values * ggml_type_size(to));
            if (half) ggml_fp32_to_fp16_row(wide.data(), (ggml_fp16_t *) data.data(), values);
            else      memcpy(data.data(), wide.data(), data.size());
            widened++;
        }
        data.resize(GGML_PAD(data.size(), align));
        if (fwrite(data.data(), 1, data.size(), file) != data.size()) {
            fprintf(stderr, "failed to write %s\n", argv[2]);
            return 1;
        }
    }
    fclose(file);
    fprintf(stderr, "%s: %d of %lld tensors widened\n", argv[2], widened, (long long) n);
    return 0;
}
