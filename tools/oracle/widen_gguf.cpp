// Copies a GGUF with every tensor widened to F32, exactly.
//
// llama.cpp rounds what a matrix is multiplied with as the matrix is stored:
// to eight bits for a Q8_0 one, on its CPU and on its CUDA backend alike,
// and to binary16 for an F16 one. That is 1e-5 of cosine a block of a vision
// tower, and hides whatever else its execution and a reference's differ by.
// With F32 matrices of the same values it rounds nothing.
//
// For small files: the whole is held in memory.
//
// Build:   make widen_gguf
// Usage:   widen_gguf <in.gguf> <out.gguf>

#include "ggml.h"
#include "gguf.h"

#include <cstdio>
#include <vector>

int main(int argc, char ** argv) {
    if (argc != 3) {
        fprintf(stderr, "usage: %s <in.gguf> <out.gguf>\n", argv[0]);
        return 1;
    }
    ggml_context * from = nullptr;
    gguf_context * in = gguf_init_from_file(argv[1], { /*.no_alloc =*/ false, /*.ctx =*/ &from });
    if (!in) { fprintf(stderr, "failed to read %s\n", argv[1]); return 1; }
    const int64_t n = gguf_get_n_tensors(in);
    size_t bytes = 0;
    for (ggml_tensor * t = ggml_get_first_tensor(from); t; t = ggml_get_next_tensor(from, t)) {
        bytes += (size_t) ggml_nelements(t) * sizeof(float) + ggml_tensor_overhead() + GGML_MEM_ALIGN;
    }
    ggml_context * wide = ggml_init({ bytes, nullptr, false });
    gguf_context * out = gguf_init_empty();
    gguf_set_kv(out, in);
    int widened = 0;
    for (int64_t i = 0; i < n; i++) {
        ggml_tensor * t = ggml_get_tensor(from, gguf_get_tensor_name(in, i));
        if (t->type != GGML_TYPE_F32) {
            ggml_tensor * f = ggml_new_tensor(wide, GGML_TYPE_F32, GGML_MAX_DIMS, t->ne);
            ggml_set_name(f, t->name);
            ggml_get_type_traits(t->type)->to_float(t->data, (float *) f->data, ggml_nelements(t));
            t = f;
            widened++;
        }
        gguf_add_tensor(out, t);
    }
    if (!gguf_write_to_file(out, argv[2], false)) {
        fprintf(stderr, "failed to write %s\n", argv[2]);
        return 1;
    }
    fprintf(stderr, "%s: %d of %lld tensors widened\n", argv[2], widened, (long long) n);
    return 0;
}
