
extern "C" {
// One warp per output row, four consecutive contraction elements per lane.
// `quant=5` is a dense fp32 matrix, used by the FFN router.
// Routed output is [token][topk][rows]; ids are consumed on-device.
__global__ void k2_project(const unsigned char* w, int quant, const float* x, const int* ids,
                           float* out, int inner, int rows, int topk, int routed) {
    int row = blockIdx.x*4 + threadIdx.y, token = blockIdx.y / topk, slot = blockIdx.y % topk;
    if (row >= rows) return;
    int expert = routed ? ids[token*topk+slot] : 0;
    long long start = ((long long)expert*rows + row)*inner;
    float acc = 0.0f;
    for (int j = 0; j < inner; j += 128) {
        float v[4];
        if (quant == 5) { for (int z=0; z<4; ++z) v[z] = ((const float*)w)[start+j+threadIdx.x*4+z]; }
        else dequant_tile_community(w, quant, start+j, threadIdx.x, v);
        for (int z=0; z<4; ++z) acc = fmaf(v[z], x[(long long)token*inner+j+threadIdx.x*4+z], acc);
    }
    for (int d=16; d>0; d>>=1) acc += __shfl_down_sync(0xffffffff, acc, d);
    if (threadIdx.x == 0) out[((long long)token*topk+slot)*rows+row] = acc;
}
// Batched dense projections reuse the unpacked row across BT tokens. The
// contraction and shuffle order of each row matches k2_project exactly.
}
template<int BT>
__device__ void project_dense_tile(const unsigned char* w, int quant, const float* x,
                                  float* out, int inner, int rows, int tokens) {
    int row = blockIdx.x*4 + threadIdx.y, t0 = blockIdx.y*BT;
    if (row >= rows) return;
    long long start = (long long)row*inner;
    float acc[BT];
    #pragma unroll
    for (int b=0; b<BT; ++b) acc[b]=0.0f;
    for (int j=0; j<inner; j+=128) {
        float v[4];
        if (quant == 5) { for (int z=0; z<4; ++z) v[z]=((const float*)w)[start+j+threadIdx.x*4+z]; }
        else dequant_tile_community(w, quant, start+j, threadIdx.x, v);
        #pragma unroll
        for (int b=0; b<BT; ++b) {
            if (t0+b >= tokens) continue;
            float4 xv=*(const float4*)(x+(long long)(t0+b)*inner+j+threadIdx.x*4);
            acc[b]=fmaf(v[0],xv.x,acc[b]); acc[b]=fmaf(v[1],xv.y,acc[b]);
            acc[b]=fmaf(v[2],xv.z,acc[b]); acc[b]=fmaf(v[3],xv.w,acc[b]);
        }
    }
    #pragma unroll
    for (int b=0; b<BT; ++b) {
        for (int d=16; d>0; d>>=1) acc[b]+=__shfl_down_sync(0xffffffff,acc[b],d);
        if (threadIdx.x==0 && t0+b<tokens) out[(long long)(t0+b)*rows+row]=acc[b];
    }
}
// Four rows per warp share each token's activation loads. Every (row, token)
// still accumulates its lane slice in project_dense_tile's order and reduces
// through the same shuffle-down tree.
template<int BT,int RPW>
__device__ void project_dense_rows(const unsigned char* w, int quant, const float* x,
                                   float* out, int inner, int rows, int tokens) {
    int row0 = (blockIdx.x*blockDim.y + threadIdx.y)*RPW, t0 = blockIdx.y*BT;
    if (row0 >= rows) return;
    float acc[RPW][BT];
    #pragma unroll
    for (int r=0; r<RPW; ++r)
        #pragma unroll
        for (int b=0; b<BT; ++b) acc[r][b]=0.0f;
    for (int j=0; j<inner; j+=128) {
        float v[RPW][4];
        #pragma unroll
        for (int r=0; r<RPW; ++r) {
            long long start = (long long)min(row0+r, rows-1)*inner;
            if (quant == 5) { for (int z=0; z<4; ++z) v[r][z]=((const float*)w)[start+j+threadIdx.x*4+z]; }
            else dequant_tile_community(w, quant, start+j, threadIdx.x, v[r]);
        }
        #pragma unroll
        for (int b=0; b<BT; ++b) {
            if (t0+b >= tokens) continue;
            float4 xv=*(const float4*)(x+(long long)(t0+b)*inner+j+threadIdx.x*4);
            #pragma unroll
            for (int r=0; r<RPW; ++r) {
                acc[r][b]=fmaf(v[r][0],xv.x,acc[r][b]); acc[r][b]=fmaf(v[r][1],xv.y,acc[r][b]);
                acc[r][b]=fmaf(v[r][2],xv.z,acc[r][b]); acc[r][b]=fmaf(v[r][3],xv.w,acc[r][b]);
            }
        }
    }
    #pragma unroll
    for (int r=0; r<RPW; ++r)
        #pragma unroll
        for (int b=0; b<BT; ++b) {
            for (int d=16; d>0; d>>=1) acc[r][b]+=__shfl_down_sync(0xffffffff,acc[r][b],d);
            if (threadIdx.x==0 && t0+b<tokens && row0+r<rows) out[(long long)(t0+b)*rows+row0+r]=acc[r][b];
        }
}
extern "C" {
__global__ void k2_project_b4(const unsigned char* w, int quant, const float* x,
                             float* out, int inner, int rows, int tokens) {
    project_dense_tile<4>(w,quant,x,out,inner,rows,tokens);
}
__global__ void k2_project_b8(const unsigned char* w, int quant, const float* x,
                             float* out, int inner, int rows, int tokens) {
    project_dense_rows<8,4>(w,quant,x,out,inner,rows,tokens);
}
// One thread per expert gathers flat (token, slot) ids in their original
// order. Prefix offsets pack padded runs; unused runs carry expert=-1.
// This follows moe_align_block_size's device-side counting and padding.
__global__ void k2_dispatch(const int* ids, int* sorted, int* owners,
                            int tokens, int topk, int experts, int capacity, int tile) {
    __shared__ int counts[128], starts[128];
    int e=threadIdx.x, pairs=tokens*topk;
    for(int b=threadIdx.x;b<capacity;b+=blockDim.x) owners[b]=-1;
    int count=0;
    if(e<experts) for(int f=0;f<pairs;++f) count += ids[f]==e;
    counts[e]=count;
    __syncthreads();
    if(e==0) {
        int cursor=0;
        for(int j=0;j<experts;++j) { starts[j]=cursor; cursor+=(counts[j]+tile-1)/tile*tile; }
    }
    __syncthreads();
    if(e>=experts) return;
    int cursor=starts[e];
    for(int f=0;f<pairs;++f) if(ids[f]==e) sorted[cursor++]=f;
    int end=starts[e]+(counts[e]+tile-1)/tile*tile;
    for(int f=cursor;f<end;++f) sorted[f]=pairs;
    for(int f=starts[e];f<end;f+=tile) owners[f/tile]=e;
}
__global__ void k2_project_grouped(const unsigned char* w, int quant, const float* x,
                                  const int* sorted, const int* owners, float* out,
                                  int inner, int rows, int tokens, int topk) {
    int e=owners[blockIdx.y], row=blockIdx.x*4+threadIdx.y;
    if(e<0 || row>=rows) return;
    int flats[8]; float acc[8];
    #pragma unroll
    for(int b=0;b<8;++b) { flats[b]=sorted[blockIdx.y*8+b]; acc[b]=0.0f; }
    long long start=((long long)e*rows+row)*inner;
    for(int j=0;j<inner;j+=128) {
        float v[4]; dequant_tile_community(w,quant,start+j,threadIdx.x,v);
        #pragma unroll
        for(int b=0;b<8;++b) {
            if(flats[b]>=tokens*topk) continue;
            float4 xv=*(const float4*)(x+(long long)(flats[b]/topk)*inner+j+threadIdx.x*4);
            acc[b]=fmaf(v[0],xv.x,acc[b]); acc[b]=fmaf(v[1],xv.y,acc[b]);
            acc[b]=fmaf(v[2],xv.z,acc[b]); acc[b]=fmaf(v[3],xv.w,acc[b]);
        }
    }
    #pragma unroll
    for(int b=0;b<8;++b) {
        for(int d=16;d>0;d>>=1) acc[b]+=__shfl_down_sync(0xffffffff,acc[b],d);
        if(threadIdx.x==0 && flats[b]<tokens*topk) out[(long long)flats[b]*rows+row]=acc[b];
    }
}
}
