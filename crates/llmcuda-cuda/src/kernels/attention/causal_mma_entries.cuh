extern "C" {
__global__ void attn_flash_causal_mma(const float* q,const unsigned short* k,const unsigned short* v,float* out,int q_heads,int kv_heads,int head_dim,const int* key_offset,float scale,int n_query ATTN_QMASK_PARAMS){attn_flash_causal_mma_body<false,8,32>(q,k,v,out,q_heads,kv_heads,head_dim,key_offset,scale,n_query ATTN_QMASK_ARGS);}
// Four query heads a KV head (Qwen3.5-9B and Clef, 16 over 4) at head_dim
// 256: the same body in a four-warp block, each thread staging two key
// requests and two value columns a tile.
__global__ void attn_flash_causal_mma_h4(const float* q,const unsigned short* k,const unsigned short* v,float* out,int q_heads,int kv_heads,int head_dim,const int* key_offset,float scale,int n_query ATTN_QMASK_PARAMS){attn_flash_causal_mma_body<false,4,32>(q,k,v,out,q_heads,kv_heads,head_dim,key_offset,scale,n_query ATTN_QMASK_ARGS);}
__global__ void attn_flash_causal_mma_k2(const float* q,const unsigned short* k,const unsigned short* v,float* out,int q_heads,int kv_heads,int head_dim,const int* key_offset,float scale,int n_query ATTN_QMASK_PARAMS){attn_flash_causal_mma_body<true,4,16>(q,k,v,out,q_heads,kv_heads,head_dim,key_offset,scale,n_query ATTN_QMASK_ARGS);}
// K2 prefill: two 16-query tiles of one KV head's four query heads share each
// staged run of 32 keys, so a barrier pair covers four key octets instead of
// one and each K/V element is staged once per 32 queries. A warp still walks
// its keys in 8-key steps with attn_flash_causal_mma_body<true>'s operations
// and stops at its own tile's visible keys, so its output is unchanged.
#define K2S_QT 16
#define K2S_SK 32
#define K2S_KSTRIDE 68
#define K2S_VSTRIDE 20
__global__ void __launch_bounds__(256,1) attn_flash_causal_mma_k2s(const float* __restrict__ q,const unsigned short* __restrict__ k,const unsigned short* __restrict__ v,float* __restrict__ out,int q_heads,int kv_heads,int head_dim,const int* __restrict__ key_offset,float scale,int n_query){
    extern __shared__ float smem_f[];
    unsigned* k_sh=(unsigned*)smem_f;
    unsigned* v_sh=k_sh+K2S_SK*K2S_KSTRIDE;
    int tid=threadIdx.x,lane=tid&31,warp=tid>>5,g=lane>>2,tg=lane&3;
    // Blocks are handed out longest causal run first: the last query block of
    // every KV head, then the next-to-last, so the deep blocks do not land in
    // the final wave. The grid keeps its (query block, KV head) shape.
    int id=blockIdx.x+gridDim.x*blockIdx.y;
    int kvh=id%gridDim.y,h=kvh*4+(warp&3);
    long long qb=(long long)(gridDim.x-1-id/gridDim.y)*(2*K2S_QT),qi0=qb+(warp>>2)*K2S_QT;
    long long off=*key_offset;
    unsigned qa0[16],qa1[16],qal0[16],qal1[16];
    {
        long long r0=qi0+g,r1=qi0+g+8;
        const float* qp0=(r0<(long long)n_query) ? q+(r0*(long long)q_heads+h)*128LL : 0;
        const float* qp1=(r1<(long long)n_query) ? q+(r1*(long long)q_heads+h)*128LL : 0;
        #pragma unroll
        for(int s=0;s<16;++s) {
            int c=4*s+tg;
            qa0[s]=0u;qa1[s]=0u;
            if(qp0)qa0[s]=pack_h2(qp0[2*c],qp0[2*c+1]);
            if(qp1)qa1[s]=pack_h2(qp1[2*c],qp1[2*c+1]);
            qal0[s]=qp0 ? pack_h2(qp0[2*c]-h2f((unsigned short)qa0[s]),qp0[2*c+1]-h2f((unsigned short)(qa0[s]>>16))) : 0;
            qal1[s]=qp1 ? pack_h2(qp1[2*c]-h2f((unsigned short)qa1[s]),qp1[2*c+1]-h2f((unsigned short)(qa1[s]>>16))) : 0;
        }
    }
    float o[16][4];
    #pragma unroll
    for(int t=0;t<16;++t){o[t][0]=0.0f;o[t][1]=0.0f;o[t][2]=0.0f;o[t][3]=0.0f;}
    float maximum0=neg_inf(),maximum1=neg_inf(),normalizer0=0.0f,normalizer1=0.0f;
    long long qt_live=(long long)n_query-qi0;if(qt_live>K2S_QT)qt_live=K2S_QT;
    long long n_tile=qt_live>0 ? off+qi0+qt_live : 0;
    long long b_live=(long long)n_query-qb;if(b_live>2*K2S_QT)b_live=2*K2S_QT;
    long long n_block=off+qb+b_live;
    // Staging: two 16-byte K chunks and eight packed V key pairs per thread.
    int vdim=tid&127,vslice=tid>>7;
    const unsigned short* vd=v+(long long)kvh*128+vdim;
    long long vrow=(long long)kv_heads*128;
#if KV_KQ8
    // q8_0 K: the same eight dimensions as one uint4 of binary16, as eight
    // codes and their block's scale, held raw across the multiply like kreg
    // and converted at the shared store.
    long long krow8=kvq8_row_bytes(kv_heads*128);
    uint2 kq8[2];unsigned short kd8[2];
#else
    uint4 kreg[2];
#endif
#if KV_VQ8
    // q8_0 V: vreg packs the two keys' codes in bytes 0 and 1; vds their scales.
    long long vrow8=kvq8_row_bytes(kv_heads*128);
    const unsigned char* vc8=(const unsigned char*)v+(long long)kvh*128+vdim;
    const unsigned char* vs8=(const unsigned char*)v+vrow+2LL*(kvh*4+(vdim>>5));
    unsigned vds[8];
#endif
    unsigned vreg[8];
    auto prefetch=[&](long long j) {
        #pragma unroll
        for(int i=0;i<2;++i) {
            int t=tid+256*i,r=t>>4;long long key=j+r;
#if KV_KQ8
            kq8[i]=make_uint2(0u,0u);kd8[i]=0;
            if(key<n_block){const unsigned char* row=(const unsigned char*)k+key*krow8;kq8[i]=((const uint2*)(row+kvh*128))[t&15];kd8[i]=((const unsigned short*)(row+kv_heads*128))[kvh*4+((t&15)>>2)];}
#else
            kreg[i]=make_uint4(0u,0u,0u,0u);
            if(key<n_block)kreg[i]=((const uint4*)(k+(key*(long long)kv_heads+kvh)*128LL))[t&15];
#endif
        }
        #pragma unroll
        for(int u=0;u<8;++u) {
            long long k0=j+2*(vslice*8+u);
#if KV_VQ8
            unsigned lo=k0<n_block ? vc8[k0*vrow8] : 0u,hi=k0+1<n_block ? vc8[(k0+1)*vrow8] : 0u;
            unsigned dlo=k0<n_block ? *(const unsigned short*)(vs8+k0*vrow8) : 0u,dhi=k0+1<n_block ? *(const unsigned short*)(vs8+(k0+1)*vrow8) : 0u;
            vreg[u]=lo|(hi<<8);vds[u]=dlo|(dhi<<16);
#else
            unsigned lo=k0<n_block ? vd[k0*vrow] : 0u,hi=k0+1<n_block ? vd[(k0+1)*vrow] : 0u;
            vreg[u]=lo|(hi<<16);
#endif
        }
    };
    prefetch(0);
    float scale2=scale*ATTN_LOG2E;
    for(long long j0=0;j0<n_block;j0+=K2S_SK) {
        __syncthreads();
        #pragma unroll
#if KV_KQ8
        for(int i=0;i<2;++i){int t=tid+256*i;uint4 h;kvq8_dequant4(kq8[i].x,kd8[i],&h.x,&h.y);kvq8_dequant4(kq8[i].y,kd8[i],&h.z,&h.w);*(uint4*)(k_sh+(t>>4)*K2S_KSTRIDE+4*(t&15))=h;}
#else
        for(int i=0;i<2;++i){int t=tid+256*i;*(uint4*)(k_sh+(t>>4)*K2S_KSTRIDE+4*(t&15))=kreg[i];}
#endif
        #pragma unroll
#if KV_VQ8
        for(int u=0;u<8;++u)v_sh[vdim*K2S_VSTRIDE+vslice*8+u]=kvq8_dequant2(vreg[u],(unsigned short)vds[u],(unsigned short)(vds[u]>>16));
#else
        for(int u=0;u<8;++u)v_sh[vdim*K2S_VSTRIDE+vslice*8+u]=vreg[u];
#endif
        __syncthreads();
        if(j0+K2S_SK<n_block)prefetch(j0+K2S_SK);
        #pragma unroll
        for(int st=0;st<K2S_SK/8;++st) {
            long long j=j0+8*st;
            if(j>=n_tile)break;
            float s0=0.0f,s1=0.0f,s2=0.0f,s3=0.0f;
            #pragma unroll
            for(int s=0;s<16;++s) {
                unsigned b0=k_sh[(st*8+g)*K2S_KSTRIDE+4*s+tg];
                mma_m16n8k8(s0,s1,s2,s3,qa0[s],qa1[s],b0);
                mma_m16n8k8(s0,s1,s2,s3,qal0[s],qal1[s],b0);
            }
            s0=__fmul_rn(s0,scale2);s1=__fmul_rn(s1,scale2);
            s2=__fmul_rn(s2,scale2);s3=__fmul_rn(s3,scale2);
            long long key=j+2*tg,limit=off+qi0+g;
            float cg=mma_softmax_pair(s0,s1,key<=limit && key<n_tile,key+1<=limit && key+1<n_tile,maximum0,normalizer0);
            float cg8=mma_softmax_pair(s2,s3,key<=limit+8 && key<n_tile,key+1<=limit+8 && key+1<n_tile,maximum1,normalizer1);
            unsigned a0=pack_h2(s0,s1),a1=pack_h2(s2,s3);
            unsigned al0=pack_h2(s0-h2f((unsigned short)a0),s1-h2f((unsigned short)(a0>>16)));
            unsigned al1=pack_h2(s2-h2f((unsigned short)a1),s3-h2f((unsigned short)(a1>>16)));
            #pragma unroll
            for(int t=0;t<16;++t){o[t][0]*=cg;o[t][1]*=cg;o[t][2]*=cg8;o[t][3]*=cg8;}
            #pragma unroll
            for(int t=0;t<16;++t) {
                unsigned b0=v_sh[(8*t+g)*K2S_VSTRIDE+4*st+tg];
                mma_m16n8k8(o[t][0],o[t][1],o[t][2],o[t][3],a0,a1,b0);
                mma_m16n8k8(o[t][0],o[t][1],o[t][2],o[t][3],al0,al1,b0);
            }
        }
    }
    #pragma unroll
    for(int t=0;t<16;++t) {
        int d=8*t+2*tg;long long r0=qi0+g,r1=qi0+g+8;
        if(r0<(long long)n_query){float inv=1.0f/normalizer0;float* op=out+(r0*(long long)q_heads+h)*128LL;op[d]=o[t][0]*inv;op[d+1]=o[t][1]*inv;}
        if(r1<(long long)n_query){float inv=1.0f/normalizer1;float* op=out+(r1*(long long)q_heads+h)*128LL;op[d]=o[t][2]*inv;op[d+1]=o[t][3]*inv;}
    }
}

