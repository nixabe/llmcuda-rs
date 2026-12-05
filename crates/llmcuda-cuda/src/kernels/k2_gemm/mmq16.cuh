__device__ __forceinline__ float k2_magic_float(int hi,int lo){return __fadd_rn(__fsub_rn(__int_as_float(hi),3233808384.0f),__int_as_float(lo));}
__device__ __forceinline__ void k2_mma_u8(int* d,unsigned a,unsigned b){asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.u8.s8.s32 {%0,%1},{%2},{%3},{%0,%1};":"+r"(d[0]),"+r"(d[1]):"r"(a),"r"(b));}
__device__ __forceinline__ void k2_mma_s8(int* d,unsigned a,unsigned b){asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1},{%2},{%3},{%0,%1};":"+r"(d[0]),"+r"(d[1]):"r"(a),"r"(b));}
// Sixteen-bit tensor-core projection on int8 m8n8k16. Activations arrive in
// fragment order (k2_quantize's MMA layout); high and low planes take one MMA
// pair each, and their int32 results combine exactly as high*256+low. Weight
// fragments and scales stay in registers across a warp's token subtiles.
// The next 128-value window is loaded into registers while this one is
// computed. Group terms, (t0+t2)+(t1+t3) windows and the ascending window sum
// are the fp32 operations of raw_gemm_q4_nibbles and raw_gemm_reuse.
// Shared memory of one sixteen-bit tile. Q6 double-buffers its activations
// so half of the warps can stage the next window while the other half still
// reads the current one.
template<int Q,int BR> struct K2MmqSmem {
    unsigned sa[4][BR*(Q==3 ? 4 : 8)+(Q==3 ? 4 : 8)];
    float2 sw[4][BR];
    float sd[Q==0 ? BR : 1];
    uint4 sb[Q==0 ? 2 : 1][4][64*4+4];
    float4 sm[Q==0 ? 2 : 1][4][32];
    int flats[64];
};
static_assert(sizeof(K2MmqSmem<0,128>)==58752,"Q6 tile shared bytes");
static_assert(sizeof(K2MmqSmem<3,128>)==31312,"Q4 tile shared bytes");
template<int Q,int BR,bool ROUTED>
__device__ __forceinline__ void k2_mmq16(const unsigned char* __restrict__ w,const uint4* __restrict__ mq,const float2* __restrict__ mm,const int* __restrict__ sorted,const int* __restrict__ owners,float* __restrict__ out,int inner,int rows,int pairs,int topk,int mode,const unsigned char* __restrict__ w1,float* __restrict__ out1,int rows1,int rb1,const unsigned char* __restrict__ w2,float* __restrict__ out2,int rows2,int rb2) {
    constexpr int BT=64,AW=Q==3 ? 4 : 8,WRS=BR/32,TFS=4,REC=(Q==3 ? K2_Q4_REC : K2_Q6_REC)*4;
    constexpr int WT=BR/64>0 ? BR/64 : 1;           // weight tasks per thread (Q4 code chunks: 4*BR)
    // Group pitches are padded so the staging stores spread over all banks.
    extern __shared__ uint4 k2_mmq_smem[];
    K2MmqSmem<Q,BR>& S=*reinterpret_cast<K2MmqSmem<Q,BR>*>(k2_mmq_smem);
    auto& sa=S.sa;auto& sw=S.sw;auto& sd=S.sd;auto& flats=S.flats;
    int tid=threadIdx.x,lane=tid&31,warp=tid>>5,wr=warp&3,wt=warp>>2;
    int expert=ROUTED ? owners[blockIdx.y] : 0;
    if(expert<0)return;
    // A dense launch may cover up to three matrices of the same input, so
    // their tails share waves: row blocks from rb1 and rb2 take the others.
    int bx=blockIdx.x;
    if(!ROUTED){if(bx>=rb2){bx-=rb2;w=w2;out=out2;rows=rows2;}else if(bx>=rb1){bx-=rb1;w=w1;out=out1;rows=rows1;}}
    int rq0=bx*(BR/4),quads=(rows+3)>>2,groups=inner>>5,records=inner>>8;
    if(tid<BT)flats[tid]=ROUTED ? sorted[blockIdx.y*BT+tid] : blockIdx.y*BT+tid;
    __syncthreads();
    if(flats[0]>=pairs)return;
    const unsigned char* wb=w+((long long)expert*quads+rq0)*records*REC;
    const uint4* wq=(const uint4*)wb;
    // Loop-invariant load offsets in uint4 units. Row quads past the matrix
    // and padded token slots read the block's first quad or first token: their
    // outputs are never stored, so every load is unconditional and in bounds.
    constexpr int RW=REC/16;
    int wo[Q==3 ? WT : 1],so=0,bo[4],mo;
    if(Q==3) {
        #pragma unroll
        for(int i=0;i<WT;++i){int task=tid+256*i,quad=task>>4,chunk=task&15;wo[i]=(rq0+quad<quads ? quad : 0)*records*RW+(chunk>>2)*8+(chunk&3);}
        so=(rq0+(tid>>2)<quads ? tid>>2 : 0)*records*RW+32;
    } else {
        wo[0]=(rq0+(tid>>3)<quads ? tid>>3 : 0)*records*RW;
        so=(194+2*((tid>>1)&3))>>2;
    }
    #pragma unroll
    for(int i=0;i<4;++i){int task=tid+256*i,f=flats[task>>4];if(f>=pairs)f=flats[0];bo[i]=((mode==1 ? f/topk : f)*groups+((task>>2)&3))*4+(task&3);}
    {int f=flats[tid>>2];if(f>=pairs)f=flats[0];mo=(mode==1 ? f/topk : f)*groups+(tid&3);}
    // Register staging for one window.
    uint4 pw[Q==3 ? WT : 5];uint4 ps[3];uint4 pb[4];float2 pm;
    auto load=[&](int j) {
        int rec=(j>>8)*RW,gw=(j>>7)&1;
        if(Q==3) {
            #pragma unroll
            for(int i=0;i<WT;++i)pw[i]=wq[wo[i]+rec+gw*4];
            if(tid<BR){ps[0]=wq[so+rec];ps[1]=wq[so+rec+1+gw];ps[2]=wq[so+rec+3+gw];}
        } else {
            // Two threads per row quad and group: low-nibble words 2h and
            // 2h+1, both high-bit words, and the subscales (h=0) or d (h=1).
            const uint4* rp=wq+wo[0]+rec+(gw*4+((tid>>1)&3))*6;int h=tid&1;
            pw[0]=rp[2*h];pw[1]=rp[2*h+1];pw[2]=rp[4];pw[3]=rp[5];
            pw[4]=h ? wq[wo[0]+rec+48] : wq[wo[0]+rec+so+2*gw];
        }
        #pragma unroll
        for(int i=0;i<4;++i)pb[i]=mq[bo[i]+(j>>3)];
        pm=mm[mo+(j>>5)];
    };
    auto store=[&](int j,int nb) {
        if(Q==3) {
            #pragma unroll
            for(int i=0;i<WT;++i) {
                int task=tid+256*i,quad=task>>4,chunk=task&15;
                if(quad<BR/4) {
                    #pragma unroll
                    for(int rr=0;rr<4;++rr)sa[chunk&3][(quad*4+rr)*AW+(chunk>>2)]=k2_part(pw[i],rr);
                }
            }
            if(tid<BR) {
                int quad=tid>>2,gl=tid&3,sh=8*gl;
                #pragma unroll
                for(int rr=0;rr<4;++rr) {
                    unsigned d=k2_part(ps[0],rr);
                    sw[gl][quad*4+rr]=make_float2(k2_half_bits((unsigned short)d)*(float)((k2_part(ps[1],rr)>>sh)&255),k2_half_bits((unsigned short)(d>>16))*(float)((k2_part(ps[2],rr)>>sh)&255));
                }
            }
        } else {
            // Code k (low word k&3, high word k>>2) lands at word (k&3)*2+(k>>2):
            // this thread's k&3 in {2h,2h+1} fill words 4h..4h+3.
            int quad=tid>>3,gl=(tid>>1)&3,h=tid&1,off=194+2*(((j>>7)&1)*4+gl);
            #pragma unroll
            for(int rr=0;rr<4;++rr) {
                unsigned c[4];
                #pragma unroll
                for(int q=0;q<4;++q) {
                    int kk=q>>1,kh=q&1;
                    unsigned v=((k2_part(pw[kk],rr)>>(4*kh))&0x0f0f0f0f)|(((k2_part(pw[2+kh],rr)>>(2*(2*h+kk)))&0x03030303)<<4);
                    c[q]=((v|0x80808080)-0x20202020)^0x80808080;
                }
                *(uint4*)&sa[gl][(quad*4+rr)*AW+4*h]=make_uint4(c[0],c[1],c[2],c[3]);
                unsigned sv=k2_part(pw[4],rr);int sh=8*(off&3);
                if(!h)sw[gl][quad*4+rr]=make_float2((float)(signed char)(sv>>sh),(float)(signed char)(sv>>(sh+8)));
                else if(gl==0)sd[quad*4+rr]=k2_half_bits((unsigned short)sv);
            }
        }
        #pragma unroll
        for(int i=0;i<4;++i){int task=tid+256*i;S.sb[nb][(task>>2)&3][(task>>4)*4+(task&3)]=pb[i];}
        {int t=tid>>2,g=tid&3;float* m=(float*)&S.sm[nb][g][t>>1];m[t&1]=pm.x;m[2+(t&1)]=pm.y;}
    };
    float acc[WRS][TFS][2];
    #pragma unroll
    for(int a=0;a<WRS;++a)
        #pragma unroll
        for(int b=0;b<TFS;++b)acc[a][b][0]=acc[a][b][1]=0;
    unsigned a0[WRS][4],a1[WRS][4];float sc0[WRS][4],sc1[WRS][4],dl[WRS];
    // One window's weight fragments and scales into registers.
    auto weights=[&]() {
        #pragma unroll
        for(int rs=0;rs<WRS;++rs) {
            int row=wr*(BR/4)+rs*8+(lane>>2);
            if(Q==0)dl[rs]=sd[row];
            #pragma unroll
            for(int g=0;g<4;++g) {
                if(Q==3){unsigned word=sa[g][row*AW+(lane&3)];a0[rs][g]=word&0x0f0f0f0f;a1[rs][g]=(word>>4)&0x0f0f0f0f;}
                else{uint2 pr=*(const uint2*)&sa[g][row*AW+(lane&3)*2];a0[rs][g]=pr.x;a1[rs][g]=pr.y;}
                float2 s2=sw[g][row];sc0[rs][g]=s2.x;sc1[rs][g]=s2.y;
            }
        }
    };
    auto products=[&](int cb) {
        #pragma unroll
        for(int ts=0;ts<TFS;++ts) {
            int tb=wt*32+ts*8;
            if(flats[tb]>=pairs)continue;
            uint4 b[4];float4 m[4];
            #pragma unroll
            for(int g=0;g<4;++g){b[g]=S.sb[cb][g][(tb+(lane>>2))*4+(lane&3)];m[g]=S.sm[cb][g][(tb>>1)+(lane&3)];}
            #pragma unroll
            for(int rs=0;rs<WRS;++rs) {
                float p[2][2];
                #pragma unroll
                for(int g=0;g<4;++g) {
                    float t0,t1;
                    if(Q==3) {
                        int hi[2]={0,0},lo[2]={0,0};
                        k2_mma_u8(hi,a0[rs][g],b[g].x);k2_mma_u8(hi,a1[rs][g],b[g].y);
                        k2_mma_u8(lo,a0[rs][g],b[g].z);k2_mma_u8(lo,a1[rs][g],b[g].w);
                        t0=raw_full_term(sc0[rs][g],hi[0]*256+lo[0],sc1[rs][g],m[g].z,m[g].x);
                        t1=raw_full_term(sc0[rs][g],hi[1]*256+lo[1],sc1[rs][g],m[g].w,m[g].y);
                    } else {
                        // The second sub-block converts on the FP32 pipe and the
                        // first through I2F, splitting Q6's two conversions per
                        // term between the two pipes.
                        int h0[2]={0,0},l0[2]={0,0};
                        int h1[2]={K2_MAGIC_HI,K2_MAGIC_HI},l1[2]={K2_MAGIC_LO,K2_MAGIC_LO};
                        k2_mma_s8(h0,a0[rs][g],b[g].x);k2_mma_s8(h1,a1[rs][g],b[g].y);
                        k2_mma_s8(l0,a0[rs][g],b[g].z);k2_mma_s8(l1,a1[rs][g],b[g].w);
                        float f00=(float)(h0[0]*256+l0[0]),f01=(float)(h0[1]*256+l0[1]);
                        float f10=k2_magic_float(h1[0],l1[0]),f11=k2_magic_float(h1[1],l1[1]);
                        t0=__fmul_rn(__fmul_rn(dl[rs],m[g].x),__fmaf_rn(f10,sc1[rs][g],__fmul_rn(f00,sc0[rs][g])));
                        t1=__fmul_rn(__fmul_rn(dl[rs],m[g].y),__fmaf_rn(f11,sc1[rs][g],__fmul_rn(f01,sc0[rs][g])));
                    }
                    if(g<2){p[g][0]=t0;p[g][1]=t1;}else{p[g&1][0]+=t0;p[g&1][1]+=t1;}
                }
                acc[rs][ts][0]+=p[0][0]+p[1][0];acc[rs][ts][1]+=p[0][1]+p[1][1];
            }
        }
    };
    load(0);
    if(Q==0) {
        // Token warp 0 stages the next window before its products and token
        // warp 1 after them, so each scheduler pairs a warp unpacking Q6 codes
        // with one multiplying. Weights reach registers before the first
        // barrier, and activations alternate between two buffers.
        store(0,0);
        __syncthreads();
        if(128<inner)load(128);
        for(int j=0,cb=0;j<inner;j+=128,cb^=1) {
            weights();
            __syncthreads();
            if(wt==0 && j+128<inner){store(j+128,cb^1);if(j+256<inner)load(j+256);}
            products(cb);
            if(wt==1 && j+128<inner){store(j+128,cb^1);if(j+256<inner)load(j+256);}
            __syncthreads();
        }
    } else {
        for(int j=0;j<inner;j+=128) {
            store(j,0);
            __syncthreads();
            if(j+128<inner)load(j+128);
            weights();
            products(0);
            __syncthreads();
        }
    }
    #pragma unroll
    for(int rs=0;rs<WRS;++rs) {
        int row=rq0*4+wr*(BR/4)+rs*8+(lane>>2);
        #pragma unroll
        for(int ts=0;ts<TFS;++ts)
            #pragma unroll
            for(int z=0;z<2;++z){int f=flats[wt*32+ts*8+(lane&3)*2+z];if(row<rows && f<pairs)out[(long long)f*rows+row]=acc[rs][ts][z];}
    }
}
extern "C" {
#define GEMV_ENTRY(NAME,Q,NT,ROUTED) __global__ void NAME(const unsigned char* __restrict__ w,const signed char* __restrict__ x,const signed char* __restrict__ xl,const float* __restrict__ sx,const float* __restrict__ sl,const float* __restrict__ sums,const int* __restrict__ ids,float* __restrict__ out,int inner,int rows,int pairs,int topk,int mode,const unsigned* __restrict__ nib) {if(!ROUTED && inner==2560)raw_gemv<Q,NT,ROUTED,2560>(w,x,xl,sx,sl,sums,ids,out,inner,rows,pairs,topk,mode);else raw_gemv<Q,NT,ROUTED>(w,x,xl,sx,sl,sums,ids,out,inner,rows,pairs,topk,mode);}
#define GEMM_ENTRY(NAME,Q,BT,MF,IR,INNER) __global__ __launch_bounds__(256,2) void NAME(const unsigned char* __restrict__ w,const signed char* __restrict__ x,const signed char* __restrict__ xl,const float* __restrict__ sx,const float* __restrict__ sl,const float* __restrict__ sums,const int* __restrict__ sorted,const int* __restrict__ owners,float* __restrict__ out,int inner,int rows,int pairs,int topk,int mode,const unsigned* __restrict__ nib) {if(Q==3 && K2_ACTIVATION_BITS>=12)raw_gemm_q4_nibbles<BT,MF,IR,INNER>(w,x,xl,sx,sl,sums,sorted,owners,out,inner,rows,pairs,topk,mode,nib);else if(Q==0 && K2_ACTIVATION_BITS>=12)raw_gemm_reuse<Q,BT,MF,IR>(w,x,xl,sx,sl,sums,sorted,owners,out,inner,rows,pairs,topk,mode);else raw_gemm_fallback<Q,BT,MF,IR>(w,x,xl,sx,sl,sums,sorted,owners,out,inner,rows,pairs,topk,mode);}
#define GEMM_REG_ENTRY(NAME,INNER) __global__ __launch_bounds__(256,(K2_ACTIVATION_BITS>=12 ? 3 : 2)) void NAME(const unsigned char* w,const signed char* x,const signed char* xl,const float* sx,const float* sl,const float* sums,const int* sorted,const int* owners,float* out,int inner,int rows,int pairs,int topk,int mode,const unsigned* nib) {if(K2_ACTIVATION_BITS>=12)raw_gemm_q4_registers<INNER>(w,x,xl,sx,sl,sums,sorted,owners,out,inner,rows,pairs,topk,mode,nib);else raw_gemm_fallback<3,64,1,4>(w,x,xl,sx,sl,sums,sorted,owners,out,inner,rows,pairs,topk,mode);}
#define GEMV16_ENTRY(NAME,Q,NT,ROUTED) __global__ void NAME(const unsigned char* __restrict__ w,const signed char* __restrict__ x,const signed char* __restrict__ xl,const float* __restrict__ sx,const float* __restrict__ sums,const int* __restrict__ ids,float* __restrict__ out,int inner,int rows,int pairs,int topk,int mode,int rq) {k2_gemv_quads<Q,NT,ROUTED>(w,x,xl,sx,sums,ids,out,inner,rows,pairs,topk,mode,rq);}
GEMV16_ENTRY(k2_gemv16_q4,3,1,true)
GEMV16_ENTRY(k2_gemv16_q6,0,1,true)
GEMV16_ENTRY(k2_gemv16_dense_q4,3,K2_DENSE_TOKENS,false)
GEMV16_ENTRY(k2_gemv16_dense_q6,0,K2_DENSE_TOKENS,false)
GEMV_ENTRY(k2_gemv_q4,3,1,true)
GEMV_ENTRY(k2_gemv_dense_q4,3,K2_DENSE_TOKENS,false)
GEMV_ENTRY(k2_gemv_q6,0,1,true)
GEMV_ENTRY(k2_gemv_dense_q6,0,K2_DENSE_TOKENS,false)
#define MMQ16_ENTRY(NAME,Q,BR,ROUTED) __global__ __launch_bounds__(256,1) void NAME(const unsigned char* __restrict__ w,const uint4* __restrict__ mq,const float2* __restrict__ mm,const int* __restrict__ sorted,const int* __restrict__ owners,float* __restrict__ out,int inner,int rows,int pairs,int topk,int mode,const unsigned char* __restrict__ w1,float* __restrict__ out1,int rows1,int rb1,const unsigned char* __restrict__ w2,float* __restrict__ out2,int rows2,int rb2) {k2_mmq16<Q,BR,ROUTED>(w,mq,mm,sorted,owners,out,inner,rows,pairs,topk,mode,w1,out1,rows1,rb1,w2,out2,rows2,rb2);}
MMQ16_ENTRY(k2_mmq16_q4,3,128,true)
MMQ16_ENTRY(k2_mmq16_dense_q4,3,128,false)
MMQ16_ENTRY(k2_mmq16_q6,0,128,true)
MMQ16_ENTRY(k2_mmq16_dense_q6,0,128,false)
GEMM_REG_ENTRY(k2_gemm_q4,0)
GEMM_ENTRY(k2_gemm_dense_q4,3,64,1,4,0)
GEMM_ENTRY(k2_gemm_q6,0,K2_ROUTED_TILE,1,4,0)
GEMM_ENTRY(k2_gemm_dense_q6,0,64,1,4,0)
GEMM_REG_ENTRY(k2_gemm_hidden_q4,2560)
GEMM_ENTRY(k2_gemm_hidden_dense_q4,3,64,1,4,2560)
}
