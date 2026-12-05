template<int Q,int IR=4>
__device__ __forceinline__ const unsigned char* weight_row(const unsigned char* __restrict__ w,int e,int r,int inner,int rows){return w+((long long)e*((rows+IR-1)/IR)+r/IR)*IR*(inner/256)*(Q==3 ? K2_Q4_REC : K2_Q6_REC)+(r%IR)*4;}
// Native records interleave aligned words across rows. Load d/dmin as one
// word and Q6 d as one halfword without changing the float conversion.
__device__ __forceinline__ float k2_half_bits(unsigned short bits){float f;asm("cvt.f32.f16 %0,%1;":"=f"(f):"h"(bits));return f;}
template<int Q,int IR=4>
__device__ __forceinline__ unsigned raw_pack4(const unsigned char* __restrict__ w,unsigned i,float* __restrict__ scale,float* __restrict__ minimum) {
    int r=i&255,g=r>>5,z=(r&31)>>2;const unsigned char* b=w+(i>>8)*(Q==3 ? K2_Q4_REC : K2_Q6_REC)*IR;
    if(Q==3){unsigned dm=*(const unsigned*)(b+128*IR);*scale=k2_half_bits((unsigned short)dm)*(float)b[((132+g)>>2)*(4*IR)+((132+g)&3)];*minimum=k2_half_bits((unsigned short)(dm>>16))*(float)b[((140+g)>>2)*(4*IR)+((140+g)&3)];unsigned code=*(const unsigned*)(b+((z%4)*32+g*4)*IR);return (z<4 ? code : code>>4)&0x0f0f0f0f;}
    *scale=k2_half_bits(*(const unsigned short*)(b+192*IR))*(float)((const signed char*)b)[((194+r/16)>>2)*(4*IR)+((194+r/16)&3)];*minimum=0;
    const unsigned char* group=b+g*24*IR;
    unsigned low=*(const unsigned*)(group+(z&3)*4*IR),high=*(const unsigned*)(group+(16+(z>>2)*4)*IR);
    unsigned code=((low>>(4*(z>>2)))&0x0f0f0f0f)|(((high>>(2*(z&3)))&0x03030303)<<4);
    return ((code|0x80808080)-0x20202020)^0x80808080;
}
template<int Q>
__device__ __forceinline__ float raw_term(float scale,int dot,int dotl,float minimum,float sum,float xs,float xsl) {
    float coefficient,result;
    if(K2_ACTIVATION_BITS==8) {
        int corrected=dot+(int)xsl*dotl;
        coefficient=__fmul_rn(scale,xs);result=__fmul_rn(coefficient,(float)corrected);
        return Q==0 ? result : __fmaf_rn(-minimum,sum,result);
    }
    asm("mul.rn.f32 %0,%1,%2;":"=f"(coefficient):"f"(scale),"f"(xs));
    asm("mul.rn.f32 %0,%1,%2;":"=f"(result):"f"(coefficient),"f"((float)(dot*(K2_ACTIVATION_BITS==12 ? 16 : 256)+dotl)));
    if(Q==3)asm("fma.rn.f32 %0,%1,%2,%3;":"=f"(result):"f"(-minimum),"f"(sum),"f"(result));return result;
}
__device__ __forceinline__ int raw_dp4a(unsigned a,unsigned b,int c) {int v;asm("dp4a.s32.s32 %0,%1,%2,%3;":"=r"(v):"r"(a),"r"(b),"r"(c));return v;}
__device__ __forceinline__ int raw_dp4a_us(unsigned a,unsigned b,int c) {int v;asm("dp4a.u32.s32 %0,%1,%2,%3;":"=r"(v):"r"(a),"r"(b),"r"(c));return v;}
__device__ __forceinline__ void raw_imma(int* d,unsigned a,unsigned b) {
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1},{%2},{%3},{%0,%1};":"+r"(d[0]),"+r"(d[1]):"r"(a),"r"(b));
}
__device__ __forceinline__ unsigned raw_nibbles(unsigned a,unsigned b) {
    // Pair even and odd bytes, then select their low nibbles. The masks
    // also preserve signed low activation digits in the twelve-bit path.
    unsigned even=__byte_perm(a,b,0x6420),odd=__byte_perm(a,b,0x7531);
    return (even&0x0f0f0f0f)|((odd<<4)&0xf0f0f0f0);
}
__device__ __forceinline__ void raw_imma4(int* d,unsigned a,unsigned b) {
    asm volatile("mma.sync.aligned.m8n8k32.row.col.s32.s4.u4.s32 {%0,%1},{%2},{%3},{%0,%1};":"+r"(d[0]),"+r"(d[1]):"r"(a),"r"(b));
}

template<int Q,int IR=4>
__device__ __forceinline__ int weight_sum(const unsigned char* __restrict__ row,unsigned i){
    if(Q==0){int sum=0;float sc,m;for(int z=0;z<4;++z)sum=raw_dp4a(raw_pack4<Q,IR>(row,i+z*4,&sc,&m),0x01010101,sum);return sum;}
    // Q4: the sum of the 32-value group holding i; only this 8-bit
    // experiment reads it.
    int sum=0;float sc,m;unsigned base=i&~31u;
    for(int z=0;z<8;++z)sum=raw_dp4a(raw_pack4<Q,IR>(row,base+z*4,&sc,&m),0x01010101,sum);return sum;
}
template<int IR> __device__ __forceinline__ float q6_subscale(const unsigned char* __restrict__ row,int i){const unsigned char* b=row+(i/256)*K2_Q6_REC*IR;int off=194+(i%256)/16;return (float)((const signed char*)b)[(off/4)*(4*IR)+(off%4)];}
template<int IR> __device__ __forceinline__ float q6_delta(const unsigned char* __restrict__ row,int i){return k2_half_bits(*(const unsigned short*)(row+(i/256)*K2_Q6_REC*IR+192*IR));}
// Fixed hidden width removes dynamic address and tail arithmetic only.
// Every scale group and the fp32 accumulation tree stay in the same order.
template<int Q,int NT,bool ROUTED,int INNER=0>
__device__ __forceinline__ void raw_gemv(const unsigned char* __restrict__ w,const signed char* __restrict__ x,const signed char* __restrict__ xl,const float* __restrict__ sx,const float* __restrict__ sl,const float* __restrict__ sums,const int* __restrict__ ids,float* __restrict__ out,int inner,int rows,int pairs,int topk,int mode) {
    if(INNER)inner=INNER;
    constexpr int IR=4;
    constexpr int RW=ROUTED ? K2_ROUTED_GEMV_ROWS : 4,LANES=32/RW;
    if(blockIdx.x*4*RW>=rows)return;
    int lane=threadIdx.x&31,within=lane%LANES;
    int r=(blockIdx.x*4+(threadIdx.x>>5))*RW+lane/LANES,f0=blockIdx.y*NT;bool live=r<rows;
    int expert=mode ? ids[f0] : 0,group=32;
    int groups=inner>>5,blocks=inner>>5;float acc[NT]={};
    for(int g0=0;g0<groups;g0+=LANES) {
        int g=g0+within;float value[NT]={};
        if(g<groups && live) {

            float scale=0,minimum=0;int dot[NT]={},dotl[NT]={};const unsigned char* row=weight_row<Q,IR>(w,expert,r,inner,rows);
            if(Q==0){
                int dh0[NT]={},dl0[NT]={},dh1[NT]={},dl1[NT]={};
                #pragma unroll
                for(int z=0;z<8;++z){unsigned weight=raw_pack4<Q,IR>(row,g*32+z*4,&scale,&minimum);
                    #pragma unroll
                    for(int n=0;n<NT;++n)if(f0+n<pairs){int t=mode==1 ? (f0+n)/topk : f0+n;unsigned xh=*(const unsigned*)(x+(long long)t*inner+g*32+z*4),lo=*(const unsigned*)(xl+(long long)t*inner+g*32+z*4);
                        if(z<4){dh0[n]=raw_dp4a(weight,xh,dh0[n]);if(K2_ACTIVATION_BITS!=8)dl0[n]=raw_dp4a(weight,lo,dl0[n]);}
                        else {dh1[n]=raw_dp4a(weight,xh,dh1[n]);if(K2_ACTIVATION_BITS!=8)dl1[n]=raw_dp4a(weight,lo,dl1[n]);}
                    }
                }
                float d=q6_delta<IR>(row,g*32),s0=q6_subscale<IR>(row,g*32),s1=q6_subscale<IR>(row,g*32+16);
                #pragma unroll
                for(int n=0;n<NT;++n)if(f0+n<pairs){int t=mode==1 ? (f0+n)/topk : f0+n,b=t*blocks+g;
                    int v0=K2_ACTIVATION_BITS==8 ? dh0[n]+(int)sl[b]*weight_sum<Q,IR>(row,g*32) : dh0[n]*(K2_ACTIVATION_BITS==12 ? 16 : 256)+dl0[n];
                    int v1=K2_ACTIVATION_BITS==8 ? dh1[n]+(int)sl[b]*weight_sum<Q,IR>(row,g*32+16) : dh1[n]*(K2_ACTIVATION_BITS==12 ? 16 : 256)+dl1[n];
                    value[n]=__fmul_rn(__fmul_rn(d,sx[b]),__fmaf_rn((float)v1,s1,__fmul_rn((float)v0,s0)));
                }
            }else{
            if(ROUTED){
                #pragma unroll
                for(int z=0;z<(Q==3 ? 8 : 4);++z){unsigned weight=raw_pack4<Q,IR>(row,g*group+z*4,&scale,&minimum);
                    #pragma unroll
                    for(int n=0;n<NT;++n)if(f0+n<pairs){int t=mode==1 ? (f0+n)/topk : f0+n;dot[n]=raw_dp4a(weight,*(const unsigned*)(x+(long long)t*inner+g*group+z*4),dot[n]);if(K2_ACTIVATION_BITS!=8)dotl[n]=raw_dp4a(weight,*(const unsigned*)(xl+(long long)t*inner+g*group+z*4),dotl[n]);}
                }
            }else{
            raw_pack4<Q,IR>(row,g*group,&scale,&minimum);
            const unsigned char* block=row+(g/(Q==3 ? 8 : 16))*(Q==3 ? K2_Q4_REC : K2_Q6_REC)*IR;
            #pragma unroll
            for(int z=0;z<4;++z){unsigned packed=*(const unsigned*)(block+((Q==3 ? z*32+(g&7)*4 : (z+((g&1)*4))*32+((g>>1)&7)*4)*IR));
                #pragma unroll
                for(int half=0;half<(Q==3 ? 2 : 1);++half){unsigned weight=Q==3 ? (packed>>(half*4))&0x0f0f0f0f : packed;
                    #pragma unroll
                    for(int n=0;n<NT;++n)if(f0+n<pairs){int t=mode==1 ? (f0+n)/topk : f0+n,idx=t*inner+g*group+z*4+half*16;dot[n]=raw_dp4a(weight,*(const unsigned*)(x+idx),dot[n]);if(K2_ACTIVATION_BITS!=8)dotl[n]=raw_dp4a(weight,*(const unsigned*)(xl+idx),dotl[n]);}
                }
            }
            }
            }
            int b=g;
            #pragma unroll
            for(int n=0;n<NT;++n)if(Q==3 && f0+n<pairs) {
                int t=mode==1 ? (f0+n)/topk : f0+n;
                value[n]=raw_term<Q>(scale,dot[n],K2_ACTIVATION_BITS==8 ? weight_sum<Q,IR>(weight_row<Q,IR>(w,expert,r,inner,rows),g*group) : dotl[n],minimum,sums[t*blocks+b],sx[t*blocks+b],sl[t*blocks+b]);
            }
        }
        #pragma unroll
        for(int n=0;n<NT;++n) {
            #pragma unroll
            for(int d=2;d>0;d>>=1)value[n]+=__shfl_xor_sync(0xffffffff,value[n],d);
            for(int l=0;l<min(LANES,groups-g0);l+=4)acc[n]+=__shfl_sync(0xffffffff,value[n],l+lane/LANES*LANES);
        }
    }
    if(within==0 && live) {
        #pragma unroll
        for(int n=0;n<NT;++n)if(f0+n<pairs)out[(long long)(f0+n)*rows+r]=acc[n];
    }
}
template<int Q,int BT,int MF,int IR>
__device__ void raw_gemm_fallback(const unsigned char* __restrict__ w,const signed char* __restrict__ x,const signed char* __restrict__ xl,const float* __restrict__ sx,const float* __restrict__ sl,const float* __restrict__ xsum,const int* __restrict__ sorted,const int* __restrict__ owners,float* __restrict__ out,int inner,int rows,int pairs,int topk,int mode) {
    constexpr int RN=64,NF=RN/8,NG=Q==3 ? 4 : 8,CS=NG+1;
    constexpr bool S4=Q==3 && K2_ACTIVATION_BITS==12;
    int expert=mode ? owners[blockIdx.y] : 0;if(expert<0)return;
    __shared__ unsigned ws[RN][32],xs[BT][32],xlow[BT][S4 ? 16 : 32],wlow[S4 ? RN : 1][S4 ? 16 : 1];
    __shared__ float scales[RN][CS],mins[Q==3 ? RN : 1][Q==3 ? CS : 1],xscale[BT][4],xscalel[BT][4];
    __shared__ float sums[BT][4];__shared__ int flats[BT];__shared__ float delta[Q==0 ? RN : 1];__shared__ int wsum[RN][CS];
    int tid=threadIdx.x,lane=tid&31,warp=tid>>5,warps=BT/(8*MF),r0=blockIdx.x*RN,blocks=inner/32;
    for(int t=tid;t<BT;t+=blockDim.x)flats[t]=mode ? sorted[blockIdx.y*BT+t] : blockIdx.y*BT+t;
    __syncthreads();float acc[MF][NF][2];
    #pragma unroll
    for(int a=0;a<MF;++a)for(int n=0;n<NF;++n)acc[a][n][0]=acc[a][n][1]=0;
    for(int j=0;j<inner;j+=128) {

        for(int rb=warp*4;rb<RN;rb+=warps*4){int r=rb+lane/8;
            #pragma unroll
            for(int z=0;z<4;++z){int pos=(lane%4)*8+(lane/4%2)*4+z;float sc=0,mn=0;unsigned v=0;const unsigned char* row=weight_row<Q,IR>(w,expert,r0+r,inner,rows);if(r0+r<rows)v=raw_pack4<Q,IR>(row,j+pos*4,&sc,&mn);
                ws[r][pos^((r&7)*4)]=v;
                if(S4 && (pos&1)==0){float s1,m1;unsigned next=0;if(r0+r<rows)next=raw_pack4<Q,IR>(row,j+pos*4+4,&s1,&m1);wlow[r][(pos/2)^(((r>>1)&3)*4)]=raw_nibbles(v,next);}
                if(pos%(Q==3 ? 8 : 4)==0){int g=pos/(Q==3 ? 8 : 4);scales[r][g]=Q==0 && r0+r<rows ? q6_subscale<IR>(row,j+pos*4) : sc;if(Q==0 && pos==0)delta[r]=r0+r<rows ? q6_delta<IR>(row,j) : 0;if(Q==3)mins[r][g]=mn;if(K2_ACTIVATION_BITS==8)wsum[r][g]=r0+r<rows ? weight_sum<Q,IR>(row,j+pos*4) : 0;}
            }
        }
        for(int t=warp;t<BT;t+=warps) {
            int f=flats[t],input=mode==1 ? f/topk : f;
            xs[t][lane^((t&7)*4)]=f<pairs ? *(const unsigned*)(x+(long long)input*inner+j+lane*4) : 0;
            if(S4){if(lane<16){unsigned lo=0,hi=0;if(f<pairs){const unsigned* p=(const unsigned*)(xl+(long long)input*inner+j+lane*8);lo=p[0];hi=p[1];}xlow[t][lane^(((t>>1)&3)*4)]=raw_nibbles(lo,hi);}}
            else xlow[t][lane^((t&7)*4)]=f<pairs ? *(const unsigned*)(xl+(long long)input*inner+j+lane*4) : 0;
            if(lane<4){xscalel[t][lane]=f<pairs ? sl[(long long)input*blocks+j/32+lane] : 0;xscale[t][lane]=f<pairs ? sx[(long long)input*blocks+j/32+lane] : 0;sums[t][lane]=f<pairs ? xsum[(long long)input*blocks+j/32+lane] : 0;}
        }
        __syncthreads();
        #pragma unroll
        for(int a=0;a<MF;++a)if(flats[(warp*MF+a)*8]<pairs) {
            #pragma unroll
            for(int nb=0;nb<NF;nb+=4) {
                constexpr int NP=2;
                float partial[NP][4][2]={},first[4][2]={};
                #pragma unroll
                for(int g=0;g<NG;++g) {
                    int tmp[4][2]={},tmpl[4][2]={};
                    #pragma unroll
                    for(int k=0;k<(Q==3 ? 2 : 1);++k) {
                        int pos=g*(Q==3 ? 8 : 4)+k*4+(lane&3);
                        unsigned act=xs[(warp*MF+a)*8+(lane>>2)][pos^((lane>>2)*4)],actl=S4 ? 0 : xlow[(warp*MF+a)*8+(lane>>2)][pos^((lane>>2)*4)];
                        #pragma unroll
                        for(int n=0;n<4;++n){unsigned weight=ws[(nb+n)*8+(lane>>2)][pos^((lane>>2)*4)];raw_imma(tmp[n],act,weight);if(K2_ACTIVATION_BITS!=8 && !S4)raw_imma(tmpl[n],actl,weight);}
                    }
                    if(S4) {
                        int pos=g*4+(lane&3);
                        unsigned low=xlow[(warp*MF+a)*8+(lane>>2)][pos^(((lane>>3)&3)*4)];
                        #pragma unroll
                        for(int n=0;n<4;++n){unsigned weight=wlow[(nb+n)*8+(lane>>2)][pos^(((lane>>3)&3)*4)];raw_imma4(tmpl[n],low,weight);}
                    }
                    #pragma unroll
                    for(int n=0;n<4;++n) {
                        int t=(warp*MF+a)*8+(lane>>2),r=(nb+n)*8+(lane&3)*2,h=Q==3 ? g : g/2;
                        float scale=xscale[t][h],scalel=xscalel[t][h],sum=Q==3 ? sums[t][h] : 0;
                        if(Q==3){
                        partial[g%NP][n][0]+=raw_term<Q>(scales[r][g],tmp[n][0],K2_ACTIVATION_BITS==8 ? wsum[r][g] : tmpl[n][0],Q==3 ? mins[r][g] : 0,sum,scale,scalel);
                        partial[g%NP][n][1]+=raw_term<Q>(scales[r+1][g],tmp[n][1],K2_ACTIVATION_BITS==8 ? wsum[r+1][g] : tmpl[n][1],Q==3 ? mins[r+1][g] : 0,sum,scale,scalel);
                        }else{
                            int v0=K2_ACTIVATION_BITS==8 ? tmp[n][0]+(int)scalel*wsum[r][g] : tmp[n][0]*(K2_ACTIVATION_BITS==12 ? 16 : 256)+tmpl[n][0];
                            int v1=K2_ACTIVATION_BITS==8 ? tmp[n][1]+(int)scalel*wsum[r+1][g] : tmp[n][1]*(K2_ACTIVATION_BITS==12 ? 16 : 256)+tmpl[n][1];
                            if((g&1)==0){first[n][0]=__fmul_rn((float)v0,scales[r][g]);first[n][1]=__fmul_rn((float)v1,scales[r+1][g]);}
                            else {int p=(g/2)%NP;partial[p][n][0]+=__fmul_rn(__fmul_rn(delta[r],scale),__fmaf_rn((float)v0,scales[r][g],first[n][0]));partial[p][n][1]+=__fmul_rn(__fmul_rn(delta[r+1],scale),__fmaf_rn((float)v1,scales[r+1][g],first[n][1]));}
                        }

                    }
                }
                #pragma unroll
                for(int n=0;n<4;++n)for(int z=0;z<2;++z) {
                    float total=partial[0][n][z]+partial[1][n][z];
                    acc[a][nb+n][z]+=total;
                }
            }
        }
        __syncthreads();
    }
    for(int a=0;a<MF;++a)for(int n=0;n<NF;++n)for(int z=0;z<2;++z){int r=r0+n*8+(lane&3)*2+z,t=(warp*MF+a)*8+(lane>>2),f=flats[t];if(r<rows && f<pairs)out[(long long)f*rows+r]=acc[a][n][z];}
}

// Operand ownership follows llama.cpp's Turing MMQ register tiles:
// ggml-cuda/mmq-vec-dot.cuh, ggml_cuda_mmq_vec_dot_q6_K_q8_1_mma.
// A warp retains one weight row fragment and its scales while visiting token
// columns. The sixteen-bit dot and 128-value fp32 tree are unchanged.
template<int Q,int BT,int MF,int IR>
__device__ void raw_gemm_reuse(const unsigned char* __restrict__ w,const signed char* __restrict__ x,const signed char* __restrict__ xl,const float* __restrict__ sx,const float* __restrict__ sl,const float* __restrict__ xsum,const int* __restrict__ sorted,const int* __restrict__ owners,float* __restrict__ out,int inner,int rows,int pairs,int topk,int mode) {
    constexpr int RN=64,NG=Q==3 ? 4 : 8,CS=NG+1;
    constexpr bool S4=Q==3 && K2_ACTIVATION_BITS==12;
    int expert=mode ? owners[blockIdx.y] : 0;if(expert<0)return;
    __shared__ unsigned ws[RN][32],xs[BT][32],xlow[BT][S4 ? 16 : 32],wlow[S4 ? RN : 1][S4 ? 16 : 1];
    __shared__ float scales[RN][CS],mins[Q==3 ? RN : 1][Q==3 ? CS : 1],xscale[BT][4],xscalel[BT][4];
    __shared__ float sums[BT][4];__shared__ int flats[BT];__shared__ float delta[Q==0 ? RN : 1];__shared__ int wsum[RN][CS];
    int tid=threadIdx.x,lane=tid&31,warp=tid>>5,warps=BT/(8*MF),r0=blockIdx.x*RN,blocks=inner/32;
    for(int t=tid;t<BT;t+=blockDim.x)flats[t]=mode ? sorted[blockIdx.y*BT+t] : blockIdx.y*BT+t;
    constexpr int WR=RN/(BT/(8*MF))/8,TF=BT/8;
    __syncthreads();float acc[TF][WR][2];
    #pragma unroll
    for(int a=0;a<TF;++a)for(int n=0;n<WR;++n)acc[a][n][0]=acc[a][n][1]=0;
    for(int j=0;j<inner;j+=128) {

        // Q6: one thread unpacks one row's 32-value group from its six words
        // and both subscales; codes and scales land where the loop below puts them.
        if(Q==0)for(int task=tid;task<RN*4;task+=blockDim.x) {
            int r=task>>2,gg=task&3;unsigned code[8]={};float s0=0,s1=0,dl=0;
            if(r0+r<rows) {
                const unsigned char* row=weight_row<Q,IR>(w,expert,r0+r,inner,rows);
                int i=j+gg*32,gi=(i&255)>>5;const unsigned char* b=row+(i>>8)*K2_Q6_REC*IR;const unsigned char* grp=b+gi*24*IR;
                unsigned low[4],high[2];
                #pragma unroll
                for(int k=0;k<4;++k)low[k]=*(const unsigned*)(grp+k*4*IR);
                #pragma unroll
                for(int k=0;k<2;++k)high[k]=*(const unsigned*)(grp+(16+k*4)*IR);
                #pragma unroll
                for(int k=0;k<8;++k){unsigned c=((low[k&3]>>(4*(k>>2)))&0x0f0f0f0f)|(((high[k>>2]>>(2*(k&3)))&0x03030303)<<4);code[k]=((c|0x80808080)-0x20202020)^0x80808080;}
                int off=194+2*gi;unsigned sv=*(const unsigned*)(b+(off>>2)*4*IR);
                s0=(float)(signed char)(sv>>(8*(off&3)));s1=(float)(signed char)(sv>>(8*(off&3)+8));
                if(gg==0)dl=q6_delta<IR>(row,j);
            }
            #pragma unroll
            for(int k=0;k<8;++k){int pos=gg*8+k;ws[r][pos^((r&7)*4)]=code[k];}
            scales[r][2*gg]=s0;scales[r][2*gg+1]=s1;if(gg==0)delta[r]=dl;
        }
        else for(int rb=warp*4;rb<RN;rb+=warps*4){int r=rb+lane/8;
            #pragma unroll
            for(int z=0;z<4;++z){int pos=(lane%4)*8+(lane/4%2)*4+z;float sc=0,mn=0;unsigned v=0;const unsigned char* row=weight_row<Q,IR>(w,expert,r0+r,inner,rows);if(r0+r<rows)v=raw_pack4<Q,IR>(row,j+pos*4,&sc,&mn);
                ws[r][pos^((r&7)*4)]=v;
                if(S4 && (pos&1)==0){float s1,m1;unsigned next=0;if(r0+r<rows)next=raw_pack4<Q,IR>(row,j+pos*4+4,&s1,&m1);wlow[r][(pos/2)^(((r>>1)&3)*4)]=raw_nibbles(v,next);}
                if(pos%(Q==3 ? 8 : 4)==0){int g=pos/(Q==3 ? 8 : 4);scales[r][g]=Q==0 && r0+r<rows ? q6_subscale<IR>(row,j+pos*4) : sc;if(Q==0 && pos==0)delta[r]=r0+r<rows ? q6_delta<IR>(row,j) : 0;if(Q==3)mins[r][g]=mn;if(K2_ACTIVATION_BITS==8)wsum[r][g]=r0+r<rows ? weight_sum<Q,IR>(row,j+pos*4) : 0;}
            }
        }
        for(int t=warp;t<BT;t+=warps) {
            int f=flats[t],input=mode==1 ? f/topk : f;
            xs[t][lane^((t&7)*4)]=f<pairs ? *(const unsigned*)(x+(long long)input*inner+j+lane*4) : 0;
            if(S4){if(lane<16){unsigned lo=0,hi=0;if(f<pairs){const unsigned* p=(const unsigned*)(xl+(long long)input*inner+j+lane*8);lo=p[0];hi=p[1];}xlow[t][lane^(((t>>1)&3)*4)]=raw_nibbles(lo,hi);}}
            else xlow[t][lane^((t&7)*4)]=f<pairs ? *(const unsigned*)(xl+(long long)input*inner+j+lane*4) : 0;
            if(lane<4){xscalel[t][lane]=f<pairs ? sl[(long long)input*blocks+j/32+lane] : 0;xscale[t][lane]=f<pairs ? sx[(long long)input*blocks+j/32+lane] : 0;sums[t][lane]=f<pairs ? xsum[(long long)input*blocks+j/32+lane] : 0;}
        }
        __syncthreads();
        unsigned weights[WR][8];float sc[WR][8],ds[WR];
        #pragma unroll
        for(int n=0;n<WR;++n) {
            int r=(warp*WR+n)*8+(lane>>2);ds[n]=delta[r];
            #pragma unroll
            for(int g=0;g<8;++g) {
                int pos=(g*4+(lane&3))^((lane>>2)*4);
                weights[n][g]=ws[r][pos];sc[n][g]=scales[r][g];
            }
        }
        #pragma unroll
        for(int a=0;a<TF;++a)if(flats[a*8]<pairs) {
            float partial[2][WR][2]={},first[WR][2]={};
            #pragma unroll
            for(int g=0;g<8;++g) {
                int total[WR][2]={},low[WR][2]={};int pos=(g*4+(lane&3))^((lane>>2)*4);
                unsigned act=xs[a*8+(lane>>2)][pos],actl=xlow[a*8+(lane>>2)][pos];
                #pragma unroll
                for(int n=0;n<WR;++n) {
                    raw_imma(total[n],weights[n][g],act);raw_imma(low[n],weights[n][g],actl);
                    int t=a*8+(lane&3)*2;
                    #pragma unroll
                    for(int z=0;z<2;++z) {
                        int v=total[n][z]*(K2_ACTIVATION_BITS==12 ? 16 : 256)+low[n][z];
                        if((g&1)==0)first[n][z]=__fmul_rn((float)v,sc[n][g]);
                        else partial[(g/2)%2][n][z]+=__fmul_rn(__fmul_rn(ds[n],xscale[t+z][g/2]),__fmaf_rn((float)v,sc[n][g],first[n][z]));
                    }
                }
            }
            #pragma unroll
            for(int n=0;n<WR;++n)for(int z=0;z<2;++z)acc[a][n][z]+=partial[0][n][z]+partial[1][n][z];
        }
        __syncthreads();
    }
    for(int a=0;a<TF;++a)for(int n=0;n<WR;++n)for(int z=0;z<2;++z){int r=r0+(warp*WR+n)*8+(lane>>2),t=a*8+(lane&3)*2+z,f=flats[t];if(r<rows && f<pairs)out[(long long)f*rows+r]=acc[a][n][z];}
}

