__device__ __forceinline__ void raw_imma4u(int* d,unsigned a,unsigned b) {
    asm volatile("mma.sync.aligned.m8n8k32.row.col.s32.u4.u4.s32 {%0,%1},{%2},{%3},{%0,%1};":"+r"(d[0]),"+r"(d[1]):"r"(a),"r"(b));
}
__device__ __forceinline__ float raw_full_term(float scale,int dot,float minimum,float sum,float xs) {
    float coefficient,result;
    asm("mul.rn.f32 %0,%1,%2;":"=f"(coefficient):"f"(scale),"f"(xs));
    asm("mul.rn.f32 %0,%1,%2;":"=f"(result):"f"(coefficient),"f"((float)dot));
    asm("fma.rn.f32 %0,%1,%2,%3;":"=f"(result):"f"(-minimum),"f"(sum),"f"(result));return result;
}
__device__ __forceinline__ void raw_imma4us(int* d,unsigned a,unsigned b) {
    asm volatile("mma.sync.aligned.m8n8k32.row.col.s32.u4.s4.s32 {%0,%1},{%2},{%3},{%0,%1};":"+r"(d[0]),"+r"(d[1]):"r"(a),"r"(b));
}
template<int BT,int MF,int IR,int INNER=0>
__device__ __forceinline__ void raw_gemm_q4_nibbles(const unsigned char* __restrict__ w,const signed char* __restrict__ x,const signed char* __restrict__ xl,const float* __restrict__ sx,const float* __restrict__ sl,const float* __restrict__ xsum,const int* __restrict__ sorted,const int* __restrict__ owners,float* __restrict__ out,int inner,int rows,int pairs,int topk,int mode,const unsigned* __restrict__ nib) {
    if(INNER)inner=INNER;
    constexpr int RN=BT==64 ? 128 : 64,NP=K2_ACTIVATION_BITS/4;
    if(blockIdx.x*RN>=rows)return;
    int expert=mode ? owners[blockIdx.y] : 0;if(expert<0)return;
    __shared__ unsigned wn[RN][16],an[NP][BT][16];
    __shared__ float scales[RN][5],mins[RN][5],xscale[BT][4],sums[BT][4];
    __shared__ int flats[BT];
    int tid=threadIdx.x,lane=tid&31,warp=tid>>5,warps=BT/(8*MF),r0=blockIdx.x*RN,blocks=inner/32;
    for(int t=tid;t<BT;t+=blockDim.x)flats[t]=mode ? sorted[blockIdx.y*BT+t] : blockIdx.y*BT+t;
    constexpr int WR=RN/(BT/(8*MF))/8, TF=BT/8;
    __syncthreads();float acc[TF][WR][2]={};
    for(int j=0;j<inner;j+=128) {

        for(int rb=warp*4;rb<RN;rb+=warps*4){int r=rb+lane/8;
            #pragma unroll
            for(int u=0;u<2;++u){int pos=lane%8+u*8;float scale=0,minimum=0,s1,m1;unsigned a=0,b=0;if(r0+r<rows){const unsigned char* row=weight_row<3,IR>(w,expert,r0+r,inner,rows);a=raw_pack4<3,IR>(row,j+pos*8,&scale,&minimum);b=raw_pack4<3,IR>(row,j+pos*8+4,&s1,&m1);}
                wn[r][pos^(((r>>1)&3)*4)]=raw_nibbles(a,b);if((pos&3)==0){scales[r][pos/4]=scale;mins[r][pos/4]=minimum;}
            }
        }
        for(int t=warp;t<BT;t+=warps)if(lane<16) {
            int f=flats[t],input=mode==1 ? f/topk : f;
            int pos=lane^(((t>>1)&3)*4);
            uint4 packed=make_uint4(0u,0u,0u,0u);if(f<pairs)packed=((const uint4*)nib)[(long long)input*blocks*4+j/8+lane];
            an[0][t][pos]=packed.x;an[1][t][pos]=packed.y;an[2][t][pos]=packed.z;if(NP==4)an[3][t][pos]=packed.w;
            if(lane<4){xscale[t][lane]=f<pairs ? sx[(long long)input*blocks+j/32+lane] : 0;sums[t][lane]=f<pairs ? xsum[(long long)input*blocks+j/32+lane] : 0;}
        }
        __syncthreads();
        // Two weight row fragments per warp, reused over all token columns.
        unsigned weights[WR][4];float sc[WR][4],mn[WR][4];
        #pragma unroll
        for(int n=0;n<WR;++n) {
            int r=(warp*WR+n)*8+(lane>>2);
            #pragma unroll
            for(int g=0;g<4;++g) {
                int pos=(g*4+(lane&3))^(((lane>>3)&3)*4);
                weights[n][g]=wn[r][pos];sc[n][g]=scales[r][g];mn[n][g]=mins[r][g];
            }
        }
        #pragma unroll
        for(int a=0;a<TF;++a)if(flats[a*8]<pairs) {
            float partial[2][WR][2]={};
            #pragma unroll
            for(int g=0;g<4;++g) {
                int total[WR][2]={};int pos=(g*4+(lane&3))^(((lane>>3)&3)*4);
                #pragma unroll
                for(int ni=NP-1;ni>=0;--ni) {
                    unsigned act=an[ni][a*8+(lane>>2)][pos];
                    #pragma unroll
                    for(int n=0;n<WR;++n) {
                        if(ni!=NP-1){total[n][0]*=16;total[n][1]*=16;}
                        if(ni==NP-1)raw_imma4us(total[n],weights[n][g],act);else raw_imma4u(total[n],weights[n][g],act);
                    }
                }
                int t=a*8+(lane&3)*2;
                #pragma unroll
                for(int n=0;n<WR;++n) {
                    partial[g%2][n][0]+=raw_full_term(sc[n][g],total[n][0],mn[n][g],sums[t][g],xscale[t][g]);
                    partial[g%2][n][1]+=raw_full_term(sc[n][g],total[n][1],mn[n][g],sums[t+1][g],xscale[t+1][g]);
                }
            }
            #pragma unroll
            for(int n=0;n<WR;++n)for(int z=0;z<2;++z)acc[a][n][z]+=partial[0][n][z]+partial[1][n][z];
        }
        __syncthreads();
    }
    for(int a=0;a<TF;++a)for(int n=0;n<WR;++n)for(int z=0;z<2;++z){int r=r0+(warp*WR+n)*8+(lane>>2),t=a*8+(lane&3)*2+z,f=flats[t];if(r<rows && f<pairs)out[(long long)f*rows+r]=acc[a][n][z];}
}

// Each fixed 64-slot dispatch run becomes two 32-token CTAs. Put the
// subtile in grid.x so dispatch capacity does not consume more grid.y.
// Unlike the dense tile, every warp reads its own weight fragments directly.
template<int INNER=0>
__device__ __forceinline__ void raw_gemm_q4_registers(const unsigned char* __restrict__ w,const signed char* __restrict__ x,const signed char* __restrict__ xl,const float* __restrict__ sx,const float* __restrict__ sl,const float* __restrict__ xsum,const int* __restrict__ sorted,const int* __restrict__ owners,float* __restrict__ out,int inner,int rows,int pairs,int topk,int mode,const unsigned* __restrict__ nib) {
    if(INNER)inner=INNER;
    constexpr int RN=128,BT=32,IR=4,NP=K2_ACTIVATION_BITS/4;
    int row_tile=blockIdx.x/2,token_base=blockIdx.y*64+(blockIdx.x%2)*BT;
    if(row_tile*RN>=rows)return;
    int expert=owners[blockIdx.y];if(expert<0)return;
    __shared__ unsigned an[NP][BT][16];
    __shared__ float xscale[BT][4],sums[BT][4];
    __shared__ int flats[BT];
    int tid=threadIdx.x,lane=tid&31,warp=tid>>5,warps=8,r0=row_tile*RN,blocks=inner/32;
    for(int t=tid;t<BT;t+=blockDim.x)flats[t]=sorted[token_base+t];
    constexpr int WR=RN/8/8, TF=BT/8;
    __syncthreads();if(flats[0]>=pairs)return;float acc[TF][WR][2]={};
    for(int j=0;j<inner;j+=128) {

        unsigned weights[WR][4];float sc[WR][4],mn[WR][4];
        #pragma unroll
        for(int n=0;n<WR;++n) {
            int r=r0+(warp*WR+n)*8+(lane>>2);
            const unsigned char* row=weight_row<3,IR>(w,expert,r,inner,rows);
            #pragma unroll
            for(int g=0;g<4;++g) {
                int pos=j+g*32+(lane&3)*8;float scale=0,minimum=0,s1,m1;unsigned a=0,b=0;
                if(r<rows){a=raw_pack4<3,IR>(row,pos,&scale,&minimum);b=raw_pack4<3,IR>(row,pos+4,&s1,&m1);}
                weights[n][g]=raw_nibbles(a,b);sc[n][g]=scale;mn[n][g]=minimum;
            }
        }
        for(int t=warp;t<BT;t+=warps)if(lane<16) {
            int f=flats[t],input=mode==1 ? f/topk : f;
            int pos=lane^(((t>>1)&3)*4);
            uint4 packed=make_uint4(0u,0u,0u,0u);if(f<pairs)packed=((const uint4*)nib)[(long long)input*blocks*4+j/8+lane];
            an[0][t][pos]=packed.x;an[1][t][pos]=packed.y;an[2][t][pos]=packed.z;if(NP==4)an[3][t][pos]=packed.w;
            if(lane<4){xscale[t][lane]=f<pairs ? sx[(long long)input*blocks+j/32+lane] : 0;sums[t][lane]=f<pairs ? xsum[(long long)input*blocks+j/32+lane] : 0;}
        }
        __syncthreads();
        #pragma unroll
        for(int a=0;a<TF;++a)if(flats[a*8]<pairs) {
            float partial[2][WR][2]={};
            #pragma unroll
            for(int g=0;g<4;++g) {
                int total[WR][2]={};int pos=(g*4+(lane&3))^(((lane>>3)&3)*4);
                #pragma unroll
                for(int ni=NP-1;ni>=0;--ni) {
                    unsigned act=an[ni][a*8+(lane>>2)][pos];
                    #pragma unroll
                    for(int n=0;n<WR;++n) {
                        if(ni!=NP-1){total[n][0]*=16;total[n][1]*=16;}
                        if(ni==NP-1)raw_imma4us(total[n],weights[n][g],act);else raw_imma4u(total[n],weights[n][g],act);
                    }
                }
                int t=a*8+(lane&3)*2;
                #pragma unroll
                for(int n=0;n<WR;++n) {
                    partial[g%2][n][0]+=raw_full_term(sc[n][g],total[n][0],mn[n][g],sums[t][g],xscale[t][g]);
                    partial[g%2][n][1]+=raw_full_term(sc[n][g],total[n][1],mn[n][g],sums[t+1][g],xscale[t+1][g]);
                }
            }
            #pragma unroll
            for(int n=0;n<WR;++n)for(int z=0;z<2;++z)acc[a][n][z]+=partial[0][n][z]+partial[1][n][z];
        }
        __syncthreads();
    }
    for(int a=0;a<TF;++a)for(int n=0;n<WR;++n)for(int z=0;z<2;++z){int r=r0+(warp*WR+n)*8+(lane>>2),t=a*8+(lane&3)*2+z,f=flats[t];if(r<rows && f<pairs)out[(long long)f*rows+r]=acc[a][n][z];}
}


