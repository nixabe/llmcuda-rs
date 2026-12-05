__device__ __forceinline__ unsigned k2_part(uint4 v,int j){return j==0 ? v.x : j==1 ? v.y : j==2 ? v.z : v.w;}
__device__ __forceinline__ unsigned k2_word(uint4 a,uint4 b,int k){return k<4 ? k2_part(a,k) : k2_part(b,k-4);}
// Sixteen-bit decode GEMV. Records interleave each word across four rows, so
// one 16-byte load gives a lane that word of a whole row quad. A lane owns one
// 32-value group of a quad and reuses its activation codes across the four
// rows; integer dots are exact in any order. Group terms are raw_term's,
// windows add (t0+t2)+(t1+t3) by raw_gemv's shuffles, and windows are summed
// in ascending order, so results match raw_gemv and the tensor-core tiles.
template<int Q,int NT,bool ROUTED>
__device__ __forceinline__ void k2_gemv_quads(const unsigned char* __restrict__ w,const signed char* __restrict__ x,const signed char* __restrict__ xl,const float* __restrict__ sx,const float* __restrict__ sums,const int* __restrict__ ids,float* __restrict__ out,int inner,int rows,int pairs,int topk,int mode,int rq) {
    extern __shared__ float k2_windows[];
    constexpr int REC=(Q==3 ? K2_Q4_REC : K2_Q6_REC)*4;
    int lane=threadIdx.x&31,warp=threadIdx.x>>5;
    int groups=inner>>5,nwin=groups>>2,records=inner>>8,quads=(rows+3)>>2;
    int quad0=(blockIdx.x*(blockDim.x>>5)+warp)*rq;
    if(quad0>=quads)return;
    int f0=blockIdx.y*NT,expert=ROUTED ? ids[f0] : 0;
    float* win=k2_windows+warp*rq*groups*NT;
    int items=rq*groups;
    for(int base=0;base<items;base+=32) {
        int item=base+lane,q=item/groups,g=item-q*groups;
        bool live=item<items && quad0+q<quads;
        float value[4][NT];
        #pragma unroll
        for(int j=0;j<4;++j)
            #pragma unroll
            for(int n=0;n<NT;++n)value[j][n]=0;
        if(live) {
            const unsigned char* rec=w+(((long long)expert*quads+quad0+q)*records+(g>>3))*REC;
            int gi=g&7;
            if(Q==3) {
                uint4 c[4];
                #pragma unroll
                for(int zz=0;zz<4;++zz)c[zz]=*(const uint4*)(rec+(zz*8+gi)*16);
                uint4 dm=*(const uint4*)(rec+32*16),sw=*(const uint4*)(rec+(33+(gi>>2))*16),mw=*(const uint4*)(rec+(35+(gi>>2))*16);
                float scale[4],minimum[4];
                #pragma unroll
                for(int j=0;j<4;++j) {
                    unsigned d=k2_part(dm,j);int sh=8*(gi&3);
                    scale[j]=k2_half_bits((unsigned short)d)*(float)((k2_part(sw,j)>>sh)&255);
                    minimum[j]=k2_half_bits((unsigned short)(d>>16))*(float)((k2_part(mw,j)>>sh)&255);
                }
                #pragma unroll
                for(int n=0;n<NT;++n)if(f0+n<pairs) {
                    int t=ROUTED ? (mode==1 ? f0/topk : f0) : f0+n;
                    const uint4* xp=(const uint4*)(x+(long long)t*inner+g*32);const uint4* lp=(const uint4*)(xl+(long long)t*inner+g*32);
                    uint4 h0=xp[0],h1=xp[1],l0=lp[0],l1=lp[1];
                    float s=sums[t*groups+g],xs=sx[t*groups+g];
                    #pragma unroll
                    for(int j=0;j<4;++j) {
                        int dot=0,dotl=0;
                        #pragma unroll
                        for(int zz=0;zz<4;++zz) {
                            unsigned wd=k2_part(c[zz],j),lo=wd&0x0f0f0f0f,hi=(wd>>4)&0x0f0f0f0f;
                            dot=raw_dp4a(lo,k2_word(h0,h1,zz),dot);dot=raw_dp4a(hi,k2_word(h0,h1,zz+4),dot);
                            dotl=raw_dp4a(lo,k2_word(l0,l1,zz),dotl);dotl=raw_dp4a(hi,k2_word(l0,l1,zz+4),dotl);
                        }
                        value[j][n]=raw_term<3>(scale[j],dot,dotl,minimum[j],s,xs,0.0f);
                    }
                }
            } else {
                uint4 c[6];
                #pragma unroll
                for(int k=0;k<6;++k)c[k]=*(const uint4*)(rec+(gi*6+k)*16);
                uint4 dw=*(const uint4*)(rec+48*16),sw=*(const uint4*)(rec+(48+((2+2*gi)>>2))*16);
                int sh=8*((2+2*gi)&3);
                unsigned codes[4][8];
                float d[4],s0[4],s1[4];
                #pragma unroll
                for(int j=0;j<4;++j) {
                    d[j]=k2_half_bits((unsigned short)k2_part(dw,j));
                    unsigned sv=k2_part(sw,j);
                    s0[j]=(float)(signed char)(sv>>sh);s1[j]=(float)(signed char)(sv>>(sh+8));
                    #pragma unroll
                    for(int k=0;k<8;++k)codes[j][k]=((k2_part(c[k&3],j)>>(4*(k>>2)))&0x0f0f0f0f)|(((k2_part(c[4+(k>>2)],j)>>(2*(k&3)))&0x03030303)<<4);
                }
                #pragma unroll
                for(int n=0;n<NT;++n)if(f0+n<pairs) {
                    int t=ROUTED ? (mode==1 ? f0/topk : f0) : f0+n;
                    const uint4* xp=(const uint4*)(x+(long long)t*inner+g*32);const uint4* lp=(const uint4*)(xl+(long long)t*inner+g*32);
                    uint4 h0=xp[0],h1=xp[1],l0=lp[0],l1=lp[1];
                    float xs=sx[t*groups+g];
                    // Codes are biased by 32: remove 32 times each subgroup's code sum.
                    int bias[2];
                    #pragma unroll
                    for(int h=0;h<2;++h) {
                        int hs=0,ls=0;
                        #pragma unroll
                        for(int z=0;z<4;++z){hs=raw_dp4a(0x01010101,k2_word(h0,h1,h*4+z),hs);ls=raw_dp4a(0x01010101,k2_word(l0,l1,h*4+z),ls);}
                        bias[h]=32*(hs*256+ls);
                    }
                    #pragma unroll
                    for(int j=0;j<4;++j) {
                        int dh0=0,dl0=0,dh1=0,dl1=0;
                        #pragma unroll
                        for(int z=0;z<4;++z) {
                            dh0=raw_dp4a_us(codes[j][z],k2_word(h0,h1,z),dh0);dl0=raw_dp4a_us(codes[j][z],k2_word(l0,l1,z),dl0);
                            dh1=raw_dp4a_us(codes[j][4+z],k2_word(h0,h1,4+z),dh1);dl1=raw_dp4a_us(codes[j][4+z],k2_word(l0,l1,4+z),dl1);
                        }
                        int v0=dh0*256+dl0-bias[0],v1=dh1*256+dl1-bias[1];
                        value[j][n]=__fmul_rn(__fmul_rn(d[j],xs),__fmaf_rn((float)v1,s1[j],__fmul_rn((float)v0,s0[j])));
                    }
                }
            }
        }
        #pragma unroll
        for(int j=0;j<4;++j)
            #pragma unroll
            for(int n=0;n<NT;++n) {
                float v=value[j][n];
                v+=__shfl_xor_sync(0xffffffff,v,2);v+=__shfl_xor_sync(0xffffffff,v,1);
                if(live && (lane&3)==0)win[(q*(groups>>2)+(g>>2))*4*NT+j*NT+n]=v;
            }
    }
    __syncwarp();
    for(int o=lane;o<rq*4*NT;o+=32) {
        int q=o/(4*NT),j=(o/NT)&3,n=o%NT,r=(quad0+q)*4+j;
        if(quad0+q>=quads || r>=rows || f0+n>=pairs)continue;
        float acc=0;
        for(int k=0;k<nwin;++k)acc+=win[(q*nwin+k)*4*NT+j*NT+n];
        out[(long long)(f0+n)*rows+r]=acc;
    }
}

// Exact float of h*256+l from MMA accumulators that started at K2_MAGIC_HI and
// K2_MAGIC_LO. Their bits are then the floats 1.5*2^31+256h and 1.5*2^23+l
// (ulp 256 and 1; |h|,|l| < 2^22), the first subtraction is exact, and the sum
// is the integer itself whenever |h*256+l| < 2^24: two full-rate adds in place
// of IMAD and a quarter-rate I2F.
#define K2_MAGIC_HI 0x4f400000
#define K2_MAGIC_LO 0x4b400000
