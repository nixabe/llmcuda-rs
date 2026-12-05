#ifndef K2_ROUTED_GEMV_ROWS
#define K2_ROUTED_GEMV_ROWS 4
#endif
#ifndef K2_ROUTED_TILE
#define K2_ROUTED_TILE 64
#endif
#ifndef K2_ACTIVATION_BITS
#define K2_ACTIVATION_BITS 16
#endif

// With `gated`, x is the gate and the quantized value is LayerOpsKernels'
// swiglu_mul product, written the same way; __fmul_rn keeps the product
// from being contracted into the activation sum below.
extern "C" __global__ void k2_quantize(const float* __restrict__ x,signed char* q,signed char* ql,float* __restrict__ scales,float* __restrict__ sl,float* __restrict__ sums,int inner,int count,unsigned* nib,int pack_nibbles,unsigned* mq,float2* mm,int mma_layout,const float* __restrict__ up,int gated) {
    int b=blockIdx.x*4+(threadIdx.x>>5),lane=threadIdx.x&31;if(b>=count)return;
    float v=x[(long long)b*32+lane];
    if(gated){float g=v;v=__fmul_rn(g/(1.0f+expf(-g)),up[(long long)b*32+lane]);}
    float a=fabsf(v);
    for(int d=16;d>0;d>>=1)a=fmaxf(a,__shfl_xor_sync(0xffffffff,a,d));
    constexpr float LIMIT=K2_ACTIVATION_BITS==8 ? 127.0f : (K2_ACTIVATION_BITS==12 ? 2039.0f : 32639.0f);
    float lower=v,upper=v;
    if(K2_ACTIVATION_BITS==8)for(int d=16;d>0;d>>=1){lower=fminf(lower,__shfl_xor_sync(0xffffffff,lower,d));upper=fmaxf(upper,__shfl_xor_sync(0xffffffff,upper,d));}
    float scale=K2_ACTIVATION_BITS==8 ? (a>0 ? fmaxf(fmaxf((upper*0.5f-lower*0.5f)/127.f,a/32512.f),1.17549435e-38f) : 1.f) : (a>0 ? a/LIMIT : 1.0f);
    float center=K2_ACTIVATION_BITS==8 ? fmaxf(-32512.f,fminf(32512.f,rintf((lower*0.5f+upper*0.5f)/scale))) : 0;
    int code=K2_ACTIVATION_BITS==8 ? (int)rintf(v/scale)-(int)center : (a>0 ? (int)rintf(v*(LIMIT/a)) : 0);code=max(-(int)LIMIT,min((int)LIMIT,code));
    constexpr int RADIX=K2_ACTIVATION_BITS==12 ? 16 : 256;
    int hi=K2_ACTIVATION_BITS==8 ? code : (code+RADIX/2)/(RADIX);
    if(K2_ACTIVATION_BITS!=8)hi=(code+RADIX/2)>>(K2_ACTIVATION_BITS==12 ? 4 : 8);
    int lo=K2_ACTIVATION_BITS==8 ? 0 : code-hi*RADIX;
    if(mma_layout && K2_ACTIVATION_BITS==16) {
        // Tensor-core fragments only: 16 bytes per (group, k chunk c) hold the
        // high and low words of values 4c..4c+3 and 16+4c..16+4c+3, in order.
        unsigned hb=((unsigned)hi&255u)<<(8*(lane&3)),lb=((unsigned)lo&255u)<<(8*(lane&3));
        hb|=__shfl_xor_sync(0xffffffff,hb,1);hb|=__shfl_xor_sync(0xffffffff,hb,2);
        lb|=__shfl_xor_sync(0xffffffff,lb,1);lb|=__shfl_xor_sync(0xffffffff,lb,2);
        if((lane&3)==0){unsigned* o=mq+(long long)b*16+((lane>>2)&3)*4;o[lane>>4]=hb;o[2+(lane>>4)]=lb;}
        float sum=v;for(int d=16;d>0;d>>=1)sum+=__shfl_xor_sync(0xffffffff,sum,d);
        if(lane==0)mm[b]=make_float2(scale,sum);
        return;
    }
    q[(long long)b*32+lane]=(signed char)hi;ql[(long long)b*32+lane]=(signed char)lo;
    if(pack_nibbles && K2_ACTIVATION_BITS>=12){
        #pragma unroll
        for(int n=0;n<K2_ACTIVATION_BITS/4;++n){unsigned word=(((unsigned)code>>(4*n))&15)<<(4*(lane&7));
            #pragma unroll
            for(int d=4;d>0;d>>=1)word|=__shfl_xor_sync(0xffffffff,word,d);
            if((lane&7)==0)nib[(long long)b*16+(lane/8)*4+n]=word;
        }
    }

    float sum=v;for(int d=16;d>0;d>>=1)sum+=__shfl_xor_sync(0xffffffff,sum,d);
    if(lane==0){scales[b]=scale;sl[b]=K2_ACTIVATION_BITS==8 ? center : scale;sums[b]=sum;}
}

// Sixteen-bit activations with four consecutive values per lane and eight
// lanes per 32-value group. Values, scales and codes are k2_quantize's. Its
// activation sum is a butterfly pairing value i with i^16, i^8, i^4, i^2 and
// i^1 in turn: here lanes xor 4, 2 and 1 hold i^16, i^8 and i^4, and the last
// two levels are in-lane, so the sum is the same tree.
extern "C" __global__ void k2_quantize16(const float* __restrict__ x,const float* __restrict__ up,int gated,int count,int mma_layout,signed char* q,signed char* ql,float* __restrict__ scales,float* __restrict__ sl,float* __restrict__ sums,uint4* mq,float2* mm) {
    int b=blockIdx.x*16+(threadIdx.x>>3),l=threadIdx.x&7;
    bool live=b<count;if(!live)b=count-1;
    long long base=(long long)b*32+4*l;
    float4 x4=*(const float4*)(x+base);
    float v[4]={x4.x,x4.y,x4.z,x4.w};
    if(gated) {
        float4 u4=*(const float4*)(up+base);float u[4]={u4.x,u4.y,u4.z,u4.w};
        #pragma unroll
        for(int k=0;k<4;++k){float g=v[k];v[k]=__fmul_rn(g/(1.0f+expf(-g)),u[k]);}
    }
    float a=fmaxf(fmaxf(fabsf(v[0]),fabsf(v[1])),fmaxf(fabsf(v[2]),fabsf(v[3])));
    for(int d=4;d>0;d>>=1)a=fmaxf(a,__shfl_xor_sync(0xffffffff,a,d));
    constexpr float LIMIT=32639.0f;
    float scale=a>0 ? a/LIMIT : 1.0f;
    unsigned hb=0,lb=0;
    #pragma unroll
    for(int k=0;k<4;++k) {
        int code=a>0 ? (int)rintf(v[k]*(LIMIT/a)) : 0;code=max(-(int)LIMIT,min((int)LIMIT,code));
        int hi=(code+128)>>8,lo=code-hi*256;
        hb|=((unsigned)hi&255u)<<(8*k);lb|=((unsigned)lo&255u)<<(8*k);
    }
    float t[4];
    #pragma unroll
    for(int k=0;k<4;++k) {
        t[k]=v[k]+__shfl_xor_sync(0xffffffff,v[k],4);
        t[k]+=__shfl_xor_sync(0xffffffff,t[k],2);
        t[k]+=__shfl_xor_sync(0xffffffff,t[k],1);
    }
    float sum=(t[0]+t[2])+(t[1]+t[3]);
    if(mma_layout) {
        // 16 bytes per k chunk c: high words of values 4c..4c+3 and
        // 16+4c..16+4c+3, then their low words, as k2_quantize writes them.
        unsigned hp=__shfl_xor_sync(0xffffffff,hb,4),lp=__shfl_xor_sync(0xffffffff,lb,4);
        if(live && l<4)mq[(long long)b*4+l]=make_uint4(hb,hp,lb,lp);
        if(live && l==0)mm[b]=make_float2(scale,sum);
        return;
    }
    if(live){*(unsigned*)(q+base)=hb;*(unsigned*)(ql+base)=lb;}
    if(live && l==0){scales[b]=scale;sl[b]=scale;sums[b]=sum;}
}

