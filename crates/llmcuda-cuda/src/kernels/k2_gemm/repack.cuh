template<int Q>
__device__ __forceinline__ unsigned raw_pack4(const unsigned char* w,long long i,float* scale,float* minimum) {
    int r=i&255;unsigned p=0;
    if(Q==3) {
        const unsigned char* b=w+(i>>8)*144;int sc,m;moe_scale_min_k4(r/32,b+4,&sc,&m);
        *scale=load_half_le(b)*(float)sc;*minimum=load_half_le(b+2)*(float)m;
        unsigned z=*(const unsigned*)(b+16+(r/64)*32+r%32);
        p=((r/32)&1) ? (z>>4)&0x0f0f0f0f : z&0x0f0f0f0f;
    } else {
        const unsigned char* b=w+(i>>8)*224;int half=r/128,g=(r%128)/32,l=r%32;
        *scale=load_half_le(b+208)*(float)((const signed char*)b)[192+r/16];*minimum=0;
        unsigned low=*(const unsigned*)(b+half*64+(g%2)*32+l),high=*(const unsigned*)(b+128+half*32+l);
        unsigned z=(((g/2) ? low>>4 : low)&0x0f0f0f0f)|(((high>>(2*g))&0x03030303)<<4);
        // Signed byte subtraction cannot borrow into a neighbour: each
        // byte has a spare high bit before subtracting 32.
        p=((z|0x80808080)-0x20202020)^0x80808080;
    }
    return p;
}
extern "C" {
__global__ void k2_repack_q4(const unsigned char* src,unsigned char* dst,long long elems,int inner,int rows,int IR) {
    long long i=((long long)blockIdx.x*blockDim.x+threadIdx.x)*4;if(i>=elems)return;
    int r=i%256,g=r/32,z=(r%32)/4;if(z>=4)return;float scale,minimum;
    unsigned lo=raw_pack4<3>(src,i,&scale,&minimum),hi=raw_pack4<3>(src,i+16,&scale,&minimum);
    long long row=i/inner;int expert=row/rows,rw=row%rows;unsigned char* out=dst+(((long long)expert*((rows+IR-1)/IR)+rw/IR)*(inner/256)+((i%inner)/256))*K2_Q4_REC*IR+(rw%IR)*4;*(unsigned*)(out+(z*32+g*4)*IR)=lo|(hi<<4);
    if(r==0){const unsigned char* in=src+(i/256)*144;*(unsigned*)(out+128*IR)=*(const unsigned*)in;}
    if(r%32==0){const unsigned char* in=src+(i/256)*144;int sc,m;moe_scale_min_k4(g,in+4,&sc,&m);out[((132+g)>>2)*(4*IR)+((132+g)&3)]=sc;out[((140+g)>>2)*(4*IR)+((140+g)&3)]=m;}
}
// Each 32-value group keeps six words: four of low nibbles, then two of high
// bit pairs. Byte b of activation word k (values 4k..4k+3) takes nibble k/4 of
// low word k%4 and bit pair k%4 of high word k/4. Codes stay biased by 32.
__global__ void k2_repack_q6(const unsigned char* src,unsigned char* dst,long long elems,int inner,int rows,int IR) {
    long long i=((long long)blockIdx.x*blockDim.x+threadIdx.x)*4;if(i>=elems || i%32)return;
    int r=i%256,g=r/32;long long row=i/inner;int e=row/rows,rw=row%rows;
    unsigned char* out=dst+(((long long)e*((rows+IR-1)/IR)+rw/IR)*(inner/256)+((i%inner)/256))*K2_Q6_REC*IR+(rw%IR)*4;
    unsigned low[4]={},high[2]={};
    for(int k=0;k<8;++k){float sc,m;unsigned p=raw_pack4<0>(src,i+k*4,&sc,&m);
        for(int b=0;b<4;++b){unsigned c=(unsigned)((int)(signed char)(p>>(b*8))+32);low[k&3]|=(c&15)<<(8*b+4*(k>>2));high[k>>2]|=(c>>4)<<(8*b+2*(k&3));}
    }
    for(int n=0;n<4;++n)*(unsigned*)(out+(g*24+n*4)*IR)=low[n];
    for(int n=0;n<2;++n)*(unsigned*)(out+(g*24+16+n*4)*IR)=high[n];
    const unsigned char* in=src+(i/256)*224;
    if(r==0){out[192*IR]=in[208];out[192*IR+1]=in[209];}
    for(int h=0;h<2;++h){int off=194+2*g+h;out[(off/4)*(4*IR)+(off%4)]=in[192+2*g+h];}
}
}
