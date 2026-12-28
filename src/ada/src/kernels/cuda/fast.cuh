#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
// mul1, small decode windows. Each quad owns two outputs and a quarter of K.
template<int K2,int C>
__device__ __forceinline__ void volta_rows(const uint32_t* tiles,int b0,int b1,const ActRef& x,size_t row0,int n_in,float (*part)[16],int lane){
    const int g=lane>>2,t=lane&3,nb=n_in/kHad;
    using LW=LaneWin<K2,0>;
    const LW lw(lane);
    float sum[C][2]={};
#pragma unroll 1
    for(int b=b0;b<b1;++b){
        float dot[C][2]={};
#pragma unroll 2
        for(int i=0;i<8;i++){
            uint32_t w[LW::NW],st[8],a[4];
#pragma unroll
            for(int j=0;j<LW::NW;j++) w[j]=__ldg(tiles+(8*b+i)*tile_stride<K2,0>()+lw.idx[j]);
            lw.states(w,st);
            tile_frag<K2,0>(st,a);
#pragma unroll
            for(int k=0;k<2;k++){
                float2 wt[2];
#pragma unroll
                for(int r=0;r<2;r++) wt[r]=__half22float2(__halves2half2(__ushort_as_half(a[2*k+r]&65535),__ushort_as_half(a[2*k+r]>>16)));
#pragma unroll
                for(int c=0;c<C;c++){
                    const size_t p=(row0+c)*n_in+128*b+16*i+4*t+2*k;
                    const float2 h=__half22float2(*reinterpret_cast<const __half2*>(x.hi+p));
                    const float2 l=__half22float2(*reinterpret_cast<const __half2*>(x.lo+p));
#pragma unroll
                    for(int r=0;r<2;r++){
                        dot[c][r]=fmaf(wt[r].x,h.x+l.x,dot[c][r]);
                        dot[c][r]=fmaf(wt[r].y,h.y+l.y,dot[c][r]);
                    }
                }
            }
        }
#pragma unroll
        for(int c=0;c<C;c++){
            const float scale=x.inv[(row0+c)*nb+b];
#pragma unroll
            for(int r=0;r<2;r++)sum[c][r]=fmaf(dot[c][r],scale,sum[c][r]);
        }
    }
#pragma unroll
    for(int c=0;c<C;c++)
#pragma unroll
        for(int r=0;r<2;r++){
            float v=sum[c][r];v+=__shfl_xor_sync(0xffffffff,v,1);v+=__shfl_xor_sync(0xffffffff,v,2);
            if(!t)part[c][g+8*r]=v;
        }
}
#endif
