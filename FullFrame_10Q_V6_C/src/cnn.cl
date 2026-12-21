// NHWC, grouped in vectors of 4 channels. Each work item computes
// four output channels for a single pixel. BN is folded at load time.
__kernel void conv(__global const float4 *src, __global float4 *dst,
                   __global const float4 *weights, __global const float4 *skip,
                   int width,int height,int cin,int cout,int stride,int residual){
    int x=get_global_id(0), y=get_global_id(1);
    int g=get_global_id(2)%cout, b=get_global_id(2)/cout;
    int id=((b*(height/stride)+y)*(width/stride)+x)*cout+g;
    float4 val=weights[cout*9*cin*4+g];
    for(int ky=0;ky<3;ky++){
        int iy=y*stride+ky-1;
        if((uint)iy>=(uint)height)continue;
        for(int kx=0;kx<3;kx++){
            int ix=x*stride+kx-1;
            if((uint)ix>=(uint)width)continue;
            int a=((b*height+iy)*width+ix)*cin;
            int k=((g*3+ky)*3+kx)*cin*4;
            for(int i=0;i<cin;i++,k+=4){
                float4 p=src[a+i];
                val=fma(p.x,weights[k],val);
                val=fma(p.y,weights[k+1],val);
                val=fma(p.z,weights[k+2],val);
                val=fma(p.w,weights[k+3],val);
            }
        }
    }
    if(residual)val+=skip[id];
    dst[id]=fmax(val,0.f);
}

__kernel void merge_features(__global const float4 *lo,__global const float4 *hi,
                             __global float4 *out,int w,int h){
    int x=get_global_id(0),y=get_global_id(1),b=get_global_id(2);
    int i=(b*h+y)*w+x, j=(b*(h/2)+y/2)*(w/2)+x/2;
    for(int k=0;k<6;k++)out[i*18+k]=lo[i*6+k];
    for(int k=0;k<12;k++)out[i*18+6+k]=hi[j*12+k];
}
__kernel void center(__global const float *src,__global const float *weights,__global float *heat){
    int i=get_global_id(0);
    float v=weights[24];
    for(int k=0;k<24;k++)v=fma(src[i*24+k],weights[k],v);
    heat[i]=1.f/(1.f+exp(-v));
}
__kernel void features(__global const float *c,__global const float *d,__global float *out){
    int k=get_global_id(0),b=get_global_id(1);
    if(k<1728){
        out[b*2112+k]=c[(b*36+k%36)*48+k/36];
    }else{
        int a=k-1728, x=a%4*3, y=a/4%4*3;
        float sum=0.f;
        for(int j=0;j<3;j++)for(int i=0;i<3;i++)
            sum+=d[((b*12+y+j)*12+x+i)*24+a/16];
        out[b*2112+k]=sum/9.f;
    }
}
