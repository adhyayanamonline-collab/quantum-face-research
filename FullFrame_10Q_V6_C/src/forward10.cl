#define SYNC barrier(CLK_LOCAL_MEM_FENCE)
typedef float2 C;
inline C mul(C a,C b){return (C)(a.x*b.x-a.y*b.y,a.x*b.y+a.y*b.x);}
inline C row(__global const C *m,C a,C b){return mul(m[0],a)+mul(m[1],b);}
inline int baseidx(int k,int bit){return k+(k&(-bit));}
__kernel void forward10(__global const float *x,__global const C *g,__global const int *perm,__global C *saved,__global float4 *results){
 int t=get_local_id(0), b=get_group_id(0);
 __local C s[1024];
 for(int i=t;i<1024;i+=256){
   C a=(C)(1,0);
   for(int j=0;j<10;j++){
     float angle=x[10*b+j]*0.5f;
     a=mul(a,(i&(512>>j))?(C)(0,-sin(angle)):(C)(cos(angle),0));
   }
   s[i]=a;
 }
 SYNC;
 for(int l=0;l<3;l++){
   for(int j=0;j<10;j++){
     int bit=512>>j;
     __global const C *m=g+(10*l+j)*16;
     for(int k=t;k<512;k+=256){
       int i=baseidx(k,bit);
       C a=s[i],d=s[i+bit];
       s[i]=row(m,a,d);s[i+bit]=row(m+2,a,d);
     }
     SYNC;
   }
   C tmp[4];
   for(int r=0;r<4;r++)tmp[r]=s[perm[l*1024+t+256*r]];
   SYNC;
   for(int r=0;r<4;r++)s[t+256*r]=tmp[r];
   SYNC;
 }
 float4 z=0;
 for(int i=t;i<1024;i+=256){
   C a=s[i];saved[1024*b+i]=a;
   z+=dot(a,a)*(float4)((i&512)?-1:1,(i&256)?-1:1,(i&128)?-1:1,0);
 }
 results[b*256+t]=z;
}

