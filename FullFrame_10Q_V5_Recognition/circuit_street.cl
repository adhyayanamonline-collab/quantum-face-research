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
// Reverse unitary evolution of both the state and its loss adjoint.
__kernel void backward10(__global const C *saved,__global const C *g,__global const int *inv,__global const float4 *dy,__global float *dw,__global float *dx){
 int t=get_local_id(0),b=get_group_id(0);
 __local C s[1024],a[1024];
 for(int i=t;i<1024;i+=256){
   s[i]=saved[b*1024+i];
   a[i]=s[i]*(2.0f*dot(dy[b],(float4)((i&512)?-1:1,(i&256)?-1:1,(i&128)?-1:1,0)));
 }
 SYNC;
 for(int l=2;l>=0;l--){
   C u[4],v[4];
   for(int r=0;r<4;r++){int i=inv[l*1024+t+256*r];u[r]=s[i];v[r]=a[i];}
   SYNC;
   for(int r=0;r<4;r++){s[t+256*r]=u[r];a[t+256*r]=v[r];}
   SYNC;
   for(int j=9;j>=0;j--){
     int bit=512>>j, h=10*l+j;
     __global const C *m=g+h*16;
     float sum[3]={0,0,0};
     for(int k=t;k<512;k+=256){
       int i=baseidx(k,bit);
       C p=s[i],q=s[i+bit],y=a[i],z=a[i+bit];
       C f=(C)(1,-1);
       C left=mul(m[0]*f,p)+mul(m[2]*f,q),right=mul(m[1]*f,p)+mul(m[3]*f,q);
       for(int d=0;d<3;d++){
         __global const C *dm=m+4*(d+1);
         sum[d]+=dot(y,row(dm,left,right))+dot(z,row(dm+2,left,right));
       }
       s[i]=left;s[i+bit]=right;
       a[i]=mul(m[0]*f,y)+mul(m[2]*f,z);
       a[i+bit]=mul(m[1]*f,y)+mul(m[3]*f,z);
     }
     for(int d=0;d<3;d++)dw[(b*90+h*3+d)*256+t]=sum[d];
     SYNC;
   }
 }
 // For RX encoding, d|psi>/dx_j = (-i/2) X_j |psi>.
 // After undoing the variational layers, a holds the input state adjoint.
 for(int j=0;j<10;j++){
   float grad=0;
   for(int i=t;i<1024;i+=256){
     C v=s[i^(512>>j)];
     grad+=dot(a[i],(C)(v.y,-v.x))*0.5f;
   }
   dx[(10*b+j)*256+t]=grad;
 }
}
__kernel void reduce90(__global const float *dw,__global float *total,int count){
 int t=get_local_id(0),d=get_group_id(0);
 __local float temp[256];
 float v=0;
 for(int b=0;b<count;b++) v+=dw[(b*90+d)*256+t];
 temp[t]=v;
 SYNC;
 for(int n=128;n>0;n/=2){if(t<n)temp[t]+=temp[t+n];SYNC;}
 if(t==0)total[d]=temp[0];
}
