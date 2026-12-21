#include "v6.h"
#define CL_TARGET_OPENCL_VERSION 120
#include <CL/cl.h>

#define CHECK(x) do { cl_int err_=(x); if(err_!=CL_SUCCESS){ \
    fprintf(stderr,"OpenCL error %d at %s:%d (%s)\n",err_,__FILE__,__LINE__,#x); exit(1); } }while(0)
#define ARG(kernel,i,x) CHECK(clSetKernelArg(kernel,i,sizeof(x),&(x)))
static cl_context ctx;
static cl_command_queue queue;
static cl_kernel conv,merge,center,features,forward10;
static cl_mem layer[13],tmp[6],output,angles,rot,perm,saved,measure;
static const int channels[]={3,16,16,24,24,24,48,48,48,48,48,32,24};
static float weights[1389156/4], *cursor;
static const float *gamma,*beta,*w1,*b1,*w2,*b2,*readout,*bias;

static cl_mem buffer(size_t size,void *data){
    cl_int rc;
    cl_mem m=clCreateBuffer(ctx,data ? CL_MEM_READ_ONLY|CL_MEM_COPY_HOST_PTR:CL_MEM_READ_WRITE,size,data,&rc);
    CHECK(rc);
    return m;
}
static cl_kernel kernel(cl_program p,const char *name){
    cl_int rc;
    cl_kernel k=clCreateKernel(p,name,&rc);
    CHECK(rc);
    return k;
}
static void run(cl_kernel k,size_t w,size_t h,size_t depth){
    size_t dims[]={w,h,depth};
    CHECK(clEnqueueNDRangeKernel(queue,k,3,NULL,dims,NULL,0,NULL,NULL));
}
static void read_back(cl_mem buf,void *host,size_t bytes){
    CHECK(clEnqueueReadBuffer(queue,buf,CL_TRUE,0,bytes,host,0,NULL,NULL));
}
static float *take(size_t n){
    float *p=cursor;
    if(n>(size_t)(weights+sizeof(weights)/4-cursor))fail("Model layout overflow");
    cursor+=n;
    return p;
}
static void load_conv(int index){
    int ci=index==10?72:channels[index], co=channels[index+1];
    int padded=ci==3?4:ci, count=co*padded*9;
    const float *w=take(co*ci*9);
    const float *scale=take(co);
    const float *shift=take(co);
    const float *mean=take(co);
    const float *var=take(co);
    float *packed=calloc(count+co,sizeof(float));
    if(!packed)fail("Out of memory");
    for(int o=0;o<co;o++){
        float gain=scale[o]/sqrtf(var[o]+1e-5f);
        packed[count+o]=shift[o]-mean[o]*gain;
        for(int i=0;i<ci;i++)for(int k=0;k<9;k++){
            int pos=((o/4*9+k)*padded+i)*4+o%4;
            packed[pos]=w[(o*ci+i)*9+k]*gain;
        }
    }
    layer[index]=buffer((count+co)*4,packed);
    free(packed);
}

// Three ordered CNOT rings, wire 0 is the most significant bit.
// forward10 reads the inverse map and uses 16 complex slots per rotation.
static void circuit_init(const float *r){
    int inverse[3][1024];
    float matrices[30][32]={0};
    for(int l=0;l<3;l++)for(int i=0;i<1024;i++){
        int dest=i;
        for(int j=0;j<10;j++)if(dest&(512>>j))dest^=512>>((j+l+1)%10);
        inverse[l][dest]=i;
    }
    for(int i=0;i<30;i++){
        double p=r[i*3]*.5,t=r[i*3+1]*.5,o=r[i*3+2]*.5;
        float *m=matrices[i];
        m[0]=(float)(cos(p+o)*cos(t)); m[1]=(float)(-sin(p+o)*cos(t));
        m[2]=(float)(-cos(p-o)*sin(t)); m[3]=(float)(-sin(p-o)*sin(t));
        m[4]=-m[2]; m[5]=m[3]; m[6]=m[0]; m[7]=-m[1];
    }
    rot=buffer(sizeof matrices,matrices);
    perm=buffer(sizeof inverse,inverse);
    angles=buffer(LIMIT*10*4,NULL);
    saved=buffer(LIMIT*1024*8,NULL);
    measure=buffer(LIMIT*256*16,NULL);
}
static char *source(const char *name){
    FILE *fp=fopen(name,"rb");
    if(!fp)fail(name);
    fseek(fp,0,SEEK_END);
    long n=ftell(fp);
    rewind(fp);
    char *s=calloc(n+2,1);
    if(!s||fread(s,1,n,fp)!=(size_t)n)fail("Kernel read error");
    fclose(fp);
    s[n]='\n';
    return s;
}
static float *head;
void model_init(int baseline){
    cl_platform_id platforms[32];
    cl_uint n=0;
    cl_int rc;
    cl_device_id dev=NULL;
    CHECK(clGetPlatformIDs(32,platforms,&n));
    for(cl_uint i=0;i<n && i<32;i++){
        cl_device_id gpu;
        if(clGetDeviceIDs(platforms[i],CL_DEVICE_TYPE_GPU,1,&gpu,NULL)!=CL_SUCCESS)continue;
        size_t maxwg;
        CHECK(clGetDeviceInfo(gpu,CL_DEVICE_MAX_WORK_GROUP_SIZE,sizeof maxwg,&maxwg,NULL));
        if(maxwg<256)continue;
        dev=gpu;
        char vendor[256];
        CHECK(clGetDeviceInfo(gpu,CL_DEVICE_VENDOR,sizeof vendor,vendor,NULL));
        if(strstr(vendor,"AMD")||strstr(vendor,"Advanced Micro Devices"))break;
    }
    if(!dev)fail("No OpenCL GPU with workgroup size >= 256");
    char name[256];
    CHECK(clGetDeviceInfo(dev,CL_DEVICE_NAME,sizeof name,name,NULL));
    printf("OpenCL GPU: %s | custom CNN + simulated 10-qubit VQC\n",name);
    ctx=clCreateContext(NULL,1,&dev,NULL,NULL,&rc); CHECK(rc);
    queue=clCreateCommandQueue(ctx,dev,0,&rc); CHECK(rc);
    const char *src[]={source("src/cnn.cl"),source("src/forward10.cl")};
    cl_program program=clCreateProgramWithSource(ctx,2,src,NULL,&rc); CHECK(rc);
    free((void*)src[0]); free((void*)src[1]);
    rc=clBuildProgram(program,1,&dev,"-cl-std=CL1.2",NULL,NULL);
    if(rc){
        char log[32768]={0};
        clGetProgramBuildInfo(program,dev,CL_PROGRAM_BUILD_LOG,sizeof log-1,log,NULL);
        fprintf(stderr,"%s\n",log); CHECK(rc);
    }
    conv=kernel(program,"conv");
    merge=kernel(program,"merge_features");
    center=kernel(program,"center");
    features=kernel(program,"features");
    forward10=kernel(program,"forward10");
    clReleaseProgram(program);

    FILE *file=fopen("models/v5.f32","rb");
    if(!file || fread(weights,1,sizeof weights,file)!=sizeof weights || fgetc(file)!=EOF)fail("Invalid models/v5.f32");
    fclose(file);
    cursor=weights;
    for(int i=0;i<12;i++)load_conv(i);
    head=take(25);
    if(!baseline){
        FILE *f=fopen("models/center_v6.f32","rb");
        if(!f||fread(head,4,25,f)!=25||fgetc(f)!=EOF)fail("Missing or incorrect V6 head");
        fclose(f);
        for(int j=0;j<25;j++)if(!isfinite(head[j]))fail("Invalid V6 weights");
    }
    layer[12]=buffer(25*4,head);
    gamma=take(FEATURES); beta=take(FEATURES);
    w1=take(96*FEATURES); b1=take(96);
    w2=take(10*96); b2=take(10);
    circuit_init(take(90));
    readout=take(9); bias=take(3);
    if(cursor!=weights+sizeof weights/4)fail("Model layout mismatch");
    // Peak tensor is the merge (72 channels at one-sixteenth area).
    for(int i=0;i<6;i++)tmp[i]=buffer(MAX_PIXELS*5*4,NULL);
    output=buffer(LIMIT*FEATURES*4,NULL);
}
void model_close(void){
    for(int i=0;i<13;i++)clReleaseMemObject(layer[i]);
    for(int i=0;i<6;i++)clReleaseMemObject(tmp[i]);
    clReleaseMemObject(output); clReleaseMemObject(angles); clReleaseMemObject(rot);
    clReleaseMemObject(perm); clReleaseMemObject(saved); clReleaseMemObject(measure);
    clReleaseKernel(conv); clReleaseKernel(merge); clReleaseKernel(center);
    clReleaseKernel(features); clReleaseKernel(forward10);
    clReleaseCommandQueue(queue); clReleaseContext(ctx);
}
static void block(int i,int src,int dest,int skip,int w,int h,int n,int stride){
    int ci=i==10?18:(channels[i]+3)/4,co=channels[i+1]/4,residual=skip>=0;
    cl_mem other=tmp[residual?skip:src];
    ARG(conv,0,tmp[src]); ARG(conv,1,tmp[dest]); ARG(conv,2,layer[i]); ARG(conv,3,other);
    ARG(conv,4,w); ARG(conv,5,h); ARG(conv,6,ci); ARG(conv,7,co);
    ARG(conv,8,stride); ARG(conv,9,residual);
    run(conv,w/stride,h/stride,n*co);
}
static void encode(const Byte *pixels,int w,int h,int n){
    static float input[MAX_PIXELS*4];
    if(w<=0||h<=0||n<=0||w%8||h%8||w>MAX_EDGE||h>MAX_EDGE||n>MAX_PIXELS/(w*h))
        fail("Invalid CNN tensor size");
    for(int i=0;i<w*h*n;i++)for(int j=0;j<3;j++)input[4*i+j]=pixels[3*i+j]/127.5f-1.f;
    CHECK(clEnqueueWriteBuffer(queue,tmp[0],CL_TRUE,0,w*h*n*16,input,0,NULL,NULL));
    block(0,0,1,-1,w,h,n,2);
    block(1,1,0,-1,w/2,h/2,n,1);
    block(2,0,1,-1,w/2,h/2,n,2);
    w/=4; h/=4;
    block(3,1,0,-1,w,h,n,1);
    block(4,0,2, 1,w,h,n,1);  // b
    block(5,2,0,-1,w,h,n,2);
    block(6,0,1,-1,w/2,h/2,n,1);
    block(7,1,3, 0,w/2,h/2,n,1);
    block(8,3,1,-1,w/2,h/2,n,1);
    block(9,1,4, 3,w/2,h/2,n,1); // c
    ARG(merge,0,tmp[2]); ARG(merge,1,tmp[4]); ARG(merge,2,tmp[5]);
    ARG(merge,3,w); ARG(merge,4,h);
    run(merge,w,h,n);
    block(10,5,0,-1,w,h,n,1);
    block(11,0,1,-1,w,h,n,1); // d
}
void copy_head(float *dest){memcpy(dest,head,25*sizeof(float));}
void center_features(const Byte *data,int w,int h,int batch,float *out){
    encode(data,w,h,batch);
    read_back(tmp[1],out,(size_t)batch*w*h/16*24*sizeof(float));
}
void detect_heat(const Byte *bgr,int w,int h,float *heat){
    encode(bgr,w,h,1);
    ARG(center,0,tmp[1]); ARG(center,1,layer[12]); ARG(center,2,output);
    run(center,w*h/16,1,1);
    read_back(output,heat,w*h/16*4);
}
static float dot(const float *a,const float *b,int n){
    double s=0;
    for(int i=0;i<n;i++)s+=(double)a[i]*b[i];
    return (float)s;
}
static void project(float *x,float *theta){
    double mean=0,var=0;
    for(int i=0;i<FEATURES;i++)mean+=x[i];
    mean/=FEATURES;
    for(int i=0;i<FEATURES;i++)var+=(x[i]-mean)*(x[i]-mean);
    double inv=1/sqrt(var/FEATURES+1e-5);
    for(int i=0;i<FEATURES;i++)x[i]=(float)((x[i]-mean)*inv)*gamma[i]+beta[i];
    float hidden[96];
    for(int i=0;i<96;i++)hidden[i]=fmaxf(0,b1[i]+dot(x,w1+i*FEATURES,FEATURES));
    for(int i=0;i<10;i++)theta[i]=1.65f*tanhf(b2[i]+dot(hidden,w2+i*96,96));
}
void verify_patches(const Byte *bgr,Detections *r,float threshold){
    int n=r->count;
    if(!n)return;
    static float feat[LIMIT][FEATURES],theta[LIMIT][10],z[LIMIT][256][4];
    encode(bgr,48,48,n);
    ARG(features,0,tmp[4]); ARG(features,1,tmp[1]); ARG(features,2,output);
    run(features,FEATURES,n,1);
    read_back(output,feat,n*sizeof feat[0]);
    for(int b=0;b<n;b++)project(feat[b],theta[b]);
    CHECK(clEnqueueWriteBuffer(queue,angles,CL_TRUE,0,n*sizeof theta[0],theta,0,NULL,NULL));
    ARG(forward10,0,angles); ARG(forward10,1,rot); ARG(forward10,2,perm);
    ARG(forward10,3,saved); ARG(forward10,4,measure);
    size_t local=256,global=local*n;
    CHECK(clEnqueueNDRangeKernel(queue,forward10,1,NULL,&global,&local,0,NULL,NULL));
    read_back(measure,z,n*sizeof z[0]);
    for(int b=0;b<n;b++){
        Box *box=&r->box[b];
        float v[3]={0},sum=0;
        for(int i=0;i<256;i++)for(int j=0;j<3;j++)v[j]+=z[b][i][j];
        for(int j=0;j<3;j++){
            box->score[j]=bias[j]+dot(readout+j*3,v,3);
            if(box->score[j]>box->score[box->label])box->label=j;
        }
        float peak=box->score[box->label];
        for(int j=0;j<3;j++)sum+=(box->score[j]=expf(box->score[j]-peak));
        for(int j=0;j<3;j++)box->score[j]/=sum;
        box->pass=box->label==2 && box->score[2]>=threshold;
        r->accepted+=box->pass;
    }
}
