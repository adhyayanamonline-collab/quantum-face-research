#include "v6.h"
// Native training of the 1x1 center convolution. All other weights stay frozen.
enum { D=25, BATCH=32, SIDE=64, CELLS=256, PIX=64*64*3 };
static float original[D], trained[D], features[MAX_PIXELS/16*24];
static Byte images[BATCH*PIX];
static double matrix[D][D+1];
static int anchors,hard[2],seen[2];
static FILE *logfile;
void fail(const char *why){fprintf(stderr,"Error: %s\n",why);exit(1);}

static FILE *array(const char *path,const char *shape,const char *type){
    FILE *fp=fopen(path,"rb");
    unsigned char h[10];
    char desc[512]={0};
    if(!fp||fread(h,1,10,fp)!=10||memcmp(h,"\x93NUMPY\x01\x00",8))fail(path);
    int n=h[8]+256*h[9];
    if(n>=512||fread(desc,1,n,fp)!=(size_t)n||!strstr(desc,shape)||!strstr(desc,type)||!strstr(desc,"False"))fail(path);
    return fp;
}
static void get(FILE *fp,void *buf,size_t size){
    if(fread(buf,1,size,fp)!=size)fail("Truncated training data");
}
static float logit(const float *x,const float *head){
    float v=head[24];
    for(int k=0;k<24;k++)v+=x[k]*head[k];
    return v;
}
// Accumulate normal equations for a regularized correction to the V5 logits.
static void sample(const float *x,double target,double weight){
    for(int i=0;i<D;i++){
        double a=weight*(i==24?1:x[i]);
        for(int j=0;j<D;j++)matrix[i][j]+=a*(j==24?1:x[j]);
        matrix[i][D]+=a*target;
    }
}
static void train_faces(int count,const char *path,const char *labels,const char *shape,const char *mask){
    FILE *f=array(path,shape,"|u1"),*g=array(labels,mask,"|u1");
    Byte centers[BATCH*CELLS];
    for(int i=0;i<count;i+=BATCH){
        get(f,images,sizeof images);get(g,centers,sizeof centers);
        center_features(images,64,64,BATCH,features);
        for(int b=0;b<BATCH;b++){
            float *data=features+b*CELLS*24;
            int outside=-1,positive=0;
            float best=-1e9f;
            for(int j=0;j<CELLS;j++){
                const float *x=data+j*24;
                float v=logit(x,original);
                if(centers[b*CELLS+j]){
                    if(v>-.8f && positive<6){
                        // Preserve teacher responses and nudge borderline true centers upward.
                        sample(x,v<1.0f?.12:0,1);
                        positive++;anchors++;
                    }
                }else if(v>best){best=v;outside=j;}
            }
            if(outside>=0)sample(data+outside*24,0,.8);
        }
    }
    fclose(f);fclose(g);
    printf("Anchored %d training images from %s\n",count,path);fflush(stdout);
}
// A proposal needs two adjacent high cells. Use the strongest such pair
// per negative window, so a large connected component cannot dominate.
static float strongest(const float *data,const float *head,int w,int h,int *a,int *b){
    float z[32*24],best=-1e9f;
    for(int j=0;j<w*h;j++)z[j]=logit(data+24*j,head);
    for(int y=0;y<h;y++)for(int x=0;x<w;x++){
        int i=y*w+x;
        for(int dy=0;dy<=1;dy++)for(int dx=dy?-1:1;dx<=1;dx++){
            if(y+dy>=h||x+dx<0||x+dx>=w)continue;
            int j=i+dy*w+dx;
            float v=fminf(z[i],z[j]);
            if(v>best){best=v;*a=i;*b=j;}
        }
    }
    return best;
}
static void mine(int n,int kind,const int *ids){
    center_features(images,64,64,n,features);
    for(int b=0;b<n;b++){
        const float *data=features+b*CELLS*24;
        int a=0,c=0;
        float v=strongest(data,original,16,16,&a,&c);
        seen[kind]++;
        if(v<0)continue; // both cells at least 0.50
        hard[kind]++;
        fprintf(logfile,"%s,%d,%d,%d,%.7f\n",kind?"fragment":"background",ids[b],a,c,1/(1+exp(-v)));
        double correction=-fmin(2.5,v+1.15);
        sample(data+24*a,correction,2);
        sample(data+24*c,correction,2);
    }
}
static void backgrounds(void){
    FILE *fp=array("work/background.npy","(10240, 64, 64, 3)","|u1");
    for(int i=0;i<10240;i+=BATCH){
        int ids[BATCH];
        for(int j=0;j<BATCH;j++)ids[j]=i+j;
        get(fp,images,sizeof images);
        mine(BATCH,0,ids);
    }
    fclose(fp);
    printf("Mined %d/%d backgrounds\n",hard[0],seen[0]);fflush(stdout);
}
// Only a small region of a labeled full-face crop is enlarged. Each contains
// at most part of the original face. These are proxies, not part annotations.
static void fragment(const Byte *src,Byte *dst,int id){
    static const int origin[6][2]={{1,14},{29,14},{8,8},{22,8},{14,26},{14,0}};
    int x0=origin[id%6][0],y0=origin[id%6][1];
    for(int y=0;y<64;y++)for(int x=0;x<64;x++){
        float u=x*17.f/63,v=y*17.f/63;
        int a=(int)u,b=(int)v;
        float dx=u-a,dy=v-b;
        const Byte *p=src+((y0+b)*48+x0+a)*3;
        for(int k=0;k<3;k++,p++){
            float t=p[0]+dx*(p[3]-p[0]),q=p[144]+dx*(p[147]-p[144]);
            *dst++=(Byte)(t+dy*(q-t)+.5f);
        }
    }
}
static void fragments(void){
    FILE *f=array("work/train_images.npy","(16872, 48, 48, 3)","|u1");
    FILE *y=array("work/train_labels.npy","(16872,)","<i4");
    int ids[BATCH],n=0;
    for(int i=0;i<16872;i++){
        int label;Byte src[48*48*3];
        get(f,src,sizeof src);get(y,&label,4);
        if(label!=2)continue;
        fragment(src,images+n*PIX,i);
        ids[n++]=i;
        if(n==BATCH){mine(n,1,ids);n=0;}
    }
    if(n)mine(n,1,ids);
    fclose(f);fclose(y);
    printf("Mined %d/%d enlarged fragments\n",hard[1],seen[1]);fflush(stdout);
}
static void solve(void){
    // Ridge penalty on the change in kernel weights. Gauss-Jordan elimination.
    for(int j=0;j<D;j++)matrix[j][j]+=j==24?30:150;
    for(int j=0;j<D;j++){
        double pivot=matrix[j][j];
        if(!(pivot>1e-10))fail("Singular training matrix");
        for(int k=j;k<=D;k++)matrix[j][k]/=pivot;
        for(int i=0;i<D;i++)if(i!=j){
            double scale=matrix[i][j];
            for(int k=j;k<=D;k++)matrix[i][k]-=scale*matrix[j][k];
        }
    }
    for(int j=0;j<D;j++){
        trained[j]=original[j]+(float)matrix[j][D];
        if(!isfinite(trained[j]))fail("Invalid optimized weight");
    }
}
static void compare(const char *name,int n,int w,int h,int *old,int *now){
    center_features(images,w,h,n,features);
    for(int b=0;b<n;b++){
        int a=0,c=0;
        float *x=features+b*w*h/16*24;
        *old+=strongest(x,original,w/4,h/4,&a,&c)>=0;
        *now+=strongest(x,trained,w/4,h/4,&a,&c)>=0;
    }
    (void)name;
}
static void evaluate(FILE *report){
    FILE *bg=array("work/bg_images.npy","(384, 96, 128, 3)","|u1");
    int before=0,after=0;
    for(int i=0;i<384;i+=8){
        get(bg,images,8*96*128*3);
        compare("background",8,128,96,&before,&after);
    }
    fclose(bg);
    fprintf(report,"background,384,%d,%d\n",before,after);
    for(int partial=0;partial<=1;partial++){
        FILE *f=array("work/val_images.npy","(4529, 48, 48, 3)","|u1");
        FILE *y=array("work/val_labels.npy","(4529,)","<i4");
        int n=0,total=0,side=partial?64:48;
        before=after=0;
        for(int i=0;i<4529;i++){
            int label;Byte src[48*48*3];
            get(f,src,sizeof src);get(y,&label,4);
            if(label!=2)continue;
            if(partial)fragment(src,images+n*PIX,i);
            else memcpy(images+n*sizeof src,src,sizeof src);
            total++;
            if(++n==BATCH){compare(NULL,n,side,side,&before,&after);n=0;}
        }
        if(n)compare(NULL,n,side,side,&before,&after);
        fclose(f);fclose(y);
        fprintf(report,"%s,%d,%d,%d\n",partial?"fragment":"full_crop",total,before,after);
    }
}
int main(void){
    model_init(1);
    copy_head(original);
    logfile=fopen("validation/mined.csv","w");
    if(!logfile)fail("Need validation directory");
    fprintf(logfile,"source,index,cell_a,cell_b,lower_pair_score\n");
    backgrounds();fragments();
    if(fclose(logfile)||!hard[0]||!hard[1])fail("Mining failed");
    train_faces(7168,"work/wider_images.npy","work/wider_centers.npy","(7168, 64, 64, 3)","(7168, 16, 16)");
    train_faces(8192,"work/celeba_images.npy","work/celeba_centers.npy","(8192, 64, 64, 3)","(8192, 16, 16)");
    solve();
    printf("Positive anchors %d. Checking held-out windows at 0.50\n",anchors);fflush(stdout);
    FILE *report=fopen("validation/windows.csv","w");
    if(!report)fail("Cannot create validation report");
    fprintf(report,"type,count,V5_proposal_windows,V6_proposal_windows\n");
    evaluate(report);
    if(fclose(report))fail("Report write failed");
    FILE *out=fopen("models/center_v6.f32","wb");
    if(!out||fwrite(trained,sizeof trained,1,out)!=1||fclose(out))fail("Cannot save head");
    puts("Saved V6 center convolution (24 weights + bias)");
    model_close();
    return 0;
}
