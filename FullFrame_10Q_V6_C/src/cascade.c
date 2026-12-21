#include "v6.h"
#include <emmintrin.h>

static int clamp(int x,int n){return x<0?0:x>=n?n-1:x;}
static int nearest(double x){return (int)nearbyint(x);}

// The x/y overlap weights depend on grid dimensions only. Compute them once
// per axis instead of using ceil, min and max inside every pixel loop.
typedef struct {
    int start[MAX_EDGE+1],first[MAX_EDGE];
    float weight[16384+2*MAX_EDGE];
} Axis;
static void axis(Axis *a,int input,int out){
    int k=0;
    double step=(double)input/out;
    for(int j=0;j<out;j++){
        double x=j*step,y=(j+1)*step;
        a->start[j]=k;
        a->first[j]=(int)x;
        for(int i=(int)x;i<ceil(y)&&i<input;i++)
            a->weight[k++]=(float)((fmin(y,i+1)-fmax(x,i))/step);
    }
    a->start[out]=k;
}
static void area(const Byte *src,int w,int h,Byte *out,int W,int H,int stride){
    static Axis ax,ay;
    if(w<1||h<1||w>16384||h>16384)fail("Unsupported input dimensions");
    axis(&ax,w,W);axis(&ay,h,H);
    float row[3*MAX_EDGE],horizontal[3*MAX_EDGE];
    int last=-1;
    for(int y=0;y<H;y++){
        memset(row,0,sizeof row);
        int iy=ay.first[y];
        for(int ky=ay.start[y];ky<ay.start[y+1];ky++,iy++){
            // A row straddling adjacent output bands can be reused exactly.
            if(iy!=last){
                const Byte *line=src+(size_t)iy*w*3;
                for(int x=0;x<W;x++){
                    float b=0,g=0,r=0;
                    const Byte *p=line+ax.first[x]*3;
                    for(int k=ax.start[x];k<ax.start[x+1];k++,p+=3){
                        float a=ax.weight[k];
                        b+=p[0]*a; g+=p[1]*a; r+=p[2]*a;
                    }
                    horizontal[3*x]=b;horizontal[3*x+1]=g;horizontal[3*x+2]=r;
                }
                last=iy;
            }
            float wy=ay.weight[ky];
            for(int i=0;i<W*3;i++)row[i]+=horizontal[i]*wy;
        }
        Byte *d=out+y*stride*3;
        int i=0;
        for(;i+16<=W*3;i+=16){
            __m128i a=_mm_cvtps_epi32(_mm_loadu_ps(row+i));
            __m128i b=_mm_cvtps_epi32(_mm_loadu_ps(row+i+4));
            __m128i c=_mm_cvtps_epi32(_mm_loadu_ps(row+i+8));
            __m128i e=_mm_cvtps_epi32(_mm_loadu_ps(row+i+12));
            _mm_storeu_si128((__m128i*)(d+i),_mm_packus_epi16(_mm_packs_epi32(a,b),_mm_packs_epi32(c,e)));
        }
        for(;i<W*3;i++)d[i]=(Byte)nearest(row[i]);
        for(int x=W;x<stride;x++)memcpy(d+x*3,d+(W-1)*3,3);
    }
    for(int y=H;y%8;y++)memcpy(out+y*stride*3,out+(H-1)*stride*3,stride*3);
}

// Match warpAffine's 10-bit coordinate rounding and 5-bit interpolation table.
static void patch(const Byte *src,int w,int h,int stride,Box box,Byte *out){
    double scale=48.0/box.side, inv=1.0/(float)scale;
    double tx=-(float)(-box.x*scale)*inv,ty=-(float)(-box.y*scale)*inv;
    for(int y=0;y<48;y++){
        int v=(nearest((ty+y*inv)*1024)+16)>>5;
        int dy=v&31,y0=clamp(v>>5,h),y1=clamp((v>>5)+1,h);
        for(int x=0;x<48;x++){
            int u=(nearest(tx*1024)+nearest(x*inv*1024)+16)>>5;
            int dx=u&31,x0=clamp(u>>5,w),x1=clamp((u>>5)+1,w);
            for(int c=0;c<3;c++){
                int a=src[(y0*stride+x0)*3+c]*(32-dx)+src[(y0*stride+x1)*3+c]*dx;
                int b=src[(y1*stride+x0)*3+c]*(32-dx)+src[(y1*stride+x1)*3+c]*dx;
                *out++=(Byte)((a*(32-dy)+b*dy+512)>>10);
            }
        }
    }
}

static void components(float *heat,int w,int h,float level,Detections *r){
    int q[MAX_EDGE*MAX_EDGE/16];
    for(int start=0;start<w*h;start++){
        if(heat[start]<level)continue;
        int l=w,t=h,right=0,bottom=0,n=1;
        float peak=heat[start];
        q[0]=start;
        heat[start]=0;
        for(int i=0;i<n;i++){
            int x=q[i]%w,y=q[i]/w;
            if(x<l)l=x;
            if(y<t)t=y;
            if(x>right)right=x;
            if(y>bottom)bottom=y;
            for(int yy=y-1;yy<=y+1;yy++)for(int xx=x-1;xx<=x+1;xx++){
                if(xx<0||xx>=w||yy<0||yy>=h)continue;
                int j=yy*w+xx;
                if(heat[j]>=level){
                    peak=fmaxf(peak,heat[j]);
                    q[n++]=j; heat[j]=0;
                }
            }
        }
        if(n<2||peak<.44f)continue;
        int cx=(l+right+1)*2,cy=(t+bottom+1)*2;
        if(cx>=r->w||cy>=r->h)continue;
        int side=nearest((fmax(right-l,bottom-t)+.35)*11);
        if(side<15)side=15;
        int k=r->count;
        while(k>0 && peak>r->box[k-1].peak){
            if(k<LIMIT)r->box[k]=r->box[k-1];
            k--;
        }
        if(k<LIMIT){
            r->box[k]=(Box){cx-side/2,cy-side/2,side,peak,{0},0,0};
            if(r->count<LIMIT)r->count++;
        }
    }
}

// Keep each crop in its own sampling grid for the frozen VQC. Convert the
// scored boxes to one grid before suppressing cross-scale duplicates.
static void one_scale(const Byte *bgr,int w,int h,int edge,float level,float cut,Detections *r){
    static Byte small[MAX_EDGE*MAX_EDGE*3],patches[LIMIT*48*48*3];
    static float heat[MAX_EDGE*MAX_EDGE/16];
    memset(r,0,sizeof *r);
    double ratio=edge/fmax(w,h);
    r->w=nearest(fmax(1,w*ratio)); r->h=nearest(fmax(1,h*ratio));
    int pw=(r->w+7)&~7,ph=(r->h+7)&~7;
    STAMP(ta);
    area(bgr,w,h,small,r->w,r->h,pw);
    ELAPSED(stage_area,ta);
    STAMP(tc);
    detect_heat(small,pw,ph,heat);
    ELAPSED(stage_cnn,tc);
    STAMP(tv);
    components(heat,pw/4,ph/4,level,r);
    for(int i=0;i<r->count;i++){
        r->box[i].scale=edge;
        patch(small,r->w,r->h,pw,r->box[i],patches+i*48*48*3);
    }
    verify_patches(patches,r,cut);
    ELAPSED(stage_verify,tv);
    r->raw=r->count;
}
static int higher(const Box *a,const Box *b){
    if(a->pass!=b->pass)return a->pass>b->pass;
    if(a->pass && a->score[2]!=b->score[2])return a->score[2]>b->score[2];
    return a->peak>b->peak;
}
static int duplicate(Box a,Box b){
    double w=fmin(a.x+a.side,b.x+b.side)-fmax(a.x,b.x);
    double h=fmin(a.y+a.side,b.y+b.side)-fmax(a.y,b.y);
    if(w<=0||h<=0)return 0;
    double intersection=w*h;
    double iou=intersection/(a.side*a.side+b.side*b.side-intersection);
    double dx=a.x-b.x+(a.side-b.side)*.5,dy=a.y-b.y+(a.side-b.side)*.5;
    double near=.25*fmax(a.side,b.side);
    return iou>=.34 || (dx*dx+dy*dy<near*near && fmin(a.side,b.side)>.3*fmax(a.side,b.side));
}
void predict(const Byte *bgr,int w,int h,int edge,int multi,float level,float cut,Detections *r){
    if(!multi){one_scale(bgr,w,h,edge,level,cut,r);return;}
    int scales[]={8*nearest(edge*.625/8),edge,(int)fmin(MAX_EDGE,8*nearest(edge*1.75/8))};
    int longest=scales[2];
    memset(r,0,sizeof *r);
    r->w=nearest(fmax(1,w*(longest/fmax(w,h))));
    r->h=nearest(fmax(1,h*(longest/fmax(w,h))));
    Box all[3*LIMIT];
    for(int s=0;s<3;s++){
        if(s&&scales[s]==scales[s-1])continue;
        Detections d;
        one_scale(bgr,w,h,scales[s],level,cut,&d);
        for(int i=0;i<d.count;i++){
            Box b=d.box[i];
            double cx=(b.x+b.side*.5)*r->w/d.w,cy=(b.y+b.side*.5)*r->h/d.h;
            b.side=nearest((double)b.side*longest/scales[s]);
            b.x=nearest(cx-b.side*.5);b.y=nearest(cy-b.side*.5);
            int pos=r->raw++;
            while(pos>0 && higher(&b,&all[pos-1])){all[pos]=all[pos-1];pos--;}
            all[pos]=b;
        }
    }
    for(int i=0;i<r->raw && r->count<LIMIT;i++){
        int suppress=0;
        for(int j=0;j<r->count;j++){
            if(duplicate(all[i],r->box[j])){suppress=1;break;}
        }
        if(!suppress){
            r->box[r->count++]=all[i];
            r->accepted+=all[i].pass;
        }
    }
}
