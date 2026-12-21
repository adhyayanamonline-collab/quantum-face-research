#include "v6.h"

static int clamp(int x,int n){return x<0?0:x>=n?n-1:x;}
static int nearest(double x){return (int)nearbyint(x);}

// Separable area resampling, with replicated right/bottom padding to stride 8.
static void area(const Byte *src,int w,int h,Byte *out,int W,int H,int stride){
    double sx=(double)w/W,sy=(double)h/H;
    float row[3*MAX_EDGE];
    for(int y=0;y<H;y++){
        double y0=y*sy,y1=(y+1)*sy;
        memset(row,0,sizeof row);
        for(int iy=(int)y0;iy<ceil(y1)&&iy<h;iy++){
            float wy=(float)((fmin(y1,iy+1)-fmax(y0,iy))/sy);
            for(int x=0;x<W;x++){
                double x0=x*sx,x1=(x+1)*sx;
                float v[3]={0};
                for(int ix=(int)x0;ix<ceil(x1)&&ix<w;ix++){
                    float wx=(float)((fmin(x1,ix+1)-fmax(x0,ix))/sx);
                    const Byte *p=src+((size_t)iy*w+ix)*3;
                    for(int c=0;c<3;c++)v[c]+=p[c]*wx;
                }
                for(int c=0;c<3;c++)row[3*x+c]+=v[c]*wy;
            }
        }
        Byte *d=out+y*stride*3;
        for(int i=0;i<W*3;i++)d[i]=(Byte)nearest(row[i]);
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
    area(bgr,w,h,small,r->w,r->h,pw);
    detect_heat(small,pw,ph,heat);
    components(heat,pw/4,ph/4,level,r);
    for(int i=0;i<r->count;i++){
        r->box[i].scale=edge;
        patch(small,r->w,r->h,pw,r->box[i],patches+i*48*48*3);
    }
    verify_patches(patches,r,cut);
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
