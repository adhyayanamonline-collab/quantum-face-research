#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include "v6.h"

// Evaluation only. One-to-one matches to WIDER rectangles using the same
// approximate inset as the preview. This is a diagnostic, not WIDER AP.
enum { CAP=4096 };
typedef struct { int x,y,w,h,invalid; } Face;
static Face gt[CAP];
static int count;
typedef struct {int images,targets,raw,boxes,hits,passed,correct;} Totals;
void fail(const char *why){fprintf(stderr,"Error: %s\n",why);exit(1);}
static double overlap(Box p,Face f,double sx,double sy){
    double dx=fmax(0,p.side-15)*.24,dy=fmax(0,p.side-15)*.18;
    double l=(p.x+dx)*sx,t=(p.y+dy)*sy,r=(p.x+p.side-dx)*sx,b=(p.y+p.side-dy)*sy;
    double u=fmax(0,fmin(r,f.x+f.w)-fmax(l,f.x)),v=fmax(0,fmin(b,f.y+f.h)-fmax(t,f.y));
    return u*v/((r-l)*(b-t)+f.w*f.h-u*v);
}
static void score(const Detections *d,int w,int h,Totals *s){
    s->images++;s->raw+=d->raw;
    for(int i=0;i<count;i++)if(!gt[i].invalid)s->targets++;
    int used[CAP]={0};
    for(int pass=1;pass>=0;pass--)for(int i=0;i<d->count;i++){
        Box b=d->box[i];
        if(b.pass!=pass)continue;
        int match=-1,ignore=0;
        double best=.30;
        for(int j=0;j<count;j++){
            double o=overlap(b,gt[j],(double)w/d->w,(double)h/d->h);
            if(gt[j].invalid){if(o>=.30)ignore=1;continue;}
            if(!used[j]&&o>=best){match=j;best=o;}
        }
        if(match<0&&ignore)continue;
        s->boxes++;s->passed+=pass;
        if(match>=0){used[match]=1;s->hits++;s->correct+=pass;}
    }
}
int wmain(int argc,wchar_t **argv){
    if(argc!=4)fail("CheckV6.exe WIDER_RAW_DIR offset stride");
    int offset=_wtoi(argv[2]),stride=_wtoi(argv[3]);
    if(offset<0||stride<1||offset>=stride)fail("Invalid sampling interval");
    wchar_t path[2048];
    swprintf(path,2048,L"%ls\\wider_face_split\\wider_face_val_bbx_gt.txt",argv[1]);
    FILE *fp=_wfopen(path,L"r");
    if(!fp)fail("Missing WIDER validation labels");
    const char *names[]={"base_65","base_55","base_multi55","base_multi65","mined_55","mined_65","mined_multi55","mined_multi65"};
    Totals stats[8]={0};
    for(int run=0;run<2;run++){
        rewind(fp);
        model_init(!run);
        char line[2048];
        int index=-1;
        while(fgets(line,sizeof line,fp)){
            if(!strstr(line,".jpg"))continue;
            index++;
            line[strcspn(line,"\r\n")]=0;
            if(swprintf(path,2048,L"%ls\\WIDER_val\\images\\%hs",argv[1],line)<0)fail("Path too long");
            if(!fgets(line,sizeof line,fp)||sscanf(line,"%d",&count)!=1||count<0||count>CAP)fail("Bad label count");
            for(int j=0;j<count;j++){
                Face *f=&gt[j];
                if(!fgets(line,sizeof line,fp)||sscanf(line,"%d%d%d%d%*d%*d%*d%d",&f->x,&f->y,&f->w,&f->h,&f->invalid)!=5)fail("Bad annotation");
                if(f->w<=0||f->h<=0)f->invalid=1;
            }
            if(index%stride!=offset)continue;
            int w,h;
            Byte *image=load_image(path,&w,&h);
            for(int mode=run*4;mode<run*4+4;mode++){
                Detections d;
                predict(image,w,h,256,mode%4>=2,mode==0||mode==3||mode==5||mode==7?.65f:.55f,.90f,&d);
                score(&d,w,h,&stats[mode]);
            }
            free(image);
        }
        model_close();
    }
    fclose(fp);
    if(!stats[0].images)fail("No samples");
    puts("mode,images,gt,raw,boxes,matched,passed,matched_passes");
    for(int i=0;i<8;i++){
        Totals s=stats[i];
        printf("%s,%d,%d,%d,%d,%d,%d,%d\n",names[i],s.images,s.targets,s.raw,s.boxes,s.hits,s.passed,s.correct);
    }
    return 0;
}
