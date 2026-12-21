#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include "v6.h"

void open_media(const wchar_t *file,int camera,int realtime);
Byte *next_frame(int *w,int *h);
int preview(const Byte *bgr,int w,int h,const Detections *r,float *cut,double fps);
void close_media(void);
void video_start(int realtime);
Byte *video_take(int *w,int *h);
void video_stop(int n,double elapsed);
void fail(const char *message){fprintf(stderr,"Error: %s\n",message);exit(1);}
static double seconds(void){
    LARGE_INTEGER t,f;
    QueryPerformanceFrequency(&f); QueryPerformanceCounter(&t);
    return (double)t.QuadPart/f.QuadPart;
}
double wall_time(void){return seconds();}
double stage_decode,stage_resize,stage_area,stage_cnn,stage_verify;
static const char *labels[]={"non-face","partial","full"};
static void trace(FILE *file,int index,const Detections *r){
    if(index)fputs(",\n",file);
    fputc('[',file);
    for(int i=0;i<r->count;i++){
        const Box *p=&r->box[i];
        if(i)fputc(',',file);
        fprintf(file,"{\"box\":[%d,%d,%d],\"scores\":[%.9g,%.9g,%.9g],"
                     "\"label\":\"%s\",\"accepted\":%s,\"peak\":%.9g,\"input\":[%d,%d],\"scale\":%d}",
                p->x,p->y,p->side,p->score[0],p->score[1],p->score[2],labels[p->label],
                p->pass?"true":"false",p->peak,r->w,r->h,p->scale);
    }
    fputc(']',file);
}
static FILE *open_samples(const wchar_t *path){
    FILE *fp=_wfopen(path,L"rb");
    if(!fp)fail("Cannot open sample file");
    Byte header[10];
    if(fread(header,1,10,fp)!=10||memcmp(header,"\x93NUMPY\x01\x00",8))fail("Expected a V5 NPY v1 file");
    char text[1024]={0};
    int len=header[8]+256*header[9];
    if(len>=1024||fread(text,1,len,fp)!=(size_t)len||!strstr(text,"(120, 540, 960, 3)")||
       !strstr(text,"'|u1'")||!strstr(text,"False"))fail("Expected V5 samples (120,540,960,3) uint8");
    return fp;
}
static double number(const wchar_t *s){
    wchar_t *end;
    double d=wcstod(s,&end);
    if(s==end||*end||!isfinite(d)||fabs(d)>2147483647)fail("Invalid numerical argument");
    return d;
}
static int integer(const wchar_t *s){
    double d=number(s);
    if(d<0 || d!=floor(d))fail("Expected a non-negative integer");
    return (int)d;
}
int wmain(int argc,wchar_t **argv){
    const wchar_t *image=NULL,*video=NULL,*samples=NULL,*json=NULL;
    int camera=0,limit=0,edge=0,headless=0,multi=1,base=0,realtime=0;
    float level=.65f,cut=.90f;
    for(int i=1;i<argc;i++){
        const wchar_t *key=argv[i];
        if(!wcscmp(key,L"--help")){
            puts("V6 [--camera 0 | --video FILE | --image FILE | --npy V5_SAMPLES] [--width 128|160|192|256|320|384|448|512]\n"
                 "   [--realtime | --all-frames] [--single] [--base-head] [--detector 0.65] [--threshold 0.90] [--frames N] [--headless] [--json NEW_FILE]");
            return 0;
        }
        if(!wcscmp(key,L"--headless")){headless=1;continue;}
        if(!wcscmp(key,L"--realtime")){realtime=1;continue;}
        if(!wcscmp(key,L"--all-frames")){realtime=0;continue;}
        if(!wcscmp(key,L"--single")){multi=0;continue;}
        if(!wcscmp(key,L"--base-head")){base=1;continue;}
        if(++i>=argc)fail("Missing argument. See --help");
        if(!wcscmp(key,L"--camera"))camera=integer(argv[i]);
        else if(!wcscmp(key,L"--image"))image=argv[i];
        else if(!wcscmp(key,L"--video"))video=argv[i];
        else if(!wcscmp(key,L"--npy"))samples=argv[i];
        else if(!wcscmp(key,L"--json"))json=argv[i];
        else if(!wcscmp(key,L"--width"))edge=integer(argv[i]);
        else if(!wcscmp(key,L"--frames"))limit=integer(argv[i]);
        else if(!wcscmp(key,L"--threshold"))cut=(float)number(argv[i]);
        else if(!wcscmp(key,L"--detector"))level=(float)number(argv[i]);
        else fail("Unknown option. See --help");
    }
    if(!!video+!!samples+!!image>1)fail("Choose one input");
    if(realtime&&!video)fail("--realtime requires a video");
    if(realtime&&json){puts("JSON requested, processing every frame.");realtime=0;}
    if(!edge)edge=(video||samples||image)?256:192;
    if(edge!=128&&edge!=160&&edge!=192&&edge!=256&&edge!=320&&edge!=384&&edge!=448&&edge!=512)fail("Invalid --width");
    if(level<.1f||level>.95f||cut<=0||cut>=1)fail("Detector must be 0.1..0.95, threshold must be between 0 and 1");
    int w=960,h=540;
    Byte *still=image?load_image(image,&w,&h):NULL;
    FILE *fp=samples?open_samples(samples):NULL;
    FILE *report=json?_wfopen(json,L"wbx"):NULL;
    if(json&&!report)fail("Cannot create JSON. Use a new output path");
    if(report)fputs("[\n",report);
    // Locate weights and kernels alongside the EXE, keeping caller-relative input paths.
    wchar_t path[32768];
    if(!GetModuleFileNameW(NULL,path,32768))fail("Cannot locate executable");
    wchar_t *last=wcsrchr(path,L'\\');
    if(!last)fail("Invalid path");
    *last=0;
    wchar_t absolute[32768];
    if(video){
        DWORD size=GetFullPathNameW(video,32768,absolute,NULL);
        if(!size||size>=32768)fail("Invalid video path");
        video=absolute;
    }
    if(!SetCurrentDirectoryW(path))fail("Cannot locate project");
    model_init(base);
    printf("V6 | %s | %s | ",base?"V5 head":"mined head",multi?"multi-scale":"single scale");
    if(!fp&&!still)open_media(video,camera,realtime);
    printf("Long edge %d  CNN %.3f  VQC %.3f\n",edge,level,cut);
    int raw=0,n=0,count=0,passed=0,classes[3]={0};
    static Byte frame[960*540*3];
    double show=0,start=seconds();
    if(video){puts(realtime?"Paced playback, skipping late frames":"Processing every video frame");video_start(realtime);}
    while(!limit||n<limit){
        Byte *data=frame;
        if(fp){
            if(n==120)break;
            if(fread(frame,1,sizeof frame,fp)!=sizeof frame)fail("Short sample file");
        }
        else if(still)data=still;
        else if(!(data=video?video_take(&w,&h):next_frame(&w,&h)))break;
        Detections r;
        predict(data,w,h,edge,multi,level,cut,&r);
        raw+=r.raw;
        if(report)trace(report,n,&r);
        count+=r.count; passed+=r.accepted;
        for(int i=0;i<r.count;i++)classes[r.box[i].label]++;
        n++;
        double tshow=seconds();
        if(!still&&!headless&&!preview(data,w,h,&r,&cut,n/(seconds()-start)))break;
        show+=seconds()-tshow;
        if(still){
            if(!headless){
                float previous=cut;
                while(preview(data,w,h,&r,&cut,0)){
                    if(cut!=previous){
                        predict(data,w,h,edge,multi,level,cut,&r);
                        previous=cut;
                    }
                    Sleep(35);
                }
            }
            break;
        }
        if(n%100==0){printf("%d frames | CNN %d | VQC passed %d\n",n,count,passed);fflush(stdout);}
    }
    double elapsed=seconds()-start;
    if(video)video_stop(n,elapsed);
    printf("Before suppression %d | ",raw);
    printf("Frames %d | CNN %d | non-face %d partial %d full %d | VQC passed %d | %.2f FPS\n",
           n,count,classes[0],classes[1],classes[2],passed,n/elapsed);
    if(n){
        double ms=1000.0/n;
        printf("ms per decoded frame (overlapped): decode %.2f  video resize %.2f | ms per analyzed frame: pyramid %.2f  CNN %.2f  verify %.2f  preview %.2f\n",
               stage_decode*ms,stage_resize*ms,stage_area*ms,stage_cnn*ms,stage_verify*ms,show*ms);
    }
    if(report){fputs("\n]\n",report);if(ferror(report)||fclose(report))fail("JSON write failed");}
    if(fp)fclose(fp);
    else close_media();
    free(still);
    model_close();
    return n?0:1;
}
