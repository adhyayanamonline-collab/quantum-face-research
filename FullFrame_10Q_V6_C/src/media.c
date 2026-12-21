#define WIN32_LEAN_AND_MEAN
#define COBJMACROS
#include <windows.h>
#include <mfapi.h>
#include <mfidl.h>
#include <mfreadwrite.h>
#include <limits.h>
#include "v6.h"

#define VIDEO MF_SOURCE_READER_FIRST_VIDEO_STREAM
#define HR(call) do { HRESULT status_=(call); if(FAILED(status_)){ \
    fprintf(stderr,"Windows media error 0x%08lx at %s:%d (%s)\n",status_,__FILE__,__LINE__,#call);exit(1);} }while(0)
static IMFSourceReader *reader;
static IMFMediaSource *source;
static int width,height,pitch,mirror,storage_h,initial_h,initial_w,left,top;
static Byte *pixels,*scaled;
static HWND window;
static int quit,show_all=1,change;
static void set_size(void){
    IMFMediaType *type;
    UINT64 packed;
    HR(IMFSourceReader_GetCurrentMediaType(reader,VIDEO,&type));
    HR(IMFMediaType_GetUINT64(type,&MF_MT_FRAME_SIZE,&packed));
    width=(int)(packed>>32); height=(int)(packed&0xffffffff);
    if(width<1||height<1||width>16384||height>16384)fail("Unsupported video size");
    UINT32 stride;
    if(FAILED(IMFMediaType_GetUINT32(type,&MF_MT_DEFAULT_STRIDE,&stride)))
        stride=width*4;
    pitch=(int)stride;
    // H.264 decoders may expose a padded 1088-row buffer for a 1080-row movie.
    // Respect the aperture, and preserve the initially negotiated display size
    // if the decoder later reports macroblock padding without an aperture.
    storage_h=height;
    if(!initial_w){initial_w=width;initial_h=height;}
    left=top=0;
    MFVideoArea area;
    if((SUCCEEDED(IMFMediaType_GetBlob(type,&MF_MT_MINIMUM_DISPLAY_APERTURE,(UINT8*)&area,sizeof area,NULL))||
        SUCCEEDED(IMFMediaType_GetBlob(type,&MF_MT_GEOMETRIC_APERTURE,(UINT8*)&area,sizeof area,NULL))) &&
        area.OffsetX.value>=0 && area.OffsetY.value>=0 && area.Area.cx>0 && area.Area.cy>0 &&
        area.Area.cx<=width-area.OffsetX.value && area.Area.cy<=height-area.OffsetY.value){
        left=area.OffsetX.value;top=area.OffsetY.value;
        width=area.Area.cx;height=area.Area.cy;
    }
    if(!mirror && width==initial_w && height>initial_h && height-initial_h<16 && height%16==0)
        height=initial_h;
    IMFMediaType_Release(type);
    free(pixels);
    pixels=malloc((size_t)width*height*3);
    if(!pixels)fail("Frame allocation failed");
    printf("Windows Media Foundation %dx%d%s\n",width,height,mirror?" mirrored camera":" video");
}
static void camera_reader(int camera,IMFAttributes *settings){
    IMFAttributes *attr;
    IMFActivate **list;
    UINT32 count;
    HR(MFCreateAttributes(&attr,1));
    HR(IMFAttributes_SetGUID(attr,&MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE,&MF_DEVSOURCE_ATTRIBUTE_SOURCE_TYPE_VIDCAP_GUID));
    HR(MFEnumDeviceSources(attr,&list,&count));
    IMFAttributes_Release(attr);
    if((UINT32)camera>=count)fail("Camera unavailable. Check camera permissions and --camera index");
    HR(IMFActivate_ActivateObject(list[camera],&IID_IMFMediaSource,(void**)&source));
    for(UINT32 i=0;i<count;i++)IMFActivate_Release(list[i]);
    CoTaskMemFree(list);
    HR(MFCreateSourceReaderFromMediaSource(source,settings,&reader));
    for(DWORD i=0;;i++){
        IMFMediaType *type;
        if(FAILED(IMFSourceReader_GetNativeMediaType(reader,VIDEO,i,&type)))break;
        UINT64 size=0;
        IMFMediaType_GetUINT64(type,&MF_MT_FRAME_SIZE,&size);
        int match=size==(((UINT64)640<<32)|480) &&
            SUCCEEDED(IMFSourceReader_SetCurrentMediaType(reader,VIDEO,NULL,type));
        IMFMediaType_Release(type);
        if(match)break;
    }
}
void open_media(const wchar_t *file,int camera){
    HR(CoInitializeEx(NULL,COINIT_MULTITHREADED));
    HR(MFStartup(MF_VERSION,MFSTARTUP_FULL));
    IMFAttributes *settings;
    HR(MFCreateAttributes(&settings,2));
    HR(IMFAttributes_SetUINT32(settings,&MF_SOURCE_READER_ENABLE_VIDEO_PROCESSING,TRUE));
    mirror=file==NULL;
    if(file)HR(MFCreateSourceReaderFromURL(file,settings,&reader));
    else camera_reader(camera,settings);
    IMFAttributes_Release(settings);
    HR(IMFSourceReader_SetStreamSelection(reader,MF_SOURCE_READER_ALL_STREAMS,FALSE));
    HR(IMFSourceReader_SetStreamSelection(reader,VIDEO,TRUE));
    IMFMediaType *type;
    HR(MFCreateMediaType(&type));
    HR(IMFMediaType_SetGUID(type,&MF_MT_MAJOR_TYPE,&MFMediaType_Video));
    HR(IMFMediaType_SetGUID(type,&MF_MT_SUBTYPE,&MFVideoFormat_RGB32));
    HR(IMFSourceReader_SetCurrentMediaType(reader,VIDEO,NULL,type));
    IMFMediaType_Release(type);
    set_size();
    scaled=malloc(960*960*3);
    if(!scaled)fail("Video allocation failed");
}
// Video preview follows V5's even dimensions with 960 pixels on the long edge.
static Byte *resize_video(int *w,int *h){
    double factor=fmin(1,960/fmax(width,height));
    *w=(int)fmax(2,2*nearbyint(width*factor/2));
    *h=(int)fmax(2,2*nearbyint(height*factor/2));
    if(*w==width&&*h==height)return pixels;
    for(int y=0;y<*h;y++){
        double sy=fmax(0,(y+.5)*height/(*h)-.5);
        int a=(int)sy,b=min(a+1,height-1);
        double v=sy-a;
        for(int x=0;x<*w;x++){
            double sx=fmax(0,(x+.5)*width/(*w)-.5);
            int i=(int)sx,j=min(i+1,width-1);
            double u=sx-i;
            for(int k=0;k<3;k++){
                const Byte *s=pixels+k;
                double top=s[(a*width+i)*3]*(1-u)+s[(a*width+j)*3]*u;
                double bottom=s[(b*width+i)*3]*(1-u)+s[(b*width+j)*3]*u;
                scaled[(y*(*w)+x)*3+k]=(Byte)nearbyint(top*(1-v)+bottom*v);
            }
        }
    }
    return scaled;
}
Byte *next_frame(int *w,int *h){
    IMFSample *sample=NULL;
    while(!sample){
        DWORD flags;
        HR(IMFSourceReader_ReadSample(reader,VIDEO,0,NULL,&flags,NULL,&sample));
        if(flags&MF_SOURCE_READERF_ERROR)fail("Media read failed");
        if(flags&MF_SOURCE_READERF_ENDOFSTREAM)return NULL;
        if(flags&MF_SOURCE_READERF_CURRENTMEDIATYPECHANGED)set_size();
    }
    IMFMediaBuffer *buf;
    HR(IMFSample_ConvertToContiguousBuffer(sample,&buf));
    BYTE *base;
    DWORD length;
    HR(IMFMediaBuffer_Lock(buf,&base,NULL,&length));
    if(pitch==INT_MIN||abs(pitch)<(left+width)*4||(size_t)length<(size_t)abs(pitch)*storage_h)fail("Unexpected RGB32 buffer layout");
    for(int y=0;y<height;y++){
        const Byte *src=base+(size_t)(pitch<0?storage_h-1-y-top:y+top)*abs(pitch)+4*left;
        Byte *dst=pixels+3*y*width;
        for(int x=0;x<width;x++){
            const Byte *p=src+4*(mirror?width-1-x:x);
            dst[3*x]=p[0];dst[3*x+1]=p[1];dst[3*x+2]=p[2];
        }
    }
    IMFMediaBuffer_Unlock(buf);
    IMFMediaBuffer_Release(buf);
    IMFSample_Release(sample);
    if(!mirror)return resize_video(w,h);
    *w=width; *h=height;
    return pixels;
}

static LRESULT CALLBACK events(HWND hwnd,UINT msg,WPARAM key,LPARAM lp){
    if(msg==WM_CLOSE){quit=1;return 0;}
    if(msg==WM_KEYDOWN){
        if(key==VK_ESCAPE||key=='Q')quit=1;
        if(key=='B')show_all=!show_all;
        if(key==VK_OEM_PLUS||key==VK_ADD)change=1;
        if(key==VK_OEM_MINUS||key==VK_SUBTRACT)change=-1;
        return 0;
    }
    return DefWindowProcW(hwnd,msg,key,lp);
}
static HFONT font;
static HDC canvas;
static HBITMAP bitmap,previous;
static Byte *dib;
static int canvas_w,canvas_h;
static void init_preview(int w,int h){
    WNDCLASSW wc={0};
    wc.lpfnWndProc=events;
    wc.hInstance=GetModuleHandleW(NULL);
    wc.lpszClassName=L"V6CPreview";
    wc.hCursor=LoadCursorW(NULL,MAKEINTRESOURCEW(32512));
    RegisterClassW(&wc);
    DWORD style=WS_OVERLAPPEDWINDOW;
    int W=max(660,w),H=h*W/w+44;
    RECT size={0,0,W,H};
    AdjustWindowRect(&size,style,FALSE);
    window=CreateWindowW(wc.lpszClassName,L"V6  |  Custom CNN + 10-qubit VQC  |  B boxes   +/- cutoff   Q exit",
        style,CW_USEDEFAULT,CW_USEDEFAULT,size.right-size.left,size.bottom-size.top,NULL,NULL,wc.hInstance,NULL);
    if(!window)fail("Cannot create preview");
    ShowWindow(window,SW_SHOW);
    HDC dc=GetDC(window);
    canvas=CreateCompatibleDC(dc);
    ReleaseDC(window,dc);
    font=CreateFontW(-18,0,0,0,FW_SEMIBOLD,0,0,0,DEFAULT_CHARSET,0,0,CLEARTYPE_QUALITY,0,L"Segoe UI");
    SelectObject(canvas,font);
    SetBkMode(canvas,TRANSPARENT);
}
int preview(const Byte *bgr,int w,int h,const Detections *r,float *cut,double fps){
    if(!window)init_preview(w,h);
    MSG message;
    while(PeekMessageW(&message,NULL,0,0,PM_REMOVE)){
        TranslateMessage(&message);
        DispatchMessageW(&message);
    }
    if(quit)return 0;
    RECT rect;
    GetClientRect(window,&rect);
    int W=rect.right,H=rect.bottom;
    if(W<1||H<45)return 1;
    HDC dc=GetDC(window);
    if(W!=canvas_w||H!=canvas_h){
        if(bitmap){SelectObject(canvas,previous);DeleteObject(bitmap);}
        bitmap=CreateCompatibleBitmap(dc,W,H);
        previous=SelectObject(canvas,bitmap);
        canvas_w=W;canvas_h=H;
    }
    FillRect(canvas,&rect,(HBRUSH)GetStockObject(BLACK_BRUSH));
    int stride=(3*w+3)&~3;
    if(stride!=3*w){
        dib=realloc(dib,(size_t)stride*h);
        if(!dib)fail("Preview allocation failed");
        for(int y=0;y<h;y++)memcpy(dib+y*stride,bgr+y*w*3,w*3);
        bgr=dib;
    }
    BITMAPINFO info={0};
    info.bmiHeader.biSize=sizeof(BITMAPINFOHEADER);
    info.bmiHeader.biWidth=w;info.bmiHeader.biHeight=-h;
    info.bmiHeader.biPlanes=1;info.bmiHeader.biBitCount=24;
    double zoom=fmin((double)W/w,(double)(H-44)/h);
    int ww=(int)nearbyint(w*zoom),hh=(int)nearbyint(h*zoom),ox=(W-ww)/2,oy=(H-44-hh)/2;
    StretchDIBits(canvas,ox,oy,ww,hh,0,0,w,h,bgr,&info,DIB_RGB_COLORS,SRCCOPY);
    double sx=(double)ww/r->w,sy=(double)hh/r->h;
    SelectObject(canvas,GetStockObject(NULL_BRUSH));
    COLORREF colors[]={RGB(255,190,40),RGB(118,238,96)};
    for(int accepted=!show_all;accepted<2;accepted++){
        HPEN pen=CreatePen(PS_SOLID,2,colors[accepted]);
        HPEN old=SelectObject(canvas,pen);
        for(int i=0;i<r->count;i++){
            const Box *b=&r->box[i];
            if(b->pass!=accepted)continue;
            double dx=(b->side-15)*.24,dy=(b->side-15)*.18;
            Rectangle(canvas,ox+(int)nearbyint((b->x+dx)*sx),oy+(int)nearbyint((b->y+dy)*sy),
                      ox+(int)nearbyint((b->x+b->side-dx)*sx),oy+(int)nearbyint((b->y+b->side-dy)*sy));
        }
        SelectObject(canvas,old);DeleteObject(pen);
    }
    char line[128];
    for(int i=0;i<3;i++){
        if(i==0)sprintf(line,"CNN boxes   %d",r->count);
        if(i==1)sprintf(line,"VQC faces   %d",r->accepted);
        if(i==2 && fps==0)sprintf(line,"Cut %.3f",*cut);
        else if(i==2)sprintf(line,"Cut %.3f    %.1f fps",*cut,fps);
        SetTextColor(canvas,i<2?colors[i]:RGB(230,235,242));
        RECT area={i*W/3,H-44,(i+1)*W/3,H};
        DrawTextA(canvas,line,-1,&area,DT_CENTER|DT_VCENTER|DT_SINGLELINE);
    }
    BitBlt(dc,0,0,W,H,canvas,0,0,SRCCOPY);
    ReleaseDC(window,dc);
    if(change){*cut=fminf(.999f,fmaxf(.001f,*cut+change*.025f));change=0;}
    return 1;
}
void close_media(void){
    if(reader)IMFSourceReader_Release(reader);
    if(source){IMFMediaSource_Shutdown(source);IMFMediaSource_Release(source);}
    if(pixels){MFShutdown();CoUninitialize();}
    free(pixels);free(scaled);free(dib);
    if(window){
        if(bitmap){SelectObject(canvas,previous);DeleteObject(bitmap);}
        DeleteDC(canvas);DeleteObject(font);DestroyWindow(window);
    }
}
