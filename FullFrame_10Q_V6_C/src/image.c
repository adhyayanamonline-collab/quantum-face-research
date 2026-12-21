#define WIN32_LEAN_AND_MEAN
#define COBJMACROS
#include <windows.h>
#include <wincodec.h>
#include "v6.h"
#define OK(call) do{HRESULT hr_=(call);if(FAILED(hr_)){fprintf(stderr,"Image load error %08lx\n",hr_);fail(#call);}}while(0)

// Native Windows decoder for still-image checks and the WIDER benchmark.
Byte *load_image(const wchar_t *path,int *width,int *height){
    IWICImagingFactory *factory;
    IWICBitmapDecoder *decoder;
    IWICBitmapFrameDecode *frame;
    IWICFormatConverter *converter;
    UINT w,h;
    OK(CoInitializeEx(NULL,COINIT_MULTITHREADED));
    OK(CoCreateInstance(&CLSID_WICImagingFactory,NULL,CLSCTX_INPROC_SERVER,
                        &IID_IWICImagingFactory,(void**)&factory));
    OK(IWICImagingFactory_CreateDecoderFromFilename(factory,path,NULL,GENERIC_READ,WICDecodeMetadataCacheOnDemand,&decoder));
    OK(IWICBitmapDecoder_GetFrame(decoder,0,&frame));
    OK(IWICBitmapFrameDecode_GetSize(frame,&w,&h));
    if(!w||!h||w>16384||h>16384)fail("Invalid image dimensions");
    OK(IWICImagingFactory_CreateFormatConverter(factory,&converter));
    OK(IWICFormatConverter_Initialize(converter,(IWICBitmapSource*)frame,&GUID_WICPixelFormat24bppBGR,
        WICBitmapDitherTypeNone,NULL,0,WICBitmapPaletteTypeCustom));
    Byte *data=malloc(w*h*3);
    if(!data)fail("Out of memory");
    OK(IWICFormatConverter_CopyPixels(converter,NULL,w*3,w*h*3,data));
    IWICFormatConverter_Release(converter);
    IWICBitmapFrameDecode_Release(frame);
    IWICBitmapDecoder_Release(decoder);
    IWICImagingFactory_Release(factory);
    CoUninitialize();
    *width=w;*height=h;
    return data;
}
