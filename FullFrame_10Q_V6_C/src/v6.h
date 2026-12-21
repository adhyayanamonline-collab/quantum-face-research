#pragma once
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>
#include <string.h>

enum { MAX_EDGE=512, MAX_PIXELS=MAX_EDGE*MAX_EDGE, LIMIT=64, FEATURES=2112 };
typedef unsigned char Byte;
typedef struct {
    int x,y,side;
    float peak, score[3];
    int label,pass,scale;
} Box;
typedef struct {
    int w,h,count,accepted,raw;
    Box box[LIMIT];
} Detections;

void fail(const char *message);
void model_init(int baseline);
void model_close(void);
void detect_heat(const Byte *bgr,int w,int h,float *heat);
void verify_patches(const Byte *bgr,Detections *result,float threshold);
void predict(const Byte *bgr,int w,int h,int edge,int multi,float level,float cut,Detections *out);

void center_features(const Byte *data,int w,int h,int batch,float *out);
void copy_head(float *dest);
Byte *load_image(const wchar_t *path,int *width,int *height);

double wall_time(void);
extern double stage_decode, stage_resize, stage_area, stage_cnn, stage_verify;
#ifdef VIDEO_PROFILE
#define STAMP(x) double x=wall_time()
#define ELAPSED(s,x) s+=wall_time()-x
#else
#define STAMP(x)
#define ELAPSED(s,x)
#endif
