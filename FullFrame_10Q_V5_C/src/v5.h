#pragma once
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>
#include <string.h>

enum { MAX_EDGE=320, LIMIT=64, FEATURES=2112 };
typedef unsigned char Byte;
typedef struct {
    int x,y,side;
    float peak, score[3];
    int label,pass;
} Box;
typedef struct {
    int w,h,count,accepted;
    Box box[LIMIT];
} Detections;

void fail(const char *message);
void model_init(void);
void model_close(void);
void detect_heat(const Byte *bgr,int w,int h,float *heat);
void verify_patches(const Byte *bgr,Detections *result,float threshold);
void predict(const Byte *bgr,int w,int h,int edge,float level,float cut,Detections *out);
