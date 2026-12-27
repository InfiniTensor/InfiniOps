
#pragma once
#include <cnrt.h>

namespace infini::ops::cambricon_delta {
enum class Projection { Direct, Pairwise, StagedAdjoint, ReplayDirect };
inline constexpr int value_tile = 32;
inline constexpr int key_cap = 128;
inline constexpr int window_cap = 16;
}

extern "C" cnrtRet_t gdr_forward_launch(const void *,const void *,const void *,const float *,const float *,void *,
                                        int,int,int,int,int,float,int,cnrtQueue_t,infini::ops::cambricon_delta::Projection);
extern "C" cnrtRet_t gdr_backward_launch(const void *,const void *,const void *,const float *,const float *,const void *,
                                         void *,void *,void *,float *,float *,float *,float *,
                                         int,int,int,int,int,int,float,int,cnrtQueue_t,infini::ops::cambricon_delta::Projection);
