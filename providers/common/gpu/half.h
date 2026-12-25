#pragma once
#include "view.h"
#ifdef INFINIOPS_MACA_VIEW
#include <maca_fp16.h>
#include <common/maca_bfloat16.h>
using BFloat = __maca_bfloat16;
#else
#include <cuda_fp16.h>
#include <cuda_bf16.h>
using BFloat = __nv_bfloat16;
#endif
