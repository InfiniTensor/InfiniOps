#pragma once
#include <cnrt.h>
namespace infini::ops::cambricon {
enum class GateOp { Softplus, SoftplusGrad, SigmoidGrad, GeluGrad, GeluTanhGrad };
void gate(GateOp, bool bf16, const void *, const void *, void *, int, float, float, cnrtQueue_t);
}
