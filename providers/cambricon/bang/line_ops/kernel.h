#pragma once
#include <cnrt.h>
namespace infini::ops::cambricon {
enum class Unary { Flip, ScanFloat, ScanInt, IsNan, IsInf, Clamp };
struct LineParams { int rows, width, limbs; float lower, upper; };
void line_transform(Unary, const void *, void *, LineParams, cnrtQueue_t);
}
