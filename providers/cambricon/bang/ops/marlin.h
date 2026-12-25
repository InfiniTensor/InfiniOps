#pragma once
#include "inference.h"

#ifdef INFINIOPS_BANG_DEVICE
#define INFINIOPS_MARLIN_FN __mlu_func__
#include "../../../common/marlin/layout.h"
namespace {
namespace layout = infini::ops::marlin;
__mlu_func__ unsigned nibble(const BangArray &x, int lane) {
  return (unsigned(integer(x, lane / 8)) >> (4*(lane % 8))) & 15u;
}
} // namespace
#endif
