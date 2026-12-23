#pragma once
#include <cnrt.h>
namespace infini::ops::cambricon {
enum class Predicate { LogicalAnd, LessEqual, Where };
struct LineLayout {
  static constexpr int max_rank = 4;
  int rank, width, rows, bytes;
  int shape[max_rank], steps[3][max_rank];
};
void predicates(Predicate, const void *, const void *, const void *, void *, LineLayout, cnrtQueue_t);
}
