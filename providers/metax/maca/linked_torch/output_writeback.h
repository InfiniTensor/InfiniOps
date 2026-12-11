#pragma once
#include <cstddef>
#include <stdexcept>
#include <utility>

namespace infini::ops::metax::linked_torch {
// Validate the complete vendor response before the first externally visible write.
template<class Result,class Primary,class Auxiliary>
void write_outputs(const Result &result,std::size_t required,const char *error,
                   Primary &&primary,Auxiliary &&auxiliary) {
  if(result.size()<required)throw std::runtime_error(error);
  std::forward<Primary>(primary)(result[0]);
  std::forward<Auxiliary>(auxiliary)(result);
}
} // namespace infini::ops::metax::linked_torch
