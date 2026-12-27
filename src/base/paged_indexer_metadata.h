#pragma once

#include "operator.h"

namespace infini::ops {

// Decode rows share a block layout across layers. Contexts are measured in
// uncompressed tokens and capped at page_count * 256.
class PagedIndexerMetadata : public Operator<PagedIndexerMetadata> {
 public:
  PagedIndexerMetadata(const Tensor positions, Tensor logical, Tensor context) {
  }
  virtual void operator()(const Tensor positions, Tensor logical,
                          Tensor context) const = 0;
};

}  // namespace infini::ops
