#ifndef INFINI_OPS_BASE_MTP_MASK_EMBEDDING_H_
#define INFINI_OPS_BASE_MTP_MASK_EMBEDDING_H_

#include "operator.h"
#include "tensor.h"

namespace infini::ops {

class MtpMaskEmbedding
    : public Operator<MtpMaskEmbedding> {
 public:
  static constexpr bool kAutomaticDefault = true;

  MtpMaskEmbedding(Tensor embedding, const Tensor positions) {}

  virtual void operator()(Tensor embedding,
                          const Tensor positions) const = 0;
};

}  // namespace infini::ops

#endif
