#pragma once
#include <infini/ops/contracts/embedding.h>

namespace infini::ops::sdk {
inline Policy embedding_record_policy() {
  return {std::string("ascend.aclnn.embedding.record:") + contracts::Embedding::hash};
}
} // namespace infini::ops::sdk
