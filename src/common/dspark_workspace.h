#pragma once
#include <memory>
namespace infini::ops {
// Hold provider temporaries for as long as their captured addresses are live.
struct DsparkWorkspace {
  virtual void finish() = 0;
  virtual ~DsparkWorkspace() = default;
};
std::unique_ptr<DsparkWorkspace> reserve_dspark_workspace(int device,
                                                          void* stream);
}  // namespace infini::ops
#include <infiniccl/comm.h>

#include "handle.h"
namespace infini::ops {
struct DsparkTpHandle final : Handle {
  infinicclComm_t comm{};
  std::unique_ptr<Handle> Clone() const override {
    return std::make_unique<DsparkTpHandle>(*this);
  }
};
}  // namespace infini::ops
