#pragma once

#include <cstdlib>
#include <dlfcn.h>
#include <stdexcept>

#include "native/ascend/qwen4_aclnn_utils_.h"

namespace infini::ops::ascend::qwen4 {

// The FLA package ships its own op-api library. Resolve only its versioned
// entry points, without replacing the process-wide CANN symbols.
inline bool UseFlaOpApi() {
  const char* path = std::getenv("INFINIOPS_FLA_OP_API");
  return path && *path;
}

inline void* FlaLibrary() {
  static void* handle = [] {
    auto* lib = dlopen(std::getenv("INFINIOPS_FLA_OP_API"), RTLD_NOW | RTLD_LOCAL);
    if (!lib) throw std::runtime_error(dlerror());
    return lib;
  }();
  return handle;
}

template <typename Fn>
inline Fn FlaSymbol(const char* name) {
  auto fn = reinterpret_cast<Fn>(dlsym(FlaLibrary(), name));
  if (!fn) throw std::runtime_error(std::string("Missing FLA entry point ") + name);
  return fn;
}

using FlaLaunch = aclnnStatus (*)(void*, uint64_t, aclOpExecutor*, aclrtStream);

// aclnnChunkGatedDeltaRuleFwdGetWorkspaceSize from fla_npu_transformer/op_api.
using ChunkGatedDeltaRuleFwdWs = aclnnStatus (*)(
    const aclTensor *q,
    const aclTensor *k,
    const aclTensor *v,
    const aclTensor *g,
    const aclTensor *beta,
    const aclTensor *aLogOptional,
    const aclTensor *dtBiasOptional,
    const aclTensor *initialStateOptional,
    const aclIntArray *cuSeqlensOptional,
    const aclIntArray *chunkIndicesOptional,
    const char *layout,
    double scale,
    int64_t chunkSize,
    bool useExp2,
    bool useQkL2norm,
    bool allowNegEigval,
    bool stateVFirst,
    const aclTensor *oOut,
    const aclTensor *finalStateOutOptional,
    const aclTensor *qHatOutOptional,
    const aclTensor *kHatOutOptional,
    const aclTensor *qRstdOutOptional,
    const aclTensor *kRstdOutOptional,
    const aclTensor *betaEffOutOptional,
    const aclTensor *gCumsumOutOptional,
    const aclTensor *aOutOptional,
    const aclTensor *hOutOptional,
    uint64_t *workspaceSize,
    aclOpExecutor **executor);

// aclnnRecurrentGatedDeltaRuleV2GetWorkspaceSize from fla_npu_transformer/op_api.
using RecurrentGatedDeltaRuleV2Ws = aclnnStatus (*)(
    const aclTensor *query, const aclTensor *key, const aclTensor *value, const aclTensor *beta,
    aclTensor *stateRef, const aclTensor *actualSeqLengths, const aclTensor *ssmStateIndices,
    const aclTensor *g, const aclTensor *gk, const aclTensor *numAcceptedTokens,
    const aclTensor *aLog, const aclTensor *dtBias, float scaleValue,
    bool useQkL2NormInKernel, bool useGateInKernel, bool useBetaSigmoidInKernel,
    bool allowNegEigval, aclTensor *out, uint64_t *workspaceSize, aclOpExecutor **executor);


inline void RunFlaOp(const char* name, FlaLaunch launch, uint64_t ws,
                     aclOpExecutor* executor, aclrtStream stream) {
  auto& arena = GetWorkspacePool().Ensure(stream, ws, "workspace");
  CheckAcl(launch(arena.buf, ws, executor, stream), name);
}

}  // namespace infini::ops::ascend::qwen4
