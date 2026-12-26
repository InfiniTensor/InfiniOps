#include <infini/ops/contracts/cat.h>
#include <infini/ops/online.h>

#include "../../../common/native_backend.h"
#include "../../../cat/execution.h"
#include "../../../../../common/copy/transfer.h"

#include <cstdint>
#include <cstring>
#include <stdexcept>

namespace {
using namespace infini::ops;
namespace rt = infini::rt::runtime;

// The Cat contract has already checked ranks, spans, dtype agreement, element
// alignment and input/output disjointness. Each row costs two RT transfers.
// Bound the qualified descriptor sizes and stay inside the RT fallback domain.
bool pitched_pair(const contracts::Cat::Args &a, std::int64_t dim) {
  const auto &y = a.out;
  if (a.inputs.size() != 2 || y.ndim() != 4 || (dim != -1 && dim != 3) ||
      y.dtype() != DataType::kBFloat16 || !y.IsContiguous() || !y.numel() ||
      y.size(3) > 4096 || y.numel() / y.size(3) > 4096 / 2)
    return false;

  const auto &left = a.inputs[0];
  const auto &right = a.inputs[1];
  if (!left.numel() || !right.numel() || !left.IsContiguous() ||
      right.IsContiguous() || right.stride(3) != 1)
    return false;

  // The right view selects a row prefix, optionally swapping the two
  // interior axes. Its actual starting address is rebound for each call.
  const auto pitch = static_cast<Tensor::Stride>(y.size(3));
  const auto h = static_cast<Tensor::Stride>(y.size(1));
  const auto w = static_cast<Tensor::Stride>(y.size(2));
  return right.stride(0) == h * w * pitch &&
         ((right.stride(1) == w * pitch && right.stride(2) == pitch) ||
          (right.stride(1) == pitch && right.stride(2) == h * pitch));
}

aclrtContext current_context() {
  aclrtContext ctx = nullptr;
  return aclrtGetCurrentContext(&ctx) == ACL_SUCCESS ? ctx : nullptr;
}

struct StridedPair final : sdk::Implementation<contracts::Cat> {
  static Support supports(const Context &ctx, const Args &args, const Attrs &attrs) {
    if (!pitched_pair(args, attrs.dim))
      return Support::No("Ascend Cat requires a dense BF16 left and pitched right view");
    if (auto ok = movement::transfer::supports(ctx); !ok)
      return ok;
    std::int32_t major = 0, minor = 0, patch = 0;
    const char *soc = aclrtGetSocName();
    if (!soc || std::strcmp(soc, "Ascend910B2C") != 0 ||
        aclrtGetVersion(&major, &minor, &patch) != ACL_SUCCESS ||
        major != 1 || minor != 17 || patch != 0)
      return Support::No("unqualified Ascend Cat runtime");

    // On this runtime CurrentGraphContext alone cannot prove stream
    // ownership. The read-only overflow query rejects foreign streams.
    std::uint32_t ignored = 0;
    rt::CaptureState state{};
    if (!current_context() || aclrtGetStreamOverflowSwitch(ctx.stream, &ignored) != ACL_SUCCESS ||
        rt::StreamGetCaptureState(static_cast<rt::Stream>(ctx.stream), &state) != rt::kSuccess ||
        state != rt::CaptureState::Detached)
      return Support::No("Ascend Cat requires a noncapturing stream in the current context");
    return Support::Yes();
  }

  StridedPair(const Context &, const Args &args, const Attrs &)
      : owner_(current_context()), execution_(args.inputs, 3, args.out) {
    if (!owner_)
      throw std::invalid_argument("missing Ascend Cat context");
  }

  Support binding_support(const Context &) const override {
    return current_context() == owner_ ? Support::Yes()
                                      : Support::No("Ascend Cat context changed");
  }

  void execute(const Context &ctx, const Args &args, const Attrs &) override {
    execution_.run(static_cast<aclrtStream>(ctx.stream), args.inputs, args.out);
  }

private:
  aclrtContext owner_;
  ascend::aclnn::CatExecution<true> execution_;
};
} // namespace

INFINIOPS_IMPLEMENTATION(CANDIDATE, StridedPair)
