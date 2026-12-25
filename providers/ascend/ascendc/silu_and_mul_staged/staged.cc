#include <infini/ops/contracts/silu_and_mul_staged.h>
#include <acl/acl.h>
#include <algorithm>
#include "aclrtlaunch_infini_staged_bf16.h"
#include "aclrtlaunch_infini_staged_f16.h"
#include "aclrtlaunch_infini_staged_f32.h"
#ifdef INFINIOPS_ASCEND_STAGED_SILU_CANN91_PREVIEW
#include "../../common/lazy_ascendc.h"
#include "../../common/stream_binding.h"
#include "staged_silu_pin.h"
#include "staged_silu_tail_pin.h"
#ifdef INFINIOPS_ASCEND_STAGED_SILU_CANN91_CAPTURE
#include <string_view>
// Lazy loading verifies the generated digest against the installed DSO.
// Graph qualification additionally binds that digest to the tested binary.
static_assert(std::string_view(INFINIOPS_STAGED_SILU_SHA256) ==
                  "9df7fd5d540bc6b52afefc0d2c32288efaf57895fc41ece35c86240c8f934b78",
              "Requalify the CANN 9.1 staged SiLU binary before enabling capture");
#endif
#endif
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <thread>

namespace {
using namespace infini::ops;
using Contract = contracts::SiluAndMulStaged;
constexpr auto device = Device::Type::kAscend;

aclrtContext active_context(const Context &context) {
  aclrtContext current = nullptr;
  int ordinal = -1;
  if (context.device.type() != device || !context.stream ||
      aclrtGetCurrentContext(&current) != ACL_SUCCESS || !current ||
      aclrtGetDevice(&ordinal) != ACL_SUCCESS || ordinal < 0 ||
      static_cast<std::size_t>(ordinal) != context.device.index()) return nullptr;
  return current;
}

Support supports(const Context &context, const Contract::Args &args, const Contract::Attrs &) {
  if (args.input.device() != context.device || args.out.device() != context.device ||
      args.input.ndim() != 2 || args.out.ndim() != 2 ||
      !args.input.IsContiguous() || !args.out.IsContiguous())
    return Support::No("Ascend staged SiLU requires contiguous rank-two tensors on the context device");
  const auto width = args.out.size(1), rows = args.out.size(0);
#ifndef INFINIOPS_ASCEND_STAGED_SILU_CANN91_PREVIEW
  if (width % 256)
    return Support::No("Ascend staged SiLU requires a width divisible by 256 on this toolkit");
#endif
  if (width > std::size_t(std::numeric_limits<std::int32_t>::max()) ||
      rows > std::size_t(std::numeric_limits<std::int32_t>::max()) ||
      (width && rows > std::size_t(std::numeric_limits<std::int64_t>::max()) / (2 * width)))
    return Support::No("Ascend staged SiLU exceeds its index range");
  if ((args.input.data() && reinterpret_cast<std::uintptr_t>(args.input.data()) % 32) ||
      (args.out.data() && reinterpret_cast<std::uintptr_t>(args.out.data()) % 32))
    return Support::No("Ascend staged SiLU requires 32-byte-aligned tensor addresses");
#ifdef INFINIOPS_ASCEND_STAGED_SILU_CANN91_PREVIEW
  if (!ascend::cann91::Binding::current(context).owner)
    return Support::No("Staged SiLU requires a stream in the current Ascend context");
#else
  const auto *soc = aclrtGetSocName();
  if (!soc || std::strcmp(soc, "Ascend910B2C") != 0 || !active_context(context))
    return Support::No("Ascend staged SiLU requires Ascend910B2C and an active context and stream");
#endif
  return Support::Yes();
}

using Launch = decltype(&aclrtlaunch_infini_staged_bf16);

Launch launcher(DataType dtype, aclrtStream stream, bool tail) {
#ifdef INFINIOPS_ASCEND_STAGED_SILU_CANN91_PREVIEW
  const char *symbol;
  switch (dtype) {
  case DataType::kBFloat16: symbol = tail ? "aclrtlaunch_infini_staged_tail_bf16" : "aclrtlaunch_infini_staged_bf16"; break;
  case DataType::kFloat16: symbol = tail ? "aclrtlaunch_infini_staged_tail_f16" : "aclrtlaunch_infini_staged_f16"; break;
  case DataType::kFloat32: symbol = tail ? "aclrtlaunch_infini_staged_tail_f32" : "aclrtlaunch_infini_staged_f32"; break;
  default: throw std::invalid_argument("Ascend staged SiLU unsupported dtype");
  }
  if (tail)
    return ascend::cann91::resolve<Launch>("libinfiniops_ascend_staged_silu_tail.so",
                                          INFINIOPS_STAGED_SILU_TAIL_SHA256, symbol, stream);
  return ascend::cann91::resolve<Launch>("libinfiniops_ascend_staged_silu.so",
                                        INFINIOPS_STAGED_SILU_SHA256, symbol, stream);
#else
  (void)stream;
  (void)tail;
  switch (dtype) {
  case DataType::kBFloat16: return &aclrtlaunch_infini_staged_bf16;
  case DataType::kFloat16: return &aclrtlaunch_infini_staged_f16;
  case DataType::kFloat32: return &aclrtlaunch_infini_staged_f32;
  default: throw std::invalid_argument("Ascend staged SiLU unsupported dtype");
  }
#endif
}

class Plan final : public sdk::Implementation<Contract> {
 public:
  Plan(const Context &context, const Contract::Args &args)
      : owner_(active_context(context)), stream_(static_cast<aclrtStream>(context.stream)),
        worker_(std::this_thread::get_id()), dtype_(args.out.dtype()) {
#ifdef INFINIOPS_ASCEND_STAGED_SILU_CANN91_PREVIEW
    binding_ = ascend::cann91::Binding::require(context);
#endif
    // The original kernel already handles partial tiles if every half-row
    // is a whole number of 32-byte DMA blocks.
    const bool tail = args.out.size(1) % (dtype_ == DataType::kFloat32 ? 8 : 16) != 0;
    launch_ = launcher(dtype_, stream_, tail);
    const auto tiles = (args.out.size(1) + (tail ? 1023 : 255)) / (tail ? 1024 : 256);
    blocks_ = static_cast<std::uint32_t>(std::min<std::int64_t>(args.out.size(0) * tiles, 32));
#if defined(INFINIOPS_ASCEND_STAGED_SILU_CAPTURE) || \
    (defined(INFINIOPS_ASCEND_STAGED_SILU_CANN91_CAPTURE) && defined(INFINIOPS_ASCEND_STAGED_SILU_CANN91_PREVIEW))
    const auto rows = args.out.size(0), width = args.out.size(1);
    // On 9.1 each width in this interval uses complete 256-element tiles
    // with the same 32-block launch. Keep the older SDK's domain unchanged.
#if defined(INFINIOPS_ASCEND_STAGED_SILU_CANN91_CAPTURE) && defined(INFINIOPS_ASCEND_STAGED_SILU_CANN91_PREVIEW)
    const bool qualified_width = width >= 12288 && width <= 17408 && width % 256 == 0;
#else
    const bool qualified_width = width == 17408;
#endif
    capture_qualified_ = args.input.dtype() == DataType::kBFloat16 &&
                         rows >= 1 && rows <= 8 && qualified_width;
#endif
  }
  bool capture_safe() const override { return capture_qualified_ && !failed_; }
  Support binding_support(const Context &context) const override {
    if (worker_ != std::this_thread::get_id() || context.stream != stream_ || active_context(context) != owner_)
      return Support::No("Ascend staged SiLU requires its original worker, context and stream");
#ifdef INFINIOPS_ASCEND_STAGED_SILU_CANN91_PREVIEW
    if (ascend::cann91::Binding::current(context).stream_id != binding_.stream_id)
      return Support::No("Ascend staged SiLU stream ID changed");
#endif
    return Support::Yes();
  }
  void execute(const Context &, const Contract::Args &args, const Contract::Attrs &) override {
    if (failed_) throw std::runtime_error("Ascend staged SiLU Plan cannot be reused after a launch failure");
    if (args.out.dtype() != dtype_) throw std::invalid_argument("Ascend staged SiLU dtype changed");
    if (!args.out.numel()) return;
    auto *input = const_cast<void *>(args.input.data());
    auto *out = const_cast<void *>(args.out.data());
    const auto rows = static_cast<std::int64_t>(args.out.size(0));
    const auto width = static_cast<std::int64_t>(args.out.size(1));
    const auto status = launch_(blocks_, stream_, input, out, rows, width);
    if (status != ACL_SUCCESS) {
      failed_ = true;
      throw std::runtime_error("Ascend staged SiLU launch failed: " + std::to_string(status));
    }
  }
 private:
  aclrtContext owner_ = nullptr;
  aclrtStream stream_ = nullptr;
  std::thread::id worker_;
  DataType dtype_;
  Launch launch_;
  std::uint32_t blocks_;
#ifdef INFINIOPS_ASCEND_STAGED_SILU_CANN91_PREVIEW
  ascend::cann91::Binding binding_;
#endif
  bool failed_ = false;
  bool capture_qualified_ = false;
};

struct ascend_ascendc_silu_and_mul_staged final {
  static void publish(sdk::Registry &registry);
};

void ascend_ascendc_silu_and_mul_staged::publish(sdk::Registry &registry) {
  const std::string id = "ascend.ascendc.silu_and_mul_staged.v2";
  registry.add<Contract>({id, Contract::hash, supports,
      [](const Context &context, const Contract::Args &args, const Contract::Attrs &) {
        return std::make_unique<Plan>(context, args);
      }, device});
  registry.set_default<Contract>(device, id);
}
}
INFINIOPS_IMPLEMENTATION(GROUP, ascend_ascendc_silu_and_mul_staged)
