#include <infini/ops/contracts/silu_and_mul_staged_sigmoid.h>

#include "launch.h"

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace {

using namespace infini::ops;
using Contract = contracts::SiluAndMulStagedSigmoid;
constexpr auto device = Device::Type::kCambricon;

Support supports(const Context &context, const Contract::Args &a,
                 const Contract::Attrs &) {
  if (context.device.type() != device || !context.stream)
    return Support::No("staged SiLU requires an explicit Cambricon stream");
  if (a.out.ndim() != 2 || !a.input.IsContiguous() || !a.out.IsContiguous())
    return Support::No("staged SiLU requires contiguous rank-two views");
  const auto rows = a.out.size(0);
  const auto width = a.out.size(1);
  if (rows == 0 || width == 0) return Support::Yes();
  if (rows > std::numeric_limits<std::size_t>::max() / 4 / width)
    return Support::No("staged SiLU requires representable extents");
  if (reinterpret_cast<std::uintptr_t>(a.input.data()) % 128 ||
      reinterpret_cast<std::uintptr_t>(a.out.data()) % 128)
    return Support::No("staged SiLU requires 128-byte-aligned input and output addresses");
  return Support::Yes();
}

class StagedSiluPlan final : public sdk::Implementation<Contract> {
public:
  StagedSiluPlan(const Context &context, const Contract::Args &a)
      : rows_(a.out.size(0)), width_(a.out.size(1)) {
    if (!rows_ || !width_) return;
    int cores = 0, clusters = 0;
    const auto index = context.device.index();
    if (cnrtDeviceGetAttribute(&cores, cnrtAttrMcorePerCluster, index) != cnrtSuccess ||
        cnrtDeviceGetAttribute(&clusters, cnrtAttrClusterCount, index) != cnrtSuccess ||
        cores <= 0 || clusters <= 0)
      throw std::runtime_error("query Cambricon staged SiLU launch geometry failed");
    grid_ = {static_cast<unsigned>(cores), static_cast<unsigned>(clusters), 1};
  }

  void execute(const Context &context, const Contract::Args &a,
               const Contract::Attrs &) override {
    if (!rows_ || !width_) return;
    const auto status = cambricon::launch_staged_silu(
        static_cast<cnrtQueue_t>(context.stream), grid_, a.input.data(),
        const_cast<void *>(a.out.data()), rows_, width_);
    if (status != cnrtSuccess)
      throw std::runtime_error("submit Cambricon staged SiLU failed: " + std::to_string(status));
  }

private:
  std::size_t rows_, width_;
  cnrtDim3_t grid_{};
};

struct cambricon_bang_silu_and_mul_staged final {
  static void publish(sdk::Registry &registry);
};

void cambricon_bang_silu_and_mul_staged::publish(sdk::Registry &registry) {
  const std::string id = std::string("cambricon.bang.staged_silu:") + Contract::hash;
  registry.add<Contract>({id, Contract::hash, supports,
                         [](const Context &context, const Contract::Args &a, const Contract::Attrs &) {
                           return std::make_unique<StagedSiluPlan>(context, a);
                         }, device});
  registry.set_default<Contract>(device, id);
}

} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, cambricon_bang_silu_and_mul_staged)
