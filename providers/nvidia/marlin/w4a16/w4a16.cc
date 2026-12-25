#include <infini/ops/contracts/w4_marlin_gemm.h>
#include <infini/ops/contracts/w4_marlin_parameters.h>
#include <infini/ops/contracts/w4_marlin_repack.h>

#include "qualification.h"
#include "submission.h"

namespace {
using namespace infini::ops;
using Parameters = contracts::W4MarlinParameters;
using Repack = contracts::W4MarlinRepack;
using Gemm = contracts::W4MarlinGemm;
constexpr auto device = Device::Type::kNvidia;

const Tensor *view(const std::optional<Tensor> &tensor) { return tensor ? &*tensor : nullptr; }

nvidia_marlin::GemmBindings bind(const Gemm::Args &a) {
  return {a.a, a.packed_weight, a.scales, a.out, view(a.zeros), view(a.g_idx), view(a.perm), view(a.bias)};
}

class ParametersPlan final : public sdk::Implementation<Parameters> {
 public:
  ParametersPlan(const Parameters::Args &a, const Parameters::Attrs &at)
      : submission_(a.scales, {at.scheme, at.size_k, static_cast<std::int64_t>(a.scales.size(1)), at.group_size}) {}
  void execute(const Context &ctx, const Parameters::Args &a, const Parameters::Attrs &) override {
    submission_.run(static_cast<cudaStream_t>(ctx.stream), a.scales, view(a.qzeros), a.scales_out, view(a.zeros_out));
  }
 private:
  nvidia_marlin::Parameters submission_;
};

class RepackPlan final : public sdk::Implementation<Repack> {
 public:
  RepackPlan(const Repack::Args &a, const Repack::Attrs &at)
      : submission_(a.qweight, view(a.perm),
                    {at.scheme, static_cast<std::int64_t>(a.out.size(0) * 16), static_cast<std::int64_t>(a.out.size(1) / 2)}) {}
  void execute(const Context &ctx, const Repack::Args &a, const Repack::Attrs &) override {
    submission_.run(static_cast<cudaStream_t>(ctx.stream), a.qweight, view(a.perm), a.out);
  }
 private:
  nvidia_marlin::Repack submission_;
};

class GemmPlan final : public sdk::Implementation<Gemm> {
 public:
  GemmPlan(const Gemm::Args &a, const Gemm::Attrs &at)
      : submission_(bind(a), {at.scheme, at.group_size, at.is_k_full, at.alpha}) {}
  std::size_t workspace_size_in_bytes() const override { return submission_.workspace_size_in_bytes(); }
  void execute(const Context &ctx, const Gemm::Args &a, const Gemm::Attrs &) override {
    submission_.run(static_cast<cudaStream_t>(ctx.stream), ctx.workspace, ctx.workspace_size_in_bytes, bind(a));
  }
 private:
  nvidia_marlin::Gemm submission_;
};

template <class Contract, class Plan, class Supports>
void add(sdk::Registry &registry, const char *name, Supports supports) {
#ifdef INFINIOPS_NVIDIA_W4_MARLIN_FROZEN_PROFILE
  const auto id = std::string("lm.native.nvidia.") + name + ".0:" + Contract::hash;
#else
  const auto id = std::string("nvidia.marlin.") + name;
#endif
  registry.add<Contract>({id, Contract::hash, supports,
      [](const Context &, const typename Contract::Args &a, const typename Contract::Attrs &attrs) {
        return std::make_unique<Plan>(a, attrs);
      }, device});
#ifdef INFINIOPS_NVIDIA_W4_MARLIN_FROZEN_PROFILE
  registry.set_default<Contract>(device, id);
#endif
}

struct nvidia_marlin_w4a16 final {
  static void publish(sdk::Registry &registry);
};

void nvidia_marlin_w4a16::publish(sdk::Registry &registry) {
  add<Parameters, ParametersPlan>(registry, "w4_marlin_parameters",
      [](const Context &ctx, const Parameters::Args &a, const Parameters::Attrs &at) {
        return nvidia_marlin::w4_parameters_v1(ctx, a.scales, a.scales_out, a.qzeros, a.zeros_out,
                                                at.scheme, at.size_k, at.group_size);
      });
  add<Repack, RepackPlan>(registry, "w4_marlin_repack",
      [](const Context &ctx, const Repack::Args &a, const Repack::Attrs &at) {
        return nvidia_marlin::w4_repack_v1(ctx, a.qweight, a.out, a.perm, at.scheme);
      });
  add<Gemm, GemmPlan>(registry, "w4_marlin_gemm",
      [](const Context &ctx, const Gemm::Args &a, const Gemm::Attrs &at) {
        return nvidia_marlin::w4_gemm_v1(ctx, a.a, a.packed_weight, a.scales, a.out, a.zeros, a.g_idx,
                                         a.perm, a.bias, at.scheme, at.group_size, at.is_k_full, at.alpha);
      });
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, nvidia_marlin_w4a16)
