#include "kernel.h"
#include "../../cnnl/common/workspace.h"
#include <infini/ops/contracts/index_pairs.h>
#include <infini/ops/contracts/index_put_pairs.h>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace {
using namespace infini::ops;
namespace rt = infini::rt::runtime;
constexpr auto device = Device::Type::kCambricon;

template <bool Put> using Op = std::conditional_t<Put, contracts::IndexPutPairs, contracts::IndexPairs>;

template <bool Put> const Tensor &input(const typename Op<Put>::Args &a) {
  if constexpr (Put) return a.values;
  else return a.input;
}

template <bool Put> class Plan final : public sdk::Implementation<Op<Put>> {
  std::size_t bytes_;

 public:
  explicit Plan(const typename Op<Put>::Args &a) : bytes_(a.rows.numel() ? sizeof(int) : 0) {}
  std::size_t workspace_size_in_bytes() const override { return bytes_; }
  void execute(const Context &ctx, const typename Op<Put>::Args &a,
               const typename Op<Put>::Attrs &) override {
    if (!bytes_) return;
    const auto &src = input<Put>(a);
    const auto &matrix = Put ? a.out : src;
    cambricon::cnnl::check_workspace(ctx, bytes_, {&src, &a.rows, &a.columns, &a.out});
    cambricon::submit_pairs(static_cast<cnrtQueue_t>(ctx.stream), src.data(), a.rows.data(),
        a.columns.data(), const_cast<void *>(a.out.data()), ctx.workspace, matrix.size(0),
        matrix.size(1), a.rows.numel(), Put);
    if (cnrtGetLastError() != cnrtSuccess)
      throw std::runtime_error("BANG pair index launch failed");
    int status = -1;
    // A synchronous status copy after the owning stream drains keeps stack
    // storage out of the asynchronous path, including on runtime errors.
    if (rt::StreamSynchronize(static_cast<rt::Stream>(ctx.stream)) != rt::kSuccess ||
        rt::Memcpy(&status, ctx.workspace, sizeof(status), rt::kMemcpyDeviceToHost) != rt::kSuccess)
      throw std::runtime_error("BANG pair index validation failed");
    if (status) throw std::out_of_range("BANG pair index outside matrix bounds");
  }
};

template <bool Put> void add(sdk::Registry &registry, const char *name) {
  using Contract = Op<Put>;
  const auto id = std::string("cambricon.bang.") + name + ":" + Contract::hash;
  registry.add<Contract>({id, Contract::hash,
    [](const Context &ctx, const typename Contract::Args &a, const typename Contract::Attrs &) {
      if (ctx.device.type() != device || !ctx.stream)
        return Support::No("BANG pair indexing requires a Cambricon queue");
      for (auto *t : {&input<Put>(a), &a.rows, &a.columns, &a.out})
        if (t->device() != ctx.device || !t->IsContiguous())
          return Support::No("BANG pair indexing requires contiguous tensors on the same device");
      const auto &matrix = Put ? a.out : input<Put>(a);
      constexpr auto limit = std::numeric_limits<int>::max();
      if (matrix.numel() > std::size_t(limit) || a.rows.numel() > std::size_t(limit / 2))
        return Support::No("BANG pair indexing requires INT32 element and index-word counts");
      int current = -1;
      if (cnrtGetDevice(&current) != cnrtSuccess)
        throw std::runtime_error("BANG pair indexing failed to query current device");
      if (current < 0 || std::size_t(current) != ctx.device.index())
        return Support::No("BANG pair indexing requires its owning current device");
      return Support::Yes();
    },
    [](const Context &, const typename Contract::Args &a, const typename Contract::Attrs &) {
      return std::make_unique<Plan<Put>>(a);
    }, device});
  registry.set_default<Contract>(device, id);
}

struct cambricon_bang_index_pairs final {
  static void publish(sdk::Registry &registry);
};

void cambricon_bang_index_pairs::publish(sdk::Registry &registry) {
  add<false>(registry, "index_pairs");
  add<true>(registry, "index_put_pairs");
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, cambricon_bang_index_pairs)
