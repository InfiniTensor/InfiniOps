#include <infini/ops/contracts/copy.h>
#ifndef INFINIOPS_NVIDIA_COPY_FROZEN_PROFILE
#include "../../../common/copy/direct_copy.h"
#endif
#include <cuda.h>

#include "native/cuda/nvidia/caster.cuh"
#include "native/cuda/nvidia/runtime_.h"
#include "../../../common/cuda_style/copy/submission.h"
#include "../../../common/cuda_style/copy/rows.cuh"
#include "shared_metadata.h"
#include "../../../common/cuda_style/copy/inline.cuh"

#include <cstdint>
#include <limits>
#include <stdexcept>

namespace {
using namespace infini::ops;
using Contract = contracts::Copy;
constexpr auto device = Device::Type::kNvidia;
using Backend = Runtime<device>;
#ifndef INFINIOPS_NVIDIA_COPY_SHARED_METADATA
#define INFINIOPS_NVIDIA_COPY_SHARED_METADATA 1
#endif
using Metadata = nvidia::copy_metadata::DescriptorStorage<Backend,
    INFINIOPS_NVIDIA_COPY_SHARED_METADATA != 0>;

#ifndef INFINIOPS_NVIDIA_COPY_FROZEN_PROFILE
struct BoundContext {
  nvidia::copy_metadata::Owner owner = nvidia::copy_metadata::Owner::current();
  void operator()(const Context &ctx) const {
    owner.validate(static_cast<CUstream>(ctx.stream));
  }
};

class RowCopyPlan final : public sdk::Implementation<Contract> {
public:
  explicit RowCopyPlan(movement::CopyRows rows)
      : rows_(rows), block_(rows.width <= 2 * warp ? dim3(warp, threads / warp)
                                                   : dim3(threads)) {}

  bool capture_safe() const override { return true; }

  void execute(const Context &ctx, const Contract::Args &args,
               const Contract::Attrs &) override {
    validate_(ctx);
    if (args.input.data() == args.out.data())
      return; // Copy V1 permits only exact aliases or disjoint views.
    const auto stream = static_cast<Backend::Stream>(ctx.stream);
    const auto prior = cudaPeekAtLastError();
    if (prior != cudaSuccess)
      throw std::runtime_error(cudaGetErrorString(prior));
    DispatchFunc<AllTypes>(
        {static_cast<int64_t>(args.out.dtype())},
        [&](auto tag) {
          using Word = TypeMapType<device, ListGet<0>(tag)>;
          cuda_style::launch_copy_rows<Word>(rows_, block_, stream, args.input, args.out);
        },
        "NVIDIA pitched Copy");
    const auto status = cudaPeekAtLastError();
    if (status != cudaSuccess)
      throw std::runtime_error(cudaGetErrorString(status));
  }

private:
  BoundContext validate_;
  // A warp handles each narrow row. Wider rows use the full block.
  static constexpr unsigned warp = 32, threads = 256;
  const movement::CopyRows rows_;
  const dim3 block_;
};

void submit_inline(const Context &context, const Contract::Args &args,
                   const cuda_style::inline_copy::Layout &layout) {
  const auto check_launch = [] {
    const auto status = cudaPeekAtLastError();
    if (status != cudaSuccess)
      throw std::runtime_error(cudaGetErrorString(status));
  };
  const auto stream = static_cast<Backend::Stream>(context.stream);
  check_launch();
  DispatchFunc<AllTypes>(
      {static_cast<int64_t>(args.out.dtype())},
      [&](auto tag) {
        using Word = TypeMapType<device, ListGet<0>(tag)>;
        cuda_style::inline_copy::launch<Word>(layout, stream, args.input, args.out);
      },
      "NVIDIA strided Copy");
  check_launch();
}
#endif

class CopyPlan final : public sdk::Implementation<Contract> {
public:
  explicit CopyPlan(const Contract::Args &args) : submission_(args.input, args.out) {}

  bool capture_safe() const override { return true; }

  void execute(const Context &context, const Contract::Args &args,
               const Contract::Attrs &) override {
    owner_.validate(static_cast<CUstream>(context.stream));
    submission_.run(static_cast<Backend::Stream>(context.stream), args.input, args.out);
  }

private:
  const nvidia::copy_metadata::Owner owner_ = nvidia::copy_metadata::Owner::current();
  cuda_style::CopySubmission<Backend, Metadata> submission_;
};

struct nvidia_cuda_copy final {
  static void publish(sdk::Registry &registry);
};

void nvidia_cuda_copy::publish(sdk::Registry &registry) {
#ifdef INFINIOPS_NVIDIA_COPY_FROZEN_PROFILE
  const auto id = std::string("lm.native.nvidia.copy.0:") + Contract::hash;
#else
  const std::string id = "nvidia.cuda.copy";
#endif
  registry.add<Contract>({
      id, Contract::hash,
      [](const Context &context, const Contract::Args &args, const Contract::Attrs &) {
        if (context.device.type() != device)
          return Support::No("NVIDIA Copy requires an NVIDIA context");
        constexpr auto max_elements = std::uint64_t{1} + std::numeric_limits<std::uint32_t>::max();
        if (args.out.numel() > max_elements)
          return Support::No("pinned NVIDIA Copy exceeds the kernel index range");
        int current = -1;
        if (Backend::GetDevice(&current) != Backend::kSuccess || current < 0 ||
            context.device.index() != current)
          return Support::No("NVIDIA Copy requires its owning device");
        CUcontext owner = nullptr;
        if (cuCtxGetCurrent(&owner) != CUDA_SUCCESS ||
            !nvidia::copy_metadata::Owner::accepts(static_cast<CUstream>(context.stream), owner))
          return Support::No("NVIDIA Copy requires a stream in the current CUDA context");
        return Support::Yes();
      },
      [](const Context &context, const Contract::Args &args, const Contract::Attrs &)
          -> std::unique_ptr<sdk::Kernel<Contract>> {
#ifndef INFINIOPS_NVIDIA_COPY_FROZEN_PROFILE
        if (auto direct = movement::GatherOrDirectCopy::prepare(context, args)) return direct;
        // Frozen Cat can delegate to this provider. Keep its original CopyPlan.
        // The element limit bounds grid.x to 2^24, including the narrow path.
        constexpr std::size_t max_grid_y = 65535;
        if (auto rows = movement::copy_rows(args.input, args.out);
            rows && rows->rows <= max_grid_y)
          return std::make_unique<RowCopyPlan>(*rows);
        if (auto layout = movement::inline_copy_layout(args.input, args.out))
          return std::make_unique<cuda_style::inline_copy::Plan<submit_inline, true, BoundContext>>(*layout);
#endif
        return std::make_unique<CopyPlan>(args);
      },
      device});
#ifdef INFINIOPS_NVIDIA_COPY_FROZEN_PROFILE
  registry.set_default<Contract>(device, id);
#endif
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, nvidia_cuda_copy)
