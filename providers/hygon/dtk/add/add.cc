#include "kernel.h"

#include "native/cuda/hygon/caster.cuh"
#include "native/cuda/hygon/runtime_.h"
#include "../../../common/cuda_style/add/exact_alias.h"
#include "qualification.h"

#include <cstddef>
#include <cstdint>
#include <type_traits>

// Use the native HIP ABI without mixing HIP and DTK CUDA frontend headers.
extern "C" int hipStreamGetDevice(void *, int *);

namespace {
using namespace infini::ops;
using Contract = contracts::Add;
constexpr auto device = Device::Type::kHygon;
using Backend = Runtime<device>;

// Load both operands before writing. Any two or all three bindings may alias.
template <class Storage, int Width>
__global__ void dense_add(Storage *out, const Storage *input, const Storage *other,
                          std::size_t packs, double alpha) {
  const auto i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= packs)
    return;
  constexpr auto bytes = sizeof(Storage) * Width;
  const auto offset = i * Width;
  Storage a[Width], b[Width], result[Width];
  __builtin_memcpy(a, __builtin_assume_aligned(input + offset, bytes), bytes);
  __builtin_memcpy(b, __builtin_assume_aligned(other + offset, bytes), bytes);
#pragma unroll
  for (int lane = 0; lane < Width; ++lane)
    result[lane] = AddOp<device>{alpha}(a[lane], b[lane]);
  __builtin_memcpy(__builtin_assume_aligned(out + offset, bytes), result, bytes);
}

struct DenseAddPolicy : cuda_style::ExactAliasAddKernelPolicy {
  template <Device::Type DeviceType, class Storage, int BlockSize, class Stream>
  static void launch(dim3 grid, dim3 block, Stream stream, Storage *out,
                     const Storage *input, const Storage *other,
                     const std::size_t *shape, const std::size_t *input_shape,
                     const std::size_t *other_shape, const std::ptrdiff_t *out_strides,
                     const std::ptrdiff_t *input_strides, const std::ptrdiff_t *other_strides,
                     std::size_t count, std::size_t rank, bool out_contiguous,
                     bool input_contiguous, bool other_contiguous, double alpha) {
    if constexpr (IsFP16<DeviceType, Storage> || IsBFloat16<DeviceType, Storage> ||
                  std::is_same_v<Storage, float>) {
      if (out_contiguous && input_contiguous && other_contiguous) {
        // Plans can be rebound to addresses with different alignment.
        constexpr int width = 16 / sizeof(Storage);
        const auto addresses = reinterpret_cast<std::uintptr_t>(input) |
                               reinterpret_cast<std::uintptr_t>(other) |
                               reinterpret_cast<std::uintptr_t>(out);
        if (addresses % 16 == 0 && count % width == 0) {
          const auto packs = count / width;
          const dim3 blocks(utils::CeilDiv(packs, block.x));
          dense_add<Storage, width><<<blocks, block, 0, stream>>>(out, input, other, packs, alpha);
        } else {
          dense_add<Storage, 1><<<grid, block, 0, stream>>>(out, input, other, count, alpha);
        }
        return;
      }
    }
    return cuda_style::ExactAliasAddKernelPolicy::launch<DeviceType, Storage, BlockSize>(
        grid, block, stream, out, input, other, shape, input_shape, other_shape,
        out_strides, input_strides, other_strides, count, rank, out_contiguous,
        input_contiguous, other_contiguous, alpha);
  }
};

template <bool ExactAlias = false>
class AddPlan final : public sdk::Implementation<Contract> {
public:
  explicit AddPlan(const Contract::Args &args)
      : submission_(args.input, args.other, args.out) {}

  AddPlan(const Contract::Args &args, const Tensor::Strides &input_strides,
          const Tensor::Strides &other_strides, bool input_contiguous, bool other_contiguous)
      : submission_(args.out, input_strides, other_strides, input_contiguous, other_contiguous) {}

  void execute(const Context &context, const Contract::Args &args,
               const Contract::Attrs &attrs) override {
    submission_.run(static_cast<Backend::Stream>(context.stream), args.input.data(),
                    args.other.data(), const_cast<void *>(args.out.data()), attrs.alpha);
  }

private:
  std::conditional_t<ExactAlias, cuda_style::BinarySubmission<Backend, DenseAddPolicy>,
                     cuda_style::AddSubmission<Backend, cuda_style::LocalMetadata<CudaDeviceBuffer<Backend>>, true>> submission_;
};

struct hygon_dtk_add final {
  static void publish(sdk::Registry &registry);
};

void hygon_dtk_add::publish(sdk::Registry &registry) {
  const auto id = std::string("pilot.hygon.add.0:") + Contract::hash;
  registry.add<Contract>({
      id, Contract::hash,
      [](const Context &context, const Contract::Args &args, const Contract::Attrs &) {
        auto support = hygon::qualify_add(context, args.input, args.other, args.out);
        if (!support || !context.stream) return support;
        // Check the current binding, including when a prepared plan changes streams.
        int owner = -1;
        if (hipStreamGetDevice(context.stream, &owner) != 0 || owner != context.device.index())
          return Support::No("Hygon Add requires a stream on the active device");
        return support;
      },
      [](const Context &, const Contract::Args &args, const Contract::Attrs &) {
        return hygon::prepare_add(args);
      },
      device});
  registry.set_default<Contract>(device, id);
}
} // namespace

namespace infini::ops::hygon {
std::unique_ptr<sdk::Kernel<contracts::Add>> prepare_add(const contracts::Add::Args &args) {
  return std::make_unique<AddPlan<true>>(args);
}

std::unique_ptr<sdk::Kernel<contracts::Add>>
prepare_add(const contracts::Add::Args &args, const Tensor::Strides &input_strides,
            const Tensor::Strides &other_strides, bool input_contiguous, bool other_contiguous) {
  return std::make_unique<AddPlan<>>(args, input_strides, other_strides,
                                    input_contiguous, other_contiguous);
}
} // namespace infini::ops::hygon

INFINIOPS_IMPLEMENTATION(GROUP, hygon_dtk_add)
