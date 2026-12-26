#include <infini/ops/contracts/masked_fill_scalar.h>
#include "../common/primary_handle.h"
#include "../training_backend.h"
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>

namespace {
using namespace infini::ops;
using Contract = contracts::MaskedFillScalar;
constexpr auto device = Device::Type::kMetax;

constexpr unsigned width = 4096;

// The compact mask may repeat over leading axes, but needs one consecutive
// flag per row inside the repeated suffix. Interior broadcasts stay generic.
unsigned row_period(const Contract::Args &a) {
  const auto n = a.out.numel();
  if (a.out.dtype() != DataType::kFloat32 || n < 16 * width ||
      n > (std::uint64_t{1} << 32) || a.out.size(-1) != width ||
      !a.mask.ndim() || a.mask.size(-1) != 1)
    return 0;
  const auto flags = a.mask.numel();
  std::size_t suffix = 1;
  for (auto i = a.mask.ndim() - 1; i && suffix < flags; --i) {
    if (a.mask.size(i - 1) != a.out.size(a.out.ndim() - a.mask.ndim() + i - 1))
      return 0;
    suffix *= a.mask.size(i - 1);
  }
  return static_cast<unsigned>(flags);
}

using Pack = std::uint32_t __attribute__((vector_size(16), may_alias));

// One wave can skip an unchanged in-place row. Disjoint output needs
// more waves per block to overlap reads of unchanged rows with stores.
template <bool InPlace>
constexpr unsigned row_threads = InPlace ? 64 : 512;

template <bool InPlace>
__global__ void fill_rows(const Pack *input, const bool *mask, Pack *out,
                          unsigned rows, unsigned period, std::uint32_t word) {
  constexpr unsigned threads = row_threads<InPlace>;
  constexpr unsigned packs = width / 4;
  const Pack fill{word, word, word, word};
  for (unsigned row = blockIdx.x; row < rows; row += gridDim.x) {
    const auto start = row * packs + threadIdx.x;
    if (mask[row % period]) {
#pragma unroll
      for (unsigned j = 0; j < packs; j += threads) out[start + j] = fill;
    } else if constexpr (!InPlace) {
      Pack data[packs / threads];
#pragma unroll
      for (unsigned j = 0; j < packs; j += threads) data[j / threads] = input[start + j];
#pragma unroll
      for (unsigned j = 0; j < packs; j += threads) out[start + j] = data[j / threads];
    }
  }
}

struct Geometry {
  std::size_t shape[4];
  std::size_t mask_stride[4];
};

template<class T>
__global__ void masked_fill(const T *input, const bool *mask, T *out,
                            std::size_t n, Geometry geometry, float value) {
  for (std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
       i < n; i += std::size_t(gridDim.x) * blockDim.x) {
    auto remaining = i;
    std::size_t offset = 0;
    for (int axis = 3; axis >= 0; --axis) {
      const auto coordinate = remaining % geometry.shape[axis];
      remaining /= geometry.shape[axis];
      offset += coordinate * geometry.mask_stride[axis];
    }
    if (mask[offset]) out[i] = T(value);
    else out[i] = input[i];
  }
}

template<class T>
void launch(const Context &ctx, const Contract::Args &a, const Contract::Attrs &attrs,
            const Geometry &geometry, unsigned grid) {
  masked_fill<<<grid, 256, 0, static_cast<mcStream_t>(ctx.stream)>>>(
      static_cast<const T *>(a.input.data()), static_cast<const bool *>(a.mask.data()),
      static_cast<T *>(const_cast<void *>(a.out.data())), a.out.numel(), geometry,
      static_cast<float>(attrs.value));
}

class Plan final : public sdk::Implementation<Contract> {
  const metax::ContextIdentity owner_ = metax::current_context();
  const unsigned period_;

public:
  explicit Plan(const Contract::Args &a) : period_(row_period(a)) {}

  Support binding_support(const Context &) const override {
    if (!owner_.context || !(metax::current_context() == owner_))
      return Support::No("MetaX MaskedFill requires its preparing context");
    return Support::Yes();
  }

  void execute(const Context &ctx, const Contract::Args &a, const Contract::Attrs &attrs) override {
    const auto n = a.out.numel();
    if (!n) return;
    metax_training::Backend::check_launch();
    // The strict plan permits new addresses and exact input alias on rebind.
    if (period_ && reinterpret_cast<std::uintptr_t>(a.input.data()) % 16 == 0 &&
        reinterpret_cast<std::uintptr_t>(a.out.data()) % 16 == 0) {
      const auto rows = static_cast<unsigned>(n / width);
      const float value = static_cast<float>(attrs.value);
      std::uint32_t word;
      std::memcpy(&word, &value, sizeof(word));
      const auto stream = static_cast<mcStream_t>(ctx.stream);
      const auto *input = static_cast<const Pack *>(a.input.data());
      const auto *mask = static_cast<const bool *>(a.mask.data());
      auto *out = static_cast<Pack *>(const_cast<void *>(a.out.data()));
      if (input == out)
        fill_rows<true><<<std::min(rows, 8192u), row_threads<true>, 0, stream>>>(
            input, mask, out, rows, period_, word);
      else
        fill_rows<false><<<std::min(rows, 32768u), row_threads<false>, 0, stream>>>(
            input, mask, out, rows, period_, word);
      metax_training::Backend::check_launch();
      return;
    }
    Geometry geometry{{1, 1, 1, 1}, {0, 0, 0, 0}};
    const auto rank = a.out.ndim();
    const auto mask_pad = rank - a.mask.ndim();
    for (std::size_t i = 0; i < rank; ++i) {
      const auto axis = 4 - rank + i;
      geometry.shape[axis] = a.out.size(i);
      if (i >= mask_pad && a.mask.size(i - mask_pad) != 1)
        geometry.mask_stride[axis] = a.mask.stride(i - mask_pad);
    }
    const auto grid = unsigned(std::min<std::size_t>(1 + (n - 1) / 256, 65535));
    if (a.input.dtype() == DataType::kFloat32) launch<float>(ctx, a, attrs, geometry, grid);
    else if (a.input.dtype() == DataType::kFloat16) launch<__half>(ctx, a, attrs, geometry, grid);
    else launch<__maca_bfloat16>(ctx, a, attrs, geometry, grid);
    metax_training::Backend::check_launch();
  }
};

struct metax_maca_masked_fill_scalar final {
  static void publish(sdk::Registry &registry);
};

void metax_maca_masked_fill_scalar::publish(sdk::Registry &registry) {
  const auto id = std::string("metax.maca.masked_fill_scalar:") + Contract::hash;
  registry.add<Contract>({id, Contract::hash,
    [](const Context &ctx, const Contract::Args &a, const Contract::Attrs &) {
      const auto type = a.input.dtype();
      int current = -1;
      if (ctx.device.type() != device || a.input.device() != ctx.device ||
          a.mask.device() != ctx.device || a.out.device() != ctx.device ||
          (type != DataType::kFloat32 && type != DataType::kFloat16 && type != DataType::kBFloat16) ||
          a.input.shape() != a.out.shape() || a.out.ndim() > 4 ||
          !a.input.IsContiguous() || !a.mask.IsContiguous() || !a.out.IsContiguous() ||
          a.out.numel() > std::numeric_limits<std::ptrdiff_t>::max() / a.out.element_size() ||
          mcGetDevice(&current) != mcSuccess || current != ctx.device.index())
        return Support::No("MetaX MaskedFill requires contiguous matching input/output, contiguous mask, rank <= 4 and active device");
      if (ctx.stream) {
        mcCtx_t active{}, owner{};
        if (mcCtxGetCurrent(&active) != mcSuccess || !active ||
            mcStreamGetCtx(static_cast<mcStream_t>(ctx.stream), &owner) != mcSuccess || owner != active)
          return Support::No("MetaX MaskedFill requires a stream on the active context");
      }
      return Support::Yes();
    },
    [](const Context &, const Contract::Args &a, const Contract::Attrs &) { return std::make_unique<Plan>(a); }, device});
  registry.set_default<Contract>(device, id);
}
}
INFINIOPS_IMPLEMENTATION(GROUP, metax_maca_masked_fill_scalar)
