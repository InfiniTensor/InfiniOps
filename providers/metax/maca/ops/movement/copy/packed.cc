#include <infini/ops/contracts/copy.h>
#include <infini/ops/source_provider.h>
#include "../../../common/primary_handle.h"
#include "../../../stream_context.h"
#include "../../../../../common/copy/transfer.h"

#include <cstdint>
#include <stdexcept>

namespace {
using namespace infini::ops;

template <class Word>
__global__ void copy_segment(Word *__restrict__ dst, const Word *__restrict__ src,
                             unsigned count) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) dst[i] = src[i];
}

void check_launch() {
  const auto status = mcGetLastError();
  if (status != mcSuccess) throw std::runtime_error(mcGetErrorString(status));
}

// Explicit alternative for repeated dense copies into subranges. A prepared
// plan may move between streams and rebind at different byte alignments.
struct Packed final : sdk::Implementation<contracts::Copy> {
  const metax::ContextIdentity owner = metax::current_context();

  static Support supports(const Context &ctx, const Args &a, const Attrs &) {
    if ((a.input.dtype() != DataType::kBFloat16 && a.input.dtype() != DataType::kFloat32) ||
        a.input.shape() != a.out.shape() || !a.input.IsContiguous() || !a.out.IsContiguous())
      return Support::No("packed Copy requires equal contiguous BF16 or FP32 tensors");
    if (!metax::owns_stream(ctx) || !metax::current_context().context)
      return Support::No("packed Copy requires a stream on the active MetaX context");
    return Support::Yes();
  }

  Support binding_support(const Context &) const override {
    return owner.context && owner == metax::current_context()
               ? Support::Yes()
               : Support::No("packed Copy changed MetaX context");
  }

  void execute(const Context &ctx, const Args &a, const Attrs &) override {
    const auto *src = static_cast<const char *>(a.input.data());
    auto *dst = static_cast<char *>(const_cast<void *>(a.out.data()));
    if (!a.out.numel() || dst == src) return;

    const auto bytes = a.out.numel() * a.out.element_size();
    const auto alignment = reinterpret_cast<std::uintptr_t>(dst) |
                           reinterpret_cast<std::uintptr_t>(src) | bytes;
    const auto stream = static_cast<mcStream_t>(ctx.stream);
    // Keep large transfers and long unaligned tails on the runtime path.
    // Include the size in the alignment check so no vector spans the end.
    check_launch();
    if (bytes > 32 * 1024 * 1024 || ((alignment & 7) && bytes > 64 * 1024))
      return movement::transfer::submit(stream, dst, src, bytes);

    const auto launch = [&](auto word) {
      using T = decltype(word);
      constexpr unsigned threads = 256;
      const auto count = static_cast<unsigned>(bytes / sizeof(T));
      copy_segment<T><<<(count - 1) / threads + 1, threads, 0, stream>>>(
          reinterpret_cast<T *>(dst), reinterpret_cast<const T *>(src), count);
    };
    if (!(alignment & 15)) launch(uint4{});
    else if (!(alignment & 7)) launch(uint2{});
    else if (!(alignment & 3)) launch(std::uint32_t{});
    else launch(std::uint16_t{});
    check_launch();
  }
};
} // namespace

INFINIOPS_IMPLEMENTATION(VARIANT, Packed)
