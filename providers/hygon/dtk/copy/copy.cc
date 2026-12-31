#include <infini/ops/detail/device_properties.h>
#include <infini/ops/contracts/copy.h>
#include "../../../common/copy/direct_copy.h"

#include "qualification.h"
#include "submission.h"
#include "bf16_rows.cuh"
#include "head128.cuh"
#include "head64.cuh"
#include "../../../common/cuda_style/copy/inline.cuh"
#include "../../../common/cuda_style/copy/rows.cuh"

// DTK's CUDA frontend cannot also include HIP headers.
extern "C" int hipStreamGetDevice(void *, int *);

#include <algorithm>
#include <cstdint>
#include <memory>
#include <type_traits>
#include <stdexcept>
#include <string>

namespace {
using namespace infini::ops;
using Contract = contracts::Copy;
constexpr auto device = Device::Type::kHygon;
using Backend = hygon::CopyRuntime;

class CopyPlan final : public sdk::Implementation<Contract> {
public:
  explicit CopyPlan(const Contract::Args &args) : submission_(args.input, args.out) {}

  void execute(const Context &context, const Contract::Args &args,
               const Contract::Attrs &) override {
    submission_.run(static_cast<Backend::Stream>(context.stream), args.input, args.out);
  }

private:
  hygon::CopySubmission submission_;
};

template <class Packet>
void submit_bf16_rows(cudaStream_t stream, movement::CopyRows layout, const Contract::Args &args) {
  constexpr auto pack = sizeof(Packet) / sizeof(std::uint16_t);
  // Matching address and pitch residues were checked for this binding.
  // Whole rows can reuse the existing kernel in units of packets.
  const auto start = reinterpret_cast<std::uintptr_t>(args.input.data()) / sizeof(std::uint16_t);
  if ((start | layout.width | layout.src_pitch) % pack == 0) {
    const movement::CopyRows packed{layout.rows, layout.width / pack,
                                    layout.src_pitch / pack, layout.dst_pitch / pack};
    cuda_style::launch_copy_rows<Packet>(packed, dim3(256), stream, args.input, args.out);
    return;
  }
  // A prefix can only reduce the number of full packets.
  const dim3 grid((layout.width / pack - 1) / 256 + 1, layout.rows);
  hygon::copy_bf16_edges<Packet><<<grid, 256, 0, stream>>>(
      static_cast<std::uint16_t *>(const_cast<void *>(args.out.data())),
      static_cast<const std::uint16_t *>(args.input.data()), layout);
}

// Neither fast path owns device metadata or retains the caller's addresses.
template <class Layout>
class LayoutPlan final : public sdk::Implementation<Contract> {
  Layout layout_;

  template <class Word>
  void submit(cudaStream_t stream, const Contract::Args &args) const {
    if constexpr (std::is_same_v<Layout, movement::CopyRows>) {
      // Wide column slices can reuse the row kernel in units of 16 bytes.
      // Check both addresses here: the plan may be rebound at any offset.
      const auto type = args.input.dtype();
      constexpr auto pack = sizeof(uint4) / sizeof(Word);
      if ((type == DataType::kBFloat16 || type == DataType::kFloat32) &&
          layout_.width >= 65536 && layout_.src_pitch >= layout_.width &&
          layout_.width % pack == 0 && layout_.src_pitch % pack == 0 &&
          layout_.dst_pitch % pack == 0 &&
          reinterpret_cast<std::uintptr_t>(args.input.data()) % 16 == 0 &&
          reinterpret_cast<std::uintptr_t>(args.out.data()) % 16 == 0) {
        const movement::CopyRows packed{layout_.rows, layout_.width / pack,
                                        layout_.src_pitch / pack, layout_.dst_pitch / pack};
        cuda_style::launch_copy_rows<uint4>(packed, dim3(256), stream, args.input, args.out);
        return;
      }
      const unsigned x = std::min<std::size_t>(256, layout_.width);
      cuda_style::launch_copy_rows<Word>(layout_, dim3(x, 256 / x), stream, args.input, args.out);
    } else {
      cuda_style::inline_copy::launch<Word>(layout_, stream, args.input, args.out);
    }
  }

public:
  explicit LayoutPlan(Layout layout) : layout_(layout) {}
  void execute(const Context &ctx, const Contract::Args &args, const Contract::Attrs &) override {
    if (args.input.data() == args.out.data()) return; // Only exact alias passes the rule.
    const auto check = [] {
      const auto status = cudaGetLastError();
      if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
    };
    const auto stream = static_cast<cudaStream_t>(ctx.stream);
    check();
    if (args.input.element_size() == 8) submit<std::uint64_t>(stream, args);
    else if (args.input.element_size() == 4) submit<std::uint32_t>(stream, args);
    else if constexpr (std::is_same_v<Layout, movement::CopyRows>) {
      const auto pack = args.input.dtype() == DataType::kBFloat16
          ? hygon::bf16_row_pack(layout_, args.input.data(), args.out.data()) : 0;
      if (pack == 8) submit_bf16_rows<uint4>(stream, layout_, args);
      else if (pack == 4) submit_bf16_rows<uint2>(stream, layout_, args);
      else if (pack == 2) submit_bf16_rows<std::uint32_t>(stream, layout_, args);
      else submit<std::uint16_t>(stream, args);
    } else if (!hygon::launch_head128(layout_, stream, args) &&
               !hygon::launch_head64(layout_, stream, args)) {
      submit<std::uint16_t>(stream, args);
    }
    check();
  }
};

struct hygon_dtk_copy final {
  static void publish(sdk::Registry &registry);
};

void hygon_dtk_copy::publish(sdk::Registry &registry) {
  const auto id = std::string("pilot.hygon.copy.0:") + Contract::hash;
  registry.add<Contract>({
      id, Contract::hash,
      [](const Context &context, const Contract::Args &args, const Contract::Attrs &) {
        int current = -1;
        if (Backend::GetDevice(&current) != Backend::kSuccess)
          current = -1;
        int owner = -1;
        if (context.stream && (hipStreamGetDevice(context.stream, &owner) != 0 || owner != current))
          return Support::No("DTK Copy requires a stream on the active device");
        return hygon::qualify_copy(context, args, current);
      },
      [](const Context &context, const Contract::Args &args, const Contract::Attrs &)
          -> std::unique_ptr<sdk::Kernel<Contract>> {
        if (auto direct = movement::GatherOrDirectCopy::prepare(context, args)) return direct;
        device_properties::LaunchLimits<cudaDeviceProp> properties{};
        if (!device_properties::read(properties, context.device.index(), cudaGetDeviceProperties, cudaSuccess))
          throw std::invalid_argument("Hygon Copy requires valid device launch limits");
        hygon::require_copy_launch_limits(args.out.numel(), properties.maxThreadsPerBlock,
                                          properties.maxGridSize[0]);
        if (properties.maxThreadsPerBlock >= 256) {
          if (auto rows = movement::copy_rows(args.input, args.out);
              rows && rows->rows <= static_cast<std::size_t>(properties.maxGridSize[1]) &&
              properties.maxThreadsDim[1] >= 256)
            return std::make_unique<LayoutPlan<movement::CopyRows>>(*rows);
          if (auto layout = movement::inline_copy_layout(args.input, args.out))
            return std::make_unique<LayoutPlan<movement::InlineCopyLayout>>(*layout);
        }
        return std::make_unique<CopyPlan>(args);
      },
      device});
  registry.set_default<Contract>(device, id);
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, hygon_dtk_copy)
