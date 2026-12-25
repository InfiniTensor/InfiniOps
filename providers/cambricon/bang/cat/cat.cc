#include <infini/ops/contracts/cat.h>
#include <infini/rt.h>
#include "../../../common/copy/contiguous_cat.h"
#include <cnrt.h>
#include <limits>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

extern "C" void cam_cat_copy_rows(cnrtQueue_t, const char*, char*,
                                  std::size_t, std::size_t, std::size_t, std::size_t);

namespace {
using namespace infini::ops;
using Contract = contracts::Cat;
namespace rt = infini::rt::runtime;
constexpr auto device = Device::Type::kCambricon;

// Cat's contract validates rank, axis, strides and the addressable byte span.
// Flatten the prefix only if each successive row starts one fixed pitch later.
// Return zero for an unsupported nonempty view. data() already includes its offset.
std::size_t input_pitch(const Tensor& input, int64_t dim) {
  if (!input.numel()) return 0;
  const auto rank = static_cast<int64_t>(input.ndim());
  const auto axis = dim < 0 ? dim + rank : dim;
  std::size_t expected = 1, pitch = 0;
  for (auto i = rank; i-- > 0;) {
    const auto extent = input.size(i);
    if (extent == 1) continue;
    const auto stride = static_cast<std::size_t>(input.stride(i));
    if (i < axis && !pitch) {
      if (stride < expected) return 0;
      pitch = stride;
    } else if (stride != expected) {
      return 0;
    }
    if (stride > std::numeric_limits<std::size_t>::max() / extent) return 0;
    expected = stride * extent;
  }
  return (pitch ? pitch : expected) * input.element_size();
}

bool pitched(const Contract::Args &args, const Contract::Attrs &attrs) {
  if (!args.out.IsContiguous()) return false;
  for (const auto &x : args.inputs)
    if (x.numel() && !input_pitch(x, attrs.dim)) return false;
  return true;
}

Support supports(const Context& context, const Contract::Args& args, const Contract::Attrs& attrs) {
  if (context.device.type() != device)
    return Support::No("Cambricon Cat requires a Cambricon device");
  if (pitched(args, attrs)) return movement::transfer::supports(context);
  return movement::contiguous_cat::supports(context, args, attrs);
}

class Plan final : public sdk::Implementation<Contract> {
  std::vector<std::size_t> pitches_;
  std::optional<movement::contiguous_cat::Layout> strided_;

 public:
  Plan(const Contract::Args& args, const Contract::Attrs& attrs) {
    if (!pitched(args, attrs)) {
      strided_.emplace(args, attrs);
      return;
    }
    pitches_.reserve(args.inputs.size());
    for (const auto& input : args.inputs) pitches_.push_back(input_pitch(input, attrs.dim));
  }

  void execute(const Context& context, const Contract::Args& args, const Contract::Attrs& attrs) override {
    if (strided_)
      return strided_->execute(static_cast<rt::Stream>(context.stream), args,
                               movement::contiguous_cat::copy_rows);
    if (!args.out.numel()) return;
    const auto rank = static_cast<int64_t>(args.out.ndim());
    const auto axis = attrs.dim < 0 ? attrs.dim + rank : attrs.dim;
    std::size_t outer = 1;
    for (int64_t i = 0; i < axis; ++i) outer *= args.out.size(i);
    const auto element_size = args.out.element_size();
    const auto output_pitch = (args.out.numel() / outer) * element_size;
    auto* output = static_cast<char*>(const_cast<void*>(args.out.data()));
    std::size_t offset = 0;
    for (std::size_t i = 0; i < args.inputs.size(); ++i) {
      const auto& input = args.inputs[i];
      if (!input.numel()) continue;
      const auto bytes = (input.numel() / outer) * element_size;
      const auto* source = static_cast<const char*>(input.data());
      if (outer == 1) {
        movement::transfer::submit(static_cast<rt::Stream>(context.stream), output + offset, source, bytes);
      } else {
        cam_cat_copy_rows(static_cast<cnrtQueue_t>(context.stream), source, output + offset,
                          bytes, pitches_[i], output_pitch, outer);
        if (cnrtGetLastError() != cnrtSuccess)
          throw std::runtime_error("Cambricon Cat pitched copy launch failed");
      }
      offset += bytes;
    }
  }
};

struct cambricon_bang_cat final {
  static void publish(sdk::Registry& registry);
};

void cambricon_bang_cat::publish(sdk::Registry& registry) {
  const auto id = std::string("cambricon.bang.cat:") + Contract::hash;
  registry.add<Contract>({id, Contract::hash, supports,
      [](const Context&, const Contract::Args& args, const Contract::Attrs& attrs) {
        return std::make_unique<Plan>(args, attrs);
      }, device});
  registry.set_default<Contract>(device, id);
}
}  // namespace

INFINIOPS_IMPLEMENTATION(GROUP, cambricon_bang_cat)
