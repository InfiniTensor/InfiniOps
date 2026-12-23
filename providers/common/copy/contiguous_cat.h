#pragma once

#include <infini/ops/contracts/cat.h>
#include <infini/rt.h>

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace infini::ops::movement::contiguous_cat {
using Contract = contracts::Cat;
namespace rt = infini::rt::runtime;

inline Support supports(const Context &ctx, const Contract::Args &args, const Contract::Attrs &) {
  if (ctx.device.type() == Device::Type::kCpu || ctx.device.type() != infini::rt::runtime_device_type() ||
      args.out.device() != ctx.device || !args.out.IsContiguous())
    return Support::No("runtime Cat requires contiguous output on the current device");
  int current = -1;
  if (rt::GetDevice(&current) != rt::kSuccess || current != ctx.device.index())
    return Support::No("runtime Cat requires its owning current device");
  const auto width = args.out.element_size();
  if (!width || args.out.numel() > std::numeric_limits<std::size_t>::max() / width)
    return Support::No("runtime Cat output byte size overflows");
  for (const auto &input : args.inputs) {
    if (input.device() != ctx.device || !input.IsContiguous() ||
        input.numel() > std::numeric_limits<std::size_t>::max() / width)
      return Support::No("runtime Cat requires contiguous inputs on the same device");
  }
  return Support::Yes();
}

inline void copy_rows(rt::Stream stream, char *destination, const char *source,
                      std::size_t outer, std::size_t bytes, std::size_t output_pitch) {
  for (std::size_t row = 0; row < outer; ++row) {
    const auto status = rt::MemcpyAsync(destination + row * output_pitch,
                                        source + row * bytes, bytes,
                                        rt::kMemcpyDeviceToDevice,
                                        stream);
    if (status != rt::kSuccess)
      throw std::runtime_error("InfiniRT Cat device copy failed: " + std::to_string(int(status)));
  }
}

// Cat V1 checks shapes, axis, aliasing and storage spans before dispatch.
// Each non-empty input contributes one contiguous segment per output row.
template <class Submit>
void execute(const Context &ctx, const Contract::Args &args, const Contract::Attrs &attrs,
             Submit submit) {
  if (!args.out.numel()) return;
  const auto rank = static_cast<int64_t>(args.out.ndim());
  const auto axis = attrs.dim < 0 ? attrs.dim + rank : attrs.dim;
  std::size_t outer = 1;
  for (int64_t i = 0; i < axis; ++i) outer *= args.out.size(i);
  const auto element_size = args.out.element_size();
  const auto output_pitch = (args.out.numel() / outer) * element_size;
  auto *output = static_cast<char *>(const_cast<void *>(args.out.data()));
  std::size_t offset = 0;
  for (const auto &input : args.inputs) {
    if (!input.numel()) continue;
    const auto bytes = (input.numel() / outer) * element_size;
    const auto *source = static_cast<const char *>(input.data());
    submit(static_cast<rt::Stream>(ctx.stream), output + offset, source, outer, bytes, output_pitch);
    offset += bytes;
  }
}
} // namespace infini::ops::movement::contiguous_cat
