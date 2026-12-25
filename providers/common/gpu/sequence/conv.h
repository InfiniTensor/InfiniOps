#pragma once
#include "state.h"

namespace {
// One lane owns a full channel. Forward-order history movement handles
// in-place updates, even when the sequence is shorter than the history.
__global__ void convolve(StatePool slots, Floating x, Floating weight, Floating bias,
                         Floating out, Size dilation) {
  const Size width = slots.state.sizes[2], channels = x.sizes[2], taps = weight.sizes[2];
  for (Size i = worker(); i < slots.requests * channels; i += workers()) {
    Size src, dst, begin, end;
    if (!slots.resolve(i / channels, src, dst, begin, end)) continue;
    const Size c = i % channels;
    const Size read = (src * channels + c) * width, write = (dst * channels + c) * width;
    for (Size t = begin; t < end; ++t) {
      float z = 0;
      for (Size k = 0; k < taps; ++k) {
        const Size offset = (t - begin) + k * dilation;
        const float a = offset < width ? slots.state.read(read + offset)
                                      : x.read((begin + (offset - width)) * channels + c);
        z += weight.read(c * taps + k) * a;
      }
      out.write(t * channels + c, z + bias.read(c));
    }
    for (Size j = 0; j < width; ++j) {
      const Size offset = end - begin + j;
      const float a = offset < width ? slots.state.read(read + offset)
                                    : x.read((begin + (offset - width)) * channels + c);
      slots.destination.write(write + j, a);
    }
  }
}
inline void submit_conv(const Context &ctx, const StatePool &slots, const Tensor &input,
                        const Tensor &weight, Floating bias, const Tensor &out, Size dilation) {
  const Size count = slots.requests * input.size(2);
  if (!count) return;
  convolve<<<blocks(count), 256, 0, static_cast<Stream>(ctx.stream)>>>(
      slots, Floating(input), Floating(weight), bias, Floating(out), dilation);
  check_launch();
}
} // namespace
