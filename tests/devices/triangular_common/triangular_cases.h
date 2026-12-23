#pragma once

#include <infini/ops/provider_sdk.h>
#include <infini/ops/testing/unary_suite.h>

#include <cstdint>
#include <stdexcept>
#include <type_traits>

namespace infini::ops {
class Handle;
}

namespace infini::ops::testing {

template <class LegacyKey, class Contract, class Buffer, class Synchronize>
void run_triangular_case(const Context &context, const UnaryCase &fixture,
                         std::int64_t diagonal, Synchronize synchronize,
                         bool capture_safe = false) {
  Buffer src(fixture.input), out(fixture.initial), rebound(fixture.initial);
  const auto view = [&](const Buffer &storage, const auto &shape, const auto &strides) {
    return Tensor(storage.data(), shape, DataType::kFloat32, context.device,
                  suite_strides(shape, strides));
  };
  const auto input = view(src, fixture.input_shape, fixture.input_strides);
  const auto output = view(out, fixture.output_shape, fixture.output_strides);
  const auto second = view(rebound, fixture.output_shape, fixture.output_strides);
  const auto verify = [&](const Buffer &buffer) {
    synchronize();
    check_unary_storage(fixture, src.download(), buffer.download());
  };

  if constexpr (!std::is_void_v<LegacyKey>) {
    const auto config = LegacyKey::DefaultConfig(context.device.type());
    if (!LegacyKey::CanMake(config, input, diagonal, output))
      throw std::runtime_error("legacy CanMake rejected a supported triangular case");
    std::conditional_t<std::is_void_v<LegacyKey>, LegacyKey, Handle> handle;
    handle.set_stream(context.stream);
    LegacyKey::Call(handle, config, input, diagonal, output);
    verify(out);

    out.upload(fixture.initial);
    auto legacy = LegacyKey::Make(config, input, diagonal, output);
    if (legacy->capture_safe() != capture_safe || legacy->workspace_size_in_bytes())
      throw std::runtime_error("unexpected legacy triangular Plan capabilities");
    (*legacy)(handle, input, diagonal, output);
    verify(out);
  }

  out.upload(fixture.initial);
  auto plan = sdk::global_registry().prepare<Contract>(context, {input, output}, {diagonal});
  if (plan.capture_safe() != capture_safe || plan.workspace_size_in_bytes())
    throw std::runtime_error("unexpected typed triangular Plan capabilities");
  plan.run(context, {input, output});
  verify(out);

  out.upload(fixture.initial);
  plan.run(context, {input, second});
  verify(rebound);
  if (out.download() != fixture.initial)
    throw std::runtime_error("typed triangular Plan wrote its obsolete binding");
}
} // namespace infini::ops::testing
