#include <common/maca_bfloat16.h>
#include <common/maca_fp16.h>
#include <mcr/mc_runtime.h>

#include <infini/ops/compat/generated.h>
#include <infini/ops/contracts/causal_conv1d.h>
#include <infini/ops/contracts/chunk_gated_delta_rule.h>
#include <infini/ops/contracts/fused_gated_delta_net_gating.h>
#include <infini/ops/contracts/i8_gemm.h>
#include <infini/ops/contracts/layer_norm.h>
#include <infini/ops/contracts/mamba_selective_scan.h>
#include <infini/ops/contracts/moe_fused_dense.h>
#include <infini/ops/contracts/mrope.h>
#include <infini/ops/contracts/per_channel_quant_i8.h>
#include <infini/ops/contracts/recurrent_gated_delta_rule.h>
#include <infini/ops/contracts/resize_bilinear2d.h>
#include <infini/ops/testing/tensor_case_values.h>

#include <cmath>
#include <cstdint>
#include <iostream>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <vector>

namespace infini::ops::sdk {
INFINIOPS_INTERNAL void register_assembled_providers(Registry &registry);
}

namespace {
using namespace infini::ops;

struct Fixture {
  std::optional<DataType> dtype;
  Tensor::Shape shape;
  Tensor::Strides strides;
  std::vector<float> initial, expected;
  float atol{};
  bool output{};
  std::vector<std::int64_t> integer_initial, integer_expected;
  std::vector<float> legacy_expected;
};

void check(mcError_t status) {
  if (status != mcSuccess)
    throw std::runtime_error(mcGetErrorString(status));
}

template <class F> void visit_dtype(DataType dtype, F fn) {
  switch (dtype) {
    case DataType::kFloat16: fn(__half(0.f)); break;
    case DataType::kBFloat16: fn(__maca_bfloat16(0.f)); break;
    case DataType::kFloat32: fn(float{}); break;
    case DataType::kFloat64: fn(double{}); break;
    case DataType::kInt8: fn(std::int8_t{}); break;
    case DataType::kInt32: fn(std::int32_t{}); break;
    case DataType::kInt64: fn(std::int64_t{}); break;
    default: throw std::invalid_argument("unsupported MACA fixture dtype");
  }
}

using Allocation = std::unique_ptr<void, decltype(&mcFree)>;

Allocation allocate(std::size_t bytes) {
  void *value = nullptr;
  if (bytes)
    check(mcMalloc(&value, bytes));
  return {value, mcFree};
}

template <class Mapping, class MakeArgs>
void run_case(const sdk::Registry &registry, const Context &context, const char *name,
              const std::vector<Fixture> &fixtures, typename Mapping::Contract::Attrs attrs, MakeArgs make_args) {
  using Modern = typename Mapping::Contract;
  using Legacy = typename Mapping::Invocation;
  using Key = typename Legacy::OperatorKey;
  std::vector<Allocation> allocations;
  std::vector<std::optional<Tensor>> views(fixtures.size());
  allocations.reserve(fixtures.size());
  for (std::size_t i = 0; i < fixtures.size(); ++i) {
    const auto &fixture = fixtures[i];
    auto storage = allocate(0);
    if (fixture.dtype) {
      if (fixture.initial.size() != fixture.expected.size() ||
          fixture.integer_initial.size() != fixture.integer_expected.size() ||
          (!fixture.legacy_expected.empty() && fixture.initial.size() != fixture.legacy_expected.size()))
        throw std::invalid_argument("fixture storage and golden sizes differ");
      visit_dtype(*fixture.dtype, [&](auto sample) {
        storage = allocate((fixture.initial.size() + fixture.integer_initial.size()) * sizeof(sample));
      });
      if (fixture.strides.empty())
        views[i].emplace(storage.get(), fixture.shape, *fixture.dtype, context.device);
      else
        views[i].emplace(storage.get(), fixture.shape, *fixture.dtype, context.device, fixture.strides);
    }
    allocations.push_back(std::move(storage));
  }

  const auto reset = [&] {
    for (std::size_t i = 0; i < fixtures.size(); ++i) {
      const auto &fixture = fixtures[i];
      if (!fixture.dtype || (fixture.initial.empty() && fixture.integer_initial.empty()))
        continue;
      visit_dtype(*fixture.dtype, [&](auto sample) {
        using T = decltype(sample);
        std::vector<T> values;
        if constexpr (std::is_integral_v<T>)
          values.assign(fixture.integer_initial.begin(), fixture.integer_initial.end());
        else
          values.assign(fixture.initial.begin(), fixture.initial.end());
        check(mcMemcpy(allocations[i].get(), values.data(), values.size() * sizeof(T), mcMemcpyHostToDevice));
      });
    }
  };
  const auto verify = [&](bool wrote_output, bool legacy = false, bool mrope_alias = false) {
    check(mcStreamSynchronize(static_cast<mcStream_t>(context.stream)));
    for (std::size_t i = 0; i < fixtures.size(); ++i) {
      const auto &fixture = fixtures[i];
      if (!fixture.dtype || (fixture.initial.empty() && fixture.integer_initial.empty()))
        continue;
      const bool golden = mrope_alias ? i < 2 : wrote_output && fixture.output;
      const auto &result = mrope_alias && i < 2 ? fixtures[i + 5] : fixture;
      visit_dtype(*fixture.dtype, [&](auto sample) {
        using T = decltype(sample);
        std::vector<T> actual(fixture.initial.size() + fixture.integer_initial.size());
        check(mcMemcpy(actual.data(), allocations[i].get(), actual.size() * sizeof(T), mcMemcpyDeviceToHost));
        for (std::size_t j = 0; j < actual.size(); ++j) {
          bool matches;
          if constexpr (std::is_integral_v<T>) {
            const auto expected = golden ? fixture.integer_expected[j] : fixture.integer_initial[j];
            matches = std::int64_t(actual[j]) == expected;
          } else {
            const auto &expected_values = legacy && !result.legacy_expected.empty()
                ? result.legacy_expected : result.expected;
            const float expected = golden ? expected_values[j] : float(T(fixture.initial[j]));
            matches = std::isfinite(float(actual[j])) && std::abs(float(actual[j]) - expected) <= (golden ? result.atol : 0.f);
          }
          if (!matches)
            throw std::runtime_error(std::string(name) + " tensor " + std::to_string(i) +
                                     " differs at element " + std::to_string(j));
        }
      });
    }
  };

  const auto args = make_args(views);
  const auto native = Mapping::arguments(args, attrs);
  const typename Legacy::Args legacy_args(native);
  reset();
  if constexpr (std::is_same_v<Modern, contracts::CausalConv1d>) {
    if (args.cu_seqlens && args.cu_seqlens->size(0) > 1) {
      // An extra slot in the backing buffer keeps every strided coordinate
      // addressable. Only the unsupported boundary stride should reject it.
      const auto &bounds = *args.cu_seqlens;
      auto padded = allocate((2 * bounds.size(0) - 1) * bounds.element_size());
      auto rejected = args;
      rejected.cu_seqlens.emplace(padded.get(), bounds.shape(), bounds.dtype(),
                                  bounds.device(), Tensor::Strides{2});
      if (registry.can_prepare<Modern>(context, rejected, attrs))
        throw std::runtime_error("causal convolution accepted noncontiguous boundaries");
    }
  }
  if constexpr (std::is_same_v<Modern, contracts::ResizeBilinear2d>) {
    auto explicit_scale = attrs;
    explicit_scale.scales_h = 2.0;
    if (registry.can_prepare<Modern>(context, args, explicit_scale))
      throw std::runtime_error("MACA bilinear resize accepted explicit scales");
  }
  auto plan = registry.prepare<Modern>(context, args, attrs);
  const auto bytes = plan.workspace_size_in_bytes();
  if constexpr (std::is_same_v<Modern, contracts::CausalConv1d> ||
                std::is_same_v<Modern, contracts::FusedGatedDeltaNetGating> ||
                std::is_same_v<Modern, contracts::RecurrentGatedDeltaRule> ||
                std::is_same_v<Modern, contracts::MambaSelectiveScan> ||
                std::is_same_v<Modern, contracts::LayerNorm> ||
                std::is_same_v<Modern, contracts::ResizeBilinear2d> ||
                std::is_same_v<Modern, contracts::Mrope>) {
    if (bytes || plan.capture_safe())
      throw std::runtime_error("unexpected MACA provider Plan capabilities");
  }
  if constexpr (std::is_same_v<Modern, contracts::ChunkGatedDeltaRule>) {
    const auto requests = args.cu_seqlens ? args.cu_seqlens->size(0) - 1 : args.q.size(0);
    const auto dimension = args.q.size(3);
    if (bytes != requests * args.v.size(2) * dimension * dimension * sizeof(float) || plan.capture_safe())
      throw std::runtime_error("unexpected chunk delta workspace or Graph capability");
  }
  auto workspace = allocate(bytes);
  auto submission = context;
  submission.workspace = workspace.get();
  submission.workspace_size_in_bytes = bytes;
  plan.run(submission, args);
  verify(true);

  if constexpr (std::is_same_v<Modern, contracts::Mrope>) {
    reset();
    const typename Modern::Args in_place{args.q, args.k, args.cos, args.sin, args.p, args.q, args.k};
    plan.run(submission, in_place);
    verify(false, false, true);
    reset();
    const typename Modern::Args cross_alias{args.q, args.k, args.cos, args.sin, args.p, args.k, args.ko};
    bool rejected = false;
    try {
      plan.run(submission, cross_alias);
    } catch (const std::invalid_argument &) {
      rejected = true;
    }
    if (!rejected)
      throw std::runtime_error("MRoPE accepted cross-aliasing query and key writes");
    verify(false);
  }

  if (bytes) {
    reset();
    auto alias = submission;
    alias.workspace = views.front()->data();
    bool rejected = false;
    try {
      plan.run(alias, args);
    } catch (const std::invalid_argument &) {
      rejected = true;
    }
    if (!rejected)
      throw std::runtime_error("plan accepted workspace aliasing a tensor");
    verify(false);
  }

#ifdef INFINIOPS_METAX_TEST_INSTALLED
  const auto config = Key::DefaultConfig(context.device.type());
  Handle handle;
  handle.set_stream(context.stream);
  handle.set_workspace(workspace.get());
  handle.set_workspace_size_in_bytes(bytes);
  std::apply([&](const auto &...parameters) {
    if (!Key::CanMake(config, parameters...))
      throw std::runtime_error("public CanMake rejected a fixture");
    reset();
    Key::Call(handle, config, parameters...);
    verify(true, true);
    reset();
    auto prepared = Key::Make(config, parameters...);
    if (prepared->workspace_size_in_bytes() != bytes)
      throw std::runtime_error("typed and legacy workspace sizes differ");
    (*prepared)(handle, parameters...);
    verify(true, true);
  }, legacy_args);
#else
  Config config;
  config.set_implementation_index(0);
  reset();
  auto legacy = compat::LegacyRegistry::prepare<Legacy>(registry, context, legacy_args, typename Legacy::Attrs(config), 0);
  if (legacy.workspace_size_in_bytes() != bytes)
    throw std::runtime_error("typed and legacy workspace sizes differ");
  legacy.run(submission, legacy_args);
  verify(true, true);
#endif
  std::cout << "PASS " << name << " typed and legacy" << std::endl;
}

int run(int ordinal, const char *expected_pci) {
  try {
    check(mcSetDevice(ordinal));
    char pci[32]{};
    check(mcDeviceGetPCIBusId(pci, sizeof(pci), ordinal));
    if (std::string(pci) != expected_pci)
      throw std::invalid_argument("unexpected MACA device PCI identity");
    mcStream_t stream{};
    check(mcStreamCreateWithFlags(&stream, mcStreamNonBlocking));
    const std::unique_ptr<std::remove_pointer_t<mcStream_t>, decltype(&mcStreamDestroy)>
        owner(stream, mcStreamDestroy);
    Context context(Device(Device::Type::kMetax, ordinal));
    context.stream = stream;
#ifdef INFINIOPS_METAX_TEST_INSTALLED
    const auto &registry = sdk::global_registry();
#else
    sdk::Registry registry;
    sdk::register_assembled_providers(registry);
    registry.freeze();
#endif
#include "cases.inc"
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
} // namespace

#ifdef INFINIOPS_METAX_TEST_INSTALLED
extern "C" INFINIOPS_API int run_metax_routed_conformance(int ordinal, const char *pci) {
  return run(ordinal, pci);
}
#else
int main(int argc, char **argv) {
  if (argc != 3) {
    std::cerr << "usage: metax_routed_ops_conformance DEVICE_ORDINAL EXPECTED_PCI_BDF\n";
    return 2;
  }
  try {
    return run(std::stoi(argv[1]), argv[2]);
  } catch (const std::invalid_argument &) {
    std::cerr << "invalid device ordinal\n";
    return 2;
  } catch (const std::out_of_range &) {
    std::cerr << "device ordinal out of range\n";
    return 2;
  }
}
#endif
