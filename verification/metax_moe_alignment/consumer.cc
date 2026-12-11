#include <infini/ops/compat/generated.h>
#include <infini/ops/contracts/moe_align_block_size.h>
#include <mcr/mc_runtime.h>

#include <array>
#include <cstdint>
#include <iostream>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <vector>

namespace infini::ops::sdk {
INFINIOPS_INTERNAL void register_assembled_providers(Registry &registry);
}

namespace {
using namespace infini::ops;
using Modern = contracts::MoeAlignBlockSize;
using Legacy = compat::MoeAlignBlockSizeOverload0;
using Values = std::vector<std::int32_t>;

struct TensorCase {
  Tensor::Shape shape;
  Values initial, expected;
  bool present = true;
};

void require(bool condition, const char *message) {
  if (!condition)
    throw std::runtime_error(message);
}

void check(mcError_t status) {
  require(status == mcSuccess, mcGetErrorString(status));
}

void run_case(const sdk::Registry &registry, const Context &context, const char *name,
              const std::array<TensorCase, 5> &fixtures, Modern::Attrs attrs) {
  using Storage = std::unique_ptr<void, decltype(&mcFree)>;
  std::vector<Storage> buffers;
  buffers.reserve(fixtures.size());
  std::array<std::optional<Tensor>, 5> views;
  for (std::size_t i = 0; i < fixtures.size(); ++i) {
    const auto &fixture = fixtures[i];
    void *data = nullptr;
    if (fixture.present && !fixture.initial.empty())
      check(mcMalloc(&data, fixture.initial.size() * sizeof(std::int32_t)));
    buffers.emplace_back(data, mcFree);
    if (fixture.present)
      views[i].emplace(data, fixture.shape, DataType::kInt32, context.device);
  }
  const auto reset = [&] {
    for (std::size_t i = 0; i < fixtures.size(); ++i) {
      const auto &values = fixtures[i].initial;
      if (!values.empty())
        check(mcMemcpy(buffers[i].get(), values.data(), values.size() * sizeof(std::int32_t),
                       mcMemcpyHostToDevice));
    }
  };
  const auto verify = [&] {
    check(mcStreamSynchronize(static_cast<mcStream_t>(context.stream)));
    for (std::size_t i = 0; i < fixtures.size(); ++i) {
      Values actual(fixtures[i].initial.size());
      if (!actual.empty())
        check(mcMemcpy(actual.data(), buffers[i].get(), actual.size() * sizeof(std::int32_t),
                       mcMemcpyDeviceToHost));
      require(actual == fixtures[i].expected, "MoE alignment differs from the shared fixture");
    }
  };
  const Modern::Args typed{*views[0], views[1], *views[2], *views[3], *views[4]};
  const Legacy::Args legacy{*views[0], views[1], attrs.num_experts, attrs.block_size,
                            *views[2], *views[3], *views[4]};

  reset();
  require(bool(registry.can_prepare<Modern>(context, typed, attrs)), "typed route rejected fixture");
  auto plan = registry.prepare<Modern>(context, typed, attrs);
  require(!plan.capture_safe() && !plan.workspace_size_in_bytes(), "unexpected plan capability");
  plan.run(context, typed);
  verify();

#ifdef INFINIOPS_METAX_MOE_TEST_INSTALLED
  const auto config = MoeAlignBlockSize::DefaultConfig(context.device.type());
  Handle handle;
  handle.set_stream(context.stream);
  std::apply([&](const auto &...args) {
    require(MoeAlignBlockSize::CanMake(config, args...), "public CanMake rejected fixture");
    reset();
    MoeAlignBlockSize::Call(handle, config, args...);
    verify();
    reset();
    auto compat = MoeAlignBlockSize::Make(config, args...);
    require(!compat->capture_safe() && compat->workspace_size_in_bytes() == 0,
            "unexpected legacy plan capability");
    (*compat)(handle, args...);
    verify();
  }, legacy);
  std::cout << "PASS " << name << " typed_and_public_legacy_routes\n";
#else
  Config config;
  config.set_implementation_index(0);
  const Legacy::Attrs legacy_attrs(config);
  reset();
  require(bool(compat::LegacyRegistry::can_prepare<Legacy>(
              registry, context, legacy, legacy_attrs, 0)),
          "legacy route rejected fixture");
  auto legacy_plan = compat::LegacyRegistry::prepare<Legacy>(
      registry, context, legacy, legacy_attrs, 0);
  legacy_plan.run(context, legacy);
  verify();
  std::cout << "PASS " << name << " typed_and_legacy_registry_routes\n";
#endif
}
} // namespace

int main(int argc, char **argv) {
  try {
    require(argc == 3, "usage: consumer DEVICE_ORDINAL EXPECTED_PCI_BDF");
    const int index = std::stoi(argv[1]);
    check(mcSetDevice(index));
    char pci[32]{};
    check(mcDeviceGetPCIBusId(pci, sizeof(pci), index));
    require(std::string_view(pci) == argv[2], "unexpected C500 device");
    mcStream_t stream{};
    check(mcStreamCreateWithFlags(&stream, mcStreamNonBlocking));
    const std::unique_ptr<std::remove_pointer_t<mcStream_t>, decltype(&mcStreamDestroy)>
        lease(stream, mcStreamDestroy);
    Context context(Device(Device::Type::kMetax, index));
    context.stream = stream;
#ifdef INFINIOPS_METAX_MOE_TEST_INSTALLED
    const auto &registry = sdk::global_registry();
#else
    sdk::Registry registry;
    sdk::register_assembled_providers(registry);
    registry.freeze();
#endif
#include "moe_alignment_cases.inc"
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
