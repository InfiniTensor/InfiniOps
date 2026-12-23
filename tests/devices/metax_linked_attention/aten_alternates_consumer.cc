#include <infini/ops.h>
#ifdef TEST_TYPED_API
#include <infini/ops/contracts/add_v2.h>
#include <infini/ops/contracts/gemm.h>
#include <infini/ops/contracts/rotary_embedding.h>
#endif

#include <algorithm>
#include <cstdio>
#include <optional>
#include <stdexcept>

namespace {
using namespace infini::ops;

template <class Key, class... Args>
void legacy(Device device, std::size_t slot, std::size_t default_slot,
            bool prepared, void *stream, const Args &...args) {
  auto config = Key::DefaultConfig(device.type());
  const auto indices = Key::active_implementation_indices(device.type());
  if (config.implementation_index() != default_slot ||
      std::find(indices.begin(), indices.end(), slot) == indices.end())
    throw std::runtime_error("Wrong alternate slot or default");
  config.set_implementation_index(slot);
  if (!Key::CanMake(config, args...))
    throw std::runtime_error("Frozen alternate rejected the fixture");
  if (prepared) {
    auto plan = Key::Make(config, args...);
    if (plan->capture_safe() || plan->workspace_size_in_bytes())
      throw std::runtime_error("Unexpected alternate preparation protocol");
    plan->set_stream(stream);
    (*plan)(args...);
  } else {
    Handle handle;
    handle.set_stream(stream);
    Key::Call(handle, config, args...);
  }
}

#ifdef TEST_TYPED_API
template <class Contract>
void run_typed(Device device, const char *operation, void *stream,
               const typename Contract::Args &args,
               const typename Contract::Attrs &attrs, bool expect_rejection) {
  Context context(device);
  context.stream = stream;
  Policy policy;
  policy.provider_id = std::string(device.type() == Device::Type::kCpu ? "cpu.aten." : "metax.aten.") +
                       operation + ":" + Contract::hash;
  const auto &registry = sdk::global_registry();
  if (expect_rejection) {
    if (registry.can_prepare<Contract>(context, args, attrs, policy))
      throw std::runtime_error("Typed alternate accepted an unqualified storage dtype");
    return;
  }
  auto plan = registry.prepare<Contract>(context, args, attrs, policy);
  if (plan.capture_safe() || plan.workspace_size_in_bytes() || plan.provider_id() != policy.provider_id)
    throw std::runtime_error("Unexpected typed alternate preparation protocol");
  plan.call(context, args);
}
#endif
} // namespace

extern "C" int run_aten_alternate(int gpu, int operation, int mode, int dtype,
                                  bool interleaved, void *a, void *b, void *y,
                                  void *positions, void *stream) {
  try {
    const Device device(gpu == -1 ? Device::Type::kCpu : Device::Type::kMetax,
                        gpu == -1 ? 0 : gpu);
    constexpr DataType types[]{DataType::kFloat32, DataType::kFloat16, DataType::kBFloat16,
                               DataType::kFloat64, DataType::kInt32};
    if (dtype < 0 || static_cast<std::size_t>(dtype) >= sizeof(types) / sizeof(types[0]))
      throw std::runtime_error("Unknown ATen fixture dtype");
    const DataType type = types[dtype];
    const bool prepared = mode == 1 || mode == 4;
    const bool short_form = mode == 3 || mode == 4;
    if (operation == 0) {
      const Tensor x(a, {2, 3}, type, device, {4, 1});
      const Tensor rhs(b, {3}, type, device);
      const Tensor out(y, {2, 3}, type, device, {5, 1});
      if (short_form)
        legacy<Add>(device, 1, 0, prepared, stream, x, rhs, out);
#ifdef TEST_TYPED_API
      else if (mode == 2)
        run_typed<contracts::AddV2>(device, "add", stream, {x, rhs, out}, {-0.5}, false);
#endif
      else
        legacy<Add>(device, 1, 0, prepared, stream, x, rhs, -0.5, out);
    } else if (operation == 1) {
      const Tensor x(a, {2, 3}, type, device, {4, 1});
      const Tensor rhs(b, short_form ? Tensor::Shape{3, 2} : Tensor::Shape{2, 3},
                       type, device, {4, 1});
      const Tensor out(y, {2, 2}, type, device, {3, 1});
      if (short_form)
        legacy<Gemm>(device, 2, 0, prepared, stream, x, rhs, out);
#ifdef TEST_TYPED_API
      else if (mode == 2 || mode == 5)
        run_typed<contracts::Gemm>(device, "gemm", stream, {x, rhs, out},
                                   {0.5f, 0, 1, false}, mode == 5);
#endif
      else
        legacy<Gemm>(device, 2, 0, prepared, stream, x, rhs, std::optional<Tensor>{},
                     std::optional<float>{0.5f}, std::optional<float>{7.0f},
                     std::optional<int>{0}, std::optional<int>{1}, out);
    } else if (operation == 2) {
      const Tensor p(positions, {2}, DataType::kInt64, device);
      const Tensor q(a, {2, 1, 6}, type, device, {8, 6, 1});
      const std::optional<Tensor> key{Tensor(b, {2, 1, 6}, type, device, {8, 6, 1})};
      const Tensor cache(y, {3, 4}, DataType::kFloat32, device);
#ifdef TEST_TYPED_API
      if (mode == 2 || mode == 5)
        run_typed<contracts::RotaryEmbedding>(device, "rotary_embedding", stream,
            {p, q, key, cache}, {6, !interleaved, 1, interleaved}, mode == 5);
      else
#endif
        legacy<RotaryEmbedding>(device, 1, gpu == -1 ? 1 : 0, prepared, stream,
                                p, q, key, cache, 6, !interleaved, 1, interleaved);
    } else {
      throw std::runtime_error("Unknown ATen fixture");
    }
    return 0;
  } catch (const std::exception &error) {
    std::fprintf(stderr, "ATen alternate failed: %s\n", error.what());
    return 1;
  }
}
