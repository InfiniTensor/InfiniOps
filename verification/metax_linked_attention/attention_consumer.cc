#ifndef TEST_TYPED_ONLY
#include <infini/ops.h>
#endif
#ifdef TEST_TYPED_API
#include <infini/ops/contracts/attention_with_kv_cache.h>
#include <infini/ops/contracts/flash_attn_varlen_func.h>
#endif

#include <cstdint>
#include <cstdio>
#include <optional>
#include <stdexcept>
#include <tuple>
#include <vector>

namespace {
using namespace infini::ops;
constexpr auto metax = Device::Type::kMetax;
#ifndef TEST_TYPED_ONLY
constexpr size_t linked_index = 16;

template <class Op, class Config, class Tuple>
void legacy(Config config, void *stream, int mode, const Tuple &args) {
  if (mode != 2) config.set_implementation_index(linked_index);
  std::apply([&](const auto &...values) {
    if (!Op::CanMake(config, values...))
      throw std::runtime_error("fixed legacy metadata query rejected the fixture");
    auto prepared = Op::Make(config, values...);
    if (prepared->capture_safe() || prepared->workspace_size_in_bytes() != 0)
      throw std::runtime_error("legacy capture/workspace protocol changed");
    if (mode == 1) {
      prepared->set_stream(stream);
      (*prepared)(values...);
    } else {
      Handle handle;
      handle.set_stream(stream);
      Op::Call(handle, config, values...);
    }
  }, args);
}
#endif

#ifdef TEST_TYPED_API
template <class Args, class Attrs, class Prepare, class Eager>
void typed(Device device, void *stream, int mode, const Args &args,
           const Attrs &attrs, void *prepared_out, const char *expected_provider,
           Prepare prepare, Eager eager) {
  Context context(device);
  context.stream = stream;
  if (mode == 3) {
    eager(context, args, attrs, Policy{});
    return;
  }
  auto initial = args;
  initial.out.data() = prepared_out;
  auto plan = prepare(context, initial, attrs, Policy{});
  if (plan.capture_safe() || plan.workspace_size_in_bytes() != 0 ||
      plan.provider_id().rfind(expected_provider, 0) != 0)
    throw std::runtime_error("typed default provider or capture/workspace protocol differs");
  plan.run(context, args);
}
#endif
} // namespace

extern "C" int run_attention(int gpu, int bf16, int kv_cache, int mode, void *stream,
                             void *qp, void *kp, void *vp, void *meta1, void *meta2,
                             void *pages, void *op, void *prepared_out) {
  try {
#ifdef TEST_TYPED_ONLY
    if (mode < 3)
      throw std::invalid_argument("this probe was built for the typed API only");
#endif
    const Device device(metax, gpu);
    const auto dtype = bf16 ? DataType::kBFloat16 : DataType::kFloat16;
    const std::optional<Tensor> none;
    const auto table = pages ? std::optional<Tensor>{Tensor(pages, {2, 1}, DataType::kInt32, device)}
                             : none;
    const auto window = std::vector<std::int64_t>{-1, -1};
    const std::optional<double> scale = 0.125;
    const Tensor::Shape qshape = kv_cache ? Tensor::Shape{2, 1, 4, 64}
                                          : Tensor::Shape{5, 4, 64};
    const Tensor::Shape kshape = table ? Tensor::Shape{2, 256, 2, 64}
                                : kv_cache ? Tensor::Shape{2, 4, 2, 64}
                                           : Tensor::Shape{7, 2, 64};
    const Tensor q(qp, qshape, dtype, device), k(kp, kshape, dtype, device),
                 v(vp, kshape, dtype, device), out(op, qshape, dtype, device);
    if (kv_cache) {
      const auto lengths = std::optional<Tensor>{Tensor(meta1, {2}, DataType::kInt32, device)};
#ifdef TEST_TYPED_API
      if (mode >= 3) {
        typed(device, stream, mode, functional::FlashAttnWithKvcacheArgs{
                  q, k, v, out, lengths, table, {}, {}, {}, {}, {}, {}, {}, {}},
              functional::FlashAttnWithKvcacheAttrs{4, scale, true, window, 0, true, 0},
              prepared_out, "metax.flash_attention.linked.kv_cache:",
              functional::prepare_attention_with_kv_cache_args, functional::attention_with_kv_cache_args);
        return 0;
      }
#endif
#ifndef TEST_TYPED_ONLY
      auto cfg = FlashAttnWithKvcacheConfig(4);
      if (mode == 2)
        cfg.set_implementation_index(FlashAttnWithKvcache::DefaultConfig(metax).implementation_index());
      legacy<FlashAttnWithKvcache>(cfg, stream, mode,
          std::make_tuple(q, k, v, none, none, none, none, lengths, none, none, table, none,
                          scale, true, window, 0.0, true, std::int64_t(0), false, out, none));
#endif
    } else {
      const Tensor cq(meta1, {3}, DataType::kInt32, device), ck(meta2, {3}, DataType::kInt32, device);
#ifdef TEST_TYPED_API
      if (mode >= 3) {
        typed(device, stream, mode, functional::FlashAttnVarlenFuncArgs{
                  q, k, v, cq, ck, out, {}, table, {}},
              functional::FlashAttnVarlenFuncAttrs{3, 4, scale, true, window},
              prepared_out, "metax.flash_attention.linked.varlen:",
              functional::prepare_flash_attn_varlen_func_args, functional::flash_attn_varlen_func_args);
        return 0;
      }
#endif
#ifndef TEST_TYPED_ONLY
      legacy<FlashAttnVarlenFunc>(FlashAttnVarlenFunc::DefaultConfig(metax), stream, mode,
          std::make_tuple(q, k, v, cq, ck, none, table, std::int64_t(3), std::int64_t(4),
                          0.0, scale, true, window, 0.0, false, false, out, none, none));
#endif
    }
    return 0;
  } catch (const std::exception &error) {
    std::fprintf(stderr, "Attention SDK call failed: %s\n", error.what());
    return 1;
  }
}
