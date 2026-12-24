#include "tensor_fixture.h"
#ifndef TEST_FIXED_SDK
#if !defined(TEST_MODERN_KV_ONLY) && !defined(TEST_MODERN_EMBEDDING_ONLY) && !defined(TEST_MODERN_TRIANGULAR_ONLY) && !defined(TEST_MODERN_ROTARY_ONLY) && !defined(TEST_MODERN_SILU_AND_MUL_ONLY)
#include <infini/ops/contracts/fill.h>
#include <infini/ops/contracts/fill_from_tensor.h>
#endif
#if !defined(TEST_MODERN_FILL_ONLY) && !defined(TEST_MODERN_EMBEDDING_ONLY) && !defined(TEST_MODERN_TRIANGULAR_ONLY) && !defined(TEST_MODERN_ROTARY_ONLY) && !defined(TEST_MODERN_SILU_AND_MUL_ONLY)
#include <infini/ops/contracts/reshape_and_cache_flash.h>
#endif
#if !defined(TEST_MODERN_ONLY) || defined(TEST_MODERN_EMBEDDING_ONLY)
#include <infini/ops/contracts/embedding.h>
#endif
#ifndef TEST_MODERN_ONLY
#include <infini/ops/contracts/fused_add_rms_norm.h>
#include <infini/ops/contracts/gelu.h>
#include <infini/ops/contracts/gemm.h>
#include <infini/ops/contracts/relu.h>
#include <infini/ops/contracts/sigmoid.h>
#include <infini/ops/contracts/silu.h>
#include <infini/ops/contracts/top_k_top_p_sampling_from_logits.h>
#endif
#if !defined(TEST_MODERN_ONLY) || defined(TEST_MODERN_SILU_AND_MUL_ONLY)
#include <infini/ops/contracts/silu_and_mul.h>
#endif
#if !defined(TEST_MODERN_ONLY) || defined(TEST_MODERN_ROTARY_ONLY)
#include <infini/ops/contracts/rotary_embedding.h>
#endif
#if !defined(TEST_MODERN_ONLY) || defined(TEST_MODERN_TRIANGULAR_ONLY)
#include <infini/ops/contracts/tril.h>
#include <infini/ops/contracts/triu.h>
#endif
#endif

#include <algorithm>
#include <iostream>
#include <optional>
#include <sstream>
#include <type_traits>

namespace {
using namespace infini::ops;
using namespace cambricon_test;

template <class Word> void emit(const char *label, const Buffer &buffer) {
  std::cout << label;
  for (auto word : buffer.get<Word>())
    std::cout << ' ' << static_cast<std::uint64_t>(word);
  std::cout << '\n';
}

#ifndef TEST_MODERN_ONLY
template <class Operation, class Bind, class Record>
void run_legacy(Device device, Bind bind, Record record) {
  require(Operation::active_implementation_indices(device.type()) ==
              std::vector<std::size_t>{0}, "expected frozen native slot 0");
  const auto config = Operation::DefaultConfig(device.type());
  auto plan = bind(false, [&](const auto &...args) {
    require(Operation::CanMake(config, args...), "legacy CanMake failed");
    return Operation::Make(config, args...);
  });
  Buffer workspace(plan->workspace_size_in_bytes());
  std::cout << "META " << workspace.bytes << ' ' << plan->capture_safe() << '\n';
  Handle handle;
  Queue first, second;
  handle.set_workspace(workspace.data);
  handle.set_workspace_size_in_bytes(workspace.bytes);
  handle.set_stream(first.value);
  bind(false, [&](const auto &...args) { Operation::Call(handle, config, args...); });
  check(cnrtQueueSync(first.value));
  record(false);
  handle.set_stream(second.value);
  bind(true, [&](const auto &...args) { (*plan)(handle, args...); });
  check(cnrtQueueSync(second.value));
  record(true);
}
#endif

#ifndef TEST_FIXED_SDK
template <class Plan, class Args, class Record>
void run_modern(Plan plan, Context context, const Args &first_args,
                const Args &second_args, const char *expected_provider, Record record) {
  require(plan.provider_id().rfind(expected_provider, 0) == 0, "unexpected provider");
  Buffer workspace(plan.workspace_size_in_bytes());
  std::cout << "META " << workspace.bytes << ' ' << plan.capture_safe() << '\n';
  Queue first, second;
  context.workspace = workspace.data;
  context.workspace_size_in_bytes = workspace.bytes;
  context.stream = first.value;
  plan.run(context, first_args);
  check(cnrtQueueSync(first.value));
  record(false);
  context.stream = second.value;
  plan.run(context, second_args);
  check(cnrtQueueSync(second.value));
  record(true);
}
#endif

#if !defined(TEST_MODERN_KV_ONLY) && !defined(TEST_MODERN_EMBEDDING_ONLY) && !defined(TEST_MODERN_TRIANGULAR_ONLY) && !defined(TEST_MODERN_ROTARY_ONLY) && !defined(TEST_MODERN_SILU_AND_MUL_ONLY)
#ifndef TEST_FIXED_SDK
// Rebind independent outputs while every command borrows the same scratch.
// A synchronous write outside the bound queue can corrupt the previous fill.
void verify_fill_order(Context ctx, DataType dtype) {
  constexpr std::size_t repeats = 64, spacing = 32;
  Buffer results(2 * repeats * spacing * sizeof(std::uint64_t));
  Queue queue;
  ctx.stream = queue.value;
  auto at = [&](std::size_t i) {
    return Tensor(static_cast<std::uint64_t *>(results.data) + i * spacing, {1},
                  dtype, ctx.device);
  };
  const double x = dtype == DataType::kInt64 ? -1.0 : 0x1p63;
  const auto expected = dtype == DataType::kInt64 ? UINT64_MAX : UINT64_C(1) << 63;
  auto first = functional::prepare_fill_args(ctx, {at(0)}, {x});
  auto second = functional::prepare_fill_args(ctx, {at(1)}, {37.0});
  Buffer workspace(std::max(first.workspace_size_in_bytes(), second.workspace_size_in_bytes()));
  ctx.workspace = workspace.data;
  ctx.workspace_size_in_bytes = workspace.bytes;
  for (std::size_t i = 0; i < repeats; ++i) {
    first.call(ctx, {at(2 * i)});
    second.call(ctx, {at(2 * i + 1)});
  }
  check(cnrtQueueSync(queue.value));
  const auto values = results.get<std::uint64_t>();
  for (std::size_t i = 0; i < repeats; ++i)
    require(values[2 * i * spacing] == expected && values[(2 * i + 1) * spacing] == 37,
            "64-bit Fill lost high bits or overwrote a previous queued scalar");
}
#endif

template <class Word>
void run_fill(const std::string &mode, DataType dtype, std::istream &source) {
  int device_scalar;
  double literal;
  require(bool(source >> device_scalar >> literal), "missing Fill settings");
  const Device device(Device::Type::kCambricon, 0);
  InputPair<Word> out(source, dtype, device), value(source, dtype, device);
  auto rebound_value = read_words<Word>(source, 1);
  value.second.put(rebound_value);
  const auto record = [&](bool second) {
    require((second ? value.second : value.first).template get<Word>() ==
                (second ? rebound_value : value.initial), "Fill modified its scalar");
    emit<Word>("OUTPUT", second ? out.second : out.first);
  };

#ifndef TEST_FIXED_SDK
  if (mode == "modern") {
    Context ctx(device);
    if (device_scalar) {
      using Args = contracts::FillFromTensor::Args;
      require(bool(functional::can_prepare_fill_from_tensor(ctx, {value.a, out.a})),
              "modern device-scalar Fill rejected");
      run_modern(functional::prepare_fill_from_tensor_args(ctx, {value.a, out.a}, {}),
                 ctx, Args{value.a, out.a}, Args{value.b, out.b}, "pilot.cambricon.fill.0:", record);
    } else {
      if (dtype == DataType::kInt64 || dtype == DataType::kUInt64)
        verify_fill_order(ctx, dtype);
      using Args = contracts::Fill::Args;
      require(bool(functional::can_prepare_fill(ctx, {out.a}, {literal})),
              "modern host-scalar Fill rejected");
      run_modern(functional::prepare_fill_args(ctx, {out.a}, {literal}),
                 ctx, Args{out.a}, Args{out.b}, "pilot.cambricon.fill.0:", record);
    }
    return;
  }
  if (mode == "reject") {
    const Context ctx(device);
    const bool supported = device_scalar
        ? bool(functional::can_prepare_fill_from_tensor(ctx, {value.a, out.a}))
        : bool(functional::can_prepare_fill(ctx, {out.a}, {literal}));
    require(!supported, "unsupported Fill was admitted");
    std::cout << "REJECT\n";
    return;
  }
#endif
#ifndef TEST_MODERN_FILL_ONLY
  require(mode == "legacy", "unknown Fill entry point");
  run_legacy<Fill>(device, [&](bool second, const auto &call) {
    const auto &dst = second ? out.b : out.a;
    if (device_scalar)
      return call(dst, second ? value.b : value.a, dst);
    return call(dst, literal, dst);
  }, record);
#else
  throw std::invalid_argument("standalone Fill only exposes modern entry points");
#endif
}

#endif

#if !defined(TEST_MODERN_ONLY) || defined(TEST_MODERN_EMBEDDING_ONLY)
template <class Word, class IndexWord>
void run_embedding(const std::string &mode, DataType dtype, DataType index_type,
                   std::istream &source) {
  int legacy_overload, has_padding, has_maximum, scale_by_frequency, sparse;
  int64_t padding;
  double maximum, order;
  require(bool(source >> legacy_overload >> has_padding >> padding >> has_maximum >>
               maximum >> order >> scale_by_frequency >> sparse), "missing Embedding attributes");
  const auto pad = has_padding ? std::optional<int64_t>{padding} : std::nullopt;
  const auto max_norm = has_maximum ? std::optional<double>{maximum} : std::nullopt;
  const bool scale = scale_by_frequency != 0, sparse_grad = sparse != 0;
  const Device device(Device::Type::kCambricon, 0);
  InputPair<IndexWord> indices(source, index_type, device);
  InputPair<Word> table(source, dtype, device), out(source, dtype, device);
  const auto record = [&](bool second) {
    require((second ? indices.second : indices.first).template get<IndexWord>() ==
                indices.initial, "Embedding modified its indices");
    emit<Word>("OUTPUT", second ? out.second : out.first);
    emit<Word>("TABLE", second ? table.second : table.first);
  };

#ifndef TEST_FIXED_SDK
  if (mode == "modern" || mode == "reject") {
    Context ctx(device);
    using C = contracts::Embedding;
    const C::Args a{indices.a, table.a, out.a}, b{indices.b, table.b, out.b};
    const C::Attrs attrs{pad, max_norm, order, scale, sparse_grad};
    const auto supported = functional::can_prepare_embedding(ctx, a, attrs);
    if (mode == "reject") {
      require(!supported && supported.reason.find("exceed FP32 range") != std::string::npos,
              "Embedding wrongly admitted the FP32 range violation");
      std::cout << "REJECT\n";
      return;
    }
    require(bool(supported), "Embedding wrongly rejected supported arguments");
    run_modern(functional::prepare_embedding_args(ctx, a, attrs),
               ctx, a, b, "pilot.cambricon.embedding.0:", record);
    return;
  }
#endif
#ifndef TEST_MODERN_ONLY
  require(mode == "legacy", "unknown Embedding entry point");
  run_legacy<Embedding>(device, [&](bool second, const auto &call) {
    const auto &x = second ? indices.b : indices.a;
    const auto &w = second ? table.b : table.a;
    const auto &y = second ? out.b : out.a;
    if (legacy_overload == 1)
      return call(x, w, y);
    if (legacy_overload == 2)
      return call(x, w, padding, scale, sparse_grad, y);
    return call(x, w, pad, max_norm, order, scale, sparse_grad, y);
  }, record);
#else
  throw std::invalid_argument("standalone Embedding only exposes modern entry points");
#endif
}
#endif

#if !defined(TEST_MODERN_ONLY) || defined(TEST_MODERN_TRIANGULAR_ONLY)
template <class Operation, bool Lower, class Word>
void run_triangle(const std::string &mode, DataType dtype, std::istream &source) {
  int64_t diagonal;
  int shared_offset;
  require(bool(source >> diagonal >> shared_offset) && shared_offset >= -1 && shared_offset <= 1,
          "missing triangular diagonal or storage binding");
  const Device device(Device::Type::kCambricon, 0);
  InputPair<Word> input(source, dtype, device), output(source, dtype, device);
  const auto bind_output = [&](bool second) {
    if (shared_offset < 0)
      return second ? output.b : output.a;
    const auto &buffer = second ? input.second : input.first;
    auto *address = static_cast<char *>(buffer.data) + shared_offset * sizeof(Word);
    return Tensor(address, output.layout.shape, dtype, device, output.layout.strides);
  };
  const auto record = [&](bool second) {
    const auto &input_buffer = second ? input.second : input.first;
    if (shared_offset < 0) {
      require(input_buffer.template get<Word>() == input.initial, "triangular mask modified its input");
      emit<Word>("OUTPUT", second ? output.second : output.first);
    } else {
      require(shared_offset == 0, "overlapping test must not execute");
      emit<Word>("OUTPUT", input_buffer);
    }
  };
  const auto first_out = bind_output(false);
#ifndef TEST_MODERN_ONLY
  if (mode == "legacy-reject") {
    require(!Operation::CanMake(Operation::DefaultConfig(device.type()), input.a, diagonal, first_out),
            "legacy triangular mask accepted invalid native arguments");
    std::cout << "REJECT\n";
    return;
  }
#endif
#ifndef TEST_FIXED_SDK
  if (mode == "modern" || mode == "reject") {
    using C = std::conditional_t<Lower, contracts::Tril, contracts::Triu>;
    Context ctx(device);
    const typename C::Args first{input.a, first_out}, second{input.b, bind_output(true)};
    const typename C::Attrs attrs{diagonal};
    const auto &registry = sdk::global_registry();
    if (mode == "reject") {
      require(!registry.can_prepare<C>(ctx, first, attrs), "modern triangular mask accepted invalid arguments");
      std::cout << "REJECT\n";
      return;
    }
    run_modern(registry.prepare<C>(ctx, first, attrs), ctx, first, second,
               Lower ? "pilot.cambricon.tril.0:" : "pilot.cambricon.triu.0:", record);
    return;
  }
#endif
#ifndef TEST_MODERN_ONLY
  require(mode == "legacy", "unknown triangular mask entry point");
  run_legacy<Operation>(device, [&](bool second, const auto &call) {
    return call(second ? input.b : input.a, diagonal, bind_output(second));
  }, record);
#else
  throw std::invalid_argument("legacy interface is absent from this SDK");
#endif
}

#endif

#if !defined(TEST_MODERN_ONLY) || defined(TEST_MODERN_ROTARY_ONLY)
template <class Word, class CacheWord>
void run_rotary_embedding(const std::string &mode, DataType dtype, DataType cache_dtype,
                          std::istream &source) {
  int64_t head_size, offset;
  bool is_neox, inverse, has_key;
  require(bool(source >> head_size >> offset >> is_neox >> inverse >> has_key),
          "missing RotaryEmbedding attributes");
  const Device device(Device::Type::kCambricon, 0);
  InputPair<std::uint64_t> positions(source, DataType::kInt64, device);
  InputPair<Word> query(source, dtype, device);
  InputPair<CacheWord> cache(source, cache_dtype, device);
  std::optional<InputPair<Word>> key;
  if (has_key)
    key.emplace(source, dtype, device);
  auto rebound_positions = read_words<std::uint64_t>(source, positions.initial.size());
  positions.second.put(rebound_positions);
  const auto key_view = [&](bool second) -> std::optional<Tensor> {
    return key ? std::optional<Tensor>(second ? key->b : key->a) : std::nullopt;
  };
  const auto record = [&](bool second) {
    require((second ? positions.second : positions.first).get<std::uint64_t>() ==
                (second ? rebound_positions : positions.initial), "RoPE modified its positions");
    require((second ? cache.second : cache.first).template get<CacheWord>() == cache.initial,
            "RoPE modified its cosine/sine cache");
    emit<Word>("OUTPUT", second ? query.second : query.first);
    if (key)
      emit<Word>("KEY", second ? key->second : key->first);
  };

#ifndef TEST_FIXED_SDK
  using C = contracts::RotaryEmbedding;
  if (mode == "modern" || mode == "reject") {
    Context ctx(device);
    const C::Args a{positions.a, query.a, key_view(false), cache.a};
    const C::Args b{positions.b, query.b, key_view(true), cache.b};
    const C::Attrs attrs{head_size, is_neox, offset, inverse};
    if (mode == "reject") {
      try {
        (void)functional::prepare_rotary_embedding_args(ctx, a, attrs);
      } catch (const std::invalid_argument &) {
        std::cout << "REJECT\n";
        return;
      }
      throw std::runtime_error("modern RoPE accepted strided position coordinates");
    }
    run_modern(functional::prepare_rotary_embedding_args(ctx, a, attrs),
               ctx, a, b, "pilot.cambricon.rotary_embedding.0:", record);
    return;
  }
#endif
#ifndef TEST_MODERN_ONLY
  require(mode == "legacy", "unknown RotaryEmbedding entry point");
  run_legacy<RotaryEmbedding>(device, [&](bool second, const auto &call) {
    return call(second ? positions.b : positions.a, second ? query.b : query.a,
                key_view(second), second ? cache.b : cache.a, head_size, is_neox, offset, inverse);
  }, record);
#else
  throw std::invalid_argument("legacy interface is absent from this SDK");
#endif
}

#endif

#ifndef TEST_MODERN_ONLY
template <class Word>
void run_gemm(const std::string &mode, DataType dtype, std::istream &source) {
  bool use_full_overload, full_fp32;
  float alpha;
  int trans_b;
  require(bool(source >> use_full_overload >> alpha >> trans_b >> full_fp32),
          "missing GEMM attributes");
  const Device device(Device::Type::kCambricon, 0);
  InputPair<Word> lhs(source, dtype, device), rhs(source, dtype, device), out(source, dtype, device);
  const auto record = [&](bool second) {
    require((second ? lhs.second : lhs.first).template get<Word>() == lhs.initial &&
                (second ? rhs.second : rhs.first).template get<Word>() == rhs.initial,
            "GEMM modified an input");
    emit<Word>("OUTPUT", second ? out.second : out.first);
  };

  if (mode == "legacy-reject") {
    require(full_fp32 && !Gemm::CanMake(GemmConfig(GemmConfig::Fp32Precision::FullFp32),
                                      lhs.a, rhs.a, out.a), "legacy Gemm accepted FullFp32");
    std::cout << "REJECT\n";
    return;
  }
#ifndef TEST_FIXED_SDK
  if (mode == "modern" || mode == "reject") {
    Context ctx(device);
    using C = contracts::Gemm;
    const C::Args first{lhs.a, rhs.a, out.a}, second{lhs.b, rhs.b, out.b};
    const C::Attrs attrs{use_full_overload ? std::optional<float>(alpha) : std::nullopt,
                         std::nullopt, std::optional<int>(trans_b), full_fp32};
    if (mode == "reject") {
      try {
        (void)functional::prepare_gemm_args(ctx, first, attrs);
      } catch (const std::invalid_argument &error) {
        const std::string reason(error.what());
        require(reason.find(full_fp32 ? "FullFp32" : "transpose flags") != std::string::npos,
                "GEMM rejection did not come from the expected condition");
        std::cout << "REJECT\n";
        return;
      }
      throw std::runtime_error("modern GEMM accepted an unsupported option");
    }
    run_modern(functional::prepare_gemm_args(ctx, first, attrs),
               ctx, first, second, "pilot.cambricon.gemm.0:", record);
    return;
  }
#endif
  require(mode == "legacy" && !full_fp32 && trans_b == 0, "invalid legacy GEMM fixture mode");
  run_legacy<Gemm>(device, [&](bool second, const auto &call) {
    const auto &a = second ? lhs.b : lhs.a;
    const auto &b = second ? rhs.b : rhs.a;
    const auto &y = second ? out.b : out.a;
    if (use_full_overload)
      return call(a, b, std::optional<Tensor>{}, std::optional<float>(alpha),
                  std::optional<float>{}, std::optional<int>{}, std::optional<int>{}, y);
    return call(a, b, y);
  }, record);
}

#endif
#if !defined(TEST_MODERN_ONLY) || defined(TEST_MODERN_SILU_AND_MUL_ONLY)
template <class Word>
void run_silu_and_mul(const std::string &mode, DataType dtype, std::istream &source) {
  const Device device(Device::Type::kCambricon, 0);
  InputPair<Word> input(source, dtype, device), out(source, dtype, device);
  const auto record = [&](bool second) {
    require((second ? input.second : input.first).template get<Word>() == input.initial,
            "SiluAndMul modified its input");
    emit<Word>("OUTPUT", second ? out.second : out.first);
  };
#ifndef TEST_FIXED_SDK
  if (mode == "modern") {
    Context ctx(device);
    using C = contracts::SiluAndMul;
    const C::Args first{input.a, out.a}, second{input.b, out.b};
    run_modern(functional::prepare_silu_and_mul_args(ctx, first, {}),
               ctx, first, second, "pilot.cambricon.silu_and_mul.fp32:", record);
    return;
  }
#endif
#ifndef TEST_MODERN_ONLY
  require(mode == "legacy", "unknown SiluAndMul entry point");
  run_legacy<SiluAndMul>(device, [&](bool second, const auto &call) {
    return call(second ? input.b : input.a, second ? out.b : out.a);
  }, record);
#else
  throw std::invalid_argument("standalone SiluAndMul requires the modern entry point");
#endif
}
#endif

#ifndef TEST_MODERN_ONLY
template <class Word>
void run_fused_add_rms_norm(const std::string &mode, DataType dtype, std::istream &source) {
  float epsilon;
  bool has_weight;
  require(bool(source >> epsilon >> has_weight), "missing fused residual RMS settings");
  const Device device(Device::Type::kCambricon, 0);
  InputPair<Word> input(source, dtype, device), residual(source, dtype, device);
  std::optional<InputPair<Word>> weight;
  if (has_weight)
    weight.emplace(source, dtype, device);
  const auto bind_weight = [&](bool second) -> std::optional<Tensor> {
    return weight ? std::optional<Tensor>(second ? weight->b : weight->a) : std::nullopt;
  };
  const auto record = [&](bool second) {
    if (weight)
      require((second ? weight->second : weight->first).template get<Word>() == weight->initial,
              "fused residual RMS modified its weight");
    emit<Word>("OUTPUT", second ? input.second : input.first);
    emit<Word>("RESIDUAL", second ? residual.second : residual.first);
  };
#ifndef TEST_FIXED_SDK
  if (mode == "modern" || mode == "reject") {
    Context ctx(device);
    using C = contracts::FusedAddRmsNorm;
    const C::Args first{input.a, residual.a, bind_weight(false)}, second{input.b, residual.b, bind_weight(true)};
    if (mode == "reject") {
      require(!sdk::global_registry().can_prepare<C>(ctx, first, {epsilon}),
              "modern fused residual RMS accepted a noncontiguous weight");
      std::cout << "REJECT\n";
      return;
    }
    run_modern(functional::prepare_fused_add_rms_norm_args(ctx, first, {epsilon}),
               ctx, first, second, "pilot.cambricon.fused_add_rms_norm.0:", record);
    return;
  }
#endif
  require(mode == "legacy", "unknown fused residual RMS entry point");
  run_legacy<FusedAddRmsNorm>(device, [&](bool second, const auto &call) {
    return call(second ? input.b : input.a, second ? residual.b : residual.a, bind_weight(second), epsilon);
  }, record);
}

#endif

#if !defined(TEST_MODERN_FILL_ONLY) && !defined(TEST_MODERN_EMBEDDING_ONLY) && !defined(TEST_MODERN_TRIANGULAR_ONLY) && !defined(TEST_MODERN_ROTARY_ONLY) && !defined(TEST_MODERN_SILU_AND_MUL_ONLY)
template <class Word>
void run_key_value_cache(const std::string &mode, DataType dtype, std::istream &source) {
  std::string cache_mode;
  require(bool(source >> cache_mode), "missing KV cache mode");
  const Device device(Device::Type::kCambricon, 0);
  InputPair<Word> key(source, dtype, device), value(source, dtype, device);
  InputPair<std::uint64_t> slots(source, DataType::kInt64, device);
  InputPair<Word> key_cache(source, dtype, device), value_cache(source, dtype, device);
  auto rebound_slots = read_words<std::uint64_t>(source, slots.initial.size());
  slots.second.put(rebound_slots);
  const auto record = [&](bool second) {
    require((second ? key.second : key.first).template get<Word>() == key.initial &&
                (second ? value.second : value.first).template get<Word>() == value.initial &&
                (second ? slots.second : slots.first).get<std::uint64_t>() ==
                    (second ? rebound_slots : slots.initial), "KV cache write modified an input");
    emit<Word>("OUTPUT", second ? key_cache.second : key_cache.first);
    emit<Word>("VALUE_CACHE", second ? value_cache.second : value_cache.first);
  };
#ifndef TEST_MODERN_ONLY
  const Tensor unused_scale(nullptr, {1}, DataType::kFloat32, device);
  if (mode == "legacy-reject") {
    require(!ReshapeAndCacheFlash::CanMake(ReshapeAndCacheFlash::DefaultConfig(device.type()),
                key.a, value.a, slots.a, unused_scale, unused_scale, cache_mode, key_cache.a, value_cache.a),
            "legacy KV cache accepted invalid native arguments");
    std::cout << "REJECT\n";
    return;
  }
#endif
#ifndef TEST_FIXED_SDK
  if (mode == "modern" || mode == "reject") {
    Context ctx(device);
    using C = contracts::ReshapeAndCacheFlash;
    const C::Args first{key.a, value.a, slots.a, key_cache.a, value_cache.a};
    const C::Args second{key.b, value.b, slots.b, key_cache.b, value_cache.b};
    if (mode == "reject") {
      require(!sdk::global_registry().can_prepare<C>(ctx, first, {}),
              "modern KV cache accepted a noncontiguous slot mapping");
      std::cout << "REJECT\n";
      return;
    }
    require(bool(functional::can_prepare_reshape_and_cache_flash(ctx, first)),
            "modern KV write rejected supported arguments");
    run_modern(functional::prepare_reshape_and_cache_flash_args(ctx, first, {}), ctx, first, second,
               "pilot.cambricon.reshape_and_cache_flash.0:", record);
    return;
  }
#endif
#ifndef TEST_MODERN_ONLY
  require(mode == "legacy", "unknown KV cache entry point");
  run_legacy<ReshapeAndCacheFlash>(device, [&](bool second, const auto &call) {
    return call(second ? key.b : key.a, second ? value.b : value.a, second ? slots.b : slots.a,
                unused_scale, unused_scale, cache_mode,
                second ? key_cache.b : key_cache.a, second ? value_cache.b : value_cache.a);
  }, record);
#else
  throw std::invalid_argument("standalone KV only exposes modern entry points");
#endif
}
#endif

#ifndef TEST_MODERN_ONLY
#ifndef TEST_FIXED_SDK
template <class Op> struct ActivationContract;
template <> struct ActivationContract<Gelu> { using Type = contracts::Gelu; };
template <> struct ActivationContract<Relu> { using Type = contracts::Relu; };
template <> struct ActivationContract<Sigmoid> { using Type = contracts::Sigmoid; };
template <> struct ActivationContract<Silu> { using Type = contracts::Silu; };
#endif

template <class Operation, class Word>
void run_activation(const std::string &mode, DataType dtype, std::istream &source,
                    const std::string &provider) {
  bool approximate;
  int shared_offset;
  require(bool(source >> approximate >> shared_offset) && shared_offset >= -1 && shared_offset <= 1,
          "missing unary activation settings");
  const Device device(Device::Type::kCambricon, 0);
  InputPair<Word> x(source, dtype, device), y(source, dtype, device);
  const auto output = [&](bool second) {
    if (shared_offset < 0)
      return second ? y.b : y.a;
    const auto &input = second ? x.second : x.first;
    return Tensor(static_cast<char *>(input.data) + shared_offset * sizeof(Word),
                  y.layout.shape, dtype, device, y.layout.strides);
  };
  const auto record = [&](bool second) {
    const auto &input = second ? x.second : x.first;
    if (shared_offset < 0) {
      require(input.template get<Word>() == x.initial, "activation modified disjoint input");
      emit<Word>("OUTPUT", second ? y.second : y.first);
    } else {
      emit<Word>("OUTPUT", input);
    }
  };
#ifndef TEST_FIXED_SDK
  if (mode == "modern") {
    using C = typename ActivationContract<Operation>::Type;
    typename C::Attrs attrs{};
    if constexpr (std::is_same_v<Operation, Gelu>)
      attrs.tanh_approximation = approximate;
    Context ctx(device);
    const typename C::Args first{x.a, output(false)}, second{x.b, output(true)};
    run_modern(sdk::global_registry().prepare<C>(ctx, first, attrs), ctx, first, second,
               provider.c_str(), record);
    return;
  }
#endif
  require(mode == "legacy", "unknown unary activation entry point");
  run_legacy<Operation>(device, [&](bool second, const auto &call) {
    if constexpr (std::is_same_v<Operation, Gelu>)
      return call(second ? x.b : x.a, std::string(approximate ? "tanh" : "none"), output(second));
    else
      return call(second ? x.b : x.a, output(second));
  }, record);
}

template <class LogitWord, class Index>
void run_sampling_typed(const std::string &mode, DataType dtype, DataType index_type,
                        std::istream &source) {
  bool top_k_first;
  int placement;
  int64_t seed_first, offset_first, seed_second, offset_second;
  require(bool(source >> top_k_first >> placement >> seed_first >> offset_first >> seed_second >> offset_second),
          "missing sampling control settings");
  const Device device(Device::Type::kCambricon, 0), cpu(Device::Type::kCpu, 0);
  InputPair<LogitWord> logits(source, dtype, device);
  using Word = std::make_unsigned_t<Index>;
  InputPair<Word> out(source, index_type, device);
  const auto rows = out.a.size(0);
  std::vector<int64_t> k(rows);
  std::vector<float> p(rows);
  for (auto &item : k)
    require(bool(source >> item), "missing host top-k");
  for (auto &item : p)
    require(bool(source >> item), "missing host top-p");
  const Tensor top_k(k.data(), {rows}, DataType::kInt64, cpu);
  const Tensor top_p(p.data(), {rows}, DataType::kFloat32, cpu);
  std::vector<Index> indices(rows);
  Buffer device_indices(placement == 2 ? rows * sizeof(Index) : 0);
  std::optional<Tensor> index_view;
  if (placement != 0) {
    for (auto &item : indices)
      require(bool(source >> item), "missing sampling row index");
    if (placement == 2) {
      device_indices.put(indices);
      index_view.emplace(device_indices.data, Tensor::Shape{rows}, index_type, device);
    } else {
      index_view.emplace(indices.data(), Tensor::Shape{rows}, index_type, cpu);
    }
  }
  const auto record = [&](bool second) {
    require((second ? logits.second : logits.first).template get<LogitWord>() == logits.initial,
            "sampling modified logits");
    emit<Word>("OUTPUT", second ? out.second : out.first);
  };
#ifndef TEST_FIXED_SDK
  if (mode == "modern" || mode == "invalid-host-index" || mode == "unsupported-sampling-options") {
    using C = contracts::TopKTopPSamplingFromLogits;
    Context ctx(device);
    const C::Args first{logits.a, top_k, top_p, out.a, index_view, seed_first, offset_first};
    const C::Args second{logits.b, top_k, top_p, out.b, index_view, seed_second, offset_second};
    if (mode == "unsupported-sampling-options") {
      const auto &registry = sdk::global_registry();
      require(!registry.can_prepare<C>(ctx, first, {top_k_first, false}),
              "modern Cambricon sampling accepted nondeterministic mode");
      std::vector<int64_t> padded(2 * rows);
      const Tensor pitched_k(padded.data(), {rows}, DataType::kInt64, cpu, {2});
      const C::Args pitched{logits.a, pitched_k, top_p, out.a, index_view, seed_first, offset_first};
      require(!registry.can_prepare<C>(ctx, pitched, {top_k_first, true}),
              "modern Cambricon sampling accepted strided host controls");
      std::cout << "REJECT\n";
      return;
    }
    auto plan = sdk::global_registry().prepare<C>(ctx, first, {top_k_first, true});
    if (mode == "invalid-host-index") {
      try {
        plan.run(ctx, first);
      } catch (const std::invalid_argument &error) {
        require(std::string(error.what()).find("row index is out of range") != std::string::npos &&
                    out.first.template get<Word>() == out.initial, "unexpected sampling rejection or write");
        std::cout << "REJECT\n";
        return;
      }
      throw std::runtime_error("invalid host sampling index was accepted");
    }
    run_modern(std::move(plan), ctx, first, second, "pilot.cambricon.top_k_top_p_sampling_from_logits.0:", record);
    return;
  }
#endif
  require(mode == "legacy", "unknown sampling entry point");
  const std::string order = top_k_first ? "top_k_first" : "joint";
  run_legacy<TopKTopPSamplingFromLogits>(device, [&](bool second, const auto &call) {
    return call(second ? logits.b : logits.a, top_k, top_p, index_view, order, true, false,
                std::optional<int64_t>(second ? seed_second : seed_first),
                std::optional<int64_t>(second ? offset_second : offset_first), second ? out.b : out.a);
  }, record);
}

template <class Word>
void run_sampling(const std::string &mode, DataType dtype, std::istream &source) {
  bool wide;
  require(bool(source >> wide), "missing sampling output dtype");
  if (wide)
    return run_sampling_typed<Word, int64_t>(mode, dtype, DataType::kInt64, source);
  run_sampling_typed<Word, int32_t>(mode, dtype, DataType::kInt32, source);
}
#endif

template <class Word>
void run(const std::string &mode, DataType dtype, std::istream &source) {
  std::string op;
  require(bool(source >> op), "missing tensor operation");
#if !defined(TEST_MODERN_KV_ONLY) && !defined(TEST_MODERN_EMBEDDING_ONLY) && !defined(TEST_MODERN_TRIANGULAR_ONLY) && !defined(TEST_MODERN_ROTARY_ONLY) && !defined(TEST_MODERN_SILU_AND_MUL_ONLY)
  if (op == "fill")
    return run_fill<Word>(mode, dtype, source);
#endif
#if !defined(TEST_MODERN_FILL_ONLY) && !defined(TEST_MODERN_EMBEDDING_ONLY) && !defined(TEST_MODERN_TRIANGULAR_ONLY) && !defined(TEST_MODERN_ROTARY_ONLY) && !defined(TEST_MODERN_SILU_AND_MUL_ONLY)
  if (op == "reshape_and_cache_flash")
    return run_key_value_cache<Word>(mode, dtype, source);
#endif
#ifdef TEST_MODERN_TRIANGULAR_ONLY
  if (op == "tril")
    return run_triangle<void, true, Word>(mode, dtype, source);
  if (op == "triu")
    return run_triangle<void, false, Word>(mode, dtype, source);
#elif !defined(TEST_MODERN_ONLY)
  if (op == "tril")
    return run_triangle<Tril, true, Word>(mode, dtype, source);
  if (op == "triu")
    return run_triangle<Triu, false, Word>(mode, dtype, source);
#endif
#if !defined(TEST_MODERN_ONLY) || defined(TEST_MODERN_SILU_AND_MUL_ONLY)
  if (op == "silu_and_mul")
    return run_silu_and_mul<Word>(mode, dtype, source);
#endif
#ifndef TEST_MODERN_ONLY
  if (op == "fused_add_rms_norm")
    return run_fused_add_rms_norm<Word>(mode, dtype, source);
  if (op == "gemm")
    return run_gemm<Word>(mode, dtype, source);
  if (op == "gelu")
    return run_activation<Gelu, Word>(mode, dtype, source, "pilot.cambricon.gelu.0:");
  if (op == "relu")
    return run_activation<Relu, Word>(mode, dtype, source, "pilot.cambricon.relu.0:");
  if (op == "sigmoid")
    return run_activation<Sigmoid, Word>(mode, dtype, source, "pilot.cambricon.sigmoid.0:");
  if (op == "silu")
    return run_activation<Silu, Word>(mode, dtype, source, "pilot.cambricon.silu.0:");
  if (op == "top_k_top_p_sampling_from_logits")
    return run_sampling<Word>(mode, dtype, source);
#endif
#if !defined(TEST_MODERN_ONLY) || defined(TEST_MODERN_ROTARY_ONLY)
  if (op == "rotary_embedding") {
    std::string cache_type;
    require(bool(source >> cache_type), "missing rotary cache dtype");
    if (cache_type == "f32")
      return run_rotary_embedding<Word, std::uint32_t>(mode, dtype, DataType::kFloat32, source);
    require(cache_type == "f16" || cache_type == "bf16", "invalid rotary cache dtype");
    return run_rotary_embedding<Word, std::uint16_t>(
        mode, dtype, cache_type == "f16" ? DataType::kFloat16 : DataType::kBFloat16, source);
  }
#endif
#if !defined(TEST_MODERN_ONLY) || defined(TEST_MODERN_EMBEDDING_ONLY)
  if (op == "embedding") {
    int index_bits;
    require(bool(source >> index_bits), "missing index dtype");
    if (index_bits == 32)
      return run_embedding<Word, std::uint32_t>(mode, dtype, DataType::kInt32, source);
    require(index_bits == 64, "unknown index dtype");
    return run_embedding<Word, std::uint64_t>(mode, dtype, DataType::kInt64, source);
  }
#endif
  throw std::invalid_argument("unknown tensor operation");
}
} // namespace

int main(int argc, char **argv) {
  try {
    require(argc == 4, "supply entry point, dtype and a shared fixture");
    use_isolated_card();
    const std::string dtype(argv[2]);
    std::istringstream source(argv[3]);
    if (dtype == "f32")
      run<std::uint32_t>(argv[1], DataType::kFloat32, source);
    else if (dtype == "f16")
      run<std::uint16_t>(argv[1], DataType::kFloat16, source);
    else if (dtype == "bf16")
      run<std::uint16_t>(argv[1], DataType::kBFloat16, source);
    else if (dtype == "i32")
      run<std::uint32_t>(argv[1], DataType::kInt32, source);
    else if (dtype == "i64")
      run<std::uint64_t>(argv[1], DataType::kInt64, source);
    else if (dtype == "f64")
      run<std::uint64_t>(argv[1], DataType::kFloat64, source);
    else if (dtype == "i8")
      run<std::uint8_t>(argv[1], DataType::kInt8, source);
    else if (dtype == "u8")
      run<std::uint8_t>(argv[1], DataType::kUInt8, source);
    else if (dtype == "i16")
      run<std::uint16_t>(argv[1], DataType::kInt16, source);
    else if (dtype == "u16")
      run<std::uint16_t>(argv[1], DataType::kUInt16, source);
    else if (dtype == "u32")
      run<std::uint32_t>(argv[1], DataType::kUInt32, source);
    else if (dtype == "u64")
      run<std::uint64_t>(argv[1], DataType::kUInt64, source);
    else
      throw std::invalid_argument("unknown fixture dtype");
    return 0;
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
