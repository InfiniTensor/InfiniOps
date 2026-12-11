#include "cases.h"
#include <cuda_runtime.h>
#ifdef PILOT_OLD_REFERENCE
#include "native/cuda/hygon/ops/add/kernel.h"
#include "native/cuda/hygon/ops/gemm/cublas.h"
#include "native/cuda/hygon/ops/rms_norm/kernel.h"
#else
#include "route_checks.h"
#include <infini/ops.h>
#include <infini/ops/contracts/rms_norm.h>
#include <infini/ops/functional.h>
#endif
#ifdef PILOT_SHARED_TRIANGULAR_CASES
#include "triangular_cases.h"
#endif
#include <array>
#include <cmath>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace infini::ops;
using namespace infini::ops::testing;
int device_index = 7;
void check(cudaError_t result) {
  if (result != cudaSuccess)
    throw std::runtime_error(cudaGetErrorString(result));
}
struct Stream {
  cudaStream_t value{};
  Stream() { check(cudaStreamCreateWithFlags(&value, cudaStreamNonBlocking)); }
  ~Stream() { cudaStreamDestroy(value); }
};
template <class T> struct DeviceBuffer {
  void *value{};
  std::size_t count;
  explicit DeviceBuffer(const std::vector<T> &data) : count(data.size()) {
    rms_require(count != 0, "fixture needs retained guard storage");
    check(cudaMalloc(&value, count * sizeof(T)));
    put(data);
  }
  ~DeviceBuffer() { cudaFree(value); }
  DeviceBuffer(const DeviceBuffer &) = delete;
  void put(const std::vector<T> &data) {
    rms_require(data.size() == count, "buffer size");
    check(cudaMemcpy(value, data.data(), count * sizeof(T),
                   cudaMemcpyHostToDevice));
  }
  std::vector<T> get() const {
    std::vector<T> data(count);
    check(cudaMemcpy(data.data(), value, count * sizeof(T),
                   cudaMemcpyDeviceToHost));
    return data;
  }
};
using Buffer = DeviceBuffer<float>;
Tensor tensor(Buffer &buffer, Tensor::Shape shape,
              Tensor::Strides strides = {}) {
  if (strides.empty())
    strides = rms_contiguous(shape);
  return Tensor(buffer.value, std::move(shape), DataType::kFloat32,
                Device(Device::Type::kHygon, device_index), std::move(strides));
}
void equal(const std::vector<float> &actual,
           const std::vector<float> &expected) {
  rms_require(actual.size() == expected.size(), "size mismatch");
  for (std::size_t i = 0; i < actual.size(); ++i)
    rms_require(std::isfinite(actual[i]) &&
                    std::abs(actual[i] - expected[i]) < 1e-4f,
                "independent golden mismatch");
}
void dump(const std::string &root, const std::string &name,
          const std::vector<float> &data) {
  std::ofstream f(root + "/" + name + ".bin", std::ios::binary);
  f.write(reinterpret_cast<const char *>(data.data()),
          data.size() * sizeof(float));
  if (!f)
    throw std::runtime_error("dump failed");
}
template <class Key, class... Args> auto make(const Args &...args) {
#ifdef PILOT_OLD_REFERENCE
  return std::unique_ptr<Key>(new Operator<Key, Device::Type::kHygon>(args...));
#else
  Config config;
  config.set_implementation_index(0);
  return Key::Make(config, args...);
#endif
}
template <class Op>
void original_graph_policy(Op &op, const std::function<void()> &replay) {
  rms_require(!op.capture_safe(), "legacy capture bool must remain false");
  // Explicit caller policy: host replay is allowed, device-only is rejected.
  bool rejected = false;
  try {
    if (!op.capture_safe())
      throw std::runtime_error("pilot requires device graph");
  } catch (const std::runtime_error &e) {
    rejected = std::string(e.what()) == "pilot requires device graph";
  }
  rms_require(rejected, "device-only policy must reject legacy declaration");
  replay();
}

// Deliberately separate from capture_safe(): this is an opt-in DTK CUDA experiment,
// not a change to the public policy or a claim that all Hygon operators
// capture.
void experimental_graph(Stream &stream, Buffer &output,
                        const std::vector<float> &initial,
                        const std::function<void()> &execute,
                        const std::function<void()> &verify,
                        const std::string &name) {
  output.put(initial);
  cudaGraph_t graph{};
  cudaGraphExec_t executable{};
  check(cudaStreamBeginCapture(stream.value, cudaStreamCaptureModeRelaxed));
  try {
    execute();
  } catch (...) {
    cudaStreamEndCapture(stream.value, &graph);
    if (graph)
      cudaGraphDestroy(graph);
    throw;
  }
  check(cudaStreamEndCapture(stream.value, &graph));
  try {
    std::size_t nodes = 0;
    check(cudaGraphGetNodes(graph, nullptr, &nodes));
    rms_require(nodes > 0, "native graph contains no work");
    rms_exact(output.get(), initial, "capture must not execute early");
    check(cudaGraphInstantiate(&executable, graph, nullptr, nullptr, 0));
    for (int replay = 0; replay < 2; ++replay) {
      output.put(initial);
      check(cudaGraphLaunch(executable, stream.value));
      check(cudaStreamSynchronize(stream.value));
      verify();
    }
    std::cout << "EXPERIMENT native_graph " << name << " nodes=" << nodes
              << " replays=2 legacy_declaration_unchanged=false PASS\n";
  } catch (...) {
    if (executable)
      cudaGraphExecDestroy(executable);
    cudaGraphDestroy(graph);
    throw;
  }
  check(cudaGraphExecDestroy(executable));
  check(cudaGraphDestroy(graph));
}

#ifndef PILOT_OLD_REFERENCE
using hygon_pilot::AtenRoute;
template <class Op, class Contract>
hygon_pilot::Route installed_route() {
  constexpr auto device = Device::Type::kHygon;
  return {Op::active_implementation_indices(device),
          Op::DefaultConfig(device).implementation_index(),
          sdk::global_registry().provider_ids<Contract>(device)};
}

void report_route(const char *name, const hygon_pilot::Route &route) {
  std::cout << "ROUTE " << name << " legacy_slots=";
  for (const auto slot : route.slots)
    std::cout << ' ' << slot;
  std::cout << " legacy_default=";
  if (route.legacy_default == Config::kAutomaticImplementation)
    std::cout << "automatic";
  else
    std::cout << route.legacy_default;
  std::cout << " typed_providers=";
  for (const auto &id : route.providers)
    std::cout << ' ' << id;
  std::cout << '\n';
}

template <class Op, class Contract>
void check_native_aten(const char *name, std::size_t aten_slot, AtenRoute mode) {
  const auto route = installed_route<Op, Contract>();
  const auto suffix = std::string(":") + Contract::hash;
  if (mode == AtenRoute::present)
    report_route(name, route);
  rms_require(hygon_pilot::matches_native_aten(route, mode,
                  std::string("pilot.hygon.") + name + ".0" + suffix,
                  std::string("hygon.aten.") + name + suffix, aten_slot),
              std::string("unexpected native/ATen routes for ") + name);
}

template <class Op, class Contract>
void check_route(const char *id) {
  constexpr auto device = Device::Type::kHygon;
  rms_require(Op::active_implementation_indices(device) ==
                  std::vector<std::size_t>{0},
              id);
  rms_require(Op::DefaultConfig(device).implementation_index() == 0, id);
  auto ids = sdk::global_registry().provider_ids<Contract>(device);
  rms_require(ids == std::vector<std::string>{std::string(id) + ":" + Contract::hash},
              id);
}

template <class Op, class Contract>
void check_unavailable_route(const char *name) {
  constexpr auto device = Device::Type::kHygon;
  rms_require(Op::active_implementation_indices(device).empty(), name);
  rms_require(sdk::global_registry().provider_ids<Contract>(device).empty(), name);
}

void check_activation_routes() {
  check_route<Gelu, contracts::Gelu>("pilot.hygon.gelu.0");
  check_route<Relu, contracts::Relu>("pilot.hygon.relu.0");
  check_route<Sigmoid, contracts::Sigmoid>("pilot.hygon.sigmoid.0");
  check_route<Silu, contracts::Silu>("pilot.hygon.silu.0");
}

void check_argmax_route() {
  const auto route = installed_route<Argmax, contracts::Argmax>();
  rms_require(hygon_pilot::matches(route, {{0}, Config::kAutomaticImplementation,
                                            {"pilot.hygon.argmax.nan.0"}}),
              "Hygon Argmax legacy slot and typed reduction");
}

void check_core_routes(AtenRoute aten) {
  check_native_aten<Add, contracts::AddV2>("add", 1, aten);
  check_native_aten<Gemm, contracts::Gemm>("gemm", 2, aten);
  check_route<Copy, contracts::Copy>("pilot.hygon.copy.0");
  check_route<Embedding, contracts::Embedding>("pilot.hygon.embedding.0");
  check_route<FusedAddRmsNorm, contracts::FusedAddRmsNorm>("pilot.hygon.fused_add_rms_norm.0");
  check_route<RmsNorm, contracts::RmsNorm>("pilot.hygon.rms_norm.0");
  check_route<ReshapeAndCacheFlash, contracts::ReshapeAndCacheFlash>("pilot.hygon.reshape_and_cache_flash.0");
  check_native_aten<RotaryEmbedding, contracts::RotaryEmbedding>("rotary_embedding", 1, aten);
  check_route<SiluAndMul, contracts::SiluAndMul>("pilot.hygon.silu_and_mul.0");
  check_route<Softmax, contracts::Softmax>("pilot.hygon.softmax.0");
  check_activation_routes();
  check_route<TopkSoftmax, contracts::TopkSoftmax>("pilot.hygon.topk_softmax.0");
  check_route<Convolution, contracts::Convolution>("pilot.hygon.convolution.0");
  check_argmax_route();
}

void check_native_routes() {
  check_core_routes(AtenRoute::absent);
  check_unavailable_route<FlashAttnVarlenFunc, contracts::FlashAttnVarlenFunc>(
      "Hygon native-only variable-length attention must be unavailable");
  check_unavailable_route<FlashAttnWithKvcache, contracts::FlashAttnWithKvcache>(
      "Hygon native-only KV-cache attention must be unavailable");
}

void check_mask_routes() {
  check_route<Fill, contracts::Fill>("pilot.hygon.fill.0");
  check_route<Triu, contracts::Triu>("pilot.hygon.triu.0");
  check_route<Tril, contracts::Tril>("pilot.hygon.tril.0");
}

void check_extended_routes() {
  check_native_routes();
  check_mask_routes();
}

template <class Contract>
void check_native_default(const char *name, const Context &context,
                          const typename Contract::Args &args,
                          const typename Contract::Attrs &attrs) {
  const auto &registry = sdk::global_registry();
  const auto suffix = std::string(":") + Contract::hash;
  const Policy native{std::string("pilot.hygon.") + name + ".0" + suffix};
  const Policy aten{std::string("hygon.aten.") + name + suffix};
  // The same public metadata is accepted by ATen and rejected by the native route.
  const auto fallback = registry.can_prepare<Contract>(context, args, attrs, aten);
  const auto named = registry.can_prepare<Contract>(context, args, attrs, native);
  const auto selected = registry.can_prepare<Contract>(context, args, attrs);
  rms_require(fallback && !named && !selected && selected.reason == named.reason,
              std::string("could not distinguish the native typed default for ") + name);
  std::cout << "DEFAULT " << name << " typed_default=" << native.provider_id << '\n';
}

template <class Op, class Contract>
void check_linked_attention(const char *id, const Context &context,
                            const typename Contract::Args &args,
                            const typename Contract::Attrs &attrs) {
  const auto route = installed_route<Op, Contract>();
  report_route(id, route);
  const auto expected = std::string(id) + ":" + Contract::hash;
  rms_require(hygon_pilot::matches(route, {{16}, Config::kAutomaticImplementation, {expected}}),
              std::string("unexpected linked attention routes for ") + id);
  // These linked Plans only cache host-side attributes until run().
  const auto plan = sdk::global_registry().prepare<Contract>(context, args, attrs);
  rms_require(plan.provider_id() == expected, std::string("typed default mismatch for ") + id);
  std::cout << "DEFAULT " << id << " typed_default=" << plan.provider_id() << '\n';
}

void check_combined_routes() {
  check_core_routes(AtenRoute::present);
  check_mask_routes();
  // Native Gemm checks its current ordinal. An unselectable ordinal makes the
  // registration probe deterministic on both a build host and a device host.
  const Device device(Device::Type::kHygon, std::numeric_limits<int>::max());
  const Context context(device);
  const Tensor half(nullptr, {1}, DataType::kFloat16, device);
  check_native_default<contracts::AddV2>("add", context, {half, half, half}, {1.0});
  const Tensor matrix(nullptr, {2, 2}, DataType::kFloat32, device);
  check_native_default<contracts::Gemm>("gemm", context, {matrix, matrix, matrix}, {});
  const Tensor positions(nullptr, {0}, DataType::kInt64, device),
      heads(nullptr, {0, 1, 2}, DataType::kFloat32, device),
      cache(nullptr, {1, 2}, DataType::kFloat32, device);
  check_native_default<contracts::RotaryEmbedding>(
      "rotary_embedding", context, {positions, heads, heads, cache}, {2, true, 0, false});

  const Tensor query(nullptr, {17, 4, 64}, DataType::kFloat16, device),
      kv(nullptr, {128, 2, 64}, DataType::kFloat16, device),
      lengths(nullptr, {2}, DataType::kInt32, device);
  contracts::FlashAttnVarlenFunc::Attrs varlen;
  varlen.max_seqlen_q = 17;
  varlen.max_seqlen_k = 32;
  check_linked_attention<FlashAttnVarlenFunc, contracts::FlashAttnVarlenFunc>(
      "hygon.flash_attention.linked.varlen", context, {query, kv, kv, lengths, lengths, query}, varlen);
  const Tensor decode(nullptr, {2, 2, 4, 64}, DataType::kBFloat16, device),
      pages(nullptr, {2, 256, 2, 64}, DataType::kBFloat16, device);
  check_linked_attention<FlashAttnWithKvcache, contracts::FlashAttnWithKvcache>(
      "hygon.flash_attention.linked.kv_cache", context, {decode, pages, pages, decode, lengths}, {});
}

#ifdef PILOT_SHARED_TRIANGULAR_CASES
struct MaskBuffer : Buffer {
  using Buffer::Buffer;
  void *data() const { return value; }
  void upload(const std::vector<float> &contents) { put(contents); }
  std::vector<float> download() const { return get(); }
};

template <class LegacyKey, class Contract>
void run_case(const Context &context, const testing::UnaryCase &fixture,
              std::int64_t diagonal) {
  testing::run_triangular_case<LegacyKey, Contract, MaskBuffer>(
      context, fixture, diagonal, [&] {
        check(cudaStreamSynchronize(static_cast<cudaStream_t>(context.stream)));
      });
}

void check_shared_triangular_cases(Stream &stream) {
  Context context(Device(Device::Type::kHygon, device_index));
  context.stream = stream.value;
#include "triu_cases.inc"
#include "tril_cases.inc"
}
#endif

void check_modern_add(Stream &stream) {
  const Device device(Device::Type::kHygon, device_index);
  Context context(device);
  context.stream = stream.value;
  const auto &registry = sdk::global_registry();
  const std::vector<float> input_data{1.f, 2.f, 3.f, 4.f};
  const std::vector<float> other_data{5.f, 6.f};
  const std::vector<float> initial(6, -99.f);
  const std::vector<float> expected{11.f, 14.f, -99.f, 13.f, 16.f, -99.f};
  Buffer input(input_data), other(other_data), output(initial), rebound(initial);
  const auto x = tensor(input, {2, 2});
  const auto b = tensor(other, {2});
  const auto y = tensor(output, {2, 2}, {3, 1});
  const auto z = tensor(rebound, {2, 2}, {3, 1});
  using Contract = contracts::AddV2;
  const Contract::Args args{x, b, y};
  const Contract::Attrs attrs{2.0};
  rms_require(static_cast<bool>(registry.can_prepare<Contract>(context, args, attrs)),
              "typed Hygon Add supports broadcast and padded output");
  Buffer inplaceBuffer(input_data);
  const auto inplace = tensor(inplaceBuffer, {2, 2});
  rms_require(static_cast<bool>(registry.can_prepare<Contract>(context, {inplace, b, inplace}, attrs)),
              "typed Hygon Add accepts exact input alias");
  auto inplace_plan = registry.prepare<Contract>(context, {inplace, b, inplace}, attrs);
  inplace_plan.run(context, {inplace, b, inplace});
  check(cudaStreamSynchronize(stream.value));
  rms_exact(inplaceBuffer.get(), {11.f, 14.f, 13.f, 16.f}, "typed Add exact in-place result");
  const Tensor broadcast_alias(input.value, {2}, DataType::kFloat32, device);
  rms_require(!registry.can_prepare<Contract>(context, {x, broadcast_alias, x}, attrs),
              "typed Hygon Add rejects broadcast alias");
  auto plan = registry.prepare<Contract>(context, args, attrs);
  rms_require(!plan.capture_safe(), "Hygon Add capture remains unqualified");
  plan.run(context, {x, b, z});
  check(cudaStreamSynchronize(stream.value));
  rms_exact(output.get(), initial, "typed Add leaves the original address intact");
  rms_exact(rebound.get(), expected, "typed Add writes rebound output and preserves guards");

  Handle handle;
  handle.set_stream(stream.value);
  const auto config = Add::DefaultConfig(Device::Type::kHygon);
  rms_require(Add::CanMake(config, x, b, 2.0, y), "legacy Add remains available");
  Add::Call(handle, config, x, b, 2.0, y);
  check(cudaStreamSynchronize(stream.value));
  rms_exact(output.get(), expected, "legacy Add matches the typed kernel results");
  rms_exact(input.get(), input_data, "Add input is unchanged");
  rms_exact(other.get(), other_data, "Add broadcast input is unchanged");

  auto legacy = Add::Make(config, x, b, 2.0, y);
  rms_require(legacy && !legacy->capture_safe() &&
                  legacy->workspace_size_in_bytes() == 0,
              "legacy Hygon Add resource policy changed");
  const std::vector<float> moved_input{3.f, 8.f, -1.f, 6.f}, moved_other{4.f, -2.f};
  Buffer new_input(moved_input), new_other(moved_other);
  const auto new_x = tensor(new_input, {2, 2});
  const auto new_b = tensor(new_other, {2});
  Stream second_stream;
  Handle second_handle;
  second_handle.set_stream(second_stream.value);
  rebound.put(initial);
  (*legacy)(second_handle, new_x, new_b, z);
  check(cudaStreamSynchronize(second_stream.value));
  rms_exact(rebound.get(), {7.f, 6.f, -99.f, 3.f, 4.f, -99.f},
            "legacy Add short call uses alpha=1 on a fully rebound instance");
  rebound.put(initial);
  (*legacy)(second_handle, new_x, new_b, -2.0, z);
  check(cudaStreamSynchronize(second_stream.value));
  rms_exact(rebound.get(), {-5.f, 12.f, -99.f, -9.f, 10.f, -99.f},
            "legacy Add full call uses live alpha on a fully rebound instance");
  rms_exact(output.get(), expected, "legacy Add leaves the original output intact");
  rms_exact(new_input.get(), moved_input, "legacy Add preserves rebound input");
  rms_exact(new_other.get(), moved_other, "legacy Add preserves rebound broadcast input");
}

template <class T>
void check_cache_write_dtype(Stream &stream, const Device &device, DataType dtype,
                             T base, T key_guard, T value_guard) {
  const Tensor::Strides key_strides{7, 3, 1}, value_strides{9, 4, 1};
  const Tensor::Strides key_cache_strides{22, 9, 3, 1}, value_cache_strides{26, 11, 4, 1};
  const auto payload = [&](const Tensor::Strides &strides, unsigned displacement) {
    std::vector<T> data(3 * strides[0], key_guard);
    for (std::size_t token = 0; token < 3; ++token)
      for (std::size_t head = 0; head < 2; ++head)
        for (std::size_t dim = 0; dim < 2; ++dim)
          data[token * strides[0] + head * strides[1] + dim] =
              static_cast<T>(base + displacement + 4 * token + 2 * head + dim);
    return data;
  };
  const auto keys = payload(key_strides, 0), values = payload(value_strides, 20);
  const std::vector<T> initial_key(44, key_guard), initial_value(52, value_guard);
  const std::vector<std::int64_t> first{3, -1, 0}, second{1, 2, -2};
  DeviceBuffer<T> key(keys), value(values), key_cache(initial_key), value_cache(initial_value),
      new_key_cache(initial_key), new_value_cache(initial_value);
  DeviceBuffer<std::int64_t> slots(first);
  const auto slot_bytes = first.size() * sizeof(std::int64_t);
  const Tensor mapping(slots.value, {first.size()}, DataType::kInt64, device);
  const Tensor no_slots(slots.value, {0}, DataType::kInt64, device);
  const Tensor scale(nullptr, {1}, DataType::kFloat32, device);
  const auto view = [&](const DeviceBuffer<T> &buffer, Tensor::Shape shape, Tensor::Strides strides) {
    return Tensor(buffer.value, std::move(shape), dtype, device, std::move(strides));
  };
  const auto k = view(key, {3, 2, 2}, key_strides);
  const auto v = view(value, {3, 2, 2}, value_strides);
  const auto kc = view(key_cache, {2, 2, 2, 2}, key_cache_strides);
  const auto vc = view(value_cache, {2, 2, 2, 2}, value_cache_strides);
  const auto new_kc = view(new_key_cache, {2, 2, 2, 2}, key_cache_strides);
  const auto new_vc = view(new_value_cache, {2, 2, 2, 2}, value_cache_strides);
  const auto expected = [](std::vector<T> initial, const std::vector<T> &input,
                           const std::vector<std::int64_t> &layout, const Tensor::Strides &source,
                           const Tensor::Strides &destination) {
    for (std::size_t i = 0; i < layout.size(); ++i) {
      if (layout[i] < 0)
        continue;
      const auto slot = std::size_t(layout[i]);
      const auto offset = (slot / 2) * destination[0] + (slot % 2) * destination[1];
      for (std::size_t head = 0; head < 2; ++head)
        for (std::size_t dim = 0; dim < 2; ++dim)
          initial[offset + head * destination[2] + dim] = input[i * source[0] + head * source[1] + dim];
    }
    return initial;
  };
  const auto expected_keys = [&](const std::vector<T> &input, const std::vector<std::int64_t> &layout) {
    return expected(initial_key, input, layout, key_strides, key_cache_strides);
  };
  const auto expected_values = [&](const std::vector<T> &input, const std::vector<std::int64_t> &layout) {
    return expected(initial_value, input, layout, value_strides, value_cache_strides);
  };
  const auto exact = [](const std::vector<T> &actual, const std::vector<T> &reference, const char *message) {
    rms_require(actual == reference, message);
  };

  Handle handle;
  handle.set_stream(stream.value);
  const auto config = ReshapeAndCacheFlash::DefaultConfig(Device::Type::kHygon);
  rms_require(ReshapeAndCacheFlash::CanMake(config, k, v, mapping, scale, scale,
                                          "auto", kc, vc),
              "legacy paged cache route remains available");
  rms_require(!ReshapeAndCacheFlash::CanMake(config, k, v, mapping, scale, scale,
                                           "int8", kc, vc),
              "legacy paged cache still rejects non-auto dtype");
  ReshapeAndCacheFlash::Call(handle, config, k, v, no_slots, scale, scale,
                            "auto", kc, vc);
  check(cudaStreamSynchronize(stream.value));
  exact(key_cache.get(), initial_key, "legacy empty slot list leaves key cache intact");
  exact(value_cache.get(), initial_value, "legacy empty slot list leaves value cache intact");
  ReshapeAndCacheFlash::Call(handle, config, k, v, mapping, scale, scale,
                            "auto", kc, vc);
  check(cudaStreamSynchronize(stream.value));
  const auto expected_key = expected_keys(keys, first);
  const auto expected_value = expected_values(values, first);
  exact(key_cache.get(), expected_key, "legacy key cache with padding and skipped slot");
  exact(value_cache.get(), expected_value, "legacy value cache with padding and skipped slot");
  auto legacy_plan = ReshapeAndCacheFlash::Make(config, k, v, mapping, scale, scale,
                                               "auto", kc, vc);
  rms_require(legacy_plan && !legacy_plan->capture_safe() &&
                  legacy_plan->workspace_size_in_bytes() == 0,
              "legacy cache write capture and workspace policy");

  Context context(device);
  context.stream = stream.value;
  const auto &registry = sdk::global_registry();
  using Contract = contracts::ReshapeAndCacheFlash;
  const Contract::Args args{k, v, mapping, kc, vc};
  rms_require(!registry.can_prepare<Contract>(context, {k, v, mapping, kc, kc}, {}),
              "typed cache write rejects overlapping cache storage");
  const Device inactive(Device::Type::kHygon, device.index() == 0 ? 1 : 0);
  const auto with_inactive_device = [&](const Tensor &view) {
    return Tensor(nullptr, view.shape(), view.dtype(), inactive, view.strides());
  };
  const Contract::Args inactive_args{
      with_inactive_device(k), with_inactive_device(v),
      with_inactive_device(mapping), with_inactive_device(kc),
      with_inactive_device(vc)};
  const auto scope = registry.can_prepare<Contract>(Context(inactive), inactive_args, {});
  rms_require(!scope && scope.reason == "Hygon cache writes require their owning device",
              "typed cache write rejects an inactive device before submitting work");
  key_cache.put(initial_key);
  value_cache.put(initial_value);
  auto plan = registry.prepare<Contract>(context, args, {});
  rms_require(!plan.capture_safe() && plan.workspace_size_in_bytes() == 0,
              "typed cache write declares no workspace and remains capture-unqualified");
  exact(key_cache.get(), initial_key, "cache preparation leaves key storage intact");
  exact(value_cache.get(), initial_value, "cache preparation leaves value storage intact");
  plan.run(context, args);
  check(cudaStreamSynchronize(stream.value));
  exact(key_cache.get(), expected_key, "typed and legacy key writes agree");
  exact(value_cache.get(), expected_value, "typed and legacy value writes agree");

  Stream replay;
  context.stream = replay.value;
  check(cudaMemcpyAsync(slots.value, second.data(), slot_bytes,
                        cudaMemcpyHostToDevice, replay.value));
  plan.run(context, {k, v, mapping, new_kc, new_vc});
  check(cudaStreamSynchronize(replay.value));
  exact(new_key_cache.get(), expected_keys(keys, second), "rebound key cache uses live slots");
  exact(new_value_cache.get(), expected_values(values, second), "rebound value cache uses live slots");
  exact(key_cache.get(), expected_key, "rebinding preserves original key cache");
  exact(value_cache.get(), expected_value, "rebinding preserves original value cache");
  exact(key.get(), keys, "cache write preserves key input");
  exact(value.get(), values, "cache write preserves value input");
  rms_require(slots.get() == second, "cache write preserves live slot mapping");

  const auto rebound_keys = payload(key_strides, 40), rebound_values = payload(value_strides, 60);
  DeviceBuffer<T> rebound_key(rebound_keys), rebound_value(rebound_values);
  DeviceBuffer<std::int64_t> rebound_slots(first);
  const auto rebound_k = view(rebound_key, {3, 2, 2}, key_strides);
  const auto rebound_v = view(rebound_value, {3, 2, 2}, value_strides);
  const Tensor rebound_mapping(rebound_slots.value, {second.size()}, DataType::kInt64, device);
  new_key_cache.put(initial_key);
  new_value_cache.put(initial_value);
  slots.put(first);
  check(cudaMemcpyAsync(rebound_slots.value, second.data(), slot_bytes,
                        cudaMemcpyHostToDevice, replay.value));
  plan.run(context, {rebound_k, rebound_v, rebound_mapping, new_kc, new_vc});
  check(cudaStreamSynchronize(replay.value));
  const auto expected_rebound_key = expected_keys(rebound_keys, second);
  const auto expected_rebound_value = expected_values(rebound_values, second);
  exact(new_key_cache.get(), expected_rebound_key,
        "typed cache write uses rebound key and mapping storage");
  exact(new_value_cache.get(), expected_rebound_value,
        "typed cache write uses rebound value and mapping storage");
  exact(key_cache.get(), expected_key, "typed address rebinding preserves original key cache");
  exact(value_cache.get(), expected_value, "typed address rebinding preserves original value cache");

  new_key_cache.put(initial_key);
  new_value_cache.put(initial_value);
  handle.set_stream(replay.value);
  (*legacy_plan)(handle, rebound_k, rebound_v, rebound_mapping, scale, scale,
                 "auto", new_kc, new_vc);
  check(cudaStreamSynchronize(replay.value));
  exact(new_key_cache.get(), expected_rebound_key,
        "legacy cache write uses rebound key and mapping storage");
  exact(new_value_cache.get(), expected_rebound_value,
        "legacy cache write uses rebound value and mapping storage");
  exact(key_cache.get(), expected_key, "legacy reuse preserves original key cache");
  exact(value_cache.get(), expected_value, "legacy reuse preserves original value cache");
}

void check_cache_write(Stream &stream, const Device &device) {
  check_cache_write_dtype(stream, device, DataType::kFloat32, 1.f, -99.f, -97.f);
  // The 16-bit storage patterns are finite and checked byte for byte after the copy.
  check_cache_write_dtype<std::uint16_t>(stream, device, DataType::kFloat16, 0x3c00, 0xbc00, 0xbc04);
  check_cache_write_dtype<std::uint16_t>(stream, device, DataType::kBFloat16, 0x3f80, 0xbf80, 0xbf84);
}

void check_rotary(Stream &stream) {
  const Device device(Device::Type::kHygon, device_index);
  const std::vector<std::int64_t> original_positions{0, 1}, live_positions{1, 0};
  const std::vector<float> original_cache{1.f, 1.f, 0.f, 0.f, -99.f, -99.f,
                                         1.f, 1.f, 0.f, 0.f, -99.f, -99.f};
  const std::vector<float> cache_values{0.f, 0.f, 1.f, -1.f, -97.f, -97.f,
                                       1.f, -1.f, 0.f, 0.f, -97.f, -97.f};
  const auto seed = [](std::size_t heads, std::size_t stride, float base) {
    std::vector<float> data(2 * stride, -99.f);
    for (std::size_t token = 0; token < 2; ++token)
      for (std::size_t head = 0; head < heads; ++head)
        for (std::size_t coordinate = 0; coordinate < 6; ++coordinate)
          data[token * stride + head * 7 + coordinate] = base + float(12 * token + 6 * head + coordinate);
    return data;
  };
  const auto old_q = seed(2, 16, 1.f), old_k = seed(1, 9, 41.f);
  const auto new_q = seed(2, 16, 21.f), new_k = seed(1, 9, 61.f);
  Buffer positions(std::vector<float>(4)), next_positions(std::vector<float>(4)),
      query(old_q), key(old_k), next_query(new_q), next_key(new_k),
      cache(original_cache), next_cache(cache_values);
  check(cudaMemcpy(positions.value, original_positions.data(), 2 * sizeof(std::int64_t),
                   cudaMemcpyHostToDevice));
  const Tensor p(positions.value, {2}, DataType::kInt64, device);
  const Tensor next_p(next_positions.value, {2}, DataType::kInt64, device);
  const auto q = tensor(query, {2, 2, 6}, {16, 7, 1});
  const auto k = tensor(key, {2, 1, 6}, {9, 7, 1});
  const auto c = tensor(cache, {2, 4}, {6, 1});
  const auto rebound_q = tensor(next_query, {2, 2, 6}, {16, 7, 1});
  const auto rebound_k = tensor(next_key, {2, 1, 6}, {9, 7, 1});
  const auto rebound_c = tensor(next_cache, {2, 4}, {6, 1});

  // Position 1 negates one coordinate pair; inverse position 0 makes opposite quarter turns.
  const auto golden = [](std::vector<float> result, std::size_t heads, std::size_t stride) {
    for (std::size_t head = 0; head < heads; ++head) {
      auto *first = result.data() + head * 7;
      first[2] = -first[2];
      first[4] = -first[4];
      auto *second = first + stride;
      const auto x = second[1], y = second[2];
      second[1] = second[3];
      second[2] = -second[4];
      second[3] = -x;
      second[4] = y;
    }
    return result;
  };
  const auto expected_q = golden(new_q, 2, 16), expected_k = golden(new_k, 1, 9);
  Stream rebound;
  check(cudaMemcpyAsync(next_positions.value, live_positions.data(), 2 * sizeof(std::int64_t),
                        cudaMemcpyHostToDevice, rebound.value));
  const auto config = RotaryEmbedding::DefaultConfig(device.type());
  const std::optional<Tensor> prepared_key{k}, live_key{rebound_k};
  rms_require(config.implementation_index() == 0 &&
                  RotaryEmbedding::CanMake(config, p, q, prepared_key, c, 6, true, 1, true),
              "legacy rotary slot 0 remains available");
  auto legacy = RotaryEmbedding::Make(config, p, q, prepared_key, c, 6, true, 1, true);
  rms_require(legacy && !legacy->capture_safe() && !legacy->workspace_size_in_bytes(),
              "legacy rotary object policy changed");
  Handle handle;
  handle.set_stream(rebound.value);
  // The old object ignores invocation attributes and uses the prepared geometry.
  (*legacy)(handle, next_p, rebound_q, live_key, rebound_c, 4, false, 0, false);
  check(cudaStreamSynchronize(rebound.value));
  rms_exact(next_query.get(), expected_q, "legacy rebound rotary query and guards");
  rms_exact(next_key.get(), expected_k, "legacy rebound rotary key and guards");
  next_query.put(new_q);
  const std::optional<Tensor> no_key;
  (*legacy)(handle, next_p, rebound_q, no_key, rebound_c, 4, false, 0, false);
  check(cudaStreamSynchronize(rebound.value));
  rms_exact(next_query.get(), expected_q, "legacy rotary reuse permits a null live key");
  rms_exact(next_key.get(), expected_k, "null live key leaves rebound key intact");

  using Contract = contracts::RotaryEmbedding;
  Context prepare_context(device), execute_context(device);
  prepare_context.stream = stream.value;
  execute_context.stream = rebound.value;
  auto plan = sdk::global_registry().prepare<Contract>(
      prepare_context, {p, q, prepared_key, c}, {6, true, 1, true});
  rms_require(!plan.capture_safe() && !plan.workspace_size_in_bytes(),
              "typed rotary object policy changed");
  next_query.put(new_q);
  next_key.put(new_k);
  plan.run(execute_context, {next_p, rebound_q, live_key, rebound_c});
  check(cudaStreamSynchronize(rebound.value));
  rms_exact(next_query.get(), expected_q, "typed rebound rotary query and guards");
  rms_exact(next_key.get(), expected_k, "typed rebound rotary key and guards");
  rms_exact(query.get(), old_q, "rotary preserves original query storage");
  rms_exact(key.get(), old_k, "rotary preserves original key storage");
  rms_exact(cache.get(), original_cache, "rotary preserves original table");
  rms_exact(next_cache.get(), cache_values, "rotary preserves rebound table");
}

void check_modern_argmax(Stream &stream) {
  const Device device(Device::Type::kHygon, device_index);
  Context context(device);
  context.stream = stream.value;
  const auto &registry = sdk::global_registry();
  constexpr std::size_t width = 4097;
  std::vector<float> values(2 * width, -10.f);
  values[17] = std::numeric_limits<float>::infinity();
  values[2050] = values[4096] = std::numeric_limits<float>::quiet_NaN();
  values[width + 5] = values[width + 3000] = 80.f;
  Buffer input(values), output({-99.f, -99.f, -99.f, -99.f});
  const Tensor indexes(output.value, {2}, DataType::kInt64, device);
  const auto in = tensor(input, {2, width});
  const Device other_device(Device::Type::kHygon, device_index == 0 ? 1 : 0);
  const Tensor other_input(input.value, {2, width}, DataType::kFloat32, other_device);
  const Tensor other_indexes(output.value, {2}, DataType::kInt64, other_device);
  rms_require(!registry.can_prepare<contracts::Argmax>(
                  Context(other_device), {other_input, other_indexes}, {-1}),
              "Argmax must reject preparation away from the current device");
  auto plan = registry.prepare<contracts::Argmax>(context, {in, indexes}, {-1});
  const auto bytes = plan.workspace_size_in_bytes();
  rms_require(bytes > 0 && !plan.capture_safe() &&
                  plan.provider_id() == "pilot.hygon.argmax.nan.0",
              "wide typed Argmax plan");
  Buffer workspace(std::vector<float>((bytes + sizeof(float) - 1) / sizeof(float)));
  context.workspace = workspace.value;
  context.workspace_size_in_bytes = workspace.count * sizeof(float);
  plan.run(context, {in, indexes});
  check(cudaStreamSynchronize(stream.value));
  std::int64_t result[2]{};
  check(cudaMemcpy(result, output.value, sizeof(result), cudaMemcpyDeviceToHost));
  rms_require(result[0] == 2050 && result[1] == 5,
              "first NaN and first numeric tie across reduction chunks");
}

void check_legacy_argmax(Stream &stream) {
  const Device device(Device::Type::kHygon, device_index);
  constexpr std::size_t elements = 4;
  const double low_step = std::ldexp(1., -30);
  const std::array<double, elements> original{1., 1. + low_step, -5., 0.5};
  const std::array<double, elements> moved{10., -10., 10. + low_step, 8.};
  const std::array<std::int64_t, 3> guards{-17, -37, -57};
  static_assert(sizeof(double) == 2 * sizeof(float));
  static_assert(sizeof(std::int64_t) == 2 * sizeof(float));
  Buffer input(std::vector<float>(elements * 2)), next_input(std::vector<float>(elements * 2)),
      output(std::vector<float>(guards.size() * 2)), next_output(std::vector<float>(guards.size() * 2));
  const auto read_output = [&](const Buffer &buffer, std::int64_t index) {
    std::array<std::int64_t, 3> result{};
    check(cudaMemcpy(result.data(), buffer.value, sizeof(result), cudaMemcpyDeviceToHost));
    rms_require(result == std::array<std::int64_t, 3>{guards[0], index, guards[2]},
                "legacy FP64 Argmax result and output guards");
  };
  check(cudaMemcpy(input.value, original.data(), sizeof(original), cudaMemcpyHostToDevice));
  check(cudaMemcpy(next_input.value, moved.data(), sizeof(moved), cudaMemcpyHostToDevice));
  check(cudaMemcpy(output.value, guards.data(), sizeof(guards), cudaMemcpyHostToDevice));
  check(cudaMemcpy(next_output.value, guards.data(), sizeof(guards), cudaMemcpyHostToDevice));
  const Tensor x(input.value, {elements}, DataType::kFloat64, device);
  const Tensor moved_x(next_input.value, {elements}, DataType::kFloat64, device);
  const Tensor y(static_cast<std::int64_t *>(output.value) + 1, {1}, DataType::kInt64, device);
  const Tensor moved_y(static_cast<std::int64_t *>(next_output.value) + 1, {1}, DataType::kInt64, device);
  const std::optional<std::int64_t> dim;
  const auto config = Argmax::DefaultConfig(device.type());
  rms_require(Argmax::CanMake(config, x, dim, false, y), "legacy FP64 Argmax is available");
  auto plan = Argmax::Make(config, x, dim, false, y);
  rms_require(plan && !plan->capture_safe() && plan->workspace_size_in_bytes() >= 256,
              "legacy Argmax owns default CUB workspace");
  Handle handle;
  handle.set_stream(stream.value);
  (*plan)(handle, x, dim, false, y);
  check(cudaStreamSynchronize(stream.value));
  read_output(output, 1);

  Stream next_stream;
  const auto bytes = plan->workspace_size_in_bytes();
  Buffer workspace(std::vector<float>((bytes + sizeof(float) - 1) / sizeof(float)));
  std::array<unsigned char, 16> initial{}, after{};
  initial.fill(0xa5);
  check(cudaMemcpy(workspace.value, initial.data(), initial.size(), cudaMemcpyHostToDevice));
  Handle next_handle;
  next_handle.set_stream(next_stream.value);
  next_handle.set_workspace(workspace.value);
  next_handle.set_workspace_size_in_bytes(bytes);
  (*plan)(next_handle, moved_x, dim, false, moved_y);
  check(cudaStreamSynchronize(next_stream.value));
  read_output(next_output, 2);
  read_output(output, 1);
  check(cudaMemcpy(after.data(), workspace.value, after.size(), cudaMemcpyDeviceToHost));
  rms_require(after != initial, "legacy CUB Argmax uses supplied workspace");
}

void check_activations(Stream &stream) {
  const Device device(Device::Type::kHygon, device_index);
  Context context(device);
  context.stream = stream.value;
  Handle handle;
  handle.set_stream(stream.value);
  const std::vector<float> values{-3.f, -1.f, 0.f, 2.f};
  const std::vector<float> guards(6, -37.f);
  Buffer input(values), output(guards);
  const auto x = tensor(input, {2, 2});
  const auto y = tensor(output, {2, 2}, {3, 1});
  const auto compare = [&](const auto &legacy, const auto &modern,
                           const auto &reference) {
    auto expected = guards;
    for (std::size_t i = 0; i < values.size(); ++i)
      expected[i / 2 * 3 + i % 2] = reference(values[i]);
    output.put(guards);
    legacy();
    check(cudaStreamSynchronize(stream.value));
    equal(output.get(), expected);
    output.put(guards);
    modern();
    check(cudaStreamSynchronize(stream.value));
    equal(output.get(), expected);
    rms_exact(input.get(), values, "activation input is unchanged");
  };
  const std::vector<float> rebound_values{3.f, -2.f, -1.5f, 0.25f};
  const std::vector<float> rebound_guards(6, -57.f);
  Buffer next_input(rebound_values), next_output(rebound_guards);
  const auto next_x = tensor(next_input, {2, 2});
  const auto next_y = tensor(next_output, {2, 2}, {3, 1});
  Stream rebound_stream;
  Handle rebound_handle;
  rebound_handle.set_stream(rebound_stream.value);
  const auto verify_rebind = [&](const auto &plan, const auto &reference,
                                 const auto &...attributes) {
    rms_require(plan && !plan->capture_safe() && plan->workspace_size_in_bytes() == 0,
                "legacy activation preparation policy changed");
    auto expected = rebound_guards;
    for (std::size_t i = 0; i < rebound_values.size(); ++i)
      expected[i / 2 * 3 + i % 2] = reference(rebound_values[i]);
    const auto original_output = output.get();
    next_output.put(rebound_guards);
    (*plan)(rebound_handle, next_x, attributes..., next_y);
    check(cudaStreamSynchronize(rebound_stream.value));
    equal(next_output.get(), expected);
    rms_exact(next_input.get(), rebound_values, "legacy rebind preserves live input");
    rms_exact(output.get(), original_output, "legacy rebind leaves the old output intact");
  };
  const auto sigmoid = [](float v) { return 1.f / (1.f + std::exp(-v)); };
  const auto silu = [&](float v) { return v * sigmoid(v); };
  const auto relu = [](float v) { return v > 0.f ? v : 0.f; };
  compare([&] { Relu::Call(handle, Relu::DefaultConfig(device.type()), x, y); },
          [&] { functional::relu(context, x, y); }, relu);
  const auto relu_config = Relu::DefaultConfig(device.type());
  verify_rebind(Relu::Make(relu_config, x, y), relu);
  compare([&] { Sigmoid::Call(handle, Sigmoid::DefaultConfig(device.type()), x, y); },
          [&] { functional::sigmoid(context, x, y); }, sigmoid);
  compare([&] { Silu::Call(handle, Silu::DefaultConfig(device.type()), x, y); },
          [&] { functional::silu(context, x, y); }, silu);
  verify_rebind(Sigmoid::Make(Sigmoid::DefaultConfig(device.type()), x, y), sigmoid);
  verify_rebind(Silu::Make(Silu::DefaultConfig(device.type()), x, y), silu);
  for (const bool tanh : {false, true}) {
    const std::string approximate = tanh ? "tanh" : "none";
    const auto reference = [&](float v) {
      const auto factor = tanh
          ? std::tanh(0.7978845608028654f * (v + 0.044715f * v * v * v))
          : std::erf(v * 0.7071067811865475f);
      return 0.5f * v * (1.f + factor);
    };
    compare([&] { Gelu::Call(handle, Gelu::DefaultConfig(device.type()), x, approximate, y); },
            [&] { functional::gelu(context, x, y, {tanh}); }, reference);
    verify_rebind(Gelu::Make(Gelu::DefaultConfig(device.type()), x, approximate, y),
                  reference, approximate);
  }

  const std::vector<float> reversed_values{5.f, -1.f, 3.f, -2.f};
  const std::vector<float> reversed_result{0.f, 3.f, 0.f, 5.f};
  Buffer reversed_input(reversed_values), reversed_output(std::vector<float>(4, -37.f));
  const Tensor reverse_view(static_cast<float *>(reversed_input.value) + 3, {4},
                            DataType::kFloat32, device, {-1});
  const auto reverse_out = tensor(reversed_output, {4});
  const auto reverse_plan = Relu::Make(relu_config, reverse_view, reverse_out);
  rms_require(reverse_plan && !reverse_plan->capture_safe() &&
                  reverse_plan->workspace_size_in_bytes() == 0,
              "legacy ReLU reverse view preparation policy changed");
  (*reverse_plan)(handle, reverse_view, reverse_out);
  check(cudaStreamSynchronize(stream.value));
  rms_exact(reversed_output.get(), reversed_result, "legacy ReLU reverse view");

  Buffer overlapping({-7.f, 2.f, -3.f, 5.f, -9.f, 41.f});
  auto *storage = static_cast<float *>(overlapping.value);
  const Tensor overlapping_in(storage + 3, {4}, DataType::kFloat32, device, {-1});
  const Tensor overlapping_out(storage + 1, {4}, DataType::kFloat32, device);
  (*reverse_plan)(rebound_handle, overlapping_in, overlapping_out);
  check(cudaStreamSynchronize(rebound_stream.value));
  rms_exact(overlapping.get(), {-7.f, 5.f, 0.f, 2.f, 0.f, 41.f},
            "legacy ReLU snapshots a rebound reverse view before overlapping writes");
  rms_exact(reversed_input.get(), reversed_values, "legacy ReLU preserves old input");
  rms_exact(reversed_output.get(), reversed_result, "legacy ReLU preserves old output");
}

void check_static_causal_mask(Stream &stream) {
  const float inf = std::numeric_limits<float>::infinity();
  const std::vector<float> initial{1, 2, 3, -37, 4, 5, 6, -37};
  Buffer mask(initial), weights(initial);
  const auto mv = tensor(mask, {2, 3}, {4, 1});
  const auto wv = tensor(weights, {2, 3}, {4, 1});
  Handle handle;
  handle.set_stream(stream.value);
  const auto fill = Fill::DefaultConfig(Device::Type::kHygon);
  const auto upper = Triu::DefaultConfig(Device::Type::kHygon);
  const auto lower = Tril::DefaultConfig(Device::Type::kHygon);
  rms_require(Fill::CanMake(fill, mv, -double(inf), mv) &&
                  Triu::CanMake(upper, mv, std::int64_t{2}, mv) &&
                  Tril::CanMake(lower, wv, std::int64_t{1}, wv),
              "legacy causal mask support");
  Fill::Call(handle, fill, mv, -double(inf), mv);
  Triu::Call(handle, upper, mv, std::int64_t{2}, mv);
  Tril::Call(handle, lower, wv, std::int64_t{1}, wv);
  check(cudaStreamSynchronize(stream.value));
  const std::vector<float> expected_mask{0, 0, -inf, -37, 0, 0, 0, -37};
  const std::vector<float> expected_weights{1, 2, 0, -37, 4, 5, 6, -37};
  rms_require(mask.get() == expected_mask && weights.get() == expected_weights,
              "legacy causal mask shape, padding and in-place semantics");

  mask.put(initial);
  weights.put(initial);
  Context context(Device(Device::Type::kHygon, device_index));
  context.stream = stream.value;
  const auto &registry = sdk::global_registry();
  auto fill_plan = registry.prepare<contracts::Fill>(context, {mv}, {-double(inf)});
  auto upper_plan = registry.prepare<contracts::Triu>(context, {mv, mv}, {2});
  auto lower_plan = registry.prepare<contracts::Tril>(context, {wv, wv}, {1});
  rms_require(!fill_plan.capture_safe() && !upper_plan.capture_safe() &&
                  !lower_plan.capture_safe(),
              "static attention plans require eager execution pending capture qualification");
  fill_plan.run(context, {mv});
  upper_plan.run(context, {mv, mv});
  lower_plan.run(context, {wv, wv});
  check(cudaStreamSynchronize(stream.value));
  rms_require(mask.get() == expected_mask && weights.get() == expected_weights,
              "modern causal mask shape, padding and in-place semantics");
}

void check_topk_softmax(Stream &stream) {
  const Device device(Device::Type::kHygon, device_index);
  Context context(device);
  context.stream = stream.value;
  const std::vector<float> values{0, 1, 2, 1, 1, 1};
  const std::vector<float> biases{0, 0.2f, 0};
  const std::vector<float> guards(4, -37.f);
  Buffer input(values), bias(biases), flags({0.f}), weights(guards),
      indices(guards), token_indices(guards);
  const bool padded[]{false, true};
  static_assert(sizeof(bool) == 1, "TopkSoftmax expects one byte per flag");
  check(cudaMemcpy(flags.value, padded, sizeof(padded), cudaMemcpyHostToDevice));
  const auto x = tensor(input, {2, 3});
  const auto bias_view = tensor(bias, {3});
  const Tensor padding(flags.value, {2}, DataType::kBool, device),
      expert_ids(indices.value, {2, 2}, DataType::kInt32, device),
      token_ids(token_indices.value, {2, 2}, DataType::kInt32, device);
  const auto y = tensor(weights, {2, 2});
  constexpr float cap = 1.25f, min_sum = 1.5f;
  for (const auto &config : {TopkSoftmaxConfig(cap, 0.f),
                             TopkSoftmaxConfig(0.f, min_sum),
                             TopkSoftmaxConfig(cap, min_sum)}) {
    rms_require(!TopkSoftmax::CanMake(config, x, bias_view, padding, true, y,
                                     expert_ids, token_ids),
                "legacy Hygon route rejects each unsupported typed configuration");
  }
  using Contract = contracts::TopkSoftmax;
  const Contract::Args args{x, bias_view, padding, y, expert_ids, token_ids};
  const Contract::Attrs attrs{true, cap, min_sum};
  auto plan = sdk::global_registry().prepare<Contract>(context, args, attrs);
  rms_require(plan.workspace_size_in_bytes() == 0 && !plan.capture_safe(),
              "typed Hygon route resource policy");
  plan.run(context, args, attrs);
  check(cudaStreamSynchronize(stream.value));
  std::int32_t experts[4]{}, tokens[4]{};
  check(cudaMemcpy(experts, indices.value, sizeof(experts), cudaMemcpyDeviceToHost));
  check(cudaMemcpy(tokens, token_indices.value, sizeof(tokens), cudaMemcpyDeviceToHost));
  const auto capped_exp = [](float value) { return std::exp(cap * std::tanh(value / cap)); };
  const auto e1 = capped_exp(1.f), e2 = capped_exp(2.f);
  const auto sum = 1.f + e1 + e2;
  rms_require(experts[0] == 1 && experts[1] == 2 && experts[2] == -1 &&
                  experts[3] == -1 && tokens[0] == 0 && tokens[1] == 2 &&
                  tokens[2] == 1 && tokens[3] == 3,
              "typed routing index order and padding");
  equal(weights.get(), {e1 / sum / min_sum, e2 / sum / min_sum,
                        1.f / 3.f / min_sum, 1.f / 3.f / min_sum});
  rms_exact(input.get(), values, "TopkSoftmax logits are unchanged");

  const auto legacy_config = TopkSoftmax::DefaultConfig(device.type());
  rms_require(legacy_config.implementation_index() == 0,
              "legacy Hygon routing default slot changed");
  auto legacy = TopkSoftmax::Make(legacy_config, x, bias_view, padding, true, y,
                                 expert_ids, token_ids);
  rms_require(legacy && !legacy->workspace_size_in_bytes() && !legacy->capture_safe(),
              "legacy Hygon routing preparation policy changed");
  const std::vector<float> moved_logits{2.f, 0.f, 1.f, 1.f, 2.f, 0.f};
  const std::vector<float> moved_bias_data{0.f, 0.f, 0.25f};
  const bool moved_padded[]{true, false};
  Buffer moved_input(moved_logits), moved_bias(moved_bias_data), moved_flags({0.f}),
      moved_weights(guards), moved_indices(guards), moved_tokens(guards);
  const auto moved_x = tensor(moved_input, {2, 3});
  const auto moved_b = tensor(moved_bias, {3});
  const auto moved_y = tensor(moved_weights, {2, 2});
  const Tensor moved_padding(moved_flags.value, {2}, DataType::kBool, device);
  const Tensor moved_ids(moved_indices.value, {2, 2}, DataType::kInt32, device);
  const Tensor moved_tids(moved_tokens.value, {2, 2}, DataType::kInt32, device);

  Stream rebound;
  check(cudaMemcpyAsync(moved_flags.value, moved_padded, sizeof(moved_padded),
                        cudaMemcpyHostToDevice, rebound.value));
  Handle rebound_handle;
  rebound_handle.set_stream(rebound.value);
  const auto original_weights = weights.get();
  (*legacy)(rebound_handle, moved_x, moved_b, moved_padding, true, moved_y, moved_ids, moved_tids);
  check(cudaStreamSynchronize(rebound.value));
  std::int32_t rebound_experts[4]{}, rebound_tokens[4]{};
  check(cudaMemcpy(rebound_experts, moved_indices.value, sizeof(rebound_experts), cudaMemcpyDeviceToHost));
  check(cudaMemcpy(rebound_tokens, moved_tokens.value, sizeof(rebound_tokens), cudaMemcpyDeviceToHost));
  rms_require(rebound_experts[0] == -1 && rebound_experts[1] == -1 &&
                  rebound_experts[2] == 1 && rebound_experts[3] == 2 &&
                  rebound_tokens[0] == 0 && rebound_tokens[1] == 2 &&
                  rebound_tokens[2] == 1 && rebound_tokens[3] == 3,
              "legacy Hygon routing rebound indices and padding");
  const auto odds_first = std::exp(1.f), odds_second = std::exp(2.f);
  equal(moved_weights.get(), {odds_first / (1.f + odds_first), 1.f / (1.f + odds_first),
                             odds_second / (1.f + odds_second), 1.f / (1.f + odds_second)});
  rms_exact(weights.get(), original_weights, "legacy routing left the old weights intact");
  rms_exact(moved_input.get(), moved_logits, "legacy routing preserves rebound logits");
  rms_exact(moved_bias.get(), moved_bias_data, "legacy routing preserves rebound bias");
}

void check_convolution(Stream &stream) {
  const Device device(Device::Type::kHygon, device_index);
  Context context(device);
  context.stream = stream.value;
  Handle handle;
  handle.set_stream(stream.value);
  const std::vector<float> inputs{1, 2, 3, 4, 5, 2, -1, 3, 0, 4};
  const std::vector<float> weights{2, -1, 0.5f, 1}, bias{0.25f, -0.5f};
  const std::vector<float> initial(12, -37.f);
  Buffer input(inputs), filters(weights), channel_bias(bias), output(initial);
  const auto x = tensor(input, {1, 2, 5});
  const auto w = tensor(filters, {2, 1, 2});
  const auto b = tensor(channel_bias, {2});
  const auto y = tensor(output, {1, 2, 5}, {12, 6, 1});
  const std::vector<std::int64_t> stride{1}, padding{1}, dilation{2}, out_padding{0};
  constexpr std::int64_t groups = 2;
  auto expected = initial;
  for (int channel = 0; channel < 2; ++channel)
    for (int i = 0; i < 5; ++i) {
      float value = bias[channel];
      for (int k = 0; k < 2; ++k) {
        const int position = i - 1 + 2 * k;
        if (position >= 0 && position < 5)
          value += inputs[channel * 5 + position] * weights[channel * 2 + k];
      }
      expected[channel * 6 + i] = value;
    }
  const auto config = Convolution::DefaultConfig(device.type());
  rms_require(Convolution::CanMake(config, x, w, b, stride, padding, dilation,
                                  false, out_padding, groups, y),
              "legacy grouped convolution support");
  Convolution::Call(handle, config, x, w, b, stride, padding, dilation,
                    false, out_padding, groups, y);
  check(cudaStreamSynchronize(stream.value));
  equal(output.get(), expected);
  output.put(initial);
  using Contract = contracts::Convolution;
  const Contract::Args args{x, w, b, y};
  auto plan = sdk::global_registry().prepare<Contract>(
      context, args, {stride, padding, dilation, groups});
  rms_require(plan.workspace_size_in_bytes() == 0 && !plan.capture_safe(),
              "grouped convolution resource policy");
  plan.run(context, args);
  check(cudaStreamSynchronize(stream.value));
  equal(output.get(), expected);
  rms_exact(input.get(), inputs, "convolution input is unchanged");
  rms_exact(filters.get(), weights, "convolution weight is unchanged");
  rms_exact(channel_bias.get(), bias, "convolution bias is unchanged");

  const std::vector<float> next_inputs{3, -1, 2, 5, 7, -4, 2, 1, 0, 6};
  const std::vector<float> next_weights{-1, 2, -2, 3};
  const std::vector<float> next_bias_values{3, -91, -4};
  Buffer next_input(next_inputs), next_filter(next_weights), next_bias(next_bias_values),
      next_output(initial), prepared_bias({13, -27, 35});
  const auto next_x = tensor(next_input, {1, 2, 5});
  const auto next_w = tensor(next_filter, {2, 1, 2});
  const auto next_b = tensor(next_bias, {2});
  const auto next_y = tensor(next_output, {1, 2, 5}, {12, 6, 1});
  const auto prep_b = tensor(prepared_bias, {2}, {2});
  Stream rebound_stream;
  Handle rebound_handle;
  rebound_handle.set_stream(rebound_stream.value);
  for (bool has_bias : {false, true}) {
    const auto legacy = Convolution::Make(
        config, x, w, has_bias ? std::optional<Tensor>(prep_b) : std::nullopt,
        stride, padding, dilation, false, out_padding, groups, y);
    rms_require(legacy && legacy->workspace_size_in_bytes() == 0 && !legacy->capture_safe(),
                "legacy convolution preparation policy");
    auto rebound_expected = initial;
    for (int channel = 0; channel < 2; ++channel)
      for (int i = 0; i < 5; ++i) {
        float value = has_bias ? next_bias_values[channel * 2] : 0.f;
        for (int k = 0; k < 2; ++k) {
          const int position = i - 1 + 2 * k;
          if (position >= 0 && position < 5)
            value += next_inputs[channel * 5 + position] * next_weights[channel * 2 + k];
        }
        rebound_expected[channel * 6 + i] = value;
      }
    next_output.put(initial);
    (*legacy)(rebound_handle, next_x, next_w, next_b, std::vector<std::int64_t>{2},
              std::vector<std::int64_t>{0}, std::vector<std::int64_t>{1}, true,
              std::vector<std::int64_t>{1}, std::int64_t{1}, next_y);
    check(cudaStreamSynchronize(rebound_stream.value));
    rms_exact(next_output.get(), rebound_expected,
              "legacy convolution uses prepared attributes and live data");
  }
  rms_exact(output.get(), expected, "legacy convolution preserves the old output");
  rms_exact(next_input.get(), next_inputs, "legacy convolution preserves rebound input");
  rms_exact(next_filter.get(), next_weights, "legacy convolution preserves rebound weight");
  rms_exact(next_bias.get(), next_bias_values, "legacy convolution preserves rebound bias");
}
#endif
} // namespace

int main(int argc, char **argv) {
  try {
    bool explicit_device = false;
#ifndef PILOT_OLD_REFERENCE
    const std::string mode = argc >= 2 ? argv[1] : "";
    explicit_device = argc == 4 && (mode == "--check-cache-write" || mode == "--check-modern-add");
#endif
    if (argc != 2 && !explicit_device)
      throw std::runtime_error("usage: hygon_pilot EXISTING_DUMP_DIRECTORY | --check-cache-write/--check-modern-add [ORDINAL PCI_BDF]");
#ifndef PILOT_OLD_REFERENCE
    if (mode == "--check-native-routes" || mode == "--check-routes") {
      check_native_routes();
      check_unavailable_route<Fill, contracts::Fill>("Hygon native-only Fill must be unavailable");
      check_unavailable_route<Triu, contracts::Triu>("Hygon native-only Triu must be unavailable");
      check_unavailable_route<Tril, contracts::Tril>("Hygon native-only Tril must be unavailable");
      std::cout << "PASS Hygon native-only route registration\n";
      return 0;
    }
    if (mode == "--check-extended-routes") {
      check_extended_routes();
      std::cout << "PASS Hygon extended route registration\n";
      return 0;
    }
    if (mode == "--check-combined-routes") {
      check_combined_routes();
      std::cout << "PASS Hygon combined host routes and typed defaults\n";
      return 0;
    }
#endif
    int ordinal = device_index;
    std::string expected_bdf = "0000:f5:00.0";
    if (explicit_device) {
      std::size_t end = 0;
      ordinal = std::stoi(argv[2], &end);
      rms_require(ordinal >= 0 && argv[2][end] == '\0', "invalid device ordinal");
      expected_bdf = argv[3];
    }
    char bus[32]{};
    check(cudaDeviceGetPCIBusId(bus, sizeof(bus), ordinal));
    rms_require(expected_bdf == bus, "physical DCU differs from admitted PCI BDF");
    check(cudaSetDevice(ordinal));
    device_index = ordinal;
    if (explicit_device)
      std::cout << "DEVICE ordinal=" << ordinal << " pci=" << bus << '\n';
    else
      std::cout << "DEVICE physical=" << ordinal << " bdf=" << bus << '\n';
    Stream stream;
#ifndef PILOT_OLD_REFERENCE
    if (mode == "--check-static-attention") {
      check_mask_routes();
      check_static_causal_mask(stream);
#ifdef PILOT_SHARED_TRIANGULAR_CASES
      check_shared_triangular_cases(stream);
      std::cout << "PASS Hygon shared Triu/Tril public cases and address rebind\n";
#endif
      std::cout << "PASS Hygon static attention mask\n";
      return 0;
    }
    if (mode == "--check-modern-argmax") {
      check_modern_argmax(stream);
      std::cout << "PASS Hygon typed Argmax precedence\n";
      return 0;
    }
    if (mode == "--check-legacy-argmax") {
      check_argmax_route();
      check_legacy_argmax(stream);
      std::cout << "PASS Hygon legacy CUB Argmax workspace and FP64 binding\n";
      return 0;
    }
    if (mode == "--check-modern-add") {
      check_native_aten<Add, contracts::AddV2>("add", 1, AtenRoute::optional);
      check_modern_add(stream);
      std::cout << "PASS Hygon typed Add and legacy route\n";
      return 0;
    }
    if (mode == "--check-cache-write") {
      check_route<ReshapeAndCacheFlash, contracts::ReshapeAndCacheFlash>(
          "pilot.hygon.reshape_and_cache_flash.0");
      check_cache_write(stream, Device(Device::Type::kHygon, ordinal));
      std::cout << "PASS Hygon legacy and typed paged cache writes\n";
      return 0;
    }
    if (mode == "--check-rotary") {
      check_native_aten<RotaryEmbedding, contracts::RotaryEmbedding>("rotary_embedding", 1, AtenRoute::optional);
      check_rotary(stream);
      std::cout << "PASS Hygon legacy and typed rebinding of rotary embedding\n";
      return 0;
    }
    if (mode == "--check-activations") {
      check_activation_routes();
      check_activations(stream);
      std::cout << "PASS Hygon legacy and typed activations\n";
      return 0;
    }
    if (mode == "--check-topk-softmax") {
      check_route<TopkSoftmax, contracts::TopkSoftmax>("pilot.hygon.topk_softmax.0");
      check_topk_softmax(stream);
      std::cout << "PASS Hygon typed TopkSoftmax configuration\n";
      return 0;
    }
    if (mode == "--check-convolution") {
      check_route<Convolution, contracts::Convolution>("pilot.hygon.convolution.0");
      check_convolution(stream);
      std::cout << "PASS Hygon legacy and typed grouped convolution\n";
      return 0;
    }
#endif
    std::size_t cases = 0;
#ifndef PILOT_OLD_REFERENCE
    std::size_t legacy_calls = 0, modern_cases = 0;
    Handle handle;
    handle.set_stream(stream.value);
    Config slot_zero;
    slot_zero.set_implementation_index(0);
#endif
    {
      Buffer a({1, -2, 3}), b({4, 5, -6}), out({-99, -99, -99});
      auto av = tensor(a, {3}), bv = tensor(b, {3}), ov = tensor(out, {3});
      auto op = make<Add>(av, bv, 2.0, ov);
      op->set_stream(stream.value);
      original_graph_policy(*op, [&] { (*op)(av, bv, 2.0, ov); });
      check(cudaStreamSynchronize(stream.value));
      equal(out.get(), {9, 8, -9});
      dump(argv[1], "add", out.get());
#ifndef PILOT_OLD_REFERENCE
      rms_require(
          Add::DefaultConfig(Device::Type::kHygon).implementation_index() == 0,
          "Hygon Add default slot");
      rms_require(Add::CanMake(slot_zero, av, bv, 2.0, ov),
                  "global Add CanMake");
      out.put({-99, -99, -99});
      Add::Call(handle, slot_zero, av, bv, 2.0, ov);
      check(cudaStreamSynchronize(stream.value));
      equal(out.get(), {9, 8, -9});
      dump(argv[1], "add-call", out.get());
      ++legacy_calls;
#endif
      ++cases;
    }
    for (const auto &item : shared_cases()) {
      const auto &f = item.data;
      Buffer input(f.input), weight(f.weight), output(f.initial);
      auto x = tensor(input, f.input_shape, f.input_strides);
      auto w = tensor(weight, f.weight_shape, f.weight_strides);
      auto y = tensor(output, f.output_shape, f.output_strides);
      const RmsNormLayout il{f.input_shape, Tensor::Strides(x.strides())};
      const RmsNormLayout ol{f.output_shape, Tensor::Strides(y.strides())};
      const auto oracle =
          rms_reference(f.input, f.weight, f.initial, il, ol, item.eps);
      rms_check_output(f.expected, oracle, ol, "shared literal golden");
      auto op = make<RmsNorm>(x, w, item.eps, y);
      op->set_stream(stream.value);
      original_graph_policy(*op, [&] { (*op)(x, w, item.eps, y); });
      check(cudaStreamSynchronize(stream.value));
      rms_check_output(output.get(), oracle, ol, "fixed Hygon RMS");
      rms_exact(input.get(), f.input, "immutable input");
      rms_exact(weight.get(), f.weight, "immutable weight");
      dump(argv[1], std::string("rms-") + item.name, output.get());
      output.put(f.initial);
      (*op)(x, w, y);
      check(cudaStreamSynchronize(stream.value));
      rms_check_output(output.get(), oracle, ol, "full to short RMS");
      experimental_graph(
          stream, output, f.initial, [&] { (*op)(x, w, y); },
          [&] {
            rms_check_output(output.get(), oracle, ol, "legacy DTK CUDA graph");
          },
          std::string("legacy-") + item.name);
      dump(argv[1], std::string("graph-rms-") + item.name, output.get());
#ifndef PILOT_OLD_REFERENCE
      rms_require(
          RmsNorm::DefaultConfig(Device::Type::kHygon).implementation_index() ==
              0,
          "Hygon RMS default slot");
      rms_require(RmsNorm::CanMake(slot_zero, x, w, item.eps, y),
                  "global RMS CanMake");
      output.put(f.initial);
      RmsNorm::Call(handle, slot_zero, x, w, item.eps, y);
      check(cudaStreamSynchronize(stream.value));
      rms_check_output(output.get(), oracle, ol, "global RMS Call");
      dump(argv[1], std::string("call-rms-") + item.name, output.get());
      ++legacy_calls;
      using Contract = contracts::RmsNorm;
      const auto &registry = sdk::global_registry();
      Context context(Device(Device::Type::kHygon, device_index));
      context.stream = stream.value;
      const Policy policy{std::string("pilot.hygon.rms_norm.0:") +
                          Contract::hash};
      const auto ids = registry.provider_ids<Contract>(Device::Type::kHygon);
      rms_require(ids.size() == 1 && ids.front() == policy.provider_id,
                  "one registered Hygon canonical view");
      rms_require(bool(registry.can_prepare<Contract>(context, {x, w, y},
                                                      {item.eps}, policy)),
                  "canonical explicit domain query");
      output.put(f.initial);
      functional::rms_norm(context, x, w, y, {item.eps});
      check(cudaStreamSynchronize(stream.value));
      rms_check_output(output.get(), oracle, ol, "canonical functional");
      dump(argv[1], std::string("functional-rms-") + item.name, output.get());
      auto plan =
          registry.prepare<Contract>(context, {x, w, y}, {item.eps}, policy);
      rms_require(plan.provider_id() == policy.provider_id &&
                      !plan.capture_safe(),
                  "canonical identity and original capture declaration");
      output.put(f.initial);
      original_graph_policy(plan, [&] { plan.run(context, {x, w, y}); });
      check(cudaStreamSynchronize(stream.value));
      rms_check_output(output.get(), oracle, ol, "canonical prepared");
      dump(argv[1], std::string("prepared-rms-") + item.name, output.get());
      experimental_graph(
          stream, output, f.initial, [&] { plan.run(context, {x, w, y}); },
          [&] {
            rms_check_output(output.get(), oracle, ol, "canonical DTK CUDA graph");
          },
          std::string("canonical-") + item.name);
      dump(argv[1], std::string("modern-graph-rms-") + item.name, output.get());
      ++modern_cases;
#endif
      std::cout << "CASE RMS " << item.name << " PASS\n";
      ++cases;
    }
    {
      Buffer a({1, 2, 3, 4}), b({5, 6, 7, 8}), out({-99, -99, -99, -99});
      auto av = tensor(a, {2, 2}), bv = tensor(b, {2, 2}),
           ov = tensor(out, {2, 2});
      auto op = make<Gemm>(av, bv, ov);
      Config config;
      op->set_config(config);
      op->set_stream(stream.value);
      original_graph_policy(*op, [&] { (*op)(av, bv, ov); });
      check(cudaStreamSynchronize(stream.value));
      equal(out.get(), {19, 22, 43, 50});
      dump(argv[1], "gemm", out.get());
#ifndef PILOT_OLD_REFERENCE
      rms_require(Gemm::CanMake(slot_zero, av, bv, ov), "global Gemm CanMake");
      out.put({-99, -99, -99, -99});
      Gemm::Call(handle, slot_zero, av, bv, ov);
      check(cudaStreamSynchronize(stream.value));
      equal(out.get(), {19, 22, 43, 50});
      dump(argv[1], "gemm-call", out.get());
      ++legacy_calls;
      const auto &registry = sdk::global_registry();
      using Contract = contracts::Gemm;
      if (!registry.provider_ids<Contract>(Device::Type::kHygon).empty()) {
        Stream prepared_stream;
        Buffer rebound({-99, -99, -99, -99});
        const auto next = tensor(rebound, {2, 2});
        Context context(ov.device());
        context.stream = prepared_stream.value;
        Contract::Attrs attrs{};
        attrs.full_fp32 = true;
        auto plan = registry.prepare<Contract>(context, {av, bv, ov}, attrs);
        rms_require(!plan.capture_safe(),
                    "typed Hygon Gemm capture remains unqualified");
        out.put({-99, -99, -99, -99});
        plan.run(context, {av, bv, next});
        check(cudaStreamSynchronize(prepared_stream.value));
        equal(rebound.get(), {19, 22, 43, 50});
        rms_exact(out.get(), {-99, -99, -99, -99},
                  "Gemm writes the rebound output");
        dump(argv[1], "gemm-modern", rebound.get());
      }
#endif
      ++cases;
    }
    rms_require(cases == 6, "fixed pilot case count");
#ifndef PILOT_OLD_REFERENCE
    rms_require(legacy_calls == 6 && modern_cases == 4,
                "installed consumer counts");
    {
      Buffer input({1, 2, 3, 4}), weight({1, 1}), output({-99, -99, -99, -99});
      const Device device(Device::Type::kHygon, device_index);
      Context context(device);
      context.stream = stream.value;
      const auto &registry = sdk::global_registry();
      const Policy policy{std::string("pilot.hygon.rms_norm.0:") +
                          contracts::RmsNorm::hash};
      for (auto dtype : {DataType::kFloat64}) {
        const Tensor x(input.value, {2, 2}, dtype, device),
            w(weight.value, {2}, dtype, device),
            y(output.value, {2, 2}, dtype, device);
        const auto support = registry.can_prepare<contracts::RmsNorm>(
            context, {x, w, y}, {.25f}, policy);
        rms_require(!support, "explicit unsupported dtype");
      }
      const Tensor x(input.value, {0, 2}, DataType::kFloat32, device),
          w(weight.value, {2}, DataType::kFloat32, device),
          y(output.value, {0, 2}, DataType::kFloat32, device);
      const auto support = registry.can_prepare<contracts::RmsNorm>(
          context, {x, w, y}, {.25f}, policy);
      rms_require(
          !support &&
              support.reason ==
                  "fixed Hygon launcher empty-row domain is not qualified",
          "explicit empty-domain rejection");
      const auto aliased = tensor(input, {2, 2});
      const auto alias_support = registry.can_prepare<contracts::RmsNorm>(
          context, {aliased, w, aliased}, {.25f}, policy);
      rms_require(static_cast<bool>(alias_support), "typed RMSNorm accepts exact input alias");
      rms_exact(output.get(), {-99, -99, -99, -99}, "query-only no write");
    }
    std::cout << "PASS installed_global_legacy_calls=6 "
                 "canonical_shared_cases=4 rms_query_fp64_empty_alias\n";
#endif
    std::cout << "PASS cases=6 physical_device=7 legacy_capture_safe=false "
                 "host_replay=6 device_only_rejections=6\n";
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "FAIL " << e.what() << '\n';
    return 1;
  }
}
