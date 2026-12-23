#include <infini/ops/build_config.h>
#include <infini/ops/contracts/attention_with_kv_cache.h>
#include <infini/ops/contracts/flash_attn_varlen_func.h>
#include <infini/ops/testing/tensor_cases.h>
#if INFINIOPS_ENABLE_LM_COMPAT
#include <infini/ops.h>
#endif

#include "../cuda_device_fixture.h"

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <string>
#include <tuple>
#include <vector>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::cuda_fixture;
using Kv = contracts::FlashAttnWithKvcache;
using Varlen = contracts::FlashAttnVarlenFunc;
using Bits = std::vector<std::uint16_t>;
constexpr auto nvidia = Device::Type::kNvidia;
constexpr std::size_t width = 32, block = 256;

auto fp16(float value) { return infini::rt::Float16::FromFloat(value).bits; }

template <class Submit>
void capture_pair(Graph &graph, cudaStream_t stream, Submit submit) {
  checked(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
  try {
    submit();
  } catch (...) {
    cudaStreamEndCapture(stream, &graph.graph);
    throw;
  }
  checked(cudaStreamEndCapture(stream, &graph.graph));
  std::size_t nodes = 0;
  checked(cudaGraphGetNodes(graph.graph, nullptr, &nodes));
  require(nodes >= 2, "expected both FlashAttention submissions in the device graph");
  checked(cudaGraphInstantiate(&graph.executable, graph.graph, 0));
}

void paged_graph() {
  using testing::nvidia_suite::buffer;
  using testing::nvidia_suite::download;
  const Device device(nvidia, 0);
  const auto half = DataType::kFloat16, i32 = DataType::kInt32;
  Bits values(2 * block * width, fp16(8));
  std::fill_n(values.begin() + block * width, width, fp16(2));
  std::fill_n(values.begin() + (block + 1) * width, width, fp16(6));
  const Bits initial(width + 1, fp16(-37));
  auto q = buffer(Bits(width, 0));
  auto k = buffer(Bits(2 * block * width, 0));
  auto v = buffer(values);
  auto len = buffer(std::vector<std::int32_t>{1});
  auto cu_q = buffer(std::vector<std::int32_t>{0, 1});
  auto cu_k = buffer(std::vector<std::int32_t>{0, 1});
  auto table = buffer(std::vector<std::int32_t>{1});
  auto kv_out = buffer(initial);
  auto varlen_out = buffer(initial);

  const Tensor cache_k(k.get(), {2, block, 1, width}, half, device);
  const Tensor cache_v(v.get(), {2, block, 1, width}, half, device);
  const Tensor pages(table.get(), {1, 1}, i32, device);
  const Kv::Args kv{Tensor(q.get(), {1, 1, 1, width}, half, device), cache_k, cache_v,
                   Tensor(kv_out.get(), {1, 1, 1, width}, half, device),
                   Tensor(len.get(), {1}, i32, device), pages};
  const Varlen::Args varlen{Tensor(q.get(), {1, 1, width}, half, device), cache_k, cache_v,
      Tensor(cu_q.get(), {2}, i32, device), Tensor(cu_k.get(), {2}, i32, device),
      Tensor(varlen_out.get(), {1, 1, width}, half, device), std::nullopt, pages};
  Kv::Attrs kv_options{};
  kv_options.logical_kv_upper_bound = block;
  kv_options.num_splits = 1;
  const Varlen::Attrs varlen_options{1, block, std::nullopt, false, {-1, -1}};
  Stream stream;
  Context kv_ctx(device), varlen_ctx(device);
  kv_ctx.stream = varlen_ctx.stream = stream.handle;
  auto kv_plan = functional::prepare_attention_with_kv_cache_args(kv_ctx, kv, kv_options);
  auto varlen_plan = functional::prepare_flash_attn_varlen_func_args(varlen_ctx, varlen, varlen_options);
  require(kv_plan.capture_safe() && varlen_plan.capture_safe(), "FlashAttention device graph support changed");
  const auto kv_words = (kv_plan.workspace_size_in_bytes() + sizeof(float) - 1) / sizeof(float);
  const auto varlen_words = (varlen_plan.workspace_size_in_bytes() + sizeof(float) - 1) / sizeof(float);
  Buffer kv_workspace{std::vector<float>(kv_words)};
  Buffer varlen_workspace{std::vector<float>(varlen_words)};
  kv_ctx.workspace = kv_workspace.data.get();
  kv_ctx.workspace_size_in_bytes = kv_workspace.bytes();
  varlen_ctx.workspace = varlen_workspace.data.get();
  varlen_ctx.workspace_size_in_bytes = varlen_workspace.bytes();

  const auto replay = [&](const Graph &graph) {
    for (const std::int32_t live : {1, 2, 1}) {
      const std::int32_t cumulative[]{0, live};
      checked(cudaMemcpy(len.get(), &live, sizeof(live), cudaMemcpyHostToDevice));
      checked(cudaMemcpy(cu_k.get(), cumulative, sizeof(cumulative), cudaMemcpyHostToDevice));
      checked(cudaMemcpy(kv_out.get(), initial.data(), initial.size() * sizeof(initial.front()), cudaMemcpyHostToDevice));
      checked(cudaMemcpy(varlen_out.get(), initial.data(), initial.size() * sizeof(initial.front()), cudaMemcpyHostToDevice));
      checked(cudaGraphLaunch(graph.executable, stream.handle));
      checked(cudaStreamSynchronize(stream.handle));
      Bits observed_kv(initial.size()), observed_varlen(initial.size());
      download(kv_out.get(), observed_kv);
      download(varlen_out.get(), observed_varlen);
      Bits expected(width + 1, fp16(live == 1 ? 2 : 4));
      expected.back() = initial.back();
      require(observed_kv == expected && observed_varlen == expected,
              "FlashAttention paged Graph replay changed live sequence lengths or output guards");
      std::cout << "BITS " << live << ' ' << std::hex << observed_kv.front() << ' '
                << observed_varlen.front() << ' ' << observed_kv.back() << std::dec << '\n';
    }
  };

  Graph modern;
  capture_pair(modern, stream.handle, [&] {
    kv_plan.run(kv_ctx, kv);
    varlen_plan.run(varlen_ctx, varlen);
  });
  replay(modern);

#if INFINIOPS_ENABLE_LM_COMPAT
  const FlashAttnWithKvcacheConfig kv_config{block};
  const auto varlen_config = FlashAttnVarlenFunc::DefaultConfig(nvidia);
  require(FlashAttnWithKvcache::DefaultConfig(nvidia).implementation_index() == Config::kAutomaticImplementation &&
              varlen_config.implementation_index() == Config::kAutomaticImplementation,
          "legacy FlashAttention lost automatic provider selection");
  const std::optional<Tensor> no_tensor;
  const auto kv_arguments = std::make_tuple(kv.q, kv.k_cache, kv.v_cache, no_tensor, no_tensor,
      no_tensor, no_tensor, kv.cache_seqlens, no_tensor, no_tensor, kv.block_table,
      no_tensor, std::optional<double>{}, false, kv_options.window_size, 0.0, true,
      std::int64_t{1}, false, kv.out, no_tensor);
  const auto varlen_arguments = std::make_tuple(varlen.q, varlen.k, varlen.v, varlen.cu_seqlens_q,
      varlen.cu_seqlens_k, no_tensor, varlen.block_table, std::int64_t{1}, std::int64_t{block}, 0.0,
      std::optional<double>{}, false, varlen_options.window_size, 0.0, false, false,
      varlen.out, no_tensor, no_tensor);
  const auto legacy_kv = std::apply([&](const auto &...values) {
    return FlashAttnWithKvcache::Make(kv_config, values...);
  }, kv_arguments);
  const auto legacy_varlen = std::apply([&](const auto &...values) {
    return FlashAttnVarlenFunc::Make(varlen_config, values...);
  }, varlen_arguments);
  require(legacy_kv->capture_safe() && legacy_varlen->capture_safe() &&
              legacy_kv->workspace_size_in_bytes() == kv_plan.workspace_size_in_bytes() &&
              legacy_varlen->workspace_size_in_bytes() == varlen_plan.workspace_size_in_bytes(),
          "legacy FlashAttention workspace or capture policy changed");
  Handle kv_handle, varlen_handle;
  kv_handle.set_stream(stream.handle);
  kv_handle.set_workspace(kv_ctx.workspace);
  kv_handle.set_workspace_size_in_bytes(kv_ctx.workspace_size_in_bytes);
  varlen_handle.set_stream(stream.handle);
  varlen_handle.set_workspace(varlen_ctx.workspace);
  varlen_handle.set_workspace_size_in_bytes(varlen_ctx.workspace_size_in_bytes);
  Graph legacy;
  capture_pair(legacy, stream.handle, [&] {
    std::apply([&](const auto &...values) { (*legacy_kv)(kv_handle, values...); }, kv_arguments);
    std::apply([&](const auto &...values) { (*legacy_varlen)(varlen_handle, values...); }, varlen_arguments);
  });
  replay(legacy);
#endif

  Bits observed_cache(values.size());
  download(v.get(), observed_cache);
  require(observed_cache == values, "FlashAttention changed the KV cache during read-only execution");
}
} // namespace

int main() {
  try {
    checked(cudaSetDevice(0));
    const auto &registry = sdk::global_registry();
#if INFINIOPS_ENABLE_LM_COMPAT
    const auto kv_id = std::string("lm.native.nvidia.flash_attn_with_kvcache.0:") + Kv::hash;
    const auto varlen_id = std::string("lm.native.nvidia.flash_attn_varlen_func.0:") + Varlen::hash;
#else
    const std::string kv_id = "nvidia.flashattention.attention_with_kv_cache";
    const std::string varlen_id = "nvidia.flashattention.flash_attn_varlen_func";
#endif
    require(registry.provider_ids<Kv>(nvidia) == std::vector<std::string>{kv_id} &&
                registry.provider_ids<Varlen>(nvidia) == std::vector<std::string>{varlen_id},
            "unexpected NVIDIA FlashAttention providers");
#include "attention_with_kv_cache.inc"
#include "flash_attn_varlen_func.inc"
    paged_graph();
    std::cout << "NVIDIA_FLASHATTENTION_SHARED_AND_PAGED_GRAPH_PASS\n";
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
