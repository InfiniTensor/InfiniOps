#include <infini/ops/build_config.h>
#include <infini/ops/contracts/cast.h>
#include <infini/ops/testing/nvidia_unary_suite.h>
#if INFINIOPS_ENABLE_LM_COMPAT
#include <infini/ops.h>
#endif

#include "../cuda_device_fixture.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <vector>

namespace {
using namespace infini::ops;
using namespace infini::ops::verification::cuda_fixture;
using namespace infini::ops::testing::nvidia_suite;
using Contract = contracts::Cast;

template <class T>
void verify_bits(const void *device, const std::vector<T> &expected) {
  std::vector<T> result(expected.size());
  download(device, result);
  require(std::memcmp(result.data(), expected.data(), expected.size() * sizeof(T)) == 0,
          "NVIDIA Cast differs from independent golden bits");
}

template <class In, class Out>
void verify_pair(const Context &context, const Context &rebound, DataType input_type,
                 DataType output_type, const std::vector<In> &input,
                 const std::vector<Out> &golden) {
  const Out guard = static_cast<Out>(21);
  const std::vector<Out> initial(golden.size() + 2, guard);
  auto expected = initial;
  std::copy(golden.begin(), golden.end(), expected.begin() + 1);
  auto src = buffer(input), src_rebound = buffer(input);
  auto dst = buffer(initial), dst_rebound = buffer(initial);
  const auto input_view = [&](const void *data) {
    return Tensor(const_cast<void *>(data), {input.size()}, input_type, context.device);
  };
  const auto output_view = [&](void *data) {
    return Tensor(static_cast<Out *>(data) + 1, {golden.size()}, output_type, context.device);
  };
  const auto x = input_view(src.get()), moved_x = input_view(src_rebound.get());
  const auto y = output_view(dst.get()), moved_y = output_view(dst_rebound.get());
  const auto stream = static_cast<cudaStream_t>(rebound.stream);
  auto plan = functional::prepare_cast(context, x, y, {});
  require(!plan.capture_safe() && plan.workspace_size_in_bytes() == 0,
          "NVIDIA Cast changed its frozen capture or workspace policy");
  plan.run(rebound, {moved_x, moved_y});
  checked(cudaStreamSynchronize(stream));
  verify_bits(dst_rebound.get(), expected);
  verify_bits(dst.get(), initial);
#if INFINIOPS_ENABLE_LM_COMPAT
  const auto config = Cast::DefaultConfig(context.device.type());
  require(config.implementation_index() == 0 && Cast::CanMake(config, x, y),
          "legacy Cast slot or dtype qualification changed");
  auto prepared = Cast::Make(config, x, y);
  require(!prepared->capture_safe() && prepared->workspace_size_in_bytes() == 0,
          "legacy Cast capture or workspace policy changed");
  Handle handle;
  handle.set_stream(rebound.stream);
  Cast::Call(handle, config, moved_x, y);
  checked(cudaStreamSynchronize(stream));
  verify_bits(dst.get(), expected);
  checked(cudaMemcpy(dst_rebound.get(), initial.data(), initial.size() * sizeof(Out),
                     cudaMemcpyHostToDevice));
  (*prepared)(handle, moved_x, moved_y);
  checked(cudaStreamSynchronize(stream));
  verify_bits(dst_rebound.get(), expected);
#endif
  verify_bits(src.get(), input);
  verify_bits(src_rebound.get(), input);
}

void verify_domain(const Context &context) {
  const std::vector<float> values{1.F, -2.F, 3.F, 4.F};
  Buffer source(values), dest(values);
  const Tensor x(source.data.get(), {2}, DataType::kFloat32, context.device);
  const Tensor partial(static_cast<float *>(source.data.get()) + 1, {2},
                       DataType::kFloat32, context.device);
  const Tensor reshape(dest.data.get(), {1, 2}, DataType::kFloat32, context.device);
  const Tensor strided(dest.data.get(), {2}, DataType::kFloat32, context.device, {2});
  const Tensor ints(dest.data.get(), {2}, DataType::kInt32, context.device);
  for (const auto &out : {partial, reshape, strided, ints}) {
    require(!sdk::global_registry().can_prepare<Contract>(context, {x, out}, {}),
            "NVIDIA Cast accepted an unsupported layout, overlap or dtype");
#if INFINIOPS_ENABLE_LM_COMPAT
    require(!Cast::CanMake(Cast::DefaultConfig(context.device.type()), x, out),
            "legacy NVIDIA Cast accepted an unsupported view");
#endif
  }
  functional::cast(context, x, x, {});
  const Tensor empty(source.data.get(), {0}, DataType::kFloat32, context.device);
  const Tensor empty_out(dest.data.get(), {0}, DataType::kFloat32, context.device);
  functional::cast(context, empty, empty_out, {});
  checked(cudaStreamSynchronize(static_cast<cudaStream_t>(context.stream)));
  verify_bits(source.data.get(), values);
  verify_bits(dest.data.get(), values);
}

void verify_chunk_boundary(const Context &context) {
  constexpr std::size_t chunk = 65535u * 256u;
  std::vector<float> input(chunk + 2, 1.F);
  input[chunk - 1] = -2.F;
  input[chunk] = 1.25F;
  input[chunk + 1] = -0.F;
  auto src = buffer(input);
  std::vector<std::uint16_t> out(input.size(), 0x7dff);
  auto dst = buffer(out);
  const Tensor x(src.get(), {input.size()}, DataType::kFloat32, context.device);
  const Tensor y(dst.get(), {input.size()}, DataType::kFloat16, context.device);
  functional::cast(context, x, y, {});
  checked(cudaStreamSynchronize(static_cast<cudaStream_t>(context.stream)));
  download(dst.get(), out);
  require(std::all_of(out.begin(), out.begin() + chunk - 1,
                      [](std::uint16_t value) { return value == 0x3c00; }) &&
              out[chunk - 1] == 0xc000 && out[chunk] == 0x3d00 && out[chunk + 1] == 0x8000,
          "NVIDIA Cast did not write the complete multi-launch range");
}
} // namespace

int main() {
  try {
    constexpr auto device = Device::Type::kNvidia;
    checked(cudaSetDevice(0));
#if INFINIOPS_ENABLE_LM_COMPAT
    const auto id = std::string("lm.native.nvidia.cast.0:") + Contract::hash;
#else
    const std::string id = "nvidia.cuda.cast";
#endif
    require(sdk::global_registry().provider_ids<Contract>(device) == std::vector<std::string>{id},
            "wrong NVIDIA Cast provider ID");
    Stream first, second;
    Context initial(Device(device, 0)), rebound(Device(device, 0));
    initial.stream = first.handle;
    rebound.stream = second.handle;
    const std::vector<float> f32{1.F, -2.F, 1.25F, 0.F, -0.F};
    const std::vector<std::uint16_t> f16{0x3c00, 0xc000, 0x3d00, 0x0000, 0x8000};
    const std::vector<std::uint16_t> bf16{0x3f80, 0xc000, 0x3fa0, 0x0000, 0x8000};
    constexpr auto fp32 = DataType::kFloat32, fp16 = DataType::kFloat16, bf = DataType::kBFloat16;
    verify_pair(initial, rebound, fp32, fp32, f32, f32);
    verify_pair(initial, rebound, fp32, fp16, f32, f16);
    verify_pair(initial, rebound, fp32, bf, f32, bf16);
    verify_pair(initial, rebound, fp16, fp32, f16, f32);
    verify_pair(initial, rebound, fp16, fp16, f16, f16);
    verify_pair(initial, rebound, fp16, bf, f16, bf16);
    verify_pair(initial, rebound, bf, fp32, bf16, f32);
    verify_pair(initial, rebound, bf, fp16, bf16, f16);
    verify_pair(initial, rebound, bf, bf, bf16, bf16);
    const std::vector<float> ties{1.00048828125F, 1.00146484375F, 1.00390625F, 1.01171875F};
    verify_pair(initial, rebound, fp32, fp16, ties,
                std::vector<std::uint16_t>{0x3c00, 0x3c02, 0x3c04, 0x3c0c});
    verify_pair(initial, rebound, fp32, bf, ties,
                std::vector<std::uint16_t>{0x3f80, 0x3f80, 0x3f80, 0x3f82});
    verify_domain(initial);
    verify_chunk_boundary(initial);
    std::cout << "NVIDIA_CAST_CONFORMANCE_PASS\n";
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
