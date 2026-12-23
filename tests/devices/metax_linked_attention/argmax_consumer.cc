#include <infini/ops.h>
#ifdef TEST_TYPED_API
#include <infini/ops/contracts/argmax.h>
#endif

#include <cstdint>
#include <cstdio>
#include <limits>
#include <stdexcept>

extern "C" int run_argmax(int gpu, int mode, int dtype, int rank, bool keepdim,
                          std::int64_t dimension, const std::size_t *shape,
                          const std::ptrdiff_t *strides, int output_rank,
                          const std::size_t *output_shape, void *input_data,
                          void *output_data, void *stream) {
  using namespace infini::ops;
  try {
    const auto device_type = gpu == -1 ? Device::Type::kCpu : Device::Type::kMetax;
    const Device device(device_type, gpu == -1 ? 0 : gpu);
    constexpr DataType types[]{DataType::kFloat32, DataType::kFloat16, DataType::kBFloat16};
    const Tensor input(input_data, Tensor::Shape(shape, shape + rank), types[dtype], device,
                       Tensor::Strides(strides, strides + rank));
    const Tensor output(output_data, Tensor::Shape(output_shape, output_shape + output_rank),
                        DataType::kInt64, device);
    const auto dim = dimension == std::numeric_limits<std::int64_t>::min()
                         ? std::nullopt : std::optional<std::int64_t>{dimension};
    if (mode != 2) {
      auto config = Argmax::DefaultConfig(device.type());
      if (config.implementation_index() != std::numeric_limits<std::size_t>::max())
        throw std::runtime_error("Argmax must retain automatic legacy selection");
      if (mode == 3)
        config.set_implementation_index(8);
      if (!Argmax::CanMake(config, input, dim, keepdim, output) ||
          Argmax::active_implementation_indices(device.type()) != std::vector<std::size_t>{8})
        throw std::runtime_error("ATen Argmax requires the frozen slot 8 route");
      if (mode != 1) {
        Handle handle;
        handle.set_stream(stream);
        Argmax::Call(handle, config, input, dim, keepdim, output);
      } else {
        auto plan = Argmax::Make(config, input, dim, keepdim, output);
        if (plan->capture_safe() || plan->workspace_size_in_bytes() != 0)
          throw std::runtime_error("Unexpected legacy Argmax preparation protocol");
        plan->set_stream(stream);
        (*plan)(input, dim, keepdim, output);
      }
    } else {
#ifdef TEST_TYPED_API
      Context context(device);
      context.stream = stream;
      const contracts::Argmax::Args args{input, output};
      const contracts::Argmax::Attrs attrs{dim, keepdim};
      auto plan = functional::prepare_argmax_args(context, args, attrs);
      const auto provider = gpu == -1 ? "cpu.aten.argmax:" : "metax.aten.argmax:";
      if (plan.capture_safe() || plan.workspace_size_in_bytes() != 0 ||
          plan.provider_id().rfind(provider, 0) != 0)
        throw std::runtime_error("Unexpected typed Argmax preparation protocol");
      plan.run(context, args);
#else
      throw std::runtime_error("Build with TEST_TYPED_API to exercise the typed Argmax");
#endif
    }
    return 0;
  } catch (const std::exception &error) {
    std::fprintf(stderr, "Argmax SDK failed: %s\n", error.what());
    return 1;
  }
}
