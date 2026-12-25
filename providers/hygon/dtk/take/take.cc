#include <infini/ops/contracts/take.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace infini::ops;
using Contract = contracts::Take;
constexpr auto kDevice = Device::Type::kHygon;

bool valid_span(const void *pointer, std::size_t bytes, std::size_t alignment) {
  const auto address = reinterpret_cast<std::uintptr_t>(pointer);
  return bytes == 0 || (pointer && address % alignment == 0 &&
                       bytes <= std::numeric_limits<std::uintptr_t>::max() - address);
}

bool overlaps(const void *a, std::size_t a_bytes, const void *b, std::size_t b_bytes) {
  const auto a_start = reinterpret_cast<std::uintptr_t>(a);
  const auto b_start = reinterpret_cast<std::uintptr_t>(b);
  return a_bytes && b_bytes && a_start < b_start + b_bytes && b_start < a_start + a_bytes;
}

bool supported_dtype(DataType dtype) {
  switch (dtype) {
    case DataType::kInt8:
    case DataType::kUInt8:
    case DataType::kInt16:
    case DataType::kUInt16:
    case DataType::kFloat16:
    case DataType::kBFloat16:
    case DataType::kInt32:
    case DataType::kUInt32:
    case DataType::kFloat32:
    case DataType::kInt64:
    case DataType::kUInt64:
    case DataType::kFloat64:
      return true;
    default:
      return false;
  }
}

bool supported(const Context &context, const Contract::Args &args) {
  const auto &input = args.input;
  const auto &index = args.index;
  const auto &output = args.out;
  if (context.device.type() != kDevice || !context.stream ||
      input.device() != context.device || index.device() != context.device ||
      output.device() != context.device || input.ndim() != 1 || index.ndim() != 1 ||
      output.shape() != index.shape() || !input.IsContiguous() ||
      !index.IsContiguous() || !output.IsContiguous() ||
      index.dtype() != DataType::kInt64 || output.dtype() != input.dtype() ||
      !supported_dtype(input.dtype())) {
    return false;
  }
  const auto count = input.numel();
  const auto indices = index.numel();
  const auto width = input.element_size();
  return (!indices || count) &&
         count <= static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max()) &&
         count <= std::numeric_limits<std::size_t>::max() / width &&
         indices <= std::numeric_limits<std::size_t>::max() / sizeof(std::int64_t);
}

void check(cudaError_t status, const char *operation) {
  if (status != cudaSuccess)
    throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status));
}

void check_submission(cudaError_t status, cudaStream_t stream, const char *operation) {
  if (status == cudaSuccess)
    return;
  const auto drain = cudaStreamSynchronize(stream);
  if (drain != cudaSuccess)
    throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(status) +
                             "; stream completion failed: " + cudaGetErrorString(drain));
  check(status, operation);
}

template <typename T>
__global__ void gather(const T *source, const std::int64_t *indices, T *output,
                       std::size_t count, std::int64_t input_count) {
  const auto step = static_cast<std::size_t>(gridDim.x) * blockDim.x;
  for (auto i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < count; i += step) {
    const auto index = indices[i];
    output[i] = source[index < 0 ? index + input_count : index];
  }
}

template <typename T>
void launch(const void *input, const std::int64_t *indices, void *output,
            std::size_t count, std::int64_t input_count, cudaStream_t stream) {
  constexpr unsigned threads = 256;
  const auto blocks = static_cast<unsigned>(
      std::min<std::size_t>((count - 1) / threads + 1, 65535));
  gather<<<blocks, threads, 0, stream>>>(static_cast<const T *>(input), indices,
                                         static_cast<T *>(output), count, input_count);
}

class TakePlan final : public sdk::Implementation<Contract> {
 public:
  explicit TakePlan(const Contract::Args &args)
      : workspace_bytes_(args.index.numel() * sizeof(std::int64_t)) {}

  std::size_t workspace_size_in_bytes() const override { return workspace_bytes_; }
  bool capture_safe() const override { return false; }

  void execute(const Context &context, const Contract::Args &args,
               const Contract::Attrs &) override {
    if (!supported(context, args) || args.index.numel() * sizeof(std::int64_t) != workspace_bytes_)
      throw std::invalid_argument("Hygon Take requires the prepared device and contiguous 1D metadata");
    if (!workspace_bytes_)
      return;

    const auto width = args.input.element_size();
    const auto input_bytes = args.input.numel() * width;
    const auto output_bytes = args.out.numel() * width;
    const auto *input = args.input.data();
    const auto *index = args.index.data();
    auto *output = const_cast<void *>(args.out.data());
    auto *workspace = context.workspace;
    if (context.workspace_size_in_bytes < workspace_bytes_ ||
        !valid_span(input, input_bytes, width) ||
        !valid_span(index, workspace_bytes_, alignof(std::int64_t)) ||
        !valid_span(output, output_bytes, width) ||
        !valid_span(workspace, workspace_bytes_, alignof(std::int64_t)) ||
        overlaps(input, input_bytes, output, output_bytes) ||
        overlaps(index, workspace_bytes_, output, output_bytes) ||
        overlaps(workspace, workspace_bytes_, input, input_bytes) ||
        overlaps(workspace, workspace_bytes_, index, workspace_bytes_) ||
        overlaps(workspace, workspace_bytes_, output, output_bytes)) {
      throw std::invalid_argument("Hygon Take requires aligned, disjoint output and workspace storage");
    }
    int current_device = -1;
    check(cudaGetDevice(&current_device), "query Hygon Take device");
    if (current_device != context.device.index())
      throw std::invalid_argument("Hygon Take requires the current context device");

    const auto stream = static_cast<cudaStream_t>(context.stream);
    // Validate the same snapshot used by the gather. Fence the device copy
    // first so no asynchronous submission can outlive the host buffer.
    check_submission(cudaMemcpyAsync(workspace, index, workspace_bytes_, cudaMemcpyDeviceToDevice, stream),
                     stream, "snapshot Hygon Take indices");
    check(cudaStreamSynchronize(stream), "synchronize Hygon Take index snapshot");
    std::vector<std::int64_t> indices(args.index.numel());
    check(cudaMemcpy(indices.data(), workspace, workspace_bytes_, cudaMemcpyDeviceToHost),
          "read Hygon Take index snapshot");
    const auto input_count = static_cast<std::int64_t>(args.input.numel());
    for (const auto value : indices) {
      if (value < -input_count || value >= input_count)
        throw std::out_of_range("Hygon Take index out of range");
    }

    const auto count = args.index.numel();
    const auto *device_indices = static_cast<const std::int64_t *>(workspace);
    switch (width) {
      case 1: launch<std::uint8_t>(input, device_indices, output, count, input_count, stream); break;
      case 2: launch<std::uint16_t>(input, device_indices, output, count, input_count, stream); break;
      case 4: launch<std::uint32_t>(input, device_indices, output, count, input_count, stream); break;
      case 8: launch<std::uint64_t>(input, device_indices, output, count, input_count, stream); break;
      default: throw std::invalid_argument("Hygon Take unsupported element width");
    }
    check_submission(cudaGetLastError(), stream, "submit Hygon Take");
  }

 private:
  std::size_t workspace_bytes_;
};

struct hygon_dtk_take final {
  static void publish(sdk::Registry &registry);
};

void hygon_dtk_take::publish(sdk::Registry &registry) {
  const auto id = std::string("pilot.hygon.take.0:") + Contract::hash;
  registry.add<Contract>({
      id, Contract::hash,
      [](const Context &context, const Contract::Args &args, const Contract::Attrs &) {
        return supported(context, args)
                   ? Support::Yes()
                   : Support::No("Hygon Take requires supported contiguous 1D data and INT64 indices");
      },
      [](const Context &context, const Contract::Args &args, const Contract::Attrs &) {
        if (!supported(context, args))
          throw std::invalid_argument("unsupported Hygon Take metadata");
        return std::make_unique<TakePlan>(args);
      },
      kDevice});
  registry.set_default<Contract>(kDevice, id);
}
}  // namespace

INFINIOPS_IMPLEMENTATION(GROUP, hygon_dtk_take)
