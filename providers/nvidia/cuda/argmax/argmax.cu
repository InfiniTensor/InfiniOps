#include <infini/ops/contracts/argmax.h>

#include "submission.h"
#include "native/cuda/nvidia/ops/argmax/kernel.cuh"

#include <algorithm>
#include <climits>
#include <limits>
#include <stdexcept>

namespace infini::ops::nvidia {
namespace {
using namespace nvidia_argmax_detail;
constexpr auto device = Device::Type::kNvidia;
constexpr auto largest_extent = static_cast<std::size_t>(INT_MAX);
constexpr auto size_max = std::numeric_limits<std::size_t>::max();
constexpr auto address_max = std::numeric_limits<std::uintptr_t>::max();

int chunk_count(std::size_t width) {
  return static_cast<int>((width - 1) / kChunkWidth + 1);
}

std::size_t row_count(const Tensor &input) {
  return input.ndim() == 2 ? input.size(0) : 1;
}

void check_launch() {
  const auto status = cudaPeekAtLastError();
  if (status != cudaSuccess)
    throw std::runtime_error(cudaGetErrorString(status));
}

template <class T>
void launch(const T *input, std::int64_t *out, unsigned rows, int width, int chunks,
            cudaStream_t stream, Candidate *partials) {
  if (chunks == 1) {
    RowsKernel<T><<<rows, kThreads, 0, stream>>>(input, out, width);
  } else {
    const auto tasks = static_cast<std::size_t>(rows) * chunks;
    const auto partial_grid = static_cast<unsigned>(std::min<std::size_t>(tasks, 65535));
    PartialsKernel<T><<<partial_grid, kThreads, 0, stream>>>(
        input, partials, static_cast<int>(rows), width, chunks);
    check_launch();
    FinishKernel<<<std::min<unsigned>(rows, 65535), kThreads, 0, stream>>>(
        partials, out, static_cast<int>(rows), chunks);
  }
  check_launch();
}
} // namespace

bool ArgmaxSubmission::supports(const Tensor &input, std::optional<std::int64_t> dim,
                                bool keepdim, const Tensor &out) {
  if (input.device().type() != device || input.device() != out.device() ||
      (input.ndim() != 1 && input.ndim() != 2) || keepdim ||
      (input.ndim() == 1 ? dim.has_value() : dim != 1) ||
      !input.IsContiguous() || !out.IsContiguous() ||
      (input.dtype() != DataType::kFloat16 && input.dtype() != DataType::kBFloat16 &&
       input.dtype() != DataType::kFloat32) || out.dtype() != DataType::kInt64)
    return false;
  const auto rows = row_count(input);
  const auto width = input.size(-1);
  if (!rows || !width || rows > largest_extent || width > largest_extent ||
      (input.ndim() == 1 ? out.ndim() != 0 : out.ndim() != 1 || out.size(0) != rows))
    return false;
  return rows <= size_max / width && rows * width <= size_max / input.element_size() &&
         rows <= size_max / sizeof(std::int64_t) &&
         (width <= kChunkWidth || rows <= size_max / chunk_count(width) / sizeof(Candidate));
}

ArgmaxSubmission::ArgmaxSubmission(const Tensor &input, std::optional<std::int64_t> dim,
                                   bool keepdim, const Tensor &out) {
  if (!supports(input, dim, keepdim, out))
    throw std::invalid_argument("unsupported NVIDIA Argmax metadata, storage or current device");
  rows_ = static_cast<unsigned>(row_count(input));
  width_ = static_cast<int>(input.size(-1));
  chunks_ = chunk_count(width_);
  workspace_bytes_ = chunks_ > 1 ? static_cast<std::size_t>(rows_) * chunks_ * sizeof(Candidate) : 0;
}

void ArgmaxSubmission::validate_storage(const Tensor &input, const Tensor &out) const {
  const auto in_start = reinterpret_cast<std::uintptr_t>(input.data());
  const auto out_start = reinterpret_cast<std::uintptr_t>(out.data());
  const auto in_bytes = input.numel() * input.element_size();
  const auto out_bytes = out.numel() * out.element_size();
  int current = -1;
  if (!in_start || !out_start || in_start % input.element_size() ||
      out_start % alignof(std::int64_t) || in_bytes > address_max - in_start ||
      out_bytes > address_max - out_start ||
      (in_start < out_start + out_bytes && out_start < in_start + in_bytes) ||
      cudaGetDevice(&current) != cudaSuccess || current != input.device().index())
    throw std::invalid_argument("unsupported NVIDIA Argmax metadata, storage or current device");
}

void ArgmaxSubmission::run(void *stream, void *workspace, std::size_t workspace_size,
                           const Tensor &input, const Tensor &out) const {
  validate_storage(input, out);
  if (workspace_bytes_) {
    const auto begin = reinterpret_cast<std::uintptr_t>(workspace);
    if (!begin || workspace_size < workspace_bytes_ || begin % alignof(Candidate))
      throw std::invalid_argument("NVIDIA Argmax workspace is missing or too small");
    if (workspace_bytes_ > address_max - begin)
      throw std::invalid_argument("NVIDIA Argmax workspace span overflows");
    const auto overlaps = [begin, end = begin + workspace_bytes_](const Tensor &tensor) {
      const auto start = reinterpret_cast<std::uintptr_t>(tensor.data());
      return begin < start + tensor.numel() * tensor.element_size() && start < end;
    };
    if (overlaps(input) || overlaps(out))
      throw std::invalid_argument("NVIDIA Argmax workspace overlaps a tensor");
  }
  auto *indices = static_cast<std::int64_t *>(const_cast<void *>(out.data()));
  auto *partials = static_cast<Candidate *>(workspace);
  const auto queue = static_cast<cudaStream_t>(stream);
  switch (input.dtype()) {
    case DataType::kFloat16:
      return launch(static_cast<const half *>(input.data()), indices, rows_, width_, chunks_, queue, partials);
    case DataType::kBFloat16:
      return launch(static_cast<const __nv_bfloat16 *>(input.data()), indices, rows_, width_, chunks_, queue, partials);
    case DataType::kFloat32:
      return launch(static_cast<const float *>(input.data()), indices, rows_, width_, chunks_, queue, partials);
    default:
      throw std::invalid_argument("NVIDIA Argmax unsupported dtype");
  }
}
} // namespace infini::ops::nvidia

namespace {
using namespace infini::ops;
using Contract = contracts::Argmax;
constexpr auto device = Device::Type::kNvidia;

class ArgmaxPlan final : public sdk::Implementation<Contract> {
public:
  ArgmaxPlan(const Contract::Args &args, const Contract::Attrs &attrs)
      : submission_(args.input, attrs.dim, attrs.keepdim, args.out) {}
  bool capture_safe() const override { return true; }
  std::size_t workspace_size_in_bytes() const override { return submission_.workspace_size_in_bytes(); }
  void execute(const Context &context, const Contract::Args &args,
               const Contract::Attrs &) override {
    submission_.run(context.stream, context.workspace, context.workspace_size_in_bytes,
                    args.input, args.out);
  }

private:
  nvidia::ArgmaxSubmission submission_;
};

struct nvidia_cuda_argmax final {
  static void publish(sdk::Registry &registry);
};

void nvidia_cuda_argmax::publish(sdk::Registry &registry) {
#ifdef INFINIOPS_NVIDIA_ARGMAX_FROZEN_PROFILE
  const auto id = std::string("lm.native.nvidia.argmax.0:") + Contract::hash;
#else
  const std::string id = "nvidia.cuda.argmax";
#endif
  registry.add<Contract>({
      id, Contract::hash,
      [](const Context &context, const Contract::Args &args, const Contract::Attrs &attrs) {
        if (context.device.type() != device ||
            !nvidia::ArgmaxSubmission::supports(args.input, attrs.dim, attrs.keepdim, args.out))
          return Support::No("NVIDIA Argmax requires a supported contiguous reduction");
        return Support::Yes();
      },
      [](const Context &, const Contract::Args &args, const Contract::Attrs &attrs) {
        return std::make_unique<ArgmaxPlan>(args, attrs);
      },
      device});
#ifdef INFINIOPS_NVIDIA_ARGMAX_FROZEN_PROFILE
  registry.set_default<Contract>(device, id);
#endif
}
} // namespace

INFINIOPS_IMPLEMENTATION(GROUP, nvidia_cuda_argmax)
