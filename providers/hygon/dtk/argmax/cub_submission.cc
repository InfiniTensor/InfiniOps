#include "cub_submission.h"

#include "dispatcher.h"
#include "native/cuda/hygon/caster.cuh"
#include "native/cuda/hygon/runtime_.h"
#include "native/cuda/ops/argmax/kernel.cuh"

namespace infini::ops::hygon {
namespace {
constexpr auto device = Device::Type::kHygon;
using Backend = Runtime<device>;
using CubStorageTypes = ConcatType<FloatTypes, ReducedFloatTypes>;
} // namespace

std::size_t cub_argmax_workspace_bytes(DataType dtype, std::size_t elements) {
  std::size_t bytes = 0;
  DispatchFunc<device, CubStorageTypes>(
      dtype, [&](auto tag) {
        using Storage = typename decltype(tag)::type;
        bytes = cuda_argmax_detail::WorkspaceSize<Storage>(elements);
      },
      "CudaArgmax::DispatchWorkspaceSize");
  return bytes;
}

void submit_cub_argmax(void *stream, DataType dtype, const void *input,
                       std::size_t elements, std::int64_t *out, void *workspace,
                       std::size_t workspace_bytes) {
  DispatchFunc<device, CubStorageTypes>(
      dtype, [&](auto tag) {
        using Storage = typename decltype(tag)::type;
        cuda_argmax_detail::Launch(workspace, workspace_bytes,
                                   static_cast<const Storage *>(input), elements, out,
                                   static_cast<Backend::Stream>(stream));
      },
      "CudaArgmax::operator()");
}

} // namespace infini::ops::hygon
