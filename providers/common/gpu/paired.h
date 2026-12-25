#pragma once
#include "logical.h"
#include <infini/rt/extensions.h>
namespace {
__global__ void validate_pairs(View rows, View cols, long long m, long long n, int *bad) {
  for (Size i = blockIdx.x * blockDim.x + threadIdx.x; i < rows.count; i += gridDim.x * blockDim.x) {
    const auto r = rows.at<long long>(i), c = cols.at<long long>(i);
    if (r < -m || r >= m || c < -n || c >= n) atomicExch(bad, 1);
  }
}
template<bool Put> __global__ void paired(View mat, View rows, View cols, View values) {
  for (Size i = blockIdx.x * blockDim.x + threadIdx.x; i < rows.count; i += gridDim.x * blockDim.x) {
    auto r = rows.at<long long>(i), c = cols.at<long long>(i);
    const Size idx = Size(r < 0 ? r + mat.sizes[0] : r) * mat.sizes[1] +
                     Size(c < 0 ? c + mat.sizes[1] : c);
    if constexpr (Put) atomicExch(&mat.at(idx), values.at(i));
    else values.at(i) = mat.at(idx);
  }
}
template<class C, bool Put> struct Pairs final : Logical<C> {
  Size workspace_size_in_bytes() const override { return sizeof(int); }
  void execute(const Context &ctx, const typename C::Args &a, const typename C::Attrs &) override {
    if (!a.rows.numel()) return;
    namespace api = infini::rt::runtime;
    auto stream = static_cast<Stream>(ctx.stream);
    const auto order = static_cast<api::Stream>(ctx.stream);
    View mat, values;
    if constexpr (Put) { mat = View(a.out); values = View(a.values); }
    else { mat = View(a.input); values = View(a.out); }
    auto bad = static_cast<int *>(ctx.workspace);
    const unsigned grid = blocks(a.rows.numel());
    if (api::MemsetAsync(bad, 0, sizeof(int), order) != api::kSuccess)
      throw std::runtime_error("failed to clear index status");
    validate_pairs<<<grid, 256, 0, stream>>>(View(a.rows), View(a.columns), mat.sizes[0], mat.sizes[1], bad);
    check_launch();
    int error = 0;
    if (api::MemcpyAsync(&error, bad, sizeof(int), api::kMemcpyDeviceToHost, order) != api::kSuccess ||
        api::StreamSynchronize(order) != api::kSuccess)
      throw std::runtime_error("failed to validate index pairs");
    if (error) throw std::out_of_range("matrix coordinate out of bounds");
    paired<Put><<<grid, 256, 0, stream>>>(mat, View(a.rows), View(a.columns), values);
    check_launch();
  }
};
} // namespace
