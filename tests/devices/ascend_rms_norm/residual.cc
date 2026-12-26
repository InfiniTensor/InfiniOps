// Test bridge only. Storage, streams and workspace are owned by torch_npu.
#include <infini/ops/contracts/residual_rms_norm.h>
#include <infini/ops/contracts/residual_rms_norm_backward.h>

#include <limits>
#include <stdexcept>

namespace {
using namespace infini::ops;
using namespace infini::ops::functional;
using F = contracts::ResidualRmsNorm;
using B = contracts::ResidualRmsNormBackward;
const Policy fp{"ascend_vector.ascend.normalization.residual_rms_norm.rows"};
const Policy bp{"ascend_vector.ascend.normalization.residual_rms_norm_backward.rows"};

struct Plans {
  ResidualRmsNormPlan forward;
  ResidualRmsNormBackwardPlan backward;
};

void check(bool ok) {
  if (!ok) throw std::runtime_error("unexpected residual RMSNorm support or selection");
}

void validate(const Context &c, const F::Args &f, const B::Args &b, float eps, int mode) {
  for (float invalid : {0.f, -1.f, std::numeric_limits<float>::infinity(),
                        std::numeric_limits<float>::quiet_NaN()}) {
    check(!can_prepare_residual_rms_norm(c, f, {invalid, mode}, fp));
    check(!can_prepare_residual_rms_norm_backward(c, b, {invalid, mode}, bp));
  }
  check(!can_prepare_residual_rms_norm(c, f, {eps, 2}, fp));
  check(!can_prepare_residual_rms_norm_backward(c, b, {eps, -1}, bp));
  Tensor::Shape shape{f.x.size(0), f.x.size(1)};
  Tensor wide(nullptr, shape, DataType::kFloat32, c.device);
  check(!can_prepare_residual_rms_norm(c, {f.x, wide, f.w, f.sum, f.y, f.r}, {eps, mode}, fp));
  Tensor strided(nullptr, shape, f.x.dtype(), c.device, {std::ptrdiff_t(f.x.size(1) + 1), 1});
  if (f.x.size(0) > 1)
    check(!can_prepare_residual_rms_norm(c, {strided, f.skip, f.w, f.sum, f.y, f.r}, {eps, mode}, fp));
  check(!can_prepare_residual_rms_norm_backward(c,
      {b.dy, b.dsum, b.sum, b.w, b.r, b.dx, b.dx, b.dw}, {eps, mode}, bp));
  check(!can_prepare_residual_rms_norm_backward(c,
      {b.dy, b.dsum, wide, b.w, b.r, b.dx, b.dskip, b.dw}, {eps, mode}, bp));
  Context empty(c.device);
  check(!can_prepare_residual_rms_norm(empty, f, {eps, mode}, fp));
  check(!can_prepare_residual_rms_norm_backward(empty, b, {eps, mode}, bp));
  if (can_prepare_residual_rms_norm(c, f, {eps, mode}))
    check(prepare_residual_rms_norm_args(c, f, {eps, mode}).provider_id() != fp.provider_id);
  if (can_prepare_residual_rms_norm_backward(c, b, {eps, mode}))
    check(prepare_residual_rms_norm_backward_args(c, b, {eps, mode}).provider_id() != bp.provider_id);
}
} // namespace

extern "C" const char *residual_check(void **handle, void **p, int device, void *stream,
                                      size_t rows, size_t cols, float eps, int mode,
                                      void *workspace, size_t *bytes, int phase) {
  try {
    infini::rt::set_runtime_device_type(Device::Type::kAscend);
    Context c(Device(Device::Type::kAscend, device));
    c.stream = stream;
    c.workspace = workspace;
    c.workspace_size_in_bytes = *bytes;
    constexpr auto bf = DataType::kBFloat16;
    auto matrix = [&](int i) { return Tensor(p[i], {rows, cols}, bf, c.device); };
    auto weight = [&](int i) { return Tensor(p[i], {cols}, bf, c.device); };
    F::Args f{matrix(0), matrix(1), weight(2), matrix(3), matrix(4),
              Tensor(p[5], {rows}, DataType::kFloat32, c.device)};
    B::Args b{matrix(6), std::nullopt, f.sum, f.w, f.r, matrix(8), matrix(9), std::nullopt};
    if (p[7]) b.dsum.emplace(matrix(7));
    if (p[10]) b.dw.emplace(weight(10));
    if (!*handle) {
      validate(c, f, b, eps, mode);
      auto fw = prepare_residual_rms_norm_args(c, f, {eps, mode}, fp);
      auto bw = prepare_residual_rms_norm_backward_args(c, b, {eps, mode}, bp);
      check(fw.provider_id() == fp.provider_id && bw.provider_id() == bp.provider_id);
      check(!fw.workspace_size_in_bytes());
      *bytes = bw.workspace_size_in_bytes();
      *handle = new Plans{std::move(fw), std::move(bw)};
    } else {
      auto &plans = *static_cast<Plans *>(*handle);
      if (phase & 1) plans.forward.run(c, f, {eps, mode});
      if (phase & 2) plans.backward.run(c, b, {eps, mode});
    }
    return nullptr;
  } catch (const std::exception &e) {
    static thread_local std::string error;
    error = e.what();
    return error.c_str();
  }
}

extern "C" void residual_release(void *handle) { delete static_cast<Plans *>(handle); }
