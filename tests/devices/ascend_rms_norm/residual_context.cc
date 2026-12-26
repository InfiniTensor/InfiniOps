#include "../ascend_common/device_fixture.h"
#include <acl/acl.h>
#include <infini/ops/contracts/residual_rms_norm.h>
#include <infini/ops/contracts/residual_rms_norm_backward.h>

#include <iostream>

namespace {
using namespace infini::ops;
using namespace infini::ops::functional;
using namespace infini::ops::testing::ascend_fixture;

template <typename Prepare> bool prepares(Prepare prepare) {
  try {
    prepare();
    return true;
  } catch (const std::invalid_argument &) {
    return false;
  }
}

// Metadata only. Never submit a kernel to a foreign stream.
bool probe(Device device, aclrtStream stream, const char *label, bool expected,
           size_t rows = 3, size_t width = 128) {
  Context c(device);
  c.stream = stream;
  Tensor x(nullptr, {rows, width}, DataType::kBFloat16, device);
  Tensor w(nullptr, {width}, DataType::kBFloat16, device);
  Tensor r(nullptr, {rows}, DataType::kFloat32, device);
  contracts::ResidualRmsNorm::Args f{x, x, w, x, x, r};
  contracts::ResidualRmsNormBackward::Args b{x, x, x, w, r, x, x, w};
  const Policy fp{"ascend_vector.ascend.normalization.residual_rms_norm.rows"};
  const Policy bp{"ascend_vector.ascend.normalization.residual_rms_norm_backward.rows"};
  const bool fc = !!can_prepare_residual_rms_norm(c, f, {}, fp);
  const bool bc = !!can_prepare_residual_rms_norm_backward(c, b, {}, bp);
  const bool fa = prepares([&] { prepare_residual_rms_norm_args(c, f, {}, fp); });
  const bool ba = prepares([&] { prepare_residual_rms_norm_backward_args(c, b, {}, bp); });
  std::cout << label << " can_prepare(F,B)=" << fc << ',' << bc
            << " prepare(F,B)=" << fa << ',' << ba << " expected=" << expected << std::endl;
  return fc == expected && bc == expected && fa == expected && ba == expected;
}
} // namespace

int main(int argc, char **argv) try {
  const int ordinal = argc == 2 ? std::stoi(argv[1]) : 0;
  const Device device = select_device(ordinal);
  Stream a;
  aclrtContext primary = nullptr, other = nullptr;
  require(aclrtGetCurrentContext(&primary) == ACL_SUCCESS && primary, "primary context");
  aclrtStream b = nullptr;
  require(aclrtCreateContext(&other, ordinal) == ACL_SUCCESS && other != primary, "second context");
  require(aclrtCreateStream(&b) == ACL_SUCCESS, "second stream");
  bool ok = probe(device, b, "B/B", true);
  ok &= probe(device, a.value, "B/A", false);
  require(aclrtSetCurrentContext(primary) == ACL_SUCCESS, "select primary context");
  ok &= probe(device, b, "A/B", false);
  ok &= probe(device, a.value, "A/A", true);
  require(aclrtSetCurrentContext(other) == ACL_SUCCESS, "select second context");
  require(aclrtDestroyStream(b) == ACL_SUCCESS, "destroy second stream");
  require(aclrtDestroyContext(other) == ACL_SUCCESS, "destroy second context");
  require(aclrtSetCurrentContext(primary) == ACL_SUCCESS, "restore primary context");
  void *node = nullptr;
  require(aclrtMalloc(&node, 64, ACL_MEM_MALLOC_NORMAL_ONLY) == ACL_SUCCESS, "allocate graph node");
  require(aclmdlRICaptureBegin(a.value, static_cast<aclmdlRICaptureMode>(0)) == ACL_SUCCESS,
          "begin capture");
  require(aclrtMemsetAsync(node, 64, 0, 64, a.value) == ACL_SUCCESS, "capture graph node");
  ok &= probe(device, a.value, "A/capture", false);
  aclmdlRI graph = nullptr;
  require(aclmdlRICaptureEnd(a.value, &graph) == ACL_SUCCESS, "end capture");
  require(aclmdlRIDestroy(graph) == ACL_SUCCESS, "destroy graph");
  require(aclrtFree(node) == ACL_SUCCESS, "free graph node");
  ok &= probe(device, a.value, "A/restored", true);
  ok &= probe(device, a.value, "zero rows", false, 0, 128);
  ok &= probe(device, a.value, "zero width", false, 3, 0);
  ok &= probe(device, a.value, "partial tile", false, 3, 129);
  ok &= probe(device, a.value, "excess rows", false, 1025, 128);
  ok &= probe(device, a.value, "excess width", false, 3, 5248);
  ok &= probe(device, a.value, "largest", true, 1024, 5120);
  require(ok, "residual RMSNorm eligibility checks failed");
} catch (const std::exception &error) {
  std::cerr << error.what() << std::endl;
  return 1;
}
