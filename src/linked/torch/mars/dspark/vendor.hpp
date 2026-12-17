#include "provider.hpp"
using namespace infini::ops::mars::dspark;
// ABI of hctlassEx 0.1.1, HPCC 3.9.0.8, PyTorch 2.10.
// Object owned by the loader. Only native C++ methods run during inference.
class hctlassExInternalHandleWrapper {
 public:
  void hctlass_w8a8_scaled_mm_azp(C, C, T&, C, C, const O&, const O&, const O&,
                                  unsigned long);
  void hctlass_hc_prenorm_gemm(C, C, T&, int, int, int, T&, std::optional<int>&,
                               unsigned long);
  int hctlass_fuse_moe_get_kernel_m_basic(C, C, T&, long, int, int, int, int,
                                          long, std::optional<int>, bool, bool,
                                          bool, bool, bool);
  void hctlass_fuse_moe_gemm_basic(C, C, T&, const O&, const O&, const O&, C, C,
                                   C, C, long, int, int, int, int, long, long,
                                   bool, std::optional<int>, bool, const O&,
                                   bool, bool, bool, bool, bool, bool);
};
