list(APPEND _profile_platform_packages
  cpu/native/ops/spatial/avg_pool2d/impl_0001.cc cpu/native/ops/spatial/max_pool2d/impl_0001.cc cpu/native/ops/normalization/batch_norm_inference/impl_0001.cc
  cpu/native/add cpu/native/mul cpu/native/relu
  cpu/native/rms_norm cpu/native/silu)
include("${PROJECT_SOURCE_DIR}/legacy/infini_tensor/CpuAten.cmake")
