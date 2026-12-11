list(APPEND _profile_platform_packages
  cpu/native/avg_pool2d cpu/native/max_pool2d cpu/native/batch_norm_inference
  cpu/native/add_v2 cpu/native/mul cpu/native/relu
  cpu/native/rms_norm cpu/native/silu)
include("${PROJECT_SOURCE_DIR}/legacy/infini_tensor/CpuAten.cmake")
