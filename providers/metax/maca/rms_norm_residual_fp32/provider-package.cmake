if(NOT InfiniRT_WITH_METAX OR NOT TARGET InfiniRT::BackendRuntime OR NOT CMAKE_CXX_COMPILER MATCHES "mxcc")
  message(FATAL_ERROR "MetaX FP32 residual RMSNorm requires the MACA InfiniRT SDK and mxcc")
endif()
infiniops_add_provider_package(NAME metax_maca_rms_norm_residual_fp32 ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS normalization/rms_norm_residual_fp32
  SOURCES rms_norm_residual_fp32.cc PRIVATE_HEADERS ../stream_context.h LANGUAGES CXX CUDA_RUNTIME maca
  LINK_LIBRARIES InfiniRT::BackendRuntime)
target_compile_options(infiniops_package_metax_maca_rms_norm_residual_fp32 PRIVATE
  -x maca -std=c++17 -ffp-contract=off)
