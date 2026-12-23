if(NOT InfiniRT_WITH_NVIDIA)
  message(FATAL_ERROR "NVIDIA FP32 residual RMSNorm requires the NVIDIA InfiniRT SDK")
endif()
infiniops_add_provider_package(NAME nvidia_cuda_rms_norm_residual_fp32 ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS normalization/rms_norm_residual_fp32
  SOURCES rms_norm_residual_fp32.cu LANGUAGES CXX CUDA LINK_LIBRARIES CUDA::cudart CUDA::cuda_driver)
