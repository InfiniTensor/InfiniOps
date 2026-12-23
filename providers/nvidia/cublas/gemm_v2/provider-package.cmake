if(NOT InfiniRT_WITH_NVIDIA)
  message(FATAL_ERROR "NVIDIA GEMM V2 requires the NVIDIA InfiniRT SDK")
endif()
find_package(CUDAToolkit 12.3 REQUIRED)
infiniops_add_provider_package(NAME nvidia_cublas_gemm_v2 ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS linear_algebra/gemm_v2
  SOURCES gemm_v2.cc LANGUAGES CXX CUDA_RUNTIME nvidia
  LINK_LIBRARIES CUDA::cublas CUDA::cuda_driver)
