if(NOT InfiniRT_WITH_NVIDIA)
  message(FATAL_ERROR "NVIDIA INT8 GEMM requires the NVIDIA InfiniRT SDK")
endif()

find_package(CUDAToolkit 12.3 REQUIRED)
infiniops_add_provider_package(NAME nvidia_cublas_i8_gemm ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS quantization/i8_gemm
  SOURCES i8_gemm.cc epilogue.cu LANGUAGES CXX CUDA
  LINK_LIBRARIES CUDA::cudart CUDA::cublas CUDA::cuda_driver)
