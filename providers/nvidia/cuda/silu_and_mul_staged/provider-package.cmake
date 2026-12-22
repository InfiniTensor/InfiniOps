if(NOT InfiniRT_WITH_NVIDIA)
  message(FATAL_ERROR "NVIDIA staged SiLU requires the NVIDIA InfiniRT SDK")
endif()
find_package(CUDAToolkit 12.8 REQUIRED)
infiniops_add_provider_package(NAME nvidia_cuda_silu_and_mul_staged ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS activation/silu_and_mul_staged_v2
  SOURCES silu_and_mul_staged.cu LANGUAGES CXX CUDA
  LINK_LIBRARIES CUDA::cudart CUDA::cuda_driver)
