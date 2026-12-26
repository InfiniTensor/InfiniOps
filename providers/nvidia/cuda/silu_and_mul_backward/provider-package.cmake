if(NOT InfiniRT_WITH_NVIDIA)
  message(FATAL_ERROR "Packed SiLU backward requires the NVIDIA InfiniRT SDK")
endif()
find_package(CUDAToolkit 12.8 REQUIRED)
infiniops_add_provider_package(NAME nvidia_cuda_silu_and_mul_backward
  ROOT "${CMAKE_CURRENT_LIST_DIR}" REQUIRES_CONTRACTS activation/silu_and_mul_backward
  SOURCES silu_and_mul_backward.cu LANGUAGES CXX CUDA
  PRIVATE_HEADERS ../common/active_stream.h
  LINK_LIBRARIES CUDA::cudart CUDA::cuda_driver)
