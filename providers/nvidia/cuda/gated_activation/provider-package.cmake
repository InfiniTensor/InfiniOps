if(NOT InfiniRT_WITH_NVIDIA)
  message(FATAL_ERROR "Gated activation requires an NVIDIA InfiniRT SDK")
endif()
find_package(CUDAToolkit 12.8 REQUIRED)
infiniops_add_provider_package(NAME nvidia_cuda_gated_activation ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS activation/gated_activation activation/gated_activation_backward
  PRIVATE_HEADERS ../common/active_stream.h
  SOURCES gated_activation.cu LANGUAGES CXX CUDA
  LINK_LIBRARIES CUDA::cudart CUDA::cuda_driver)
