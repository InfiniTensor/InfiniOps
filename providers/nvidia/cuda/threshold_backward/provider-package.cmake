if(NOT InfiniRT_WITH_NVIDIA)
  message(FATAL_ERROR "NVIDIA threshold backward requires the NVIDIA InfiniRT SDK")
endif()
infiniops_add_provider_package(NAME nvidia_cuda_threshold_backward ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS activation/threshold_backward SOURCES threshold_backward.cu
  LANGUAGES CXX CUDA LINK_LIBRARIES CUDA::cudart)
