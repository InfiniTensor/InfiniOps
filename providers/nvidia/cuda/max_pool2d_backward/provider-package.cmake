if(NOT InfiniRT_WITH_NVIDIA)
  message(FATAL_ERROR "NVIDIA MaxPool2dBackward requires the NVIDIA InfiniRT SDK")
endif()
find_package(CUDAToolkit 12.3 REQUIRED)
infiniops_add_provider_package(NAME nvidia_cuda_max_pool2d_backward ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS spatial/max_pool2d_backward SOURCES max_pool2d_backward.cu
  LANGUAGES CXX CUDA LINK_LIBRARIES CUDA::cudart CUDA::cuda_driver)
