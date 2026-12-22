if(NOT InfiniRT_WITH_NVIDIA)
  message(FATAL_ERROR "NVIDIA BatchNormBackward requires the NVIDIA InfiniRT SDK")
endif()
find_package(CUDAToolkit 12.3 REQUIRED)

infiniops_add_provider_package(NAME nvidia_cuda_batch_norm_backward
  ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS normalization/batch_norm_backward
  SOURCES batch_norm_backward.cu LANGUAGES CXX CUDA CUDA_RUNTIME nvidia
  LINK_LIBRARIES CUDA::cudart CUDA::cuda_driver)
