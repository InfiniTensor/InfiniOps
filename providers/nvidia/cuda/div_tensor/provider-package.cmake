if(NOT InfiniRT_WITH_NVIDIA)
  message(FATAL_ERROR "NVIDIA DivTensor requires the NVIDIA InfiniRT SDK")
endif()
infiniops_add_provider_package(NAME nvidia_cuda_div_tensor ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS arithmetic/div_tensor
  SOURCES div_tensor.cu LANGUAGES CXX CUDA
  LINK_LIBRARIES CUDA::cudart CUDA::cuda_driver)
