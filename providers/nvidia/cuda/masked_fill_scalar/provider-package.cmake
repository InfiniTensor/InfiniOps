if(NOT InfiniRT_WITH_NVIDIA)
  message(FATAL_ERROR "NVIDIA MaskedFillScalar requires the NVIDIA InfiniRT SDK")
endif()
infiniops_add_provider_package(NAME nvidia_cuda_masked_fill_scalar ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS movement/masked_fill_scalar
  SOURCES masked_fill_scalar.cu LANGUAGES CXX CUDA
  LINK_LIBRARIES CUDA::cudart CUDA::cuda_driver)
