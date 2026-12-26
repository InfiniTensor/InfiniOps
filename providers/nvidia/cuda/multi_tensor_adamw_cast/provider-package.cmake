if(NOT InfiniRT_WITH_NVIDIA)
  message(FATAL_ERROR "NVIDIA multi-tensor AdamW requires the NVIDIA InfiniRT SDK")
endif()
find_package(CUDAToolkit 12.8 REQUIRED)
infiniops_add_provider_package(NAME nvidia_cuda_multi_tensor_adamw_cast ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS optimizer/multi_tensor_adamw_cast
  SOURCES multi_tensor_adamw_cast.cu LANGUAGES CXX CUDA
  LINK_LIBRARIES CUDA::cudart CUDA::cuda_driver)
