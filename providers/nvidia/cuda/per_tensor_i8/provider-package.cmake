if(NOT InfiniRT_WITH_NVIDIA)
  message(FATAL_ERROR "NVIDIA per-tensor INT8 conversion requires the NVIDIA InfiniRT SDK")
endif()

infiniops_add_provider_package(NAME nvidia_cuda_per_tensor_i8 ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS quantization/per_tensor_quant_i8 quantization/per_tensor_dequant_i8
  SOURCES per_tensor_i8.cu kernel.cu LANGUAGES CXX CUDA
  LINK_LIBRARIES CUDA::cudart)
