if(NOT InfiniRT_WITH_NVIDIA)
  message(FATAL_ERROR "NVIDIA optimizer pointwise requires the NVIDIA InfiniRT SDK")
endif()
infiniops_add_provider_package(NAME nvidia_cuda_optimizer_pointwise ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS arithmetic/sqrt arithmetic/lerp_scalar arithmetic/addcmul_scalar arithmetic/addcdiv_scalar
  SOURCES optimizer_pointwise.cu LANGUAGES CXX CUDA LINK_LIBRARIES CUDA::cudart)
