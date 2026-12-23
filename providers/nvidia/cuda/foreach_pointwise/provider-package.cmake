if(NOT InfiniRT_WITH_NVIDIA)
  message(FATAL_ERROR "NVIDIA foreach pointwise requires the NVIDIA InfiniRT SDK")
endif()
find_package(CUDAToolkit 12.8 REQUIRED)
infiniops_add_provider_package(NAME nvidia_cuda_foreach_pointwise ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS
    arithmetic/foreach_add
    arithmetic/foreach_mul_scalar
    arithmetic/foreach_lerp_scalar
    arithmetic/foreach_addcmul_scalar
    arithmetic/foreach_addcdiv_scalar
    arithmetic/foreach_div_scalar
    arithmetic/foreach_add_scalar
    arithmetic/foreach_sqrt
  SOURCES foreach_pointwise.cu LANGUAGES CXX CUDA
  LINK_LIBRARIES CUDA::cudart)
