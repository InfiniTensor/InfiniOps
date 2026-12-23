if(NOT InfiniRT_WITH_NVIDIA)
  message(FATAL_ERROR "Mask predicates requires NVIDIA InfiniRT")
endif()
infiniops_add_provider_package(NAME nvidia_cuda_mask_predicates ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS arithmetic/bool_and arithmetic/less_equal_int64 arithmetic/where_tensor
  PRIVATE_HEADERS ../training_backend.h ../../../common/cuda_style/mask_predicates/kernel.cuh
  SOURCES mask_predicates.cu
  LANGUAGES CXX CUDA LINK_LIBRARIES CUDA::cudart)
