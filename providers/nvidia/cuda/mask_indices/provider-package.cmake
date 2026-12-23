if(NOT InfiniRT_WITH_NVIDIA)
  message(FATAL_ERROR "Mask indexing requires NVIDIA InfiniRT")
endif()
infiniops_add_provider_package(NAME nvidia_cuda_mask_indices ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS arithmetic/equal_int64_scalar indexing/bool_row_indices
  PRIVATE_HEADERS ../training_backend.h ../../../common/cuda_style/mask_indices/kernel.cuh
  SOURCES mask_indices.cu
  LANGUAGES CXX CUDA LINK_LIBRARIES CUDA::cudart)
