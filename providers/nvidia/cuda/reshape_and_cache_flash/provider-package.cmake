if(NOT InfiniRT_WITH_NVIDIA)
  message(FATAL_ERROR "NVIDIA KV cache writes require the NVIDIA InfiniRT SDK")
endif()

infiniops_add_provider_package(NAME nvidia_cuda_reshape_and_cache_flash ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS attention/reshape_and_cache_flash
  SOURCES reshape_and_cache_flash.cc submission.cu LANGUAGES CXX CUDA
  LINK_LIBRARIES CUDA::cudart)
