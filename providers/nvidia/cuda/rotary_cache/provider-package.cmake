if(NOT InfiniRT_WITH_NVIDIA)
  message(FATAL_ERROR "NVIDIA RotaryCache requires the NVIDIA InfiniRT SDK")
endif()
find_package(CUDAToolkit 12.8 REQUIRED)
infiniops_add_provider_package(NAME nvidia_cuda_rotary_cache ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS position/rotary_cache
  SOURCES rotary_cache.cu LANGUAGES CXX CUDA LINK_LIBRARIES CUDA::cudart CUDA::cuda_driver)
