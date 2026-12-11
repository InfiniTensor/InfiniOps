if(NOT InfiniRT_WITH_NVIDIA)
  message(FATAL_ERROR "NVIDIA Take requires the NVIDIA InfiniRT SDK")
endif()

infiniops_add_provider_package(NAME nvidia_cuda_take ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS indexing/take
  SOURCES take.cu kernel.cu LANGUAGES CXX CUDA
  LINK_LIBRARIES CUDA::cudart)
