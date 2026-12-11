if(NOT InfiniRT_WITH_NVIDIA)
  message(FATAL_ERROR "NVIDIA Pad requires the NVIDIA InfiniRT SDK")
endif()

infiniops_add_provider_package(NAME nvidia_cuda_pad ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS spatial/pad_constant
  SOURCES pad.cu kernel.cu LANGUAGES CXX CUDA
  LINK_LIBRARIES CUDA::cudart)
