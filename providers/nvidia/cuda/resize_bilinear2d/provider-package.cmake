if(NOT InfiniRT_WITH_NVIDIA)
  message(FATAL_ERROR "NVIDIA bilinear resize requires the NVIDIA InfiniRT SDK")
endif()

infiniops_add_provider_package(NAME nvidia_cuda_resize_bilinear2d ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS spatial/resize_bilinear2d
  SOURCES resize_bilinear2d.cc submission.cu LANGUAGES CXX CUDA
  LINK_LIBRARIES CUDA::cudart)
