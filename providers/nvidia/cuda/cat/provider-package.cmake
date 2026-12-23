if(NOT InfiniRT_WITH_NVIDIA)
  message(FATAL_ERROR "NVIDIA Cat requires the NVIDIA InfiniRT SDK")
endif()

infiniops_add_provider_package(NAME nvidia_cuda_cat ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS movement/cat movement/copy
  SOURCES cat.cu kernel.cu LANGUAGES CXX CUDA
  PRIVATE_HEADERS submission.h ../plan_metadata.h ../../../common/cuda_style/copy/cat.cuh
  LINK_LIBRARIES CUDA::cudart CUDA::cuda_driver)
