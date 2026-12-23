if(NOT InfiniRT_WITH_NVIDIA)
  message(FATAL_ERROR "CUDA Matmul requires the NVIDIA InfiniRT SDK")
endif()
infiniops_add_provider_package(NAME nvidia_cuda_matmul ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS linear_algebra/matmul
  PRIVATE_HEADERS ../../../common/matmul/layout.h ../common/direct_launch.cuh ../common/checked_context.cuh
  SOURCES matmul.cu LANGUAGES CXX CUDA
  LINK_LIBRARIES CUDA::cudart CUDA::cuda_driver)
