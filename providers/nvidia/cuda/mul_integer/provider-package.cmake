if(NOT InfiniRT_WITH_NVIDIA)
  message(FATAL_ERROR "MulInteger requires NVIDIA InfiniRT")
endif()
infiniops_add_provider_package(NAME nvidia_cuda_mul_integer ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS arithmetic/mul_integer
  PRIVATE_HEADERS ../common/active_stream.h ../training_backend.h ../../../common/cuda_style/pointwise_layout.h
    ../../../common/cuda_style/mul_integer/kernel.cuh
  SOURCES mul_integer.cu
  LANGUAGES CXX CUDA LINK_LIBRARIES CUDA::cudart CUDA::cuda_driver)
