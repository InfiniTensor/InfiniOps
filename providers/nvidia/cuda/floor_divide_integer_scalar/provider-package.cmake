if(NOT InfiniRT_WITH_NVIDIA)
  message(FATAL_ERROR "FloorDivideIntegerScalar requires NVIDIA InfiniRT")
endif()
infiniops_add_provider_package(NAME nvidia_cuda_floor_divide_integer_scalar ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS arithmetic/floor_divide_integer_scalar
  PRIVATE_HEADERS ../training_backend.h ../../../common/cuda_style/floor_divide_integer_scalar/kernel.cuh
  SOURCES floor_divide_integer_scalar.cu
  LANGUAGES CXX CUDA LINK_LIBRARIES CUDA::cudart)
