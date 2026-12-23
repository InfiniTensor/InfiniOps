if(NOT InfiniRT_WITH_HYGON)
 message(FATAL_ERROR "Hygon provider requires DTK")
endif()
include("${CMAKE_CURRENT_LIST_DIR}/../Runtime.cmake")
infiniops_add_provider_package(NAME hygon_dtk_floor_divide_integer_scalar ROOT "${CMAKE_CURRENT_LIST_DIR}" REQUIRES_CONTRACTS arithmetic/floor_divide_integer_scalar
  PRIVATE_HEADERS ../training_backend.h ../../../common/cuda_style/floor_divide_integer_scalar/kernel.cuh
  SOURCES floor_divide_integer_scalar.cc LANGUAGES CXX CUDA_RUNTIME dtk INCLUDE_DIRS "${_hygon_dtk_include}" LINK_LIBRARIES CUDA::cudart)
infiniops_hygon_dtk_device_code(infiniops_package_hygon_dtk_floor_divide_integer_scalar)
