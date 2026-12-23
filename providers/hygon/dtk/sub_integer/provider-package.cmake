if(NOT InfiniRT_WITH_HYGON)
 message(FATAL_ERROR "Hygon provider requires DTK")
endif()
include("${CMAKE_CURRENT_LIST_DIR}/../Runtime.cmake")
infiniops_add_provider_package(NAME hygon_dtk_sub_integer ROOT "${CMAKE_CURRENT_LIST_DIR}" REQUIRES_CONTRACTS arithmetic/sub_integer
  PRIVATE_HEADERS ../training_backend.h ../../../common/cuda_style/sub_integer/kernel.cuh
  SOURCES sub_integer.cc LANGUAGES CXX CUDA_RUNTIME dtk INCLUDE_DIRS "${_hygon_dtk_include}" LINK_LIBRARIES CUDA::cudart)
infiniops_hygon_dtk_device_code(infiniops_package_hygon_dtk_sub_integer)
