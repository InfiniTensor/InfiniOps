if(NOT InfiniRT_WITH_HYGON)
 message(FATAL_ERROR "Hygon provider requires DTK")
endif()
include("${CMAKE_CURRENT_LIST_DIR}/../Runtime.cmake")
infiniops_add_provider_package(NAME hygon_dtk_stable_sort ROOT "${CMAKE_CURRENT_LIST_DIR}" REQUIRES_CONTRACTS indexing/stable_sort
  PRIVATE_HEADERS ../training_backend.h ../../../common/cuda_style/stable_sort/kernel.cuh
  SOURCES stable_sort.cc LANGUAGES CXX CUDA_RUNTIME dtk INCLUDE_DIRS "${_hygon_dtk_include}" LINK_LIBRARIES CUDA::cudart)
infiniops_hygon_dtk_device_code(infiniops_package_hygon_dtk_stable_sort)
