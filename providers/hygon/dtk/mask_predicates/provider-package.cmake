if(NOT InfiniRT_WITH_HYGON)
 message(FATAL_ERROR "Hygon provider requires DTK")
endif()
include("${CMAKE_CURRENT_LIST_DIR}/../Runtime.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/../common/HipRuntime.cmake")
infiniops_add_provider_package(NAME hygon_dtk_mask_predicates ROOT "${CMAKE_CURRENT_LIST_DIR}" REQUIRES_CONTRACTS arithmetic/bool_and arithmetic/less_equal_int64 arithmetic/where_tensor
  PRIVATE_HEADERS ../training_backend.h ../../../common/cuda_style/mask_predicates/kernel.cuh
  SOURCES mask_predicates.cc LANGUAGES CXX CUDA_RUNTIME dtk INCLUDE_DIRS "${_hygon_dtk_include}" LINK_LIBRARIES CUDA::cudart "${_hygon_dtk_hip_runtime}")
infiniops_hygon_dtk_device_code(infiniops_package_hygon_dtk_mask_predicates)
