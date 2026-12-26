if(NOT InfiniRT_WITH_HYGON)
  message(FATAL_ERROR "Hygon gated activation requires the DTK InfiniRT SDK")
endif()
include("${CMAKE_CURRENT_LIST_DIR}/../Runtime.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/../common/HipRuntime.cmake")
infiniops_add_provider_package(NAME hygon_dtk_gated_activation ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS activation/gated_activation activation/gated_activation_backward
  PRIVATE_HEADERS ../../../common/workspace.h ../training_backend.h ../Runtime.cmake ../common/HipRuntime.cmake
  SOURCES gated_activation.cc LANGUAGES CXX CUDA_RUNTIME dtk
  INCLUDE_DIRS "${_hygon_dtk_include}" LINK_LIBRARIES CUDA::cudart "${_hygon_dtk_hip_runtime}")
infiniops_hygon_dtk_device_code(infiniops_package_hygon_dtk_gated_activation)
