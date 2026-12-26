if(NOT InfiniRT_WITH_HYGON)
  message(FATAL_ERROR "Hygon Sum requires the DTK InfiniRT SDK")
endif()
include("${CMAKE_CURRENT_LIST_DIR}/../Runtime.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/../common/HipRuntime.cmake")
infiniops_add_provider_package(NAME hygon_dtk_sum_axis ROOT "${CMAKE_CURRENT_LIST_DIR}"
  PRIVATE_HEADERS ordered_gqa.cuh text_rows.cuh
  REQUIRES_CONTRACTS reduction/sum SOURCES sum_axis.cc LANGUAGES CXX CUDA_RUNTIME dtk
  INCLUDE_DIRS "${_hygon_dtk_include}" LINK_LIBRARIES CUDA::cudart "${_hygon_dtk_hip_runtime}")
infiniops_hygon_dtk_device_code(infiniops_package_hygon_dtk_sum_axis)
