if(NOT InfiniRT_WITH_HYGON)
 message(FATAL_ERROR "Hygon SafeSoftmax requires DTK")
endif()
include("${CMAKE_CURRENT_LIST_DIR}/../Runtime.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/../common/HipRuntime.cmake")
infiniops_add_provider_package(NAME hygon_dtk_safe_softmax ROOT "${CMAKE_CURRENT_LIST_DIR}"
 REQUIRES_CONTRACTS reduction/safe_softmax SOURCES safe_softmax.cc PRIVATE_HEADERS ../softmax/long_rows.cuh LANGUAGES CXX CUDA_RUNTIME dtk
 INCLUDE_DIRS "${_hygon_dtk_include}" LINK_LIBRARIES CUDA::cudart "${_hygon_dtk_hip_runtime}")
infiniops_hygon_dtk_device_code(infiniops_package_hygon_dtk_safe_softmax)
