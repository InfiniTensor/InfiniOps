if(NOT InfiniRT_WITH_HYGON)
  message(FATAL_ERROR "Hygon rotary embedding requires the DTK InfiniRT SDK")
endif()
include("${CMAKE_CURRENT_LIST_DIR}/../Runtime.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/../common/HipRuntime.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/../../../common/cuda_style/PinnedInputs.cmake")
if(NOT DEFINED INFINIOPS_HYGON_ROTARY_PINNED_OPS)
  set(INFINIOPS_HYGON_ROTARY_PINNED_OPS "" CACHE PATH "Fixed InfiniOps source for DTK rotary embedding")
endif()
set(_hygon_rotary_native "${PROJECT_BINARY_DIR}/generated/hygon-rotary-fixed")
infiniops_stage_cuda_style_inputs("${INFINIOPS_HYGON_ROTARY_PINNED_OPS}"
  "${CMAKE_CURRENT_LIST_DIR}/native-source.sha256" "${_hygon_rotary_native}" "rotary embedding")

infiniops_add_provider_package(NAME hygon_dtk_rotary_embedding ROOT "${CMAKE_CURRENT_LIST_DIR}"
  PRIVATE_HEADERS native-source.sha256
  REQUIRES_CONTRACTS position/rotary_embedding
  SOURCES rotary_embedding.cc LANGUAGES CXX CUDA_RUNTIME dtk
  INCLUDE_DIRS "${_hygon_rotary_native}" "${_hygon_dtk_include}"
  LINK_LIBRARIES CUDA::cudart "${_hygon_dtk_hip_runtime}")
infiniops_hygon_dtk_device_code(infiniops_package_hygon_dtk_rotary_embedding)
target_compile_definitions(infiniops_package_hygon_dtk_rotary_embedding PRIVATE WITH_HYGON=1)
