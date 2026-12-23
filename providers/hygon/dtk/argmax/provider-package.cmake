if(NOT InfiniRT_WITH_HYGON)
  message(FATAL_ERROR "Hygon Argmax requires the DTK InfiniRT SDK")
endif()
include("${CMAKE_CURRENT_LIST_DIR}/../Runtime.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/../../../common/cuda_style/PinnedInputs.cmake")
if(NOT DEFINED INFINIOPS_HYGON_ARGMAX_PINNED_OPS)
  set(INFINIOPS_HYGON_ARGMAX_PINNED_OPS "" CACHE PATH "Fixed InfiniOps source for the DTK Argmax kernel")
endif()
set(_hygon_argmax_native "${PROJECT_BINARY_DIR}/generated/hygon-argmax-fixed")
infiniops_stage_cuda_style_inputs("${INFINIOPS_HYGON_ARGMAX_PINNED_OPS}"
  "${CMAKE_CURRENT_LIST_DIR}/native-source.sha256" "${_hygon_argmax_native}" "Argmax")

infiniops_add_provider_package(NAME hygon_dtk_argmax ROOT "${CMAKE_CURRENT_LIST_DIR}"
  PRIVATE_HEADERS native-source.sha256
  REQUIRES_CONTRACTS reduction/argmax SOURCES argmax.cc LANGUAGES CXX CUDA_RUNTIME dtk
  INCLUDE_DIRS "${_hygon_argmax_native}" "${_hygon_dtk_include}"
  LINK_LIBRARIES CUDA::cudart)
infiniops_hygon_dtk_device_code(infiniops_package_hygon_dtk_argmax)
target_compile_definitions(infiniops_package_hygon_dtk_argmax PRIVATE WITH_HYGON=1)
