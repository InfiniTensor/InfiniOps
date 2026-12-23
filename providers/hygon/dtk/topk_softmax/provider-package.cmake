if(NOT InfiniRT_WITH_HYGON)
  message(FATAL_ERROR "Hygon TopkSoftmax requires the DTK InfiniRT SDK")
endif()
include("${CMAKE_CURRENT_LIST_DIR}/../Runtime.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/../../../common/cuda_style/PinnedInputs.cmake")
if(NOT DEFINED INFINIOPS_HYGON_TOPK_SOFTMAX_PINNED_OPS)
  set(INFINIOPS_HYGON_TOPK_SOFTMAX_PINNED_OPS "" CACHE PATH "Fixed InfiniOps source for DTK TopkSoftmax")
endif()
set(_hygon_topk_softmax_native "${PROJECT_BINARY_DIR}/generated/hygon-topk-softmax-fixed")
infiniops_stage_cuda_style_inputs("${INFINIOPS_HYGON_TOPK_SOFTMAX_PINNED_OPS}"
  "${CMAKE_CURRENT_LIST_DIR}/native-source.sha256" "${_hygon_topk_softmax_native}" "TopkSoftmax")

infiniops_add_provider_package(NAME hygon_dtk_topk_softmax ROOT "${CMAKE_CURRENT_LIST_DIR}"
  PRIVATE_HEADERS native-source.sha256
  REQUIRES_CONTRACTS moe/topk_softmax
  SOURCES topk_softmax.cc LANGUAGES CXX CUDA_RUNTIME dtk
  INCLUDE_DIRS "${_hygon_topk_softmax_native}" "${_hygon_dtk_include}"
  LINK_LIBRARIES CUDA::cudart)
infiniops_hygon_dtk_device_code(infiniops_package_hygon_dtk_topk_softmax)
target_compile_definitions(infiniops_package_hygon_dtk_topk_softmax PRIVATE WITH_HYGON=1)
