if(NOT InfiniRT_WITH_METAX OR NOT TARGET InfiniRT::BackendRuntime)
  message(FATAL_ERROR "MetaX TopkSoftmax requires the MACA InfiniRT SDK")
endif()
if(NOT CMAKE_CXX_COMPILER MATCHES "mxcc")
  message(FATAL_ERROR "MetaX TopkSoftmax requires an explicitly selected mxcc CXX toolchain")
endif()

if(NOT DEFINED INFINIOPS_METAX_TOPK_SOFTMAX_PINNED_OPS)
  set(INFINIOPS_METAX_TOPK_SOFTMAX_PINNED_OPS "" CACHE PATH
    "Fixed InfiniOps source for MACA TopkSoftmax")
endif()
include("${CMAKE_CURRENT_LIST_DIR}/../../../common/cuda_style/PinnedInputs.cmake")
set(_metax_topk_native "${PROJECT_BINARY_DIR}/generated/metax-topk-softmax-fixed")
infiniops_stage_cuda_style_inputs("${INFINIOPS_METAX_TOPK_SOFTMAX_PINNED_OPS}"
  "${CMAKE_CURRENT_LIST_DIR}/native-source.sha256" "${_metax_topk_native}" "TopkSoftmax")

infiniops_add_provider_package(NAME metax_maca_topk_softmax ROOT "${CMAKE_CURRENT_LIST_DIR}"
  PRIVATE_HEADERS native-source.sha256
  REQUIRES_CONTRACTS moe/topk_softmax SOURCES topk_softmax.cc
  LANGUAGES CXX CUDA_RUNTIME maca INCLUDE_DIRS "${_metax_topk_native}"
  LINK_LIBRARIES InfiniRT::BackendRuntime)
target_compile_options(infiniops_package_metax_maca_topk_softmax PRIVATE -x maca -std=c++17)
