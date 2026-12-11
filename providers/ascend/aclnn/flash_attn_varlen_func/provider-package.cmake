include_guard(GLOBAL)

if(NOT InfiniRT_WITH_ASCEND)
  message(FATAL_ERROR "CANN 8.2 BSH attention requires the Ascend InfiniRT SDK")
endif()
if(NOT DEFINED INFINIOPS_ASCEND_VARLEN_PINNED_OPS)
  set(INFINIOPS_ASCEND_VARLEN_PINNED_OPS "" CACHE PATH "Fixed InfiniOps source for CANN 8.2 attention descriptors")
endif()
if(NOT DEFINED INFINIOPS_ASCEND_VARLEN_CANN)
  set(INFINIOPS_ASCEND_VARLEN_CANN "" CACHE PATH "CANN toolkit used by the CANN 8.2 BSH attention provider")
endif()
if(NOT IS_ABSOLUTE "${INFINIOPS_ASCEND_VARLEN_PINNED_OPS}" OR
   NOT IS_DIRECTORY "${INFINIOPS_ASCEND_VARLEN_PINNED_OPS}/src" OR
   NOT IS_ABSOLUTE "${INFINIOPS_ASCEND_VARLEN_CANN}")
  message(FATAL_ERROR "CANN 8.2 BSH attention requires an absolute fixed source and toolkit path")
endif()

include("${CMAKE_CURRENT_LIST_DIR}/../../common/Cann82.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/../common/PinnedInputs.cmake")
set(_bsh_toolkit "${INFINIOPS_ASCEND_VARLEN_CANN}")
infiniops_verify_cann82_opapi("${_bsh_toolkit}")
infiniops_require_cann82_input("${_bsh_toolkit}/include/aclnnop/aclnn_fused_infer_attention_score_v3.h"
  7155b94a01cf97b2dce4a393c49a5db43da8348004ef7cdf06fb25a49515b0cb
  "Ascend CANN 8.2 V3 attention declaration")
infiniops_ascend_aclnn_libraries(_bsh_libraries "${_bsh_toolkit}")
set(_bsh_native "${PROJECT_BINARY_DIR}/generated/ascend-cann82-bsh-fixed")
infiniops_stage_ascend_aclnn_inputs("${INFINIOPS_ASCEND_VARLEN_PINNED_OPS}/src" "${_bsh_native}")

infiniops_add_provider_package(NAME ascend_aclnn_cann82_varlen_bsh ROOT "${CMAKE_CURRENT_LIST_DIR}"
  SOURCES flash_attn_varlen_func.cc LANGUAGES CXX
  REQUIRES_CONTRACTS attention/flash_attn_varlen_func
  INCLUDE_DIRS "${_bsh_native}" "${_bsh_toolkit}/include" "${_bsh_toolkit}/include/aclnn"
    "${_bsh_toolkit}/include/aclnnop"
  LINK_LIBRARIES ${_bsh_libraries})
