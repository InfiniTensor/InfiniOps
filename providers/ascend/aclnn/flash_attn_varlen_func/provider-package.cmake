include_guard(GLOBAL)

if(NOT InfiniRT_WITH_ASCEND)
  message(FATAL_ERROR "CANN BSH attention requires the Ascend InfiniRT SDK")
endif()
if(NOT DEFINED INFINIOPS_ASCEND_VARLEN_PINNED_OPS)
  set(INFINIOPS_ASCEND_VARLEN_PINNED_OPS "" CACHE PATH "Fixed InfiniOps source for CANN attention descriptors")
endif()
if(NOT DEFINED INFINIOPS_ASCEND_VARLEN_CANN)
  set(INFINIOPS_ASCEND_VARLEN_CANN "" CACHE PATH "CANN toolkit used by the CANN BSH attention provider")
endif()
if(NOT IS_ABSOLUTE "${INFINIOPS_ASCEND_VARLEN_PINNED_OPS}" OR
   NOT IS_DIRECTORY "${INFINIOPS_ASCEND_VARLEN_PINNED_OPS}/src" OR
   NOT IS_ABSOLUTE "${INFINIOPS_ASCEND_VARLEN_CANN}")
  message(FATAL_ERROR "CANN BSH attention requires an absolute fixed source and toolkit path")
endif()

include("${CMAKE_CURRENT_LIST_DIR}/../../common/Cann82.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/../common/PinnedInputs.cmake")
set(_bsh_toolkit "${INFINIOPS_ASCEND_VARLEN_CANN}")
option(INFINIOPS_ASCEND_VARLEN_CANN91_PREVIEW "Enable pinned CANN 9.1.0 V3 BSH preview" OFF)
if(INFINIOPS_ASCEND_VARLEN_CANN91_PREVIEW)
  if(INFINIOPS_ENABLE_LEGACY)
    message(FATAL_ERROR "CANN 9.1.0 varlen preview requires legacy OFF")
  endif()
  set(_bsh_version cann91)
  infiniops_require_cann82_input("${_bsh_toolkit}/lib64/libopapi.so"
    a734f928a4eb8096d3a1a7505f81149dfcea4cdeb19caec5c1e5679bd58f9aba
    "Ascend CANN 9.1.0 opapi")
  infiniops_require_cann82_input("${_bsh_toolkit}/include/aclnnop/aclnn_fused_infer_attention_score_v3.h"
    14ebd6d631fa2de39688a69be339a5bf7ac9b84cbfc00592f29387a4e0b8eb9f
    "Ascend CANN 9.1.0 V3 attention declaration")
  set_property(SOURCE "${CMAKE_CURRENT_LIST_DIR}/flash_attn_varlen_func.cc"
    APPEND PROPERTY COMPILE_DEFINITIONS INFINIOPS_ASCEND_VARLEN_CANN91_PREVIEW=1)
else()
  set(_bsh_version cann82)
  infiniops_verify_cann82_opapi("${_bsh_toolkit}")
  infiniops_require_cann82_input("${_bsh_toolkit}/include/aclnnop/aclnn_fused_infer_attention_score_v3.h"
    7155b94a01cf97b2dce4a393c49a5db43da8348004ef7cdf06fb25a49515b0cb
    "Ascend CANN 8.2 V3 attention declaration")
endif()
infiniops_ascend_aclnn_libraries(_bsh_libraries "${_bsh_toolkit}")
set(_bsh_native "${PROJECT_BINARY_DIR}/generated/ascend-${_bsh_version}-bsh-fixed")
infiniops_stage_ascend_aclnn_inputs("${INFINIOPS_ASCEND_VARLEN_PINNED_OPS}/src" "${_bsh_native}")

option(INFINIOPS_ASCEND_VARLEN_TRAINING "Enable qualification-only CANN91 packed training attention" OFF)
option(INFINIOPS_ASCEND_VARLEN_D72 "Enable single-sequence BF16 D72 FlashAttention on CANN91" OFF)
option(INFINIOPS_ASCEND_VARLEN_D72_PIPELINE "Overlap single-sequence prefix validation with BSND setup" OFF)
if(INFINIOPS_ASCEND_VARLEN_D72_PIPELINE)
  if(NOT INFINIOPS_ASCEND_VARLEN_D72)
    message(FATAL_ERROR "D72 pipelining requires the D72 provider")
  endif()
  set_property(SOURCE "${CMAKE_CURRENT_LIST_DIR}/training.cc"
    APPEND PROPERTY COMPILE_DEFINITIONS INFINIOPS_ASCEND_VARLEN_D72_PIPELINE=1)
endif()
if(INFINIOPS_ASCEND_VARLEN_D72)
  if(NOT INFINIOPS_ASCEND_VARLEN_TRAINING)
    message(FATAL_ERROR "D72 requires the CANN91 packed training attention package")
  endif()
  set_property(SOURCE "${CMAKE_CURRENT_LIST_DIR}/flash_attn_varlen_func.cc"
                      "${CMAKE_CURRENT_LIST_DIR}/training.cc"
    APPEND PROPERTY COMPILE_DEFINITIONS INFINIOPS_ASCEND_VARLEN_D72=1)
endif()
set(_train_sources)
set(_train_contracts)
if(INFINIOPS_ASCEND_VARLEN_TRAINING)
  if(NOT INFINIOPS_ASCEND_VARLEN_CANN91_PREVIEW)
    message(FATAL_ERROR "This isolated packed training qualification targets CANN91")
  endif()
  infiniops_require_cann82_input("${_bsh_toolkit}/include/aclnnop/aclnn_flash_attention_score.h"
    391cb956338aa74f6b610a5e8c974704326ad5ed15bb56ce3d1c0ba389f70062 "CANN91 training attention")
  infiniops_require_cann82_input("${_bsh_toolkit}/include/aclnnop/aclnn_flash_attention_score_grad.h"
    fe0f4b4d130e05c9455dc7e7a3fb928bd09d4c3ce52890563fafe6abdb8e66fc "CANN91 training attention gradient")
  list(APPEND _train_sources training.cc)
  list(APPEND _train_contracts attention/flash_attn_varlen_backward)
  set_property(SOURCE "${CMAKE_CURRENT_LIST_DIR}/flash_attn_varlen_func.cc"
    APPEND PROPERTY COMPILE_DEFINITIONS INFINIOPS_ASCEND_VARLEN_TRAINING=1)
endif()

infiniops_add_provider_package(NAME ascend_aclnn_${_bsh_version}_varlen_bsh ROOT "${CMAKE_CURRENT_LIST_DIR}"
  PRIVATE_HEADERS bsh_scratch.h submission.h training.h
  SOURCES flash_attn_varlen_func.cc ${_train_sources} LANGUAGES CXX
  REQUIRES_CONTRACTS attention/flash_attn_varlen_func ${_train_contracts}
  INCLUDE_DIRS "${_bsh_native}" "${_bsh_toolkit}/include" "${_bsh_toolkit}/include/aclnn"
    "${_bsh_toolkit}/include/aclnnop"
  LINK_LIBRARIES ${_bsh_libraries})
