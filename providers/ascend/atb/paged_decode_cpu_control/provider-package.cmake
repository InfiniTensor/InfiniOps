include_guard(GLOBAL)
if(NOT InfiniRT_WITH_ASCEND)
  message(FATAL_ERROR "ATB CPU-control attention requires an Ascend InfiniRT SDK")
endif()
set(INFINIOPS_ASCEND_ATB_CANN "" CACHE PATH "CANN toolkit for Ascend ATB")
set(INFINIOPS_ASCEND_ATB_ROOT "" CACHE PATH "ABI-compatible ATB SDK root")
if(NOT IS_ABSOLUTE "${INFINIOPS_ASCEND_ATB_CANN}" OR
   NOT EXISTS "${INFINIOPS_ASCEND_ATB_CANN}/include/acl/acl.h" OR
   NOT EXISTS "${INFINIOPS_ASCEND_ATB_CANN}/lib64/libascendcl.so" OR
   NOT IS_ABSOLUTE "${INFINIOPS_ASCEND_ATB_ROOT}" OR
   NOT EXISTS "${INFINIOPS_ASCEND_ATB_ROOT}/include/atb/atb_infer.h" OR
   NOT EXISTS "${INFINIOPS_ASCEND_ATB_ROOT}/lib/libatb.so")
  message(FATAL_ERROR "ATB CPU-control attention needs absolute matching CANN and ATB SDK paths")
endif()
infiniops_add_provider_package(NAME ascend_atb_paged_decode_cpu_control ROOT "${CMAKE_CURRENT_LIST_DIR}"
  PRIVATE_HEADERS ../../../common/checked_create.h
  REQUIRES_CONTRACTS attention/attention_paged_decode_cpu_control
  LANGUAGES CXX SOURCES paged_decode_cpu_control.cc
  INCLUDE_DIRS "${INFINIOPS_ASCEND_ATB_CANN}/include" "${INFINIOPS_ASCEND_ATB_ROOT}/include"
  LINK_LIBRARIES "${INFINIOPS_ASCEND_ATB_CANN}/lib64/libascendcl.so" "${INFINIOPS_ASCEND_ATB_ROOT}/lib/libatb.so")
