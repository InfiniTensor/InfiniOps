include_guard(GLOBAL)

if(NOT InfiniRT_WITH_ASCEND)
  message(FATAL_ERROR "CANN 8.2 rotary embedding requires an Ascend InfiniRT SDK")
endif()
set(INFINIOPS_ASCEND_ROPE_PINNED_OPS "${INFINIOPS_ASCEND_ROPE_PINNED_OPS}" CACHE PATH "Fixed InfiniOps source for CANN 8.2 rotary descriptors")
set(INFINIOPS_ASCEND_ROPE_CANN "${INFINIOPS_ASCEND_ROPE_CANN}" CACHE PATH "CANN 8.2 toolkit used by rotary embedding")
set(INFINIOPS_ASCEND_ROPE_HEADER "${INFINIOPS_ASCEND_ROPE_HEADER}" CACHE FILEPATH "Pinned CANN 8.2 rotary declaration")
if(NOT IS_ABSOLUTE "${INFINIOPS_ASCEND_ROPE_PINNED_OPS}" OR
   NOT IS_DIRECTORY "${INFINIOPS_ASCEND_ROPE_PINNED_OPS}/src" OR
   NOT IS_ABSOLUTE "${INFINIOPS_ASCEND_ROPE_CANN}" OR
   NOT IS_ABSOLUTE "${INFINIOPS_ASCEND_ROPE_HEADER}")
  message(FATAL_ERROR "CANN 8.2 rotary embedding requires absolute source, toolkit and declaration paths")
endif()

include("${CMAKE_CURRENT_LIST_DIR}/../../common/Cann82.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/../common/PinnedInputs.cmake")
set(_rope_toolkit "${INFINIOPS_ASCEND_ROPE_CANN}")
set(_rope_native "${PROJECT_BINARY_DIR}/generated/ascend-cann82-rope")
infiniops_verify_cann82_opapi("${_rope_toolkit}")
infiniops_require_cann82_input("${INFINIOPS_ASCEND_ROPE_HEADER}"
  55c15c1eb76524465948c8a2103f1f580a4b450ca59c1d85cda9a732c74b17e1
  "Ascend CANN 8.2 rotary declaration")
configure_file("${INFINIOPS_ASCEND_ROPE_HEADER}"
  "${_rope_native}/aclnnop/aclnn_rotary_position_embedding.h" COPYONLY)
infiniops_stage_ascend_aclnn_inputs("${INFINIOPS_ASCEND_ROPE_PINNED_OPS}/src" "${_rope_native}")
infiniops_ascend_aclnn_libraries(_rope_libraries "${_rope_toolkit}")

set(INFINIOPS_ASCEND_PACKED_ROPE_LIBRARY "" CACHE FILEPATH
  "Optional AscendC packed rotary launch library")
if(INFINIOPS_ASCEND_PACKED_ROPE_LIBRARY)
  if(NOT IS_ABSOLUTE "${INFINIOPS_ASCEND_PACKED_ROPE_LIBRARY}" OR
     NOT EXISTS "${INFINIOPS_ASCEND_PACKED_ROPE_LIBRARY}" OR
     IS_DIRECTORY "${INFINIOPS_ASCEND_PACKED_ROPE_LIBRARY}")
    message(FATAL_ERROR "ASCEND_PACKED_ROPE_LIBRARY must identify the AscendC launch library")
  endif()
  list(APPEND _rope_libraries "${INFINIOPS_ASCEND_PACKED_ROPE_LIBRARY}")
endif()

infiniops_add_provider_package(NAME ascend_aclnn_cann82_rotary ROOT "${CMAKE_CURRENT_LIST_DIR}"
  SOURCES rotary_embedding.cc LANGUAGES CXX REQUIRES_CONTRACTS position/rotary_embedding
  INCLUDE_DIRS "${_rope_native}" "${_rope_toolkit}/include" "${_rope_toolkit}/include/aclnn"
    "${_rope_toolkit}/include/aclnnop"
  LINK_LIBRARIES ${_rope_libraries})
if(INFINIOPS_ASCEND_PACKED_ROPE_LIBRARY)
  target_compile_definitions(infiniops_package_ascend_aclnn_cann82_rotary
    PRIVATE INFINIOPS_ASCEND_PACKED_ROPE=1)
endif()
