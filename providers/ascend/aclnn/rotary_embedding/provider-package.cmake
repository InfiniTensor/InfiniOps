include_guard(GLOBAL)

option(INFINIOPS_ASCEND_ROPE_CANN91_PREVIEW "Enable pinned Ascend910B2C BF16 NeoX RoPE" OFF)
if(INFINIOPS_ASCEND_ROPE_CANN91_PREVIEW)
  include("${CMAKE_CURRENT_LIST_DIR}/Packed91.cmake")
  return()
endif()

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
option(INFINIOPS_ASCEND_PACKED_ROPE_BF16 "Enable BF16 single-round entry in packed launch library" OFF)
if(INFINIOPS_ASCEND_PACKED_ROPE_BF16 AND NOT INFINIOPS_ASCEND_PACKED_ROPE_LIBRARY)
  message(FATAL_ERROR "BF16 packed RoPE requires a packed launch library with the BF16 entry")
endif()
if(INFINIOPS_ASCEND_PACKED_ROPE_LIBRARY)
  if(NOT IS_ABSOLUTE "${INFINIOPS_ASCEND_PACKED_ROPE_LIBRARY}" OR
     NOT EXISTS "${INFINIOPS_ASCEND_PACKED_ROPE_LIBRARY}" OR
     IS_DIRECTORY "${INFINIOPS_ASCEND_PACKED_ROPE_LIBRARY}")
    message(FATAL_ERROR "ASCEND_PACKED_ROPE_LIBRARY must identify the AscendC launch library")
  endif()
  list(APPEND _rope_libraries "${INFINIOPS_ASCEND_PACKED_ROPE_LIBRARY}")
endif()
if(INFINIOPS_ASCEND_PACKED_ROPE_BF16)
  if(NOT CMAKE_NM)
    message(FATAL_ERROR "BF16 packed RoPE requires CMAKE_NM for launch symbol validation")
  endif()
  execute_process(COMMAND "${CMAKE_NM}" -D --defined-only "${INFINIOPS_ASCEND_PACKED_ROPE_LIBRARY}"
    RESULT_VARIABLE _rope_nm_result OUTPUT_VARIABLE _rope_symbols ERROR_VARIABLE _rope_nm_error)
  if(NOT _rope_nm_result EQUAL 0 OR
     NOT _rope_symbols MATCHES "[ \t]aclrtlaunch_infini_checked_rope_bf16_single_round([\r\n]|$)")
    message(FATAL_ERROR "BF16 packed RoPE launch library lacks aclrtlaunch_infini_checked_rope_bf16_single_round: ${_rope_nm_error}")
  endif()
endif()
option(INFINIOPS_ASCEND_INLINE_ROPE "Enable checked BF16 inline host positions" OFF)
set(_rope_sources rotary_embedding.cc)
set(_rope_contracts position/rotary_embedding)
if(INFINIOPS_ASCEND_INLINE_ROPE)
  if(NOT INFINIOPS_ASCEND_PACKED_ROPE_BF16 OR
     NOT _rope_symbols MATCHES "[ \t]aclrtlaunch_infini_rope_bf16_inline_positions([\r\n]|$)")
    message(FATAL_ERROR "Inline RoPE needs AscendC launch support")
  endif()
  list(APPEND _rope_sources host_positions_provider.cc)
  list(APPEND _rope_contracts position/rotary_embedding_host_positions)
endif()
infiniops_add_provider_package(NAME ascend_aclnn_cann82_rotary ROOT "${CMAKE_CURRENT_LIST_DIR}"
  PRIVATE_HEADERS ../../common/lazy_ascendc.h ../../common/stream_binding.h ../../common/stream_context.h
    ../common/launch.h ../common/status.h submission.h
  SOURCES ${_rope_sources} LANGUAGES CXX REQUIRES_CONTRACTS ${_rope_contracts}
  INCLUDE_DIRS "${_rope_native}" "${_rope_toolkit}/include" "${_rope_toolkit}/include/aclnn"
    "${_rope_toolkit}/include/aclnnop"
  LINK_LIBRARIES ${_rope_libraries})
# Existing launch libraries still serve inline batches of up to four rows.
set(_rope_required_soname "")
if(INFINIOPS_ASCEND_INLINE_ROPE AND
   _rope_symbols MATCHES "[ \t]aclrtlaunch_infini_rope_bf16_contiguous_positions([\r\n]|$)")
  target_compile_definitions(infiniops_package_ascend_aclnn_cann82_rotary
    PRIVATE INFINIOPS_ASCEND_CONTIGUOUS_ROPE=1)
  # Reject a mismatched helper at load even for RTLD_LAZY users.
  target_link_options(infiniops_package_ascend_aclnn_cann82_rotary
    INTERFACE "LINKER:-z,now")
  set(_rope_required_soname "libinfini_checked_rope.so.1")
endif()
if(INFINIOPS_ASCEND_PACKED_ROPE_LIBRARY)
  target_compile_definitions(infiniops_package_ascend_aclnn_cann82_rotary
    PRIVATE INFINIOPS_ASCEND_PACKED_ROPE=1)
  infiniops_bundle_ascend_packed_rope(infiniops_package_ascend_aclnn_cann82_rotary
    "${INFINIOPS_ASCEND_PACKED_ROPE_LIBRARY}" ${_rope_required_soname})
endif()
if(INFINIOPS_ASCEND_PACKED_ROPE_BF16)
  target_compile_definitions(infiniops_package_ascend_aclnn_cann82_rotary
    PRIVATE INFINIOPS_ASCEND_PACKED_ROPE_BF16=1)
endif()
