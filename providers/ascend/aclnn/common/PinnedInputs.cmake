include_guard(GLOBAL)

function(infiniops_overlay_ascend_aclnn_workspace destination)
  # The caller must first verify the original 1ca4777 input. Apply this
  # provider-local Release-safety adaptation only in the build tree.
  set(_root "${CMAKE_CURRENT_FUNCTION_LIST_DIR}")
  configure_file("${_root}/workspace_pool_pinned.h"
    "${destination}/native/ascend/workspace_pool_.h" COPYONLY)
  configure_file("${_root}/workspace_pool.h"
    "${destination}/native/ascend/workspace_pool.h" COPYONLY)
endfunction()

function(infiniops_stage_ascend_aclnn_inputs native_source destination)
  # Use the same private descriptor and workspace closure from 1ca4777 in
  # standalone and compatibility builds.
  set(_root "${CMAKE_CURRENT_FUNCTION_LIST_DIR}")
  set(_manifest "${_root}/native-source.sha256")
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_manifest}")
  file(STRINGS "${_manifest}" _inputs)
  foreach(_record IN LISTS _inputs)
    string(REPLACE " " ";" _fields "${_record}")
    list(GET _fields 0 _expected)
    list(GET _fields 1 _path)
    set(_input "${native_source}/${_path}")
    file(SHA256 "${_input}" _actual)
    if(NOT _actual STREQUAL _expected)
      message(FATAL_ERROR "Fixed Ascend ACLNN source hash mismatch: ${_path}")
    endif()
    if(_path STREQUAL "native/ascend/workspace_pool_.h")
      set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_input}")
    else()
      configure_file("${_input}" "${destination}/${_path}" COPYONLY)
    endif()
  endforeach()
  infiniops_overlay_ascend_aclnn_workspace("${destination}")
endfunction()

function(infiniops_ascend_aclnn_libraries output toolkit)
  set(_libraries)
  set(_identity)
  foreach(_library IN ITEMS ascendcl nnopbase opapi)
    set(_input "${toolkit}/lib64/lib${_library}.so")
    if(NOT EXISTS "${_input}")
      message(FATAL_ERROR "Ascend ACLNN library missing: ${_input}")
    endif()
    list(APPEND _libraries "${_input}")
    get_filename_component(_actual "${_input}" REALPATH)
    list(APPEND _identity "${_actual}")
  endforeach()
  get_property(_selected GLOBAL PROPERTY INFINIOPS_ASCEND_ACLNN_LIBRARIES)
  if(_selected AND NOT _selected STREQUAL _identity)
    message(FATAL_ERROR "Ascend ACLNN packages must select the same CANN libraries")
  endif()
  set_property(GLOBAL PROPERTY INFINIOPS_ASCEND_ACLNN_LIBRARIES "${_identity}")
  set(${output} "${_libraries};${CMAKE_DL_LIBS}" PARENT_SCOPE)
endfunction()

option(INFINIOPS_ASCEND_ACLNN_DECODE_REPLAY
  "Enable qualified direct same-stream ACLNN decode steps on CANN 9.1.0" OFF)

option(INFINIOPS_ASCEND_RESIDUAL_CANN91_CAPTURE
  "Enable qualified CANN 9.1 residual Add and RMSNorm recording" OFF)
# Each recording package contributes its own policy leaf. Declare the
# dispatcher once; DiscoverPackages collects and sorts the public surface
# before compilation, so the first declaration does not select any policy.
function(infiniops_ascend_record_headers out leaf)
  if(INFINIOPS_ENABLE_LEGACY OR NOT INFINIOPS_ASCEND_ACLNN_DECODE_REPLAY)
    message(FATAL_ERROR "Ascend graph policy requires typed CANN 9.1 decode replay")
  endif()
  file(REAL_PATH "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/.." root)
  set(headers "infiniops_extensions/${leaf}")
  get_property(declared DIRECTORY PROPERTY INFINIOPS_ASCEND_GRAPH_POLICY SET)
  if(NOT declared)
    list(APPEND headers infiniops_extensions/graph_policy.h)
    set_property(DIRECTORY PROPERTY INFINIOPS_ASCEND_GRAPH_POLICY TRUE)
  endif()
  set(${out} ROOT "${root}" PUBLIC_HEADERS ${headers} PARENT_SCOPE)
endfunction()

function(infiniops_ascend_decode_replay package toolkit)
  # These helpers are part of the compiled provider even when replay is off.
  file(REAL_PATH "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../../common/decode_replay.h" _shared)
  set(_headers "${_shared}")
  get_property(_public TARGET "infiniops_package_${package}" PROPERTY INFINIOPS_PUBLIC_HEADERS)
  if(_public)
    get_property(_root TARGET "infiniops_package_${package}" PROPERTY INFINIOPS_PACKAGE_ROOT)
    # Lock the dispatcher in both packages, regardless of registration order.
    list(APPEND _public infiniops_extensions/graph_policy.h)
    foreach(_header IN LISTS _public)
      list(APPEND _headers "${_root}/include/${_header}")
    endforeach()
  endif()
  if(package STREQUAL "ascend_aclnn_embedding")
    list(APPEND _headers "${CMAKE_CURRENT_LIST_DIR}/execution.h")
  endif()
  set(_common "${CMAKE_CURRENT_FUNCTION_LIST_DIR}")
  list(APPEND _headers "${_common}/workspace_pool.h" "${_common}/workspace_pool_pinned.h")
  if(package STREQUAL "ascend_aclnn_add_v2")
    list(APPEND _headers "${_common}/first_query_guard.h" "${CMAKE_CURRENT_LIST_DIR}/execution.h"
         "${CMAKE_CURRENT_LIST_DIR}/submission.h" "${_common}/descriptor_binding.h")
  endif()
  if(INFINIOPS_ASCEND_RESIDUAL_CANN91_CAPTURE AND
     (package STREQUAL "ascend_aclnn_rms_norm" OR package STREQUAL "ascend_aclnn_add_v2" OR
      (INFINIOPS_ASCEND_DYNAMIC_DECODE AND package STREQUAL "ascend_aclnn_fused_add_rms_norm")))
    if(NOT INFINIOPS_ASCEND_ACLNN_DECODE_REPLAY)
      message(FATAL_ERROR "Native residual capture requires pinned CANN 9.1 decode replay")
    endif()
    file(REAL_PATH "${_common}/../../common" _stream)
    list(APPEND _headers "${_common}/decode_recording.h" "${_common}/first_query_guard.h"
         "${_stream}/stream_binding.h" "${_stream}/stream_context.h")
    if(package STREQUAL "ascend_aclnn_fused_add_rms_norm")
      file(REAL_PATH "${_common}/../fused_add_rms_norm_context_workspace/context_plan.h" _fused_plan)
      target_compile_definitions("infiniops_package_${package}" PRIVATE INFINIOPS_ASCEND_FUSED_RECORD=1)
      list(APPEND _headers "${_fused_plan}" "${_stream}/context_capture.h" "${_common}/launch.h")
    endif()
    if(package STREQUAL "ascend_aclnn_rms_norm")
      list(APPEND _headers "${_common}/launch.h")
      file(REAL_PATH "${_common}/../rms_norm_context_workspace/context_plan.h" _rms_plan)
      list(APPEND _headers "${_rms_plan}")

    endif()
    target_compile_definitions("infiniops_package_${package}" PRIVATE
        INFINIOPS_ASCEND_RESIDUAL_CANN91_CAPTURE=1)
  endif()
  list(REMOVE_DUPLICATES _headers)
  set_property(TARGET "infiniops_package_${package}" APPEND PROPERTY
    INFINIOPS_PROVIDER_SOURCES ${_headers})
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS ${_headers})
  if(INFINIOPS_ASCEND_ACLNN_DECODE_REPLAY)
    include("${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../FullFp32.cmake")
    infiniops_verify_ascend_aclnn_bundle("${toolkit}" ON)
    target_compile_definitions("infiniops_package_${package}" PRIVATE
      INFINIOPS_ASCEND_ACLNN_DECODE_REPLAY=1)
  endif()
endfunction()
