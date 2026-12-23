include_guard(GLOBAL)

function(infiniops_cambricon_decode_profile target)
  set(INFINIOPS_CAMBRICON_GRAPH_PROFILE "bf16-decode-v1" CACHE STRING
      "Cambricon TaskTopo qualification profile")
  if(NOT INFINIOPS_CAMBRICON_GRAPH_PROFILE STREQUAL "bf16-decode-v1")
    message(FATAL_ERROR "Unknown Cambricon graph qualification profile")
  endif()
  set(_root "${CMAKE_CURRENT_FUNCTION_LIST_DIR}")
  set(_dir "${CMAKE_CURRENT_BINARY_DIR}/cambricon-graph-profile")
  include("${_root}/../profiles/${INFINIOPS_CAMBRICON_GRAPH_PROFILE}.cmake")
  configure_file("${_root}/decode_profile.h.in" "${_dir}/cambricon_decode_profile.h" @ONLY)
  target_include_directories(${target} PRIVATE "${_dir}")
  # Bind the resolved private profile and qualification predicates to the
  # existing per-package source manifest without exposing an SDK header.
  set_property(TARGET ${target} APPEND PROPERTY INFINIOPS_PROVIDER_SOURCES
    "${_dir}/cambricon_decode_profile.h" "${_root}/decode.h")
  if(target MATCHES "_cnnl_|_bang_add$")
    # Match the include scanner's path in Ninja's CMake regeneration rule.
    get_filename_component(_capture_header "${_root}/../cnnl/common/capture.h" ABSOLUTE)
    set_property(TARGET ${target} APPEND PROPERTY INFINIOPS_PROVIDER_SOURCES
      "${_capture_header}")
  endif()
endfunction()
