if(NOT InfiniRT_WITH_ASCEND)
  message(FATAL_ERROR "ACLNN implementations require an Ascend InfiniRT SDK")
endif()
include("${CMAKE_CURRENT_LIST_DIR}/../common/PinnedInputs.cmake")

# Accept historical package settings only for explicitly requested old paths.
# A combined tree uses one toolkit and one verified descriptor helper closure.
function(_infiniops_aclnn_tree_input out key)
  set(value "${INFINIOPS_ASCEND_ACLNN_${key}}")
  foreach(member IN LISTS _infiniops_compat_members)
    get_filename_component(parent "${member}" DIRECTORY)
    get_filename_component(name "${parent}" NAME)
    string(REPLACE "_" "" name "${name}")
    string(TOUPPER "${name}" name)
    set(old "INFINIOPS_ASCEND_${name}_${key}")
    if(NOT "${${old}}" STREQUAL "")
      if(NOT IS_ABSOLUTE "${${old}}")
        message(FATAL_ERROR "${old} must be an absolute path")
      endif()
      get_filename_component(input "${${old}}" REALPATH)
      if(value)
        get_filename_component(previous "${value}" REALPATH)
        if(NOT previous STREQUAL input)
          message(FATAL_ERROR "Conflicting ACLNN ${key} setting from ${old}")
        endif()
      endif()
      set(value "${${old}}")
    endif()
  endforeach()
  if(NOT IS_ABSOLUTE "${value}" OR NOT IS_DIRECTORY "${value}")
    message(FATAL_ERROR "Set INFINIOPS_ASCEND_ACLNN_${key} to an absolute directory")
  endif()
  get_filename_component(value "${value}" REALPATH)
  set(${out} "${value}" PARENT_SCOPE)
endfunction()

_infiniops_aclnn_tree_input(_aclnn_toolkit CANN)
_infiniops_aclnn_tree_input(_aclnn_pinned PINNED_OPS)
# Identical SDK attachments in sibling directories share one object target.
# Its staged include directory must also be independent of the caller.
set(_aclnn_native "${CMAKE_BINARY_DIR}/ascend-aclnn-fixed")
infiniops_stage_ascend_aclnn_inputs("${_aclnn_pinned}/src" "${_aclnn_native}")
infiniops_ascend_aclnn_libraries(_aclnn_libraries "${_aclnn_toolkit}")
infiniops_add_implementation_tree(NAME ascend_aclnn DEVICE ascend
  ROOT "${CMAKE_CURRENT_LIST_DIR}" EXTENSIONS cc cpp cxx LANGUAGES CXX
  INCLUDE_DIRS "${_aclnn_native}" "${_aclnn_toolkit}/include"
    "${_aclnn_toolkit}/include/aclnn" "${_aclnn_toolkit}/include/aclnnop"
  LINK_LIBRARIES ${_aclnn_libraries}
  PRIVATE_HEADERS reduced.h spatial/direct_convolution.h ../common/PinnedInputs.cmake ../common/native-source.sha256
    ../common/workspace_pool.h ../common/workspace_pool_pinned.h
    ../common/launch.h ../common/status.h)
