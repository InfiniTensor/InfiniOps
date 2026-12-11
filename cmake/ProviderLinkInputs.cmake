include_guard(GLOBAL)

# Source packages can identify a locked ELF while linking by basename to
# preserve the loader name of extensions without a SONAME.
function(infiniops_verify_provider_link_inputs target)
  set(_locks)
  foreach(_input IN LISTS ARGN)
    get_property(_input_locks TARGET "${_input}" PROPERTY INFINIOPS_LOCKED_LINK_INPUTS)
    list(APPEND _locks ${_input_locks})
  endforeach()
  if(NOT _locks)
    return()
  endif()
  list(REMOVE_DUPLICATES _locks)
  set_property(TARGET "${target}" PROPERTY INFINIOPS_LOCKED_LINK_INPUTS "${_locks}")
  get_target_property(_type "${target}" TYPE)
  if(_type STREQUAL "STATIC_LIBRARY")
    # Archives do not link an ELF. Pass this target to the same function when
    # linking the final executable or shared object.
    return()
  endif()

  set(_prefix "${CMAKE_CURRENT_BINARY_DIR}/${target}-provider-link")
  set(_manifest "${_prefix}.sha256")
  string(REPLACE ";" "\n" _lines "${_locks}")
  file(GENERATE OUTPUT "${_manifest}" CONTENT "${_lines}\n")
  set(_map "${_prefix}-$<CONFIG>.map")
  set(_check "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/VerifyProviderLink.cmake")
  if(CMAKE_READELF)
    set(_readelf "${CMAKE_READELF}")
  else()
    find_program(_readelf NAMES readelf REQUIRED)
  endif()
  set_property(TARGET "${target}" APPEND PROPERTY LINK_DEPENDS "${_manifest}" "${_check}")
  target_link_options("${target}" PRIVATE "LINKER:-Map=${_map}" "LINKER:--cref")
  add_custom_command(TARGET "${target}" POST_BUILD
    COMMAND "${CMAKE_COMMAND}" "-Dlink_map=${_map}" "-Dmanifest=${_manifest}"
      "-Dlinked_elf=$<TARGET_FILE:${target}>" "-Dreadelf=${_readelf}" -P "${_check}"
    VERBATIM)
endfunction()
