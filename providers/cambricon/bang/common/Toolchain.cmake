include_guard(GLOBAL)

# Preserve the existing build profile. This flag selects a compiler target,
# not the set of chips qualified to run each provider.
set(INFINIOPS_CAMBRICON_BANG_ARCH "mtp_592" CACHE STRING
    "Single target for the Cambricon BANG device compiler")

# The optional third output is the host include directory used by -idirafter.
function(infiniops_cambricon_bang_toolchain compiler arch)
  if(NOT InfiniRT_WITH_CAMBRICON OR NOT TARGET InfiniRT::BackendRuntime)
    message(FATAL_ERROR "Cambricon BANG requires a Cambricon InfiniRT SDK")
  endif()
  set(_home "$ENV{NEUWARE_HOME}")
  set(_compiler "${_home}/bin/cncc")
  if(NOT IS_ABSOLUTE "${_home}" OR NOT EXISTS "${_compiler}" OR
     IS_DIRECTORY "${_compiler}" OR NOT EXISTS "${_home}/include/cnrt.h" OR
     IS_DIRECTORY "${_home}/include/cnrt.h")
    message(FATAL_ERROR "BANG requires NEUWARE_HOME with cncc and CNRT headers")
  endif()
  if(NOT "${INFINIOPS_CAMBRICON_BANG_ARCH}" MATCHES "^[A-Za-z0-9][A-Za-z0-9_]*$")
    message(FATAL_ERROR "Set INFINIOPS_CAMBRICON_BANG_ARCH to one BANG target")
  endif()

  get_target_property(_headers InfiniRT::BackendRuntime INTERFACE_INCLUDE_DIRECTORIES)
  get_target_property(_runtime InfiniRT::BackendRuntime INTERFACE_LINK_LIBRARIES)
  get_filename_component(_rt_header "${_headers}/cnrt.h" REALPATH)
  get_filename_component(_sdk_header "${_home}/include/cnrt.h" REALPATH)
  get_filename_component(_rt_library "${_runtime}" REALPATH)
  set(_libraries)
  foreach(_dir IN ITEMS lib64 lib)
    set(_library "${_home}/${_dir}/libcnrt.so")
    if(EXISTS "${_library}" AND NOT IS_DIRECTORY "${_library}")
      get_filename_component(_library "${_library}" REALPATH)
      list(APPEND _libraries "${_library}")
    endif()
  endforeach()
  if(NOT "${_rt_header}" STREQUAL "${_sdk_header}" OR NOT _rt_library IN_LIST _libraries)
    message(FATAL_ERROR "Cambricon BANG requires the same CNRT files as the InfiniRT SDK")
  endif()

  if(ARGC GREATER 2)
    execute_process(COMMAND "${_compiler}" -print-resource-dir
      RESULT_VARIABLE _status OUTPUT_VARIABLE _resources ERROR_VARIABLE _error
      OUTPUT_STRIP_TRAILING_WHITESPACE TIMEOUT 15)
    if(NOT "${_status}" STREQUAL "0" OR NOT IS_ABSOLUTE "${_resources}" OR
       NOT IS_DIRECTORY "${_resources}/include" OR "${_resources}" MATCHES "[;\r\n]")
      message(FATAL_ERROR "Invalid resource directory from ${_compiler} (${_status}): ${_resources} ${_error}")
    endif()
    set(${ARGV2} "${_resources}/include" PARENT_SCOPE)
  endif()
  set(${compiler} "${_compiler}" PARENT_SCOPE)
  set(${arch} "--bang-mlu-arch=${INFINIOPS_CAMBRICON_BANG_ARCH}" PARENT_SCOPE)
endfunction()

# Opt in only for release builds with a fixed layout below a common root.
# Host compiler prefix mapping and install RPATH remain build-recipe choices.
set(INFINIOPS_CAMBRICON_BANG_REPRO_ROOT "" CACHE PATH
    "Map this source and build parent to . and stabilize CNCC temporary names")

function(infiniops_compile_bang_object object compiler)
  cmake_parse_arguments(PARSE_ARGV 2 rule "" "" "FLAGS;DEPENDS")
  if(rule_UNPARSED_ARGUMENTS OR NOT rule_FLAGS OR NOT rule_DEPENDS)
    message(FATAL_ERROR "Invalid BANG object rule for ${object}")
  endif()
  set(root "${INFINIOPS_CAMBRICON_BANG_REPRO_ROOT}")
  # Make does not track command line changes when toggling the recipe.
  set(signature "${object}.flags")
  file(GENERATE OUTPUT "${signature}" CONTENT "${root}\n${compiler}\n${rule_FLAGS}\n")
  list(APPEND rule_DEPENDS "${compiler}" "${signature}" "${CMAKE_CURRENT_FUNCTION_LIST_FILE}")
  if(root STREQUAL "")
    add_custom_command(OUTPUT "${object}"
      COMMAND "${compiler}" ${rule_FLAGS} -o "${object}"
      DEPENDS ${rule_DEPENDS} VERBATIM)
    return()
  endif()

  if(NOT IS_ABSOLUTE "${root}" OR NOT IS_DIRECTORY "${root}")
    message(FATAL_ERROR "BANG reproducible builds require an absolute directory")
  endif()
  foreach(dir IN ITEMS "${PROJECT_SOURCE_DIR}" "${PROJECT_BINARY_DIR}")
    file(RELATIVE_PATH relative "${root}" "${dir}")
    if(relative MATCHES "^[.][.](/|$)" OR IS_ABSOLUTE "${relative}")
      message(FATAL_ERROR "BANG reproducibility root must contain ${dir}")
    endif()
  endforeach()

  # CNCC embeds the randomly named fatbin translation unit in the object.
  # Saving intermediates gives it a stable name. Never share a working
  # directory between kernels, even when they use the same source basename.
  file(RELATIVE_PATH output "${PROJECT_BINARY_DIR}" "${object}")
  if(output MATCHES "^[.][.](/|$)" OR IS_ABSOLUTE "${output}" OR NOT output MATCHES "[.]o$")
    message(FATAL_ERROR "Expected a BANG object inside the build directory")
  endif()
  set(work "${object}.work")
  set_property(DIRECTORY APPEND PROPERTY ADDITIONAL_CLEAN_FILES "${work}")
  add_custom_command(OUTPUT "${object}"
    # Discard intermediates left by an interrupted invocation.
    COMMAND "${CMAKE_COMMAND}" -E remove_directory "${work}"
    COMMAND "${CMAKE_COMMAND}" -E make_directory "${work}"
    COMMAND "${CMAKE_COMMAND}" -E chdir "${work}" "${compiler}"
      -save-temps=obj "-ffile-prefix-map=${root}=." ${rule_FLAGS} -o kernel.o
    COMMAND "${CMAKE_COMMAND}" -E rename "${work}/kernel.o" "${object}"
    COMMAND "${CMAKE_COMMAND}" -E remove_directory "${work}"
    DEPENDS ${rule_DEPENDS} VERBATIM)
endfunction()
