function(infiniops_attach_add_v2_cases target)
  find_package(Python3 REQUIRED COMPONENTS Interpreter)
  set(INFINIOPS_VALIDATION_SUITE "${InfiniOps_SUITE_DIR}/add_v2.json" CACHE FILEPATH
    "Shared AddV2 cases used by all SDKs in the comparison")
  set(_suite "${INFINIOPS_VALIDATION_SUITE}")
  if(NOT EXISTS "${_suite}" OR IS_DIRECTORY "${_suite}")
    message(FATAL_ERROR "Missing shared AddV2 suite: ${_suite}")
  endif()
  set(_cases "${CMAKE_CURRENT_BINARY_DIR}/cases.inc")
  get_filename_component(_tools "${InfiniOps_PROVIDER_ASSEMBLER}" DIRECTORY)
  set(_generate "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/generate_cases.py")
  add_custom_command(OUTPUT "${_cases}"
    COMMAND "${Python3_EXECUTABLE}" -B "${_generate}" "${_tools}" "${_suite}" "${_cases}"
    DEPENDS "${_generate}" "${_suite}" "${_tools}/generate_suites.py"
    VERBATIM)
  target_sources(${target} PRIVATE "${_cases}")
  target_include_directories(${target} PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
endfunction()
