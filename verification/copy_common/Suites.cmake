function(infiniops_attach_copy_cases target)
  find_package(Python3 REQUIRED COMPONENTS Interpreter)
  set(_suite "${InfiniOps_SUITE_DIR}/copy.json")
  set(_cases "${CMAKE_CURRENT_BINARY_DIR}/cases.inc")
  get_filename_component(_tools "${InfiniOps_PROVIDER_ASSEMBLER}" DIRECTORY)
  set(_generate "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/generate_cases.py")
  add_custom_command(OUTPUT "${_cases}"
    COMMAND "${Python3_EXECUTABLE}" -B "${_generate}" "${_tools}" "${_suite}" "${_cases}"
    DEPENDS "${_generate}" "${_suite}" "${_tools}/generate_suites.py" "${_tools}/generate_contracts.py"
    VERBATIM)
  target_sources(${target} PRIVATE "${_cases}")
  target_include_directories(${target} PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
endfunction()
