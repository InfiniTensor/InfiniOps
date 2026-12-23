function(infiniops_attach_triangular_cases target)
  set(_common "${CMAKE_CURRENT_FUNCTION_LIST_DIR}")
  set(_root "${_common}/../../..")
  foreach(_mask triu tril)
    set(_suite "${_root}/suites/movement/${_mask}.json")
    set(_cases "${CMAKE_CURRENT_BINARY_DIR}/${_mask}_cases.inc")
    add_custom_command(OUTPUT "${_cases}"
      COMMAND "${Python3_EXECUTABLE}" -B "${_common}/generate_cases.py"
        "${_suite}" "${_cases}"
      DEPENDS "${_suite}" "${_common}/generate_cases.py"
        "${_root}/tools/generate_suites.py" "${_root}/tools/generate_contracts.py"
      VERBATIM)
    target_sources(${target} PRIVATE "${_cases}")
  endforeach()
  target_include_directories(${target} PRIVATE "${CMAKE_CURRENT_BINARY_DIR}" "${_common}")
endfunction()
