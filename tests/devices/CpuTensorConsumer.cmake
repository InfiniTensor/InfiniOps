find_package(InfiniOps CONFIG REQUIRED)
find_package(Python3 COMPONENTS Interpreter REQUIRED)

function(infiniops_add_cpu_tensor_consumer operator source)
  set(INFINIOPS_VALIDATION_SUITE "${InfiniOps_SUITE_DIR}/${operator}.json" CACHE FILEPATH
    "Shared ${operator} cases used by all SDKs in this comparison")
  get_filename_component(_tools "${InfiniOps_PROVIDER_ASSEMBLER}" DIRECTORY)
  set(_contract "${InfiniOps_CONTRACT_DIR}/${operator}.contract.json")
  set(_runner "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/generate_cuda_component_cases.py")
  set(_cases "${CMAKE_CURRENT_BINARY_DIR}/cases.inc")
  include("${CMAKE_CURRENT_FUNCTION_LIST_DIR}/SuiteInputs.cmake")
  infiniops_suite_inputs(_fixture_inputs "${INFINIOPS_VALIDATION_SUITE}")
  add_custom_command(OUTPUT "${_cases}"
    COMMAND "${Python3_EXECUTABLE}" -B "${_runner}" "${_tools}" "${_contract}"
      "${INFINIOPS_VALIDATION_SUITE}" "${_cases}" testing::run_cpu_tensor_cases cpu
    DEPENDS ${_fixture_inputs} "${_runner}" "${_contract}" "${INFINIOPS_VALIDATION_SUITE}"
      "${_tools}/generate_suites.py" "${_tools}/generate_contracts.py"
    VERBATIM)
  set(_target "cpu_${operator}")
  add_executable("${_target}" "${source}" "${_cases}")
  target_include_directories("${_target}" PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
  target_link_libraries("${_target}" PRIVATE InfiniOps::infiniops)
  add_test(NAME "${_target}_installed_sdk" COMMAND "${_target}")
endfunction()
