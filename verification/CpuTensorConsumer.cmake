find_package(InfiniOps CONFIG REQUIRED)
find_package(Python3 COMPONENTS Interpreter REQUIRED)

function(infiniops_add_cpu_tensor_consumer operator)
  set(INFINIOPS_VALIDATION_SUITE "${InfiniOps_SUITE_DIR}/${operator}.json" CACHE FILEPATH
    "Shared ${operator} cases used by all SDKs in this comparison")
  get_filename_component(_tools "${InfiniOps_PROVIDER_ASSEMBLER}" DIRECTORY)
  set(_contract "${InfiniOps_CONTRACT_DIR}/${operator}.contract.json")
  set(_runner "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/generate_cuda_component_cases.py")
  set(_cases "${CMAKE_CURRENT_BINARY_DIR}/cases.inc")
  add_custom_command(OUTPUT "${_cases}"
    COMMAND "${Python3_EXECUTABLE}" -B "${_runner}" "${_tools}" "${_contract}"
      "${INFINIOPS_VALIDATION_SUITE}" "${_cases}" testing::run_cpu_tensor_cases cpu
    DEPENDS "${_runner}" "${_contract}" "${INFINIOPS_VALIDATION_SUITE}"
      "${_tools}/generate_suites.py" "${_tools}/generate_contracts.py"
    VERBATIM)
  set(_target "cpu_${operator}")
  add_executable("${_target}" main.cc "${_cases}")
  target_include_directories("${_target}" PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
  target_link_libraries("${_target}" PRIVATE InfiniOps::infiniops)
  add_test(NAME "${_target}_installed_sdk" COMMAND "${_target}")
endfunction()
