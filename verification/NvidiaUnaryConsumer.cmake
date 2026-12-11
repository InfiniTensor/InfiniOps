find_package(InfiniOps CONFIG REQUIRED)
find_package(CUDAToolkit REQUIRED)
find_package(Python3 COMPONENTS Interpreter REQUIRED)

function(infiniops_generate_nvidia_component_cases operator runner suite cases)
  if(NOT EXISTS "${suite}" OR IS_DIRECTORY "${suite}")
    message(FATAL_ERROR "Missing shared ${operator} suite: ${suite}")
  endif()
  set(_contract "${InfiniOps_CONTRACT_DIR}/${operator}.contract.json")
  get_filename_component(_tools "${InfiniOps_PROVIDER_ASSEMBLER}" DIRECTORY)
  set(_generate "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/generate_cuda_component_cases.py")
  add_custom_command(OUTPUT "${cases}"
    COMMAND "${Python3_EXECUTABLE}" -B "${_generate}" "${_tools}" "${_contract}"
      "${suite}" "${cases}" "${runner}"
    DEPENDS "${_generate}" "${_contract}" "${suite}"
      "${_tools}/generate_suites.py" "${_tools}/generate_contracts.py"
    VERBATIM)
endfunction()

function(infiniops_add_nvidia_component_consumer operator runner)
  set(INFINIOPS_VALIDATION_SUITE "${InfiniOps_SUITE_DIR}/${operator}.json" CACHE FILEPATH
    "Shared ${operator} cases used by all SDKs in this comparison")
  set(_cases "${CMAKE_CURRENT_BINARY_DIR}/cases.inc")
  infiniops_generate_nvidia_component_cases("${operator}" "${runner}"
    "${INFINIOPS_VALIDATION_SUITE}" "${_cases}")
  set(_target "nvidia_${operator}")
  add_executable("${_target}" main.cc "${_cases}")
  target_include_directories("${_target}" PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
  target_link_libraries("${_target}" PRIVATE InfiniOps::infiniops CUDA::cudart)
  add_test(NAME "${_target}_installed_sdk" COMMAND "${_target}")
endfunction()

function(infiniops_add_nvidia_unary_consumer operator)
  infiniops_add_nvidia_component_consumer("${operator}" "testing::run_nvidia_unary_case")
endfunction()
