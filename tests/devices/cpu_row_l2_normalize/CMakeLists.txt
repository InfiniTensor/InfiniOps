cmake_minimum_required(VERSION 3.20)
project(InfiniOpsCpuRowL2NormalizeConformance LANGUAGES CXX)

find_package(InfiniOps CONFIG REQUIRED)
find_package(Python3 COMPONENTS Interpreter REQUIRED)
get_filename_component(_tools "${InfiniOps_PROVIDER_ASSEMBLER}" DIRECTORY)
set(_contract "${InfiniOps_CONTRACT_DIR}/row_l2_normalize.contract.json")
set(_suite "${InfiniOps_SUITE_DIR}/row_l2_normalize.json")
set(_suite_source "${CMAKE_CURRENT_BINARY_DIR}/public_suite.cc")
add_custom_command(OUTPUT "${_suite_source}"
  COMMAND "${Python3_EXECUTABLE}" -B "${_tools}/generate_suites.py"
    --contracts "${_contract}" --suites "${_suite}" --output "${_suite_source}"
  DEPENDS "${_contract}" "${_suite}" "${_tools}/generate_suites.py"
  VERBATIM)
add_executable(row_l2_public_suite "${_suite_source}")
target_link_libraries(row_l2_public_suite PRIVATE InfiniOps::infiniops)
add_executable(row_l2_protocols main.cc)
target_link_libraries(row_l2_protocols PRIVATE InfiniOps::infiniops ${CMAKE_DL_LIBS})
enable_testing()
add_test(NAME row_l2_public_suite_installed_sdk COMMAND row_l2_public_suite)
add_test(NAME row_l2_protocols_installed_sdk COMMAND row_l2_protocols)
