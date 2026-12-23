cmake_minimum_required(VERSION 3.20)
project(InfiniOpsCpuSiluAndMulConformance LANGUAGES CXX)
find_package(InfiniOps CONFIG REQUIRED)
find_package(Python3 COMPONENTS Interpreter REQUIRED)
set(_suite "${InfiniOps_SUITE_DIR}/silu_and_mul.json")
set(_cases "${CMAKE_CURRENT_BINARY_DIR}/cases.inc")
get_filename_component(_tools "${InfiniOps_PROVIDER_ASSEMBLER}" DIRECTORY)
set(_generate "${CMAKE_CURRENT_SOURCE_DIR}/../packed_silu_common/generate_cases.py")
add_custom_command(OUTPUT "${_cases}"
  COMMAND "${Python3_EXECUTABLE}" -B "${_generate}" "${_tools}" "${_suite}" "${_cases}"
  DEPENDS "${_generate}" "${_suite}" "${_tools}/generate_suites.py"
  VERBATIM)
add_executable(cpu_silu_and_mul main.cc "${_cases}")
target_include_directories(cpu_silu_and_mul PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
target_link_libraries(cpu_silu_and_mul PRIVATE InfiniOps::infiniops ${CMAKE_DL_LIBS})
enable_testing()
add_test(NAME cpu_silu_and_mul_installed_sdk COMMAND cpu_silu_and_mul)
