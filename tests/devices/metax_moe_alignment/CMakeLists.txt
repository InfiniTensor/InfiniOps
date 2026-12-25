cmake_minimum_required(VERSION 3.20)
project(MetaxMoeAlignmentConformance LANGUAGES CXX)

if(METAX_LINKED_SDK_ROOT AND NOT InfiniRT_METAX_ROOT)
  set(InfiniRT_METAX_ROOT "${METAX_LINKED_SDK_ROOT}")
endif()
find_package(InfiniOps CONFIG REQUIRED)
find_package(Python3 REQUIRED COMPONENTS Interpreter)
option(INFINIOPS_METAX_MOE_TEST_INSTALLED "Test the public routes of an SDK with MoE alignment installed" OFF)

set(_root "${CMAKE_CURRENT_LIST_DIR}/../../..")
set(_suite "${_root}/suites/moe/moe_align_block_size.json")
set(_cases "${CMAKE_CURRENT_BINARY_DIR}/moe_alignment_cases.inc")
add_custom_command(OUTPUT "${_cases}"
  COMMAND "${Python3_EXECUTABLE}" -B "${CMAKE_CURRENT_LIST_DIR}/generate_cases.py"
    "${_suite}" "${_cases}"
  DEPENDS "${_suite}" "${CMAKE_CURRENT_LIST_DIR}/generate_cases.py"
  VERBATIM)

add_executable(metax_moe_alignment_conformance consumer.cc "${_cases}")
target_compile_features(metax_moe_alignment_conformance PRIVATE cxx_std_17)
target_include_directories(metax_moe_alignment_conformance PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
target_include_directories(metax_moe_alignment_conformance SYSTEM PRIVATE "${METAX_LINKED_SDK_ROOT}/include")
if(INFINIOPS_METAX_MOE_TEST_INSTALLED)
  target_compile_definitions(metax_moe_alignment_conformance PRIVATE INFINIOPS_METAX_MOE_TEST_INSTALLED)
  target_link_libraries(metax_moe_alignment_conformance PRIVATE InfiniOps::infiniops
    "${METAX_LINKED_SDK_ROOT}/lib/libmcruntime.so")
else()
  include("${_root}/legacy/providers/metax/extensions/moe/provider-package.cmake")
  infiniops_assemble_provider_packages(TARGET metax_moe_alignment_conformance PACKAGES infiniops_package_metax_moe)
endif()
