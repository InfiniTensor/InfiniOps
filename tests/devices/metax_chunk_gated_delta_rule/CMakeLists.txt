cmake_minimum_required(VERSION 3.20)
project(MetaxChunkDeltaConformance LANGUAGES CXX)

find_package(InfiniOps CONFIG REQUIRED)
get_target_property(_runtime InfiniOps::infiniops INFINIOPS_CUDA_RUNTIME)
if(NOT _runtime STREQUAL "maca" OR NOT TARGET InfiniRT::BackendRuntime)
  message(FATAL_ERROR "Select an installed MACA InfiniOps SDK")
endif()

add_executable(metax_chunk_gated_delta_rule main.cc)
target_link_libraries(metax_chunk_gated_delta_rule PRIVATE InfiniOps::infiniops InfiniRT::BackendRuntime)
enable_testing()
add_test(NAME metax_chunk_gated_delta_rule_installed_sdk COMMAND metax_chunk_gated_delta_rule)
