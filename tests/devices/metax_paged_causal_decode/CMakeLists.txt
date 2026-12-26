cmake_minimum_required(VERSION 3.20)
project(MetaxPagedCausalDecodeConformance LANGUAGES CXX)

find_package(InfiniOps CONFIG REQUIRED COMPONENTS Modern)
get_target_property(_runtime InfiniOps::infiniops INFINIOPS_CUDA_RUNTIME)
if(NOT _runtime STREQUAL "maca" OR NOT TARGET InfiniRT::BackendRuntime)
  message(FATAL_ERROR "Select an installed MACA InfiniOps SDK")
endif()

add_executable(metax_paged_causal_decode main.cc)
target_compile_features(metax_paged_causal_decode PRIVATE cxx_std_17)
target_link_libraries(metax_paged_causal_decode PRIVATE InfiniOps::infiniops InfiniRT::BackendRuntime)
enable_testing()
add_test(NAME metax_paged_causal_decode COMMAND metax_paged_causal_decode)
