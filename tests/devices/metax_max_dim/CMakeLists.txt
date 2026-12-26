cmake_minimum_required(VERSION 3.20)
project(MetaxMaxDimConformance LANGUAGES CXX)

find_package(InfiniOps CONFIG REQUIRED COMPONENTS Modern)
get_target_property(_runtime InfiniOps::infiniops INFINIOPS_CUDA_RUNTIME)
if(NOT _runtime STREQUAL "maca" OR NOT TARGET InfiniRT::BackendRuntime)
  message(FATAL_ERROR "Select an installed MACA InfiniOps SDK")
endif()

add_executable(metax_max_dim main.cc)
target_compile_features(metax_max_dim PRIVATE cxx_std_17)
target_link_libraries(metax_max_dim PRIVATE InfiniOps::infiniops InfiniRT::BackendRuntime)
enable_testing()
add_test(NAME metax_max_dim COMMAND metax_max_dim)
