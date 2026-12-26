cmake_minimum_required(VERSION 3.20)
project(MetaxCopyConformance LANGUAGES CXX)

find_package(InfiniOps CONFIG REQUIRED COMPONENTS Modern)
get_target_property(_runtime InfiniOps::infiniops INFINIOPS_CUDA_RUNTIME)
if(NOT _runtime STREQUAL "maca" OR NOT TARGET InfiniRT::BackendRuntime)
  message(FATAL_ERROR "Select an installed MACA InfiniOps SDK")
endif()

add_executable(metax_copy main.cc)
target_link_libraries(metax_copy PRIVATE InfiniOps::infiniops InfiniRT::BackendRuntime)
enable_testing()
add_test(NAME metax_copy_installed_sdk COMMAND metax_copy)
