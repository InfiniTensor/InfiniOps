cmake_minimum_required(VERSION 3.20)
project(MetaxSafeSoftmaxConformance LANGUAGES CXX)

find_package(InfiniOps CONFIG REQUIRED COMPONENTS Modern)
get_target_property(_runtime InfiniOps::infiniops INFINIOPS_CUDA_RUNTIME)
if(NOT _runtime STREQUAL "maca" OR NOT TARGET InfiniRT::BackendRuntime)
  message(FATAL_ERROR "Select an installed MACA InfiniOps SDK")
endif()

add_executable(metax_safe_softmax main.cc)
target_compile_features(metax_safe_softmax PRIVATE cxx_std_17)
target_link_libraries(metax_safe_softmax PRIVATE InfiniOps::infiniops InfiniRT::BackendRuntime)
enable_testing()
add_test(NAME metax_safe_softmax COMMAND metax_safe_softmax)
