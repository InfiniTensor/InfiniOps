cmake_minimum_required(VERSION 3.20)
project(MetaxScaledMaskedSoftmaxConformance LANGUAGES CXX)

find_package(InfiniOps CONFIG REQUIRED)
get_target_property(_runtime InfiniOps::infiniops INFINIOPS_CUDA_RUNTIME)
if(NOT _runtime STREQUAL "maca" OR NOT TARGET InfiniRT::BackendRuntime)
  message(FATAL_ERROR "Select an installed MACA InfiniOps SDK")
endif()

add_executable(metax_scaled_masked_softmax main.cc wave.cc)
target_compile_features(metax_scaled_masked_softmax PRIVATE cxx_std_17)
target_link_libraries(metax_scaled_masked_softmax PRIVATE InfiniOps::infiniops InfiniRT::BackendRuntime)
enable_testing()
add_test(NAME metax_scaled_masked_softmax COMMAND metax_scaled_masked_softmax)
