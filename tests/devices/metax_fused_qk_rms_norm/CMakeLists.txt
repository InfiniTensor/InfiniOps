cmake_minimum_required(VERSION 3.20)
project(MetaxFusedQkRmsNormConformance LANGUAGES CXX)

find_package(InfiniOps CONFIG REQUIRED)
get_target_property(_runtime InfiniOps::infiniops INFINIOPS_CUDA_RUNTIME)
if(NOT _runtime STREQUAL "maca" OR NOT TARGET InfiniRT::BackendRuntime)
  message(FATAL_ERROR "Select an installed MACA InfiniOps SDK")
endif()

add_executable(metax_fused_qk_rms_norm main.cc)
target_compile_features(metax_fused_qk_rms_norm PRIVATE cxx_std_17)
target_link_libraries(metax_fused_qk_rms_norm PRIVATE InfiniOps::infiniops InfiniRT::BackendRuntime)
enable_testing()
add_test(NAME metax_fused_qk_rms_norm COMMAND metax_fused_qk_rms_norm)
