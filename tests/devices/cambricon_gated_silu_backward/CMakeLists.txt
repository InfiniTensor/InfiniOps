cmake_minimum_required(VERSION 3.18)
project(CambriconGatedSiluBackward LANGUAGES CXX)

find_package(InfiniOps CONFIG REQUIRED)
add_executable(cambricon_gated_silu_backward consumer.cc)
target_compile_features(cambricon_gated_silu_backward PRIVATE cxx_std_17)
target_include_directories(cambricon_gated_silu_backward PRIVATE
  "$ENV{NEUWARE_HOME}/include" "${CMAKE_CURRENT_SOURCE_DIR}/../cambricon_common")
target_link_libraries(cambricon_gated_silu_backward PRIVATE InfiniOps::infiniops
  "$ENV{NEUWARE_HOME}/lib64/libcnrt.so" "$ENV{NEUWARE_HOME}/lib64/libcnnl.so")
