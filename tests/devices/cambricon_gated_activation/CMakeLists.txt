cmake_minimum_required(VERSION 3.18)
project(CambriconGatedActivation LANGUAGES CXX)

find_package(InfiniOps CONFIG REQUIRED)
add_executable(cambricon_gated_activation consumer.cc)
target_compile_features(cambricon_gated_activation PRIVATE cxx_std_17)
target_include_directories(cambricon_gated_activation PRIVATE
  "$ENV{NEUWARE_HOME}/include" "${CMAKE_CURRENT_SOURCE_DIR}/../cambricon_common")
target_link_libraries(cambricon_gated_activation PRIVATE InfiniOps::infiniops
  "$ENV{NEUWARE_HOME}/lib64/libcnrt.so")
