cmake_minimum_required(VERSION 3.18)
project(CambriconGatedDelta LANGUAGES CXX)
find_package(InfiniOps CONFIG REQUIRED)
add_executable(cambricon_gated_delta main.cc)
target_compile_features(cambricon_gated_delta PRIVATE cxx_std_17)
target_include_directories(cambricon_gated_delta PRIVATE
  "$ENV{NEUWARE_HOME}/include" "${CMAKE_CURRENT_SOURCE_DIR}/../cambricon_common")
target_link_libraries(cambricon_gated_delta PRIVATE InfiniOps::infiniops
  "$ENV{NEUWARE_HOME}/lib64/libcnrt.so")
