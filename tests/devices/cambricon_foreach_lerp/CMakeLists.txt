cmake_minimum_required(VERSION 3.18)
project(CambriconForeachLerpConformance LANGUAGES CXX)
find_package(InfiniOps CONFIG REQUIRED COMPONENTS Modern)
add_executable(cambricon_foreach_lerp consumer.cc)
target_compile_features(cambricon_foreach_lerp PRIVATE cxx_std_17)
target_include_directories(cambricon_foreach_lerp PRIVATE
  "$ENV{NEUWARE_HOME}/include" "${CMAKE_CURRENT_SOURCE_DIR}/../cambricon_common")
target_link_libraries(cambricon_foreach_lerp PRIVATE InfiniOps::infiniops
  "$ENV{NEUWARE_HOME}/lib64/libcnrt.so")
