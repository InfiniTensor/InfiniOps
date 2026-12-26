cmake_minimum_required(VERSION 3.18)
project(CambriconPackedRope LANGUAGES CXX)
find_package(InfiniOps CONFIG REQUIRED)
add_executable(packed_rope main.cc)
target_compile_features(packed_rope PRIVATE cxx_std_17)
target_include_directories(packed_rope PRIVATE
  "$ENV{NEUWARE_HOME}/include" "${CMAKE_CURRENT_SOURCE_DIR}/../cambricon_common")
target_link_libraries(packed_rope PRIVATE InfiniOps::infiniops
  "$ENV{NEUWARE_HOME}/lib64/libcnrt.so")
