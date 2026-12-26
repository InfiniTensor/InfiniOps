cmake_minimum_required(VERSION 3.18)
project(CambriconCastAccumulate LANGUAGES CXX)
find_package(InfiniOps CONFIG REQUIRED)
add_executable(cast_accumulate main.cc)
target_compile_features(cast_accumulate PRIVATE cxx_std_17)
target_include_directories(cast_accumulate PRIVATE
  "$ENV{NEUWARE_HOME}/include" "${CMAKE_CURRENT_SOURCE_DIR}/../cambricon_common")
target_link_libraries(cast_accumulate PRIVATE InfiniOps::infiniops
  "$ENV{NEUWARE_HOME}/lib64/libcnrt.so")
