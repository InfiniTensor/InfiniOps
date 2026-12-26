cmake_minimum_required(VERSION 3.18)
project(CambriconCastDense LANGUAGES CXX)
find_package(InfiniOps CONFIG REQUIRED)
add_executable(cast_dense main.cc)
target_compile_features(cast_dense PRIVATE cxx_std_17)
target_include_directories(cast_dense PRIVATE
  "$ENV{NEUWARE_HOME}/include" "${CMAKE_CURRENT_SOURCE_DIR}/../cambricon_common")
target_link_libraries(cast_dense PRIVATE InfiniOps::infiniops
  "$ENV{NEUWARE_HOME}/lib64/libcnrt.so")
