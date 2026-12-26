cmake_minimum_required(VERSION 3.18)
project(CambriconSiluCropped LANGUAGES CXX)

find_package(InfiniOps CONFIG REQUIRED)
add_executable(cambricon_silu_cropped consumer.cc)
target_compile_features(cambricon_silu_cropped PRIVATE cxx_std_17)
target_include_directories(cambricon_silu_cropped PRIVATE
  "$ENV{NEUWARE_HOME}/include" "${CMAKE_CURRENT_SOURCE_DIR}/../cambricon_common")
target_link_libraries(cambricon_silu_cropped PRIVATE InfiniOps::infiniops
  "$ENV{NEUWARE_HOME}/lib64/libcnrt.so")
add_test(NAME cambricon_silu_cropped COMMAND cambricon_silu_cropped)
