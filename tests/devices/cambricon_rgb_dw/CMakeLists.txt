cmake_minimum_required(VERSION 3.18)
project(CambriconRgbDw LANGUAGES CXX)

find_package(InfiniOps CONFIG REQUIRED)
add_executable(cambricon_rgb_dw consumer.cc)
target_compile_features(cambricon_rgb_dw PRIVATE cxx_std_17)
target_include_directories(cambricon_rgb_dw PRIVATE
  "$ENV{NEUWARE_HOME}/include" "${CMAKE_CURRENT_SOURCE_DIR}/../cambricon_common")
target_link_libraries(cambricon_rgb_dw PRIVATE InfiniOps::infiniops
  "$ENV{NEUWARE_HOME}/lib64/libcnrt.so" "$ENV{NEUWARE_HOME}/lib64/libcnnl.so")
