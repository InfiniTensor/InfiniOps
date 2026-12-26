cmake_minimum_required(VERSION 3.18)
project(CambriconConv2d LANGUAGES CXX)

find_package(InfiniOps CONFIG REQUIRED)
add_executable(cambricon_conv2d consumer.cc)
target_compile_features(cambricon_conv2d PRIVATE cxx_std_17)
target_include_directories(cambricon_conv2d PRIVATE
  "$ENV{NEUWARE_HOME}/include" "${CMAKE_CURRENT_SOURCE_DIR}/../cambricon_common")
target_link_libraries(cambricon_conv2d PRIVATE InfiniOps::infiniops
  "$ENV{NEUWARE_HOME}/lib64/libcnrt.so")

# Backward is an independent contract. The forward-only SDK must remain usable.
if(INFINIOPS_TEST_CONVOLUTION_BACKWARD)
  add_executable(cambricon_conv2d_backward backward.cc)
  target_compile_features(cambricon_conv2d_backward PRIVATE cxx_std_17)
  target_include_directories(cambricon_conv2d_backward PRIVATE
    "$ENV{NEUWARE_HOME}/include" "${CMAKE_CURRENT_SOURCE_DIR}/../cambricon_common")
  target_link_libraries(cambricon_conv2d_backward PRIVATE InfiniOps::infiniops
    "$ENV{NEUWARE_HOME}/lib64/libcnrt.so")
endif()
