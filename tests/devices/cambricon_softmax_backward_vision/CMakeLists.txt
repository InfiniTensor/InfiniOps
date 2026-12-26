cmake_minimum_required(VERSION 3.18)
project(CambriconSoftmaxBackwardVision LANGUAGES CXX)

find_package(InfiniOps CONFIG REQUIRED)
add_executable(cambricon_softmax_backward_vision consumer.cc)
target_compile_features(cambricon_softmax_backward_vision PRIVATE cxx_std_17)
target_include_directories(cambricon_softmax_backward_vision PRIVATE
  "$ENV{NEUWARE_HOME}/include" "${CMAKE_CURRENT_SOURCE_DIR}/../cambricon_common")
target_link_libraries(cambricon_softmax_backward_vision PRIVATE InfiniOps::infiniops
  "$ENV{NEUWARE_HOME}/lib64/libcnrt.so")
