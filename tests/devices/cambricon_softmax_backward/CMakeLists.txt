cmake_minimum_required(VERSION 3.18)
project(CambriconSoftmaxBackward LANGUAGES CXX)

find_package(InfiniOps CONFIG REQUIRED)
add_executable(cambricon_softmax_backward consumer.cc)
target_compile_features(cambricon_softmax_backward PRIVATE cxx_std_17)
target_include_directories(cambricon_softmax_backward PRIVATE
  "$ENV{NEUWARE_HOME}/include" "${CMAKE_CURRENT_SOURCE_DIR}/../cambricon_common")
target_link_libraries(cambricon_softmax_backward PRIVATE InfiniOps::infiniops
  "$ENV{NEUWARE_HOME}/lib64/libcnrt.so")
