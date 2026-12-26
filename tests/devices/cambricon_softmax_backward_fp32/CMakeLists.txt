cmake_minimum_required(VERSION 3.18)
project(CambriconSoftmaxBackwardFP32 LANGUAGES CXX)

find_package(InfiniOps CONFIG REQUIRED)
add_executable(cambricon_softmax_backward_fp32 consumer.cc)
target_compile_features(cambricon_softmax_backward_fp32 PRIVATE cxx_std_17)
target_include_directories(cambricon_softmax_backward_fp32 PRIVATE
  "$ENV{NEUWARE_HOME}/include" "${CMAKE_CURRENT_SOURCE_DIR}/../cambricon_common")
target_link_libraries(cambricon_softmax_backward_fp32 PRIVATE InfiniOps::infiniops
  "$ENV{NEUWARE_HOME}/lib64/libcnrt.so" "$ENV{NEUWARE_HOME}/lib64/libcnnl.so")
