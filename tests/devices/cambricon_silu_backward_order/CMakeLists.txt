cmake_minimum_required(VERSION 3.18)
project(CambriconSiluBackwardOrder LANGUAGES CXX)

find_package(InfiniOps CONFIG REQUIRED)
add_executable(cambricon_silu_backward_order consumer.cc)
target_compile_features(cambricon_silu_backward_order PRIVATE cxx_std_17)
target_include_directories(cambricon_silu_backward_order PRIVATE
  "$ENV{NEUWARE_HOME}/include" "${CMAKE_CURRENT_SOURCE_DIR}/../cambricon_common")
target_link_libraries(cambricon_silu_backward_order PRIVATE InfiniOps::infiniops
  "$ENV{NEUWARE_HOME}/lib64/libcnrt.so" "$ENV{NEUWARE_HOME}/lib64/libcnnl.so")
