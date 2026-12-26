cmake_minimum_required(VERSION 3.18)
project(CambriconSumTranspose LANGUAGES CXX)

find_package(InfiniOps CONFIG REQUIRED)
add_executable(cambricon_sum_transpose consumer.cc)
target_compile_features(cambricon_sum_transpose PRIVATE cxx_std_17)
target_include_directories(cambricon_sum_transpose PRIVATE
  "$ENV{NEUWARE_HOME}/include" "${CMAKE_CURRENT_SOURCE_DIR}/../cambricon_common")
target_link_libraries(cambricon_sum_transpose PRIVATE InfiniOps::infiniops
  "$ENV{NEUWARE_HOME}/lib64/libcnrt.so")
