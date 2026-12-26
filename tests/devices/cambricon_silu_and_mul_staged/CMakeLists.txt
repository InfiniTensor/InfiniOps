cmake_minimum_required(VERSION 3.18)
project(CambriconSiluAndMulStaged LANGUAGES CXX)

find_package(InfiniOps CONFIG REQUIRED)
add_executable(cambricon_silu_and_mul_staged consumer.cc)
target_compile_features(cambricon_silu_and_mul_staged PRIVATE cxx_std_17)
target_include_directories(cambricon_silu_and_mul_staged PRIVATE "$ENV{NEUWARE_HOME}/include")
target_link_libraries(cambricon_silu_and_mul_staged PRIVATE InfiniOps::infiniops
  "$ENV{NEUWARE_HOME}/lib64/libcnrt.so")
