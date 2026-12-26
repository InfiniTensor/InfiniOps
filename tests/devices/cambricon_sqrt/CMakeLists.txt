cmake_minimum_required(VERSION 3.18)
project(CambriconSqrtConformance LANGUAGES CXX)
find_package(InfiniOps CONFIG REQUIRED COMPONENTS Modern)
add_executable(cambricon_sqrt consumer.cc)
target_compile_features(cambricon_sqrt PRIVATE cxx_std_17)
target_include_directories(cambricon_sqrt PRIVATE
  "$ENV{NEUWARE_HOME}/include" "${CMAKE_CURRENT_SOURCE_DIR}/../cambricon_common")
target_link_libraries(cambricon_sqrt PRIVATE InfiniOps::infiniops
  "$ENV{NEUWARE_HOME}/lib64/libcnrt.so")
