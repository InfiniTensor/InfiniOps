cmake_minimum_required(VERSION 3.18)
project(CambriconAdamwConformance LANGUAGES CXX)
find_package(InfiniOps CONFIG REQUIRED COMPONENTS Modern)
add_executable(cambricon_adamw consumer.cc)
target_compile_features(cambricon_adamw PRIVATE cxx_std_17)
target_include_directories(cambricon_adamw PRIVATE
  "$ENV{NEUWARE_HOME}/include" "${CMAKE_CURRENT_SOURCE_DIR}/../cambricon_common")
target_link_libraries(cambricon_adamw PRIVATE InfiniOps::infiniops
  "$ENV{NEUWARE_HOME}/lib64/libcnrt.so")
