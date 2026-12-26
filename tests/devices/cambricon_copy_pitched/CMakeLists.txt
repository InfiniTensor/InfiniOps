cmake_minimum_required(VERSION 3.20)
project(CambriconCopyPitched LANGUAGES CXX)
find_package(InfiniOps CONFIG REQUIRED COMPONENTS Modern)
add_executable(copy_pitched main.cc)
target_compile_features(copy_pitched PRIVATE cxx_std_17)
target_include_directories(copy_pitched PRIVATE
  "$ENV{NEUWARE_HOME}/include" "${CMAKE_CURRENT_SOURCE_DIR}/../cambricon_common")
target_link_libraries(copy_pitched PRIVATE InfiniOps::infiniops
  "$ENV{NEUWARE_HOME}/lib64/libcnrt.so")
add_test(NAME cambricon_copy_pitched COMMAND copy_pitched)
