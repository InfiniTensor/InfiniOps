cmake_minimum_required(VERSION 3.20)
project(CambriconDenseZero LANGUAGES CXX)
enable_testing()
find_package(InfiniOps CONFIG REQUIRED COMPONENTS Modern)
add_executable(dense_zero main.cc)
target_compile_features(dense_zero PRIVATE cxx_std_17)
target_include_directories(dense_zero PRIVATE
  "$ENV{NEUWARE_HOME}/include" "${CMAKE_CURRENT_SOURCE_DIR}/../cambricon_common")
target_link_libraries(dense_zero PRIVATE InfiniOps::infiniops
  "$ENV{NEUWARE_HOME}/lib64/libcnrt.so")
add_test(NAME cambricon_dense_zero COMMAND dense_zero)
