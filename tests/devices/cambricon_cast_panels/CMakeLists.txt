cmake_minimum_required(VERSION 3.18)
project(CambriconCastPanels LANGUAGES CXX)
find_package(InfiniOps CONFIG REQUIRED)
add_executable(cast_panels main.cc)
target_compile_features(cast_panels PRIVATE cxx_std_17)
target_include_directories(cast_panels PRIVATE
  "$ENV{NEUWARE_HOME}/include" "${CMAKE_CURRENT_SOURCE_DIR}/../cambricon_common")
target_link_libraries(cast_panels PRIVATE InfiniOps::infiniops
  "$ENV{NEUWARE_HOME}/lib64/libcnrt.so")
