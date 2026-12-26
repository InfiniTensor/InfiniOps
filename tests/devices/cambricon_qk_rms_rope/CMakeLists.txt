cmake_minimum_required(VERSION 3.18)
project(CambriconQkRmsRope LANGUAGES CXX)
find_package(InfiniOps CONFIG REQUIRED)
add_executable(qk_rms_rope main.cc)
target_compile_features(qk_rms_rope PRIVATE cxx_std_17)
target_include_directories(qk_rms_rope PRIVATE
  "$ENV{NEUWARE_HOME}/include" "${CMAKE_CURRENT_SOURCE_DIR}/../cambricon_common")
target_link_libraries(qk_rms_rope PRIVATE InfiniOps::infiniops
  "$ENV{NEUWARE_HOME}/lib64/libcnrt.so")
