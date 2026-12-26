cmake_minimum_required(VERSION 3.18)
project(CambriconQkRmsRopePair LANGUAGES CXX)
find_package(InfiniOps CONFIG REQUIRED)
add_executable(qk_rms_rope_pair main.cc)
target_compile_features(qk_rms_rope_pair PRIVATE cxx_std_17)
target_compile_options(qk_rms_rope_pair PRIVATE -ffp-contract=off)
target_include_directories(qk_rms_rope_pair PRIVATE
  "$ENV{NEUWARE_HOME}/include" "${CMAKE_CURRENT_SOURCE_DIR}/../cambricon_common")
target_link_libraries(qk_rms_rope_pair PRIVATE InfiniOps::infiniops
  "$ENV{NEUWARE_HOME}/lib64/libcnrt.so")
