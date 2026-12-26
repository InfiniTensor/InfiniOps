cmake_minimum_required(VERSION 3.18)
project(CambriconOffsetRmsTraining LANGUAGES CXX)

find_package(InfiniOps CONFIG REQUIRED)
add_executable(cambricon_offset_rms_training consumer.cc)
target_compile_features(cambricon_offset_rms_training PRIVATE cxx_std_17)
target_include_directories(cambricon_offset_rms_training PRIVATE
  "$ENV{NEUWARE_HOME}/include" "${CMAKE_CURRENT_SOURCE_DIR}/../cambricon_common")
target_link_libraries(cambricon_offset_rms_training PRIVATE InfiniOps::infiniops
  "$ENV{NEUWARE_HOME}/lib64/libcnrt.so")
