cmake_minimum_required(VERSION 3.18)
project(CambriconOrderedRmsTraining LANGUAGES CXX)

find_package(InfiniOps CONFIG REQUIRED)
add_executable(cambricon_ordered_rms_training consumer.cc)
target_compile_features(cambricon_ordered_rms_training PRIVATE cxx_std_17)
target_include_directories(cambricon_ordered_rms_training PRIVATE
  "$ENV{NEUWARE_HOME}/include" "${CMAKE_CURRENT_SOURCE_DIR}/../cambricon_common")
target_link_libraries(cambricon_ordered_rms_training PRIVATE InfiniOps::infiniops
  "$ENV{NEUWARE_HOME}/lib64/libcnrt.so")
add_executable(ordered_rms_metadata metadata.cc)
target_compile_features(ordered_rms_metadata PRIVATE cxx_std_17)
target_link_libraries(ordered_rms_metadata PRIVATE InfiniOps::infiniops)
