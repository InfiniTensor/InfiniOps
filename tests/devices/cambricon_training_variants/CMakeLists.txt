cmake_minimum_required(VERSION 3.18)
project(CambriconTrainingVariants LANGUAGES CXX)

find_package(InfiniOps CONFIG REQUIRED)
add_executable(cambricon_training_variants consumer.cc)
target_compile_features(cambricon_training_variants PRIVATE cxx_std_17)
target_include_directories(cambricon_training_variants PRIVATE
  "$ENV{NEUWARE_HOME}/include" "${CMAKE_CURRENT_SOURCE_DIR}/../cambricon_common")
target_link_libraries(cambricon_training_variants PRIVATE InfiniOps::infiniops
  "$ENV{NEUWARE_HOME}/lib64/libcnrt.so")
