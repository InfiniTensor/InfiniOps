cmake_minimum_required(VERSION 3.18)
project(FrozenRmsTraining LANGUAGES CXX)

find_package(InfiniOps CONFIG REQUIRED)
enable_testing()
add_executable(frozen_rms_metadata metadata.cc)
target_link_libraries(frozen_rms_metadata PRIVATE InfiniOps::infiniops)
add_test(NAME frozen_rms_metadata COMMAND frozen_rms_metadata)
if(InfiniRT_WITH_CAMBRICON)
  add_executable(cambricon_frozen_rms_training consumer.cc)
  target_include_directories(cambricon_frozen_rms_training PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/../cambricon_common")
  target_link_libraries(cambricon_frozen_rms_training PRIVATE InfiniOps::infiniops InfiniRT::BackendRuntime)
endif()
