cmake_minimum_required(VERSION 3.20)
project(MetaxBatchNormBackwardConformance LANGUAGES CXX)

find_package(InfiniOps CONFIG REQUIRED COMPONENTS ProviderSDK)
if(NOT CMAKE_CXX_COMPILER MATCHES "mxcc")
  message(FATAL_ERROR "Select mxcc for the MetaX BatchNormBackward kernel tests")
endif()
add_executable(metax_batch_norm_backward main.cc)
target_link_libraries(metax_batch_norm_backward PRIVATE InfiniOps::infiniops InfiniRT::BackendRuntime)
infiniops_attach_provider(TARGET metax_batch_norm_backward
  ROOT "${CMAKE_CURRENT_LIST_DIR}/../../../providers/metax/maca/batch_norm_training")
enable_testing()
add_test(NAME metax_batch_norm_backward COMMAND metax_batch_norm_backward)
