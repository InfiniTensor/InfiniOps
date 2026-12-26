cmake_minimum_required(VERSION 3.20)
project(MetaxSoftmaxBackwardConformance LANGUAGES CXX)

find_package(InfiniOps CONFIG REQUIRED COMPONENTS ProviderSDK)
if(NOT CMAKE_CXX_COMPILER MATCHES "mxcc")
  message(FATAL_ERROR "Select mxcc for the MetaX SoftmaxBackward kernel tests")
endif()
add_executable(metax_softmax_backward main.cc)
target_link_libraries(metax_softmax_backward PRIVATE InfiniOps::infiniops InfiniRT::BackendRuntime)
infiniops_attach_provider(TARGET metax_softmax_backward
  ROOT "${CMAKE_CURRENT_LIST_DIR}/../../../providers/metax/maca/softmax_backward")
target_link_options(metax_softmax_backward PRIVATE "-Wl,--wrap=mcLaunchKernel")
enable_testing()
add_test(NAME metax_softmax_backward COMMAND metax_softmax_backward)
