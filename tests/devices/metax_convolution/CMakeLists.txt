cmake_minimum_required(VERSION 3.20)
project(MetaxConvolutionConformance LANGUAGES CXX)
find_package(InfiniOps CONFIG REQUIRED COMPONENTS ProviderSDK)
add_executable(metax_convolution main.cc)
target_link_libraries(metax_convolution PRIVATE InfiniOps::infiniops InfiniRT::BackendRuntime)
infiniops_attach_provider(TARGET metax_convolution
  ROOT "${CMAKE_CURRENT_LIST_DIR}/../../../providers/metax/maca/convolution")
target_link_options(metax_convolution PRIVATE "-Wl,--wrap=mcLaunchKernel")
