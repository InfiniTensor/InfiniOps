cmake_minimum_required(VERSION 3.20)
project(MetaxLoraConformance LANGUAGES CXX)
find_package(InfiniOps CONFIG REQUIRED COMPONENTS ProviderSDK)
add_executable(metax_lora_linear main.cc)
target_link_libraries(metax_lora_linear PRIVATE InfiniOps::infiniops InfiniRT::BackendRuntime)
infiniops_attach_provider(TARGET metax_lora_linear ROOT
  "${CMAKE_CURRENT_LIST_DIR}/../../../providers/metax/maca/lora_linear")
enable_testing()
add_test(NAME metax_lora_linear COMMAND metax_lora_linear)
