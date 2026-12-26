cmake_minimum_required(VERSION 3.20)
project(MetaXPackTN LANGUAGES CXX)
find_package(InfiniOps CONFIG REQUIRED COMPONENTS ProviderSDK)
# Exercise the assembled SDK, including ordinary candidate registration.
add_executable(metax_pack_tn main.cc)
target_compile_features(metax_pack_tn PRIVATE cxx_std_17)
target_link_libraries(metax_pack_tn PRIVATE InfiniOps::infiniops InfiniRT::BackendRuntime)
enable_testing()
add_test(NAME metax_pack_tn COMMAND metax_pack_tn)
