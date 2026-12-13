cmake_minimum_required(VERSION 3.18)
project(InstalledProviderSDKConsumer LANGUAGES CXX)
find_package(InfiniOps CONFIG REQUIRED)
add_executable(provider_consumer main.cc)
infiniops_attach_provider(TARGET provider_consumer SOURCE "${PROVIDER_SOURCE}"
  REQUIRES_CONTRACTS arithmetic/add)
