infiniops_add_provider_package(NAME cpu_native_embedding ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS indexing/embedding SOURCES embedding.cc LANGUAGES CXX)
