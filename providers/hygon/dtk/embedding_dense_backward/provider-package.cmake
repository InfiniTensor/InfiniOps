include("${CMAKE_CURRENT_LIST_DIR}/../Runtime.cmake")
infiniops_add_provider_package(NAME hygon_dtk_embedding_dense_backward ROOT "${CMAKE_CURRENT_LIST_DIR}"
 REQUIRES_CONTRACTS indexing/embedding_dense_backward SOURCES embedding_dense_backward.cc LANGUAGES CXX CUDA_RUNTIME dtk
 INCLUDE_DIRS "${_hygon_dtk_include}" LINK_LIBRARIES CUDA::cudart)
infiniops_hygon_dtk_device_code(infiniops_package_hygon_dtk_embedding_dense_backward)
