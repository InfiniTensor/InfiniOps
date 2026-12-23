infiniops_add_provider_package(
  NAME nvidia_cuda_batch_norm_inference
  ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS normalization/batch_norm_inference
  SOURCES batch_norm_inference.cc submission.cu
  LANGUAGES CXX CUDA
  LINK_LIBRARIES CUDA::cudart)
