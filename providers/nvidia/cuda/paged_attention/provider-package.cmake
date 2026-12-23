if(NOT InfiniRT_WITH_NVIDIA)
  message(FATAL_ERROR "CUDA paged attention requires NVIDIA InfiniRT")
endif()
infiniops_add_provider_package(NAME nvidia_cuda_paged_attention ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS attention/flash_attn_varlen_func_v2 attention/attention_with_kv_cache_v2
    attention/reshape_and_cache_flash_v2
  PRIVATE_HEADERS ../../../common/cuda_style/paged_attention/plan.h
    ../../../common/cuda_style/paged_attention/submit.cuh ../training_backend.h ../common/checked_context.cuh
  SOURCES paged.cu LANGUAGES CUDA LINK_LIBRARIES CUDA::cudart CUDA::cuda_driver)
