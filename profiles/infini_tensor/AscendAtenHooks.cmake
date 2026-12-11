if(INFINIOPS_ENABLE_INFINITENSOR_GENERATED_ATEN AND NOT INFINIOPS_ENABLE_INFINITENSOR_ASCEND_ATEN)
  message(FATAL_ERROR "The fixed Torch and Ascend Torch NPU recipes use separate SDK prefixes")
endif()
list(APPEND _profile_platform_packages ascend/torch_npu/max_pool2d)
