set(_cuda_native_dispatch "${CMAKE_CURRENT_LIST_DIR}/cuda-native-dispatch.json")
list(APPEND _infinitensor_extra_dispatch_arguments --profile "${_cuda_native_dispatch}")
list(APPEND _infinitensor_extra_dispatch_inputs "${_cuda_native_dispatch}")
list(APPEND _infinitensor_dispatch_operators RotaryEmbeddingInfinilm)
