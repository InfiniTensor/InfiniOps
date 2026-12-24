include("${CMAKE_CURRENT_LIST_DIR}/CudaNative.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/CudaCopy.cmake")
set(_infinitensor_nvidia_slots "${CMAKE_CURRENT_LIST_DIR}/cuda-aten-slots.json")
list(APPEND _profile_lock_inputs "${PROJECT_SOURCE_DIR}/legacy/providers/nvidia/convolution.h")
list(APPEND _infinitensor_slot_arguments --fixed-device-slots Nvidia "${_infinitensor_nvidia_slots}")
list(APPEND _infinitensor_slot_manifests "${_infinitensor_nvidia_slots}")
string(APPEND INFINIOPS_PROFILE_REGISTRATION_DECLARATION
  "\nINFINIOPS_INTERNAL void register_infinitensor_nvidia_native(Registry &);"
  "\nINFINIOPS_INTERNAL void register_infinitensor_nvidia_copy(Registry &);"
  "\nINFINIOPS_INTERNAL void register_infinitensor_nvidia_aten(Registry &);")
string(APPEND INFINIOPS_PROFILE_REGISTRATION_CALL
  "\n    register_infinitensor_nvidia_native(*result);"
  "\n    register_infinitensor_nvidia_copy(*result);"
  "\n    register_infinitensor_nvidia_aten(*result);")

set(INFINIOPS_NVIDIA_INFINILM_ROPE_PINNED_OPS "" CACHE PATH
  "Fixed InfiniOps source for the RotaryEmbeddingInfinilm NVIDIA kernel")
set(INFINIOPS_NVIDIA_COPY_PINNED_OPS "" CACHE PATH
  "Fixed InfiniOps source for the NVIDIA Copy kernel")

function(infiniops_attach_infinitensor_nvidia_bridge target)
  include("${PROJECT_SOURCE_DIR}/providers/nvidia/PinnedInputs.cmake")
  set(_rope_stage "${PROJECT_BINARY_DIR}/generated/infinitensor-nvidia-rope-fixed")
  infiniops_nvidia_stage_kernel_inputs("${INFINIOPS_NVIDIA_INFINILM_ROPE_PINNED_OPS}"
    "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/cuda-native-rope.sha256"
    "${_rope_stage}" "RotaryEmbeddingInfinilm")
  set(_native "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/src/nvidia_native.cu")
  set(_copy "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/src/nvidia_copy.cu")
  set(_copy_stage "${PROJECT_BINARY_DIR}/generated/infinitensor-nvidia-copy-fixed")
  infiniops_nvidia_stage_kernel_inputs("${INFINIOPS_NVIDIA_COPY_PINNED_OPS}"
    "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/nvidia-copy-kernel.sha256" "${_copy_stage}" "Copy")
  set(_copy_wrapper "${PROJECT_SOURCE_DIR}/legacy/frozen/infiniops-f43ba8c/src/native/cuda/ops/copy/kernel.h")
  file(SHA256 "${_copy_wrapper}" _copy_hash)
  if(NOT _copy_hash STREQUAL "bb9c839ce156ae011a19452637a7318cdbeb43d60003443ec68378765eafc77d")
    message(FATAL_ERROR "Fixed InfiniTensor Copy wrapper hash mismatch")
  endif()
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${_copy_wrapper}")
  set_property(SOURCE "${_copy}" PROPERTY INCLUDE_DIRECTORIES
    "${PROJECT_SOURCE_DIR}/legacy/frozen/infiniops-f43ba8c/src;${_copy_stage};${PROJECT_SOURCE_DIR}/providers")
  target_link_libraries(${target} PRIVATE CUDA::cuda_driver)
  target_sources(${target} PRIVATE "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/src/nvidia_aten.cc"
    "${_native}" "${_copy}")
  set_target_properties(${target} PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
  foreach(_package add_v2 gelu mul relu rms_norm sigmoid silu softmax)
    get_target_property(_dir "infiniops_package_nvidia_cuda_${_package}"
      INFINIOPS_NVIDIA_PINNED_INCLUDE_DIR)
    set_property(SOURCE "${_native}" APPEND PROPERTY INCLUDE_DIRECTORIES "${_dir}")
  endforeach()
  set_property(SOURCE "${_native}" APPEND PROPERTY INCLUDE_DIRECTORIES "${_rope_stage}")
endfunction()
