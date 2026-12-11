set(_infinitensor_cpu_slots "${CMAKE_CURRENT_LIST_DIR}/cpu-aten-slots.json")
list(APPEND _infinitensor_slot_arguments --fixed-cpu-slots "${_infinitensor_cpu_slots}")
list(APPEND _infinitensor_slot_manifests "${_infinitensor_cpu_slots}")
set(_infinitensor_dispatch_operators
  Add AvgPool2d Cat Clip Convolution ExpandCopy Gelu Hardsigmoid Matmul
  MaxPool2dWithIndices Mean Mul NativeBatchNorm PermuteCopy Relu RmsNorm
  Sigmoid Silu SliceCopy Softmax)
set(INFINIOPS_PROFILE_REGISTRATION_DECLARATION
  "INFINIOPS_INTERNAL void register_infinitensor_cpu_aten(Registry &);")
set(INFINIOPS_PROFILE_REGISTRATION_CALL "    register_infinitensor_cpu_aten(*result);")

function(infiniops_attach_infinitensor_cpu_aten_bridge target)
  set(_native "${PROJECT_SOURCE_DIR}/legacy/providers/cpu")
  # Use the byte-copy submission directly because the fixed RT predates Bool.
  target_sources(${target} PRIVATE
    "${PROJECT_SOURCE_DIR}/providers/cpu/native/cat/submission.cc"
    "${_infinitensor_legacy_root}/src/cpu_aten.cc"
    "${_infinitensor_legacy_root}/src/cpu_native_mul.cc"
    "${_infinitensor_legacy_root}/src/cpu_shared.cc"
    "${_native}/add.cc" "${_native}/cat.cc" "${_native}/relu.cc"
    "${_native}/rms_norm.cc" "${_native}/silu.cc")
  if(INFINIOPS_ENABLE_INFINITENSOR_METAX_ATEN)
    set_property(SOURCE "${_infinitensor_legacy_root}/src/cpu_aten.cc"
      "${_infinitensor_legacy_root}/src/cpu_shared.cc"
      APPEND PROPERTY COMPILE_DEFINITIONS INFINIOPS_FIXED_CPU_ATEN_ROUTES=1)
    set_property(SOURCE "${_infinitensor_legacy_root}/src/cpu_native_mul.cc"
      "${_native}/add.cc" "${_native}/cat.cc" "${_native}/relu.cc"
      "${_native}/rms_norm.cc" "${_native}/silu.cc"
      APPEND PROPERTY COMPILE_DEFINITIONS INFINIOPS_FIXED_CPU_NATIVE_ROUTES=1)
  endif()
  find_package(OpenMP REQUIRED COMPONENTS CXX)
  target_link_libraries(${target} PRIVATE OpenMP::OpenMP_CXX)
  target_compile_definitions(${target} PRIVATE WITH_CPU=1)
endfunction()
