function(infiniops_attach_nvidia target package)
  target_compile_definitions(${target} PRIVATE WITH_NVIDIA=1)
  target_link_libraries(${target} PRIVATE CUDA::cudart CUDA::cublas CUDA::cublasLt CUDA::cuda_driver)
  set_target_properties(${target} PROPERTIES CUDA_STANDARD 17 CUDA_STANDARD_REQUIRED ON)
  separate_arguments(_omp NATIVE_COMMAND "${OpenMP_CXX_FLAGS}")
  foreach(_flag IN LISTS _omp)
    target_compile_options(${target} PRIVATE "$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=${_flag}>")
  endforeach()
  file(GLOB_RECURSE _native CONFIGURE_DEPENDS "${package}/src/native/cuda/nvidia/*.cu")
  list(FILTER _native EXCLUDE REGEX "/ops/w4_marlin/")
  # A provider may prepare a child through the public compatibility entry
  # (Cat -> Copy). Helpers compiled as separate TUs need complete bindings too.
  set_source_files_properties(${_native} PROPERTIES
    COMPILE_OPTIONS "--pre-include=infini/ops/compat/generated.h")
  target_sources(${target} PRIVATE ${_native})
  include("${PROJECT_SOURCE_DIR}/cmake/NvidiaFlash.cmake")
  infiniops_attach_flash(${target} "${package}")
  include("${PROJECT_SOURCE_DIR}/cmake/NvidiaMarlin.cmake")
  infiniops_attach_marlin(${target} "${package}")
  set(INFINIOPS_TVM_FFI_ROOT "" CACHE PATH "Pinned apache-tvm-ffi package root")
  set(INFINIOPS_SAMPLING_LIBRARY "" CACHE FILEPATH "Pinned FlashInfer sampling.so")
  if(NOT EXISTS "${INFINIOPS_TVM_FFI_ROOT}/include/tvm/ffi/function.h"
      OR NOT EXISTS "${INFINIOPS_TVM_FFI_ROOT}/lib/libtvm_ffi.so"
      OR NOT EXISTS "${INFINIOPS_SAMPLING_LIBRARY}")
    message(FATAL_ERROR "The LM NVIDIA recipe requires fixed TVM FFI headers/library and sampling.so")
  endif()
  target_sources(${target} PRIVATE
    "${package}/src/linked/tvm_ffi/nvidia/ops/top_k_top_p_sampling_from_logits/flashinfer.cu")
  target_include_directories(${target} PRIVATE "${INFINIOPS_TVM_FFI_ROOT}/include"
    "${INFINIOPS_TVM_FFI_ROOT}/3rdparty/dlpack/include")
  get_filename_component(_sampling_dir "${INFINIOPS_SAMPLING_LIBRARY}" DIRECTORY)
  get_filename_component(_sampling_name "${INFINIOPS_SAMPLING_LIBRARY}" NAME)
  if(NOT _sampling_name STREQUAL "sampling.so")
    message(FATAL_ERROR "The original LM packager requires the fixed sampling.so basename")
  endif()
  # These extension DSOs have no SONAME. An absolute link item would bake the
  # build host's artifact path into DT_NEEDED and break relocated LM wheels.
  target_link_directories(${target} PRIVATE "${INFINIOPS_TVM_FFI_ROOT}/lib" "${_sampling_dir}")
  target_link_libraries(${target} PRIVATE "-l:libtvm_ffi.so"
    "-Wl,--push-state,--no-as-needed" "-l:sampling.so" "-Wl,--pop-state")
  set_property(TARGET ${target} APPEND PROPERTY BUILD_RPATH "${INFINIOPS_TVM_FFI_ROOT}/lib" "${_sampling_dir}")
  set_target_properties(${target} PROPERTIES INSTALL_RPATH "$ORIGIN")
  install(FILES "${INFINIOPS_TVM_FFI_ROOT}/lib/libtvm_ffi.so" "${INFINIOPS_SAMPLING_LIBRARY}"
    DESTINATION "${CMAKE_INSTALL_LIBDIR}")
endfunction()
