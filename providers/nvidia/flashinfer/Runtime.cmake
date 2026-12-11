include_guard(GLOBAL)

function(infiniops_attach_flashinfer_sampling_runtime target visibility)
  set(INFINIOPS_TVM_FFI_ROOT "" CACHE PATH "Pinned apache-tvm-ffi package root")
  set(INFINIOPS_SAMPLING_LIBRARY "" CACHE FILEPATH "Pinned FlashInfer sampling.so")
  if(NOT EXISTS "${INFINIOPS_TVM_FFI_ROOT}/include/tvm/ffi/function.h"
      OR NOT EXISTS "${INFINIOPS_TVM_FFI_ROOT}/lib/libtvm_ffi.so"
      OR NOT EXISTS "${INFINIOPS_SAMPLING_LIBRARY}")
    message(FATAL_ERROR "FlashInfer sampling requires fixed TVM FFI headers/library and sampling.so")
  endif()
  get_filename_component(_sampling_dir "${INFINIOPS_SAMPLING_LIBRARY}" DIRECTORY)
  get_filename_component(_sampling_name "${INFINIOPS_SAMPLING_LIBRARY}" NAME)
  if(NOT _sampling_name STREQUAL "sampling.so")
    message(FATAL_ERROR "FlashInfer sampling requires the fixed sampling.so basename")
  endif()
  target_include_directories(${target} PRIVATE "${INFINIOPS_TVM_FFI_ROOT}/include"
    "${INFINIOPS_TVM_FFI_ROOT}/3rdparty/dlpack/include")
  set(_runtime_dirs "${INFINIOPS_TVM_FFI_ROOT}/lib" "${_sampling_dir}")
  # These DSOs lack SONAMEs. Link by basename for relocatable SDKs and wheels.
  target_link_directories(${target} ${visibility} ${_runtime_dirs})
  target_link_libraries(${target} ${visibility} "-l:libtvm_ffi.so"
    "-Wl,--push-state,--no-as-needed" "-l:sampling.so" "-Wl,--pop-state")
  set_property(TARGET ${target} APPEND PROPERTY INFINIOPS_BUNDLED_RUNTIME_DIRS ${_runtime_dirs})
  install(FILES "${INFINIOPS_TVM_FFI_ROOT}/lib/libtvm_ffi.so" "${INFINIOPS_SAMPLING_LIBRARY}"
    DESTINATION "${CMAKE_INSTALL_LIBDIR}")
endfunction()
