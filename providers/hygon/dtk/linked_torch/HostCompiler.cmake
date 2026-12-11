include_guard(GLOBAL)

function(infiniops_hygon_linked_host_compiler target)
  # Torch HIP and the DTK CUDA compatibility headers share vector types.
  # Use the same AMD bridge and header ordering as the fixed Torch build.
  target_compile_definitions("${target}" PRIVATE __HIP_PLATFORM_AMD__ __CUDA_HIP_PLATFORM_AMD__)
  target_compile_options("${target}" PRIVATE "SHELL:-include hip/hip_runtime.h")
  get_filename_component(compiler "${CMAKE_CXX_COMPILER}" REALPATH)
  get_filename_component(dtk_frontend "${HYGON_DTK_CUDA_ROOT}/bin/nvcc" REALPATH)
  if(EXISTS "${dtk_frontend}" AND compiler STREQUAL dtk_frontend)
    find_program(HYGON_LINKED_HOST_CXX NAMES g++ REQUIRED)
    set(launcher "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/host-cxx.sh")
    set_property(TARGET "${target}" PROPERTY CXX_COMPILER_LAUNCHER
      "/bin/sh;${launcher};${HYGON_LINKED_HOST_CXX}")
    get_target_property(sources "${target}" INFINIOPS_PROVIDER_SOURCES)
    set_property(SOURCE ${sources} APPEND PROPERTY OBJECT_DEPENDS "${launcher}")
  endif()
endfunction()
