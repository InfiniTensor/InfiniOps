set(HYGON_DTK_CUDA_ROOT "/opt/dtk/cuda/cuda" CACHE PATH
  "DTK CUDA compatibility toolkit used by the Hygon build recipe")
set(_hygon_dtk_include "${HYGON_DTK_CUDA_ROOT}/include")
set(_hygon_dtk_cudart "${HYGON_DTK_CUDA_ROOT}/lib64/libcudart.so")
set(_hygon_dtk_cublas "${HYGON_DTK_CUDA_ROOT}/lib64/libcublas.so")

# The fixed Hygon InfiniRT exposes CUDA::cudart through FindCUDAToolkit.
# Check the resolved runtime and headers because NVIDIA ships the same names.
if(InfiniRT_WITH_HYGON)
  if(NOT TARGET CUDA::cudart)
    message(FATAL_ERROR
      "Cannot verify the DTK SDK: Hygon InfiniRT did not resolve CUDA::cudart.")
  endif()
  get_target_property(_hygon_rt_cudart CUDA::cudart IMPORTED_LOCATION)
  if(NOT IS_ABSOLUTE "${_hygon_rt_cudart}" OR NOT EXISTS "${_hygon_rt_cudart}"
      OR IS_DIRECTORY "${_hygon_rt_cudart}" OR NOT EXISTS "${_hygon_dtk_cudart}"
      OR IS_DIRECTORY "${_hygon_dtk_cudart}")
    message(FATAL_ERROR
      "Cannot verify the DTK libcudart selected by Hygon InfiniRT. Set CUDAToolkit_ROOT to HYGON_DTK_CUDA_ROOT.")
  endif()
  get_filename_component(_hygon_rt_cudart_real "${_hygon_rt_cudart}" REALPATH)
  get_filename_component(_hygon_dtk_cudart_real "${_hygon_dtk_cudart}" REALPATH)
  if(NOT _hygon_rt_cudart_real STREQUAL _hygon_dtk_cudart_real)
    message(FATAL_ERROR
      "Hygon InfiniRT resolved ${_hygon_rt_cudart_real}, but the DTK provider selected ${_hygon_dtk_cudart_real}. Set CUDAToolkit_ROOT to HYGON_DTK_CUDA_ROOT.")
  endif()
  get_target_property(_hygon_rt_includes CUDA::cudart INTERFACE_INCLUDE_DIRECTORIES)
  foreach(_hygon_header IN ITEMS cuda_runtime.h cuda_runtime_api.h)
    set(_hygon_rt_header "")
    foreach(_hygon_include IN LISTS _hygon_rt_includes)
      if(IS_ABSOLUTE "${_hygon_include}" AND EXISTS "${_hygon_include}/${_hygon_header}"
          AND NOT IS_DIRECTORY "${_hygon_include}/${_hygon_header}")
        set(_hygon_rt_header "${_hygon_include}/${_hygon_header}")
        break()
      endif()
    endforeach()
    set(_hygon_dtk_header "${_hygon_dtk_include}/${_hygon_header}")
    if(NOT _hygon_rt_header OR NOT EXISTS "${_hygon_dtk_header}"
        OR IS_DIRECTORY "${_hygon_dtk_header}")
      message(FATAL_ERROR
        "Cannot verify DTK ${_hygon_header}. Set CUDAToolkit_ROOT to HYGON_DTK_CUDA_ROOT.")
    endif()
    get_filename_component(_hygon_rt_header_real "${_hygon_rt_header}" REALPATH)
    get_filename_component(_hygon_dtk_header_real "${_hygon_dtk_header}" REALPATH)
    if(NOT _hygon_rt_header_real STREQUAL _hygon_dtk_header_real)
      message(FATAL_ERROR
        "Hygon InfiniRT resolved ${_hygon_rt_header_real}, but the DTK provider selected ${_hygon_dtk_header_real}. Set CUDAToolkit_ROOT to HYGON_DTK_CUDA_ROOT.")
    endif()
  endforeach()
endif()

# Only targets that compile DTK device code require the toolkit's frontend.
# A CXX compiler launcher can wrap this compiler without changing its identity.
function(infiniops_hygon_dtk_options out target)
  set(_expected "${HYGON_DTK_CUDA_ROOT}/bin/nvcc")
  if(NOT EXISTS "${_expected}" OR IS_DIRECTORY "${_expected}")
    message(FATAL_ERROR "Hygon device target ${target} requires the DTK frontend at ${_expected}.")
  endif()
  get_filename_component(_expected "${_expected}" REALPATH)
  get_filename_component(_actual "${CMAKE_CXX_COMPILER}" REALPATH)
  if(NOT _actual STREQUAL _expected)
    message(FATAL_ERROR
      "Hygon device target ${target} uses ${CMAKE_CXX_COMPILER}. "
      "Configure a separate build with -DCMAKE_CXX_COMPILER=${HYGON_DTK_CUDA_ROOT}/bin/nvcc.")
  endif()
  set(INFINIOPS_HYGON_ARCH "gfx936" CACHE STRING "DTK device image for this build")
  if(NOT INFINIOPS_HYGON_ARCH MATCHES "^gfx[0-9][0-9a-f]+$")
    message(FATAL_ERROR "Expected one DTK device architecture, got ${INFINIOPS_HYGON_ARCH}")
  endif()
  set(${out} -x cu "-arch=${INFINIOPS_HYGON_ARCH}" -std=c++17 PARENT_SCOPE)
endfunction()

function(infiniops_hygon_dtk_device_code target)
  infiniops_hygon_dtk_options(_options "${target}")
  target_compile_options(${target} PRIVATE ${_options})
endfunction()
