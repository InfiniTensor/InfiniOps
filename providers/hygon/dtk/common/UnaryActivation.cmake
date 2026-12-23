include_guard(GLOBAL)

function(infiniops_add_hygon_unary_activation name root pinned_source)
  if(NOT InfiniRT_WITH_HYGON)
    message(FATAL_ERROR "Hygon ${name} requires the DTK InfiniRT SDK")
  endif()
  include("${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../Runtime.cmake")
  include("${CMAKE_CURRENT_FUNCTION_LIST_DIR}/../../../common/cuda_style/PinnedInputs.cmake")
  if(NOT DEFINED ${pinned_source})
    set(${pinned_source} "" CACHE PATH "Fixed InfiniOps source for DTK ${name}")
  endif()
  set(native "${PROJECT_BINARY_DIR}/generated/hygon-${name}-fixed")
  infiniops_stage_cuda_style_inputs("${${pinned_source}}"
    "${root}/native-source.sha256" "${native}" "${name}")

  set(_unary_headers native-source.sha256 ../common/UnaryActivation.cmake
      ../../../common/cuda_style/pointwise_layout.h ../../../common/cuda_style/unary/submission.h)
  if(EXISTS "${root}/../../../common/cuda_style/${name}/submission.h")
    list(APPEND _unary_headers "../../../common/cuda_style/${name}/submission.h")
  endif()
  infiniops_add_provider_package(NAME "hygon_dtk_${name}" ROOT "${root}"
    PRIVATE_HEADERS ${_unary_headers}
    REQUIRES_CONTRACTS "activation/${name}"
    SOURCES "${name}.cc" LANGUAGES CXX CUDA_RUNTIME dtk
    INCLUDE_DIRS "${native}" "${_hygon_dtk_include}"
    LINK_LIBRARIES CUDA::cudart)
  set(target "infiniops_package_hygon_dtk_${name}")
  set_property(TARGET "${target}" PROPERTY INFINIOPS_HYGON_PINNED_INCLUDE_DIR "${native}")
  infiniops_hygon_dtk_device_code("${target}")
  target_compile_definitions("${target}" PRIVATE WITH_HYGON=1)
endfunction()
