if(NOT InfiniRT_WITH_HYGON)
  message(FATAL_ERROR "Hygon LoRA requires the DTK InfiniRT SDK")
endif()
include("${CMAKE_CURRENT_LIST_DIR}/../Runtime.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/../common/HipRuntime.cmake")
if(NOT EXISTS "${_hygon_dtk_cublas}" OR NOT EXISTS "${_hygon_dtk_include}/cublas_v2.h")
  message(FATAL_ERROR "Hygon LoRA requires DTK BLAS from HYGON_DTK_CUDA_ROOT")
endif()
# The native GEMM decomposition depends on the DTK 26.04 reduction policy.
function(_hygon_lora_pin file digest)
  file(SHA256 "${file}" actual)
  if(NOT actual STREQUAL digest)
    message(FATAL_ERROR "Hygon LoRA requires the qualified DTK 26.04 input: ${file}")
  endif()
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${file}")
endfunction()
_hygon_lora_pin("${_hygon_dtk_cublas}" c06fcaa76e04342e10034e149fc14a3cef79938b6a5867c38aced26a40108c2a)
_hygon_lora_pin("${_hygon_dtk_include}/cublas_v2.h" bd5fd2dcc25e0692914924a9eecb13a0997cb3ebf788e43011d0161a332d6d31)
_hygon_lora_pin("${_hygon_dtk_include}/cuda_bf16.h" 4ab87f42e112cb196b4e778cb6e495a59056f8ee3a833ff139d13b8e10beed03)
_hygon_lora_pin("${_hygon_dtk_root}/lib/librocblas.so" 4c8e0ddc36b12a967686fd833493d6ef40acb4015f6ea3842bb20a978dc24fe4)
infiniops_add_provider_package(NAME hygon_dtk_lora_linear ROOT "${CMAKE_CURRENT_LIST_DIR}"
  PRIVATE_HEADERS rank8.cuh ../gemm/submission.h ../gemm/handle_policy.h
                  ../Runtime.cmake ../common/HipRuntime.cmake provider-package.cmake
  REQUIRES_CONTRACTS linear_algebra/lora_linear linear_algebra/lora_linear_backward
  SOURCES lora_linear.cc LANGUAGES CXX CUDA_RUNTIME dtk
  INCLUDE_DIRS "${_hygon_dtk_include}"
  LINK_LIBRARIES CUDA::cudart "${_hygon_dtk_cublas}" "${_hygon_dtk_hip_runtime}")
infiniops_hygon_dtk_device_code(infiniops_package_hygon_dtk_lora_linear)
if(NOT INFINIOPS_HYGON_ARCH STREQUAL "gfx936")
  message(FATAL_ERROR "Hygon LoRA requires gfx936")
endif()
