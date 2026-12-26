if(NOT InfiniRT_WITH_NVIDIA)
  message(FATAL_ERROR "CUB GeluBackward requires an NVIDIA InfiniRT SDK")
endif()
infiniops_add_provider_package(NAME nvidia_cub_gelu_backward ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS activation/gelu_backward
  PRIVATE_HEADERS provider-package.cmake ../../cuda/common/checked_context.cuh
  SOURCES gelu_backward.cu LANGUAGES CXX CUDA
  LINK_LIBRARIES CUDA::cudart CUDA::cuda_driver)

# Pin the toolkit's CCCL entry point, dispatch and tuning policy.
function(_gelu_check_cub header expected)
  set(path "${CUDAToolkit_INCLUDE_DIRS}/cub/${header}")
  file(SHA256 "${path}" digest)
  if(NOT digest STREQUAL expected)
    message(FATAL_ERROR "CUB GeluBackward requires the qualified CUB 2.8.2 header: ${path}")
  endif()
  set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${path}")
endfunction()
_gelu_check_cub(version.cuh 49fee4e41576d175824cbf98c39eb64b3dfda94ed1830223035073c48282de8e)
_gelu_check_cub(device/device_transform.cuh 48fedbc34cfa51d2e18774c3a384fb614da553379858adef84e57e93e7dd769d)
_gelu_check_cub(device/dispatch/dispatch_transform.cuh ce342bffb2662e596cee5a2689381e70f8f38683b3e0c13b87db70ef8fb01e91)
_gelu_check_cub(device/dispatch/tuning/tuning_transform.cuh 0df275591ceef447b9144db590bc6546c53cea6afdf13ac6246da0ecf951214c)

option(INFINIOPS_NVIDIA_CUB_GELU_BACKWARD_ONLINE
  "Allow online comparison against the matching BF16 CUDA primary on immediate calls" OFF)
if(INFINIOPS_NVIDIA_CUB_GELU_BACKWARD_ONLINE)
  target_compile_definitions(infiniops_package_nvidia_cub_gelu_backward PRIVATE INFINIOPS_NVIDIA_CUB_GELU_BACKWARD_ONLINE=1)
endif()
