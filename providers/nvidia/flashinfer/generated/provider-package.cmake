if(NOT InfiniRT_WITH_NVIDIA)
  message(FATAL_ERROR "Generated FlashInfer providers require InfiniRT with NVIDIA support")
endif()
set(INFINIOPS_FLASHINFER_INCLUDE "" CACHE PATH "SDK directory containing flashinfer/*.cuh")
infiniops_generate_providers(NAME flashinfer DEVICE nvidia
  ADAPTER "${CMAKE_CURRENT_LIST_DIR}/provider_adapter.py" SDK "${INFINIOPS_FLASHINFER_INCLUDE}"
  OUT_SOURCES _fi_sources OUT_CONTRACTS _fi_contracts)
if(NOT _fi_sources)
  message(FATAL_ERROR "No compatible FlashInfer CUDA entry points in ${INFINIOPS_FLASHINFER_INCLUDE}")
endif()
file(GLOB _fi_headers CONFIGURE_DEPENDS RELATIVE "${CMAKE_CURRENT_LIST_DIR}"
  "${CMAKE_CURRENT_LIST_DIR}/*.cuh")
set(_fi_include "${INFINIOPS_FLASHINFER_INCLUDE}")
# Wheels install CUTLASS beside data/include. A merged SDK has it directly
# in the include tree and takes precedence over the wheel layout.
if(IS_DIRECTORY "${INFINIOPS_FLASHINFER_INCLUDE}/../cutlass/include")
  list(APPEND _fi_include "${INFINIOPS_FLASHINFER_INCLUDE}/../cutlass/include")
endif()
# Recent wheels use cuda::fast_mod_div via the RoPE page descriptors.
# Keep their matched CCCL headers local to this generated CUDA target.
set(_fi_cccl "${INFINIOPS_FLASHINFER_INCLUDE}/../cccl")
if(EXISTS "${_fi_cccl}/libcudacxx/include/cuda/cmath")
  list(APPEND _fi_include "${_fi_cccl}/libcudacxx/include" "${_fi_cccl}/cub" "${_fi_cccl}/thrust")
endif()
infiniops_add_provider_package(NAME nvidia_flashinfer_generated ROOT "${CMAKE_CURRENT_LIST_DIR}"
  SOURCES ${_fi_sources} REQUIRES_CONTRACTS ${_fi_contracts}
  INCLUDE_DIRS "${CMAKE_CURRENT_LIST_DIR}" ${_fi_include}
  PRIVATE_HEADERS ${_fi_headers} LANGUAGES CXX CUDA LINK_LIBRARIES CUDA::cudart)
target_compile_definitions(infiniops_package_nvidia_flashinfer_generated PRIVATE ENABLE_BF16)
