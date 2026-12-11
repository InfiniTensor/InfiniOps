if(NOT InfiniRT_WITH_NVIDIA)
  message(FATAL_ERROR "FlashInfer sampling requires the NVIDIA InfiniRT SDK")
endif()

infiniops_add_provider_package(NAME nvidia_flashinfer_top_k_top_p_sampling_from_logits
  ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS sampling/top_k_top_p_sampling_from_logits
  SOURCES sampling.cc submission.cu LANGUAGES CXX CUDA
  LINK_LIBRARIES CUDA::cudart)
include("${CMAKE_CURRENT_LIST_DIR}/../Runtime.cmake")
infiniops_attach_flashinfer_sampling_runtime(
  infiniops_package_nvidia_flashinfer_top_k_top_p_sampling_from_logits INTERFACE)
install(FILES "${CMAKE_CURRENT_LIST_DIR}/LICENSES/InfiniCore-MIT.txt"
  DESTINATION "${CMAKE_INSTALL_DATADIR}/licenses/InfiniOps")
