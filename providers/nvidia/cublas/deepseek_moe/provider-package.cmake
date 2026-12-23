if(NOT InfiniRT_WITH_NVIDIA)
  message(FATAL_ERROR "NVIDIA DeepSeek MoE requires the NVIDIA InfiniRT SDK")
endif()

infiniops_add_provider_package(NAME nvidia_cublas_deepseek_moe ROOT "${CMAKE_CURRENT_LIST_DIR}"
  PRIVATE_HEADERS submission.h engine.h ../common/handle_owner.h ../../cuda/common/moe_device_guard.h
  REQUIRES_CONTRACTS moe/deepseek_moe
  SOURCES deepseek_moe.cc submission.cu LANGUAGES CXX CUDA
  LINK_LIBRARIES CUDA::cudart CUDA::cublas CUDA::cuda_driver)
install(FILES "${CMAKE_CURRENT_LIST_DIR}/LICENSES/InfiniCore-MIT.txt"
  DESTINATION "${CMAKE_INSTALL_DATADIR}/licenses/InfiniOps")
