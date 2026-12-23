find_package(OpenMP REQUIRED COMPONENTS CXX)
infiniops_add_provider_package(NAME cpu_native_fused_add_rms_norm ROOT "${CMAKE_CURRENT_LIST_DIR}"
  REQUIRES_CONTRACTS normalization/fused_add_rms_norm
  PRIVATE_HEADERS submission.h ../common/numeric.h
  SOURCES fused_add_rms_norm.cc LANGUAGES CXX
  LINK_LIBRARIES OpenMP::OpenMP_CXX)
