#pragma once
// Raw-source mechanism tests may intentionally have no configured SDK. Every
// installed SDK contains this generated header and checks its actual consumer.
#if defined(__has_include)
#if __has_include(<infini/ops/abi_config.h>)
#include <infini/ops/abi_config.h>
#elif defined(INFINIOPS_REQUIRE_ABI_CONFIG)
#error "InfiniOps installed SDK ABI configuration header is missing"
#endif
#elif defined(INFINIOPS_REQUIRE_ABI_CONFIG)
#error "InfiniOps installed SDK requires C++17 __has_include support"
#endif
#if defined(_WIN32)
#if defined(INFINIOPS_BUILDING_LIBRARY)
#define INFINIOPS_API __declspec(dllexport)
#else
#define INFINIOPS_API __declspec(dllimport)
#endif
#define INFINIOPS_INTERNAL
#else
#define INFINIOPS_API __attribute__((visibility("default")))
#define INFINIOPS_INTERNAL __attribute__((visibility("hidden")))
#endif
