#pragma once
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
