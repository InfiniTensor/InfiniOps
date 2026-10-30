#pragma once
#if defined(_WIN32)
#if defined(INFINIOPS_BUILDING_LIBRARY)
#define INFINIOPS_API __declspec(dllexport)
#else
#define INFINIOPS_API __declspec(dllimport)
#endif
#else
#define INFINIOPS_API __attribute__((visibility("default")))
#endif
