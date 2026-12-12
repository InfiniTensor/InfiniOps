#pragma once

inline constexpr int RTLD_NOW = 1;
inline constexpr int RTLD_NOLOAD = 2;
inline void *const RTLD_DEFAULT = nullptr;
void *dlopen(const char *, int);
void *dlsym(void *, const char *);
int dlclose(void *);
