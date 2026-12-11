#include "launch.h"
#ifndef EXTERNAL_RMS_THREADS
#error The package private dependency target must supply launch configuration.
#endif
namespace external_rms {
int launch_threads() { return EXTERNAL_RMS_THREADS; }
} // namespace external_rms
