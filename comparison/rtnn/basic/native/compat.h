#pragma once
#include <cuda_runtime.h>
#include <thrust/host_vector.h>
#include <thrust/scan.h>
#include <thrust/fill.h>
#include <thrust/count.h>
#include <thrust/unique.h>
#include <ctime>
#include <cstdint>
#include <climits>
#include <limits>
#include <string>
#include <vector>

// optix_stubs.h uses Win32 POINT. Keep the original particle enum distinct.
#ifdef _WIN32
#include <windows.h>
#define POINT RTNN_PARTICLE_POINT
#endif
#include <optix_stubs.h>

struct RTNNState;
void prepare(RTNNState &);
void results(RTNNState &);
