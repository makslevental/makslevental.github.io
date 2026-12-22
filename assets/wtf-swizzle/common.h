#pragma once
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>

#define CHECK(x)                                                              \
  do {                                                                        \
    hipError_t e = (x);                                                       \
    if (e != hipSuccess) {                                                    \
      fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, hipGetErrorString(e)); \
      exit(1);                                                                \
    }                                                                         \
  } while (0)

// Time `launch` (a lambda that enqueues one kernel), return the median of
// `reps` runs in milliseconds after a few warmups.
template <typename F>
float time_ms(F launch, int reps = 20) {
  hipEvent_t a, b;
  CHECK(hipEventCreate(&a));
  CHECK(hipEventCreate(&b));
  for (int i = 0; i < 3; i++) launch();
  CHECK(hipDeviceSynchronize());
  float ts[64];
  for (int i = 0; i < reps; i++) {
    CHECK(hipEventRecord(a));
    launch();
    CHECK(hipEventRecord(b));
    CHECK(hipEventSynchronize(b));
    CHECK(hipEventElapsedTime(&ts[i], a, b));
  }
  // insertion sort, take median
  for (int i = 1; i < reps; i++)
    for (int j = i; j > 0 && ts[j] < ts[j - 1]; j--) {
      float t = ts[j]; ts[j] = ts[j - 1]; ts[j - 1] = t;
    }
  return ts[reps / 2];
}
