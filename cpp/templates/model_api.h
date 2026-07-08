#pragma once

#ifdef _WIN32
#define STOCHMOD_EXPORT __declspec(dllexport)
#else
#define STOCHMOD_EXPORT __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

STOCHMOD_EXPORT void compute_propensities(
    const double *state,
    const double *params,
    const double *compartments,
    double *propensities_out);

#ifdef __cplusplus
}
#endif
