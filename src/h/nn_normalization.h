#ifndef NN_NORMALIZATION_H
#define NN_NORMALIZATION_H

#include <math.h>
#include <stdint.h>

/*
 * Welford's online algorithm for population
 * mean and variance.
 */
typedef struct {
    uint64_t count;
    double mean;
    double m2;
} NormalizationStats;

static inline void nn_stats_add(
    NormalizationStats *s, double value)
{
    s->count++;

    double delta = value - s->mean;

    s->mean += delta / (double)s->count;

    double delta2 = value - s->mean;

    s->m2 += delta * delta2;
}

static inline double nn_stats_stddev(
    const NormalizationStats *s)
{
    if (s->count == 0)
        return NAN;

    double variance = s->m2 / (double)s->count;

    return sqrt(fmax(variance, 0.0));
}

/*
 * Constant dimensions use an effective scale of 1.
 */
static inline double nn_stats_scale(
    const NormalizationStats *s)
{
    double stddev = nn_stats_stddev(s);

    return stddev == 0.0 ? 1.0 : stddev;
}

static inline float nn_standardize(
    float value, double mean, double scale)
{
    return (float)(((double)value - mean) / scale);
}

static inline float nn_destandardize(
    float value, double mean, double scale)
{
    return (float)((double)value * scale + mean);
}

static inline void nn_standardize_vector(
    float *v, int length,
    const double *mean, const double *scale)
{
    for (int i = 0; i < length; i++)
        v[i] = nn_standardize(v[i], mean[i], scale[i]);
}


static inline void nn_destandardize_vector(
    float *v, int length,
    const double *mean, const double *scale)
{
    for (int i = 0; i < length; i++)
        v[i] = nn_destandardize(v[i], mean[i], scale[i]);
}

/* Convert a business tolerance without translating it by the mean.
 * Reject invalid scales and nonrepresentable thresholds. */
static inline int nn_standardize_tolerances(
    const double *outputTolerances, const double *outputScales,
    double *standardizedTolerances, int outputCount)
{
    if (!outputTolerances || !outputScales || !standardizedTolerances ||
        outputCount <= 0)
        return 0;

    for (int j = 0; j < outputCount; j++) {
        const double tolerance = outputTolerances[j];
        const double scale = outputScales[j];
        if (!isfinite(tolerance) || tolerance < 0.0 ||
            !isfinite(scale) || scale <= 0.0)
            return 0;
        const double standardized = tolerance / scale;
        if (!isfinite(standardized) || (tolerance > 0.0 && standardized == 0.0))
            return 0;
        standardizedTolerances[j] = standardized;
    }
    return 1;
}

#ifdef __CUDACC__
__host__ __device__
#endif
static inline int nn_regression_output_correct(
    float expected, float predicted, double standardizedTolerance)
{
    return fabs((double)expected - (double)predicted) <= standardizedTolerance;
}

#endif
