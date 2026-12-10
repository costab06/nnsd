#include <stdlib.h>
#include <math.h>
#include <stdio.h>

#include "nn_normalization.h"

#define CHECK(condition) do {                         \
    if (!(condition)) {                               \
        fprintf(stderr, "FAIL: %s at line %d\n",      \
                #condition, __LINE__);                 \
        exit(EXIT_FAILURE);                           \
    }                                                 \
} while (0)

static void near(double actual,
                 double expected,
                 double tolerance)
{
    CHECK(isfinite(actual));
    CHECK(fabs(actual - expected) <= tolerance);
}

static void test_population_statistics(void)
{
    NormalizationStats s = {0};

    double values[] = {2, 4, 4, 4, 5, 5, 7, 9};

    for (int i = 0; i < 8; i++)
        nn_stats_add(&s, values[i]);

    CHECK(s.count == 8);

    near(s.mean, 5.0, 1e-12);
    near(nn_stats_stddev(&s), 2.0, 1e-12);

    printf("PASS: population statistics\n");
}

static void test_standardized_distribution(void)
{
    NormalizationStats original = {0};
    NormalizationStats transformed = {0};

    float values[] = {2, 4, 4, 4, 5, 5, 7, 9};

    for (int i = 0; i < 8; i++)
        nn_stats_add(&original, values[i]);

    double scale = nn_stats_scale(&original);

    for (int i = 0; i < 8; i++) {
        float z = nn_standardize(
            values[i], original.mean, scale);

        nn_stats_add(&transformed, z);

        near(nn_destandardize(
                 z, original.mean, scale),
             values[i], 1e-6);
    }

    near(transformed.mean, 0.0, 1e-12);
    near(nn_stats_stddev(&transformed), 1.0, 1e-12);

    printf("PASS: standardized distribution and round trip\n");
}

static void test_constant_dimension(void)
{
    NormalizationStats s = {0};

    for (int i = 0; i < 100; i++)
        nn_stats_add(&s, 42.0);

    near(s.mean, 42.0, 0.0);
    near(nn_stats_stddev(&s), 0.0, 0.0);
    near(nn_stats_scale(&s), 1.0, 0.0);

    near(nn_standardize(42.0f, s.mean, 1.0),
         0.0, 0.0);

    near(nn_standardize(45.0f, s.mean, 1.0),
         3.0, 0.0);

    near(nn_destandardize(3.0f, s.mean, 1.0),
         45.0, 0.0);

    printf("PASS: constant dimension\n");
}

static void test_outside_training_range(void)
{
    NormalizationStats s = {0};

    nn_stats_add(&s, 10.0);
    nn_stats_add(&s, 20.0);

    double scale = nn_stats_scale(&s);

    near(nn_standardize(30.0f, s.mean, scale),
         3.0, 0.0);

    near(nn_standardize(0.0f, s.mean, scale),
         -3.0, 0.0);

    printf("PASS: out-of-range inference without clipping\n");
}

static void test_large_offset(void)
{
    NormalizationStats s = {0};

    nn_stats_add(&s, 1e12 - 2.0);
    nn_stats_add(&s, 1e12);
    nn_stats_add(&s, 1e12 + 2.0);

    near(s.mean, 1e12, 0.0);

    near(nn_stats_stddev(&s),
         sqrt(8.0 / 3.0), 1e-12);

    printf("PASS: large offset with small variance\n");
}

static void test_empty_population(void)
{
    NormalizationStats s = {0};

    CHECK(isnan(nn_stats_stddev(&s)));
    CHECK(isnan(nn_stats_scale(&s)));

    printf("PASS: empty population\n");
}


static void test_vector_normalization(void)
{
    float values[] = {1200.0f, -0.25f, 42.0f, 15.0f};

    const double means[] = {1000.0, 0.0, 42.0, 10.0};
    const double scales[] = {100.0, 0.5, 1.0, 2.0};

    const float expectedStandardized[] = {
        2.0f, -0.5f, 0.0f, 2.5f
    };

    const float expectedOriginal[] = {
        1200.0f, -0.25f, 42.0f, 15.0f
    };

    nn_standardize_vector(values, 4, means, scales);

    for (int dimension = 0; dimension < 4; dimension++)
        near(values[dimension],
             expectedStandardized[dimension], 1e-7);

    nn_destandardize_vector(values, 4, means, scales);

    for (int dimension = 0; dimension < 4; dimension++)
        near(values[dimension],
             expectedOriginal[dimension], 1e-7);

    printf("PASS: independent vector normalization and round trip\n");
}

static void test_regression_tolerances(void)
{
    const double means[] = {50.0, 1000.0, 42.0};
    const double scales[] = {8.0, 128.0, 1.0};
    const double tolerances[] = {0.5, 2.0, 0.0};
    const float actual[] = {50.0f, 1000.0f, 42.0f};
    const float predictions[][3] = {
        {50.5f, 1002.0f, 42.0f},
        {50.625f, 1002.0f, 42.0f},
        {50.0f, 997.0f, 42.0f},
        {50.0f, 1000.0f, 43.0f},
        {49.5f, 998.0f, 42.0f},
        {NAN, 1000.0f, 42.0f}
    };
    const int expectedFacts[] = {1, 0, 0, 0, 1, 0};
    double standardized[3];
    CHECK(nn_standardize_tolerances(tolerances, scales, standardized, 3));
    near(standardized[0], 0.0625, 0.0);
    near(standardized[1], 0.015625, 0.0);
    near(standardized[2], 0.0, 0.0);
    for (int fact = 0; fact < 6; fact++) {
        int originalCorrect = 1, standardizedCorrect = 1;
        for (int j = 0; j < 3; j++) {
            originalCorrect &= fabs((double)actual[j] - predictions[fact][j]) <= tolerances[j];
            standardizedCorrect &= nn_regression_output_correct(
                nn_standardize(actual[j], means[j], scales[j]),
                nn_standardize(predictions[fact][j], means[j], scales[j]),
                standardized[j]);
        }
        CHECK(originalCorrect == expectedFacts[fact]);
        CHECK(standardizedCorrect == originalCorrect);
    }
    const double invalidScales[] = {8.0, 0.0, 1.0};
    const double invalidTolerances[] = {0.5, -2.0, 0.0};
    CHECK(!nn_standardize_tolerances(tolerances, invalidScales, standardized, 3));
    CHECK(!nn_standardize_tolerances(invalidTolerances, scales, standardized, 3));
    CHECK(!nn_standardize_tolerances(tolerances, scales, standardized, 0));
    printf("PASS: original and standardized regression tolerance equivalence\n");
}

int main(void)
{
    test_population_statistics();
    test_standardized_distribution();
    test_constant_dimension();
    test_outside_training_range();
    test_large_offset();
    test_empty_population();
    test_vector_normalization();
    test_regression_tolerances();

    printf("\nAll normalization tests passed\n");

    return 0;
}
