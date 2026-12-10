#include <stdio.h>
#include <stdlib.h>
#include <math.h>

#include "nn_output.h"

static int passed = 0;
static int failed = 0;

#define CHECK(condition, message)                    \
    do {                                             \
        if (condition) {                             \
            passed++;                                \
        } else {                                     \
            failed++;                                \
            printf("FAIL: %s\n", message);           \
        }                                            \
    } while (0)


static int near(double actual,
                double expected,
                double tolerance)
{
    return isfinite(actual) &&
           fabs(actual - expected) <= tolerance;
}


static void test_task_type(void)
{
    CHECK(nn_task_type(0, 1) ==
          NN_TASK_REGRESSION,
          "Scalar regression");

    CHECK(nn_task_type(0, 10) ==
          NN_TASK_REGRESSION,
          "Vector regression");

    CHECK(nn_task_type(1, 1) ==
          NN_TASK_BINARY_CLASSIFICATION,
          "Binary classification");

    CHECK(nn_task_type(1, 2) ==
          NN_TASK_MULTICLASS_CLASSIFICATION,
          "Two-output classification");

    CHECK(nn_task_type(1, 10) ==
          NN_TASK_MULTICLASS_CLASSIFICATION,
          "Multiclass classification");

    CHECK(nn_task_type(1, 0) == -1,
          "Reject zero outputs");

    CHECK(nn_task_type(0, -1) == -1,
          "Reject negative outputs");

    CHECK(nn_task_type(2, 1) == -1,
          "Reject invalid categorical flag");
}


static void test_regression(void)
{
    float prediction[] = {-3.0f, 2.0f, 5.0f};
    float target[] = {-1.0f, 1.0f, 8.0f};

    CHECK(near(nn_regression_loss(
                   prediction, target, 3),
               7.0, 1e-12),
          "Regression half squared error");

    CHECK(nn_output_delta(-1.0f, -3.0f) == 2.0f,
          "Positive regression delta");

    CHECK(nn_output_delta(1.0f, 2.0f) == -1.0f,
          "Negative regression delta");

    CHECK(nn_output_delta(5.0f, 5.0f) == 0.0f,
          "Zero regression delta");
}


static void test_binary(void)
{
    CHECK(near(nn_output_sigmoid(0.0f),
               0.5, 1e-7),
          "Sigmoid at zero");

    CHECK(near(nn_binary_loss(0.0f, 0.0f),
               log(2.0), 1e-12),
          "Binary loss at zero, target zero");

    CHECK(near(nn_binary_loss(0.0f, 1.0f),
               log(2.0), 1e-12),
          "Binary loss at zero, target one");

    CHECK(near(nn_binary_loss(-1000.0f, 1.0f),
               1000.0, 1e-12),
          "Extreme incorrect negative logit");

    CHECK(near(nn_binary_loss(1000.0f, 0.0f),
               1000.0, 1e-12),
          "Extreme incorrect positive logit");

    CHECK(near(nn_binary_loss(1000.0f, 1.0f),
               0.0, 1e-12),
          "Extreme correct positive logit");

    CHECK(near(nn_binary_loss(-1000.0f, 0.0f),
               0.0, 1e-12),
          "Extreme correct negative logit");

    CHECK(nn_output_delta(
              1.0f, nn_output_sigmoid(-1000.0f))
              == 1.0f,
          "Incorrect saturated output retains gradient");

    CHECK(nn_output_delta(
              0.0f, nn_output_sigmoid(1000.0f))
              == -1.0f,
          "Incorrect saturated output retains gradient");

    CHECK(isnan(nn_binary_loss(0.0f, 0.5f)),
          "Reject invalid binary target");
}


static void test_softmax(void)
{
    float equal[] = {0.0f, 0.0f, 0.0f};
    float p[3];

    CHECK(nn_output_softmax(equal, p, 3) == 0,
          "Equal-logit softmax");

    for (int j = 0; j < 3; j++)
        CHECK(near(p[j], 1.0 / 3.0, 1e-7),
              "Uniform class probability");

    CHECK(near(nn_multiclass_loss(equal, 3, 1),
               log(3.0), 1e-12),
          "Uniform categorical loss");

    float logits[] = {1.0f, 2.0f, 3.0f};
    float shifted[] = {1001.0f, 1002.0f, 1003.0f};
    float q[3];

    CHECK(nn_output_softmax(logits, p, 3) == 0,
          "Ordinary softmax");

    CHECK(nn_output_softmax(shifted, q, 3) == 0,
          "Shifted softmax");

    double denominator =
        exp(1.0) + exp(2.0) + exp(3.0);

    double sum = 0.0;

    for (int j = 0; j < 3; j++) {
        CHECK(near(p[j],
                   exp(j + 1.0) / denominator,
                   1e-7),
              "Independent softmax reference");

        CHECK(p[j] == q[j],
              "Softmax translation invariance");

        sum += p[j];
    }

    CHECK(near(sum, 1.0, 1e-7),
          "Softmax probabilities sum to one");

    CHECK(near(nn_multiclass_loss(logits, 3, 1),
               log(denominator) - 2.0, 1e-12),
          "Independent categorical loss");

    CHECK(near(nn_multiclass_loss(logits, 3, 1),
               nn_multiclass_loss(shifted, 3, 1),
               1e-12),
          "Categorical loss translation invariance");

    float extreme[] = {1000.0f, 0.0f, -1000.0f};

    CHECK(nn_output_softmax(extreme, p, 3) == 0,
          "Extreme softmax");

    CHECK(p[0] == 1.0f &&
          p[1] == 0.0f &&
          p[2] == 0.0f,
          "Extreme probabilities remain finite");

    CHECK(near(nn_multiclass_loss(extreme, 3, 2),
               2000.0, 1e-12),
          "Extreme incorrect categorical loss");

    CHECK(nn_output_delta(1.0f, p[2]) == 1.0f,
          "Incorrect class retains gradient");

    CHECK(nn_output_delta(0.0f, p[0]) == -1.0f,
          "Incorrect winning class retains gradient");

    CHECK(nn_output_softmax(logits, logits, 3) == 0,
          "In-place softmax");

    for (int j = 0; j < 3; j++)
        CHECK(logits[j] == q[j],
              "In-place result matches reference");

    float invalid[] = {0.0f, NAN, 1.0f};

    CHECK(nn_output_softmax(invalid, p, 3) == -1,
          "Reject nonfinite softmax logits");

    CHECK(isnan(nn_multiclass_loss(invalid, 3, 1)),
          "Reject nonfinite categorical logits");

    CHECK(isnan(nn_multiclass_loss(equal, 3, 3)),
          "Reject invalid class index");
}


/*
 * Use the actual representable FP32 perturbations
 * in the finite-difference denominator.
 */
static void test_regression_derivative(void)
{
    const float h = 0.001f;

    for (int i = -20; i <= 20; i++) {
        float z = i * 0.25f;
        float target = 1.5f;

        float plus = z + h;
        float minus = z - h;

        double numerical =
            -(nn_regression_loss(&plus, &target, 1)
              - nn_regression_loss(&minus, &target, 1))
            / ((double)plus - minus);

        double analytical =
            nn_output_delta(target, z);

        CHECK(near(numerical, analytical, 1e-6),
              "Regression finite-difference derivative");
    }
}


static void test_binary_derivative(void)
{
    const float h = 0.001f;

    for (int target = 0; target <= 1; target++) {
        for (int i = -80; i <= 80; i++) {
            float z = i * 0.25f;

            float plus = z + h;
            float minus = z - h;

            double numerical =
                -(nn_binary_loss(plus, target)
                  - nn_binary_loss(minus, target))
                / ((double)plus - minus);

            double analytical =
                nn_output_delta(
                    target, nn_output_sigmoid(z));

            CHECK(near(numerical, analytical, 2e-7),
                  "Binary finite-difference derivative");
        }
    }
}


static void test_multiclass_derivative(void)
{
    const float h = 0.001f;

    for (int c = 0; c < 3; c++) {
        for (int i = -40; i <= 40; i++) {

            float logits[] = {
                i * 0.25f, -1.25f, 2.5f
            };

            float p[3];

            CHECK(nn_output_softmax(logits, p, 3) == 0,
                  "Derivative fixture softmax");

            double deltaSum = 0.0;

            for (int j = 0; j < 3; j++) {
                float original = logits[j];

                float plus = original + h;
                float minus = original - h;

                logits[j] = plus;
                double upper =
                    nn_multiclass_loss(logits, 3, c);

                logits[j] = minus;
                double lower =
                    nn_multiclass_loss(logits, 3, c);

                logits[j] = original;

                double numerical =
                    -(upper - lower)
                    / ((double)plus - minus);

                double analytical =
                    nn_output_delta(j == c, p[j]);

                deltaSum += analytical;

                CHECK(near(numerical,
                           analytical, 2e-7),
                      "Multiclass finite-difference derivative");
            }

            CHECK(near(deltaSum, 0.0, 2e-7),
                  "Multiclass output deltas sum to zero");
        }
    }
}



static void test_output_activation(void)
{
    float regression[] = {-10.0f, 0.0f, 15.0f};

    CHECK(nn_activate_output(
              regression, 3, NN_TASK_REGRESSION) == 0,
          "Multi-output linear activation");

    CHECK(regression[0] == -10.0f &&
          regression[1] == 0.0f &&
          regression[2] == 15.0f,
          "Linear activation preserves all values");

    float scalar[] = {-25.0f};

    CHECK(nn_activate_output(
              scalar, 1, NN_TASK_REGRESSION) == 0 &&
          scalar[0] == -25.0f,
          "Scalar linear activation");

    float binary[] = {0.0f};

    CHECK(nn_activate_output(
              binary, 1,
              NN_TASK_BINARY_CLASSIFICATION) == 0 &&
          binary[0] == 0.5f,
          "Binary output activation");

    float multiclass[] = {1.0f, 2.0f, 3.0f};
    float reference[3];

    CHECK(nn_output_softmax(
              multiclass, reference, 3) == 0,
          "Reference multiclass activation");

    CHECK(nn_activate_output(
              multiclass, 3,
              NN_TASK_MULTICLASS_CLASSIFICATION) == 0,
          "Multiclass output activation");

    for (int j = 0; j < 3; j++)
        CHECK(multiclass[j] == reference[j],
              "Multiclass activation matches softmax");

    CHECK(nn_activate_output(
              regression, 3,
              NN_TASK_BINARY_CLASSIFICATION) == -1,
          "Reject multi-output binary activation");

    CHECK(nn_activate_output(
              scalar, 1,
              NN_TASK_MULTICLASS_CLASSIFICATION) == -1,
          "Reject scalar multiclass activation");

    CHECK(nn_activate_output(
              scalar, 1, (NNTaskType)99) == -1,
          "Reject unknown task");

    float invalid[] = {NAN};

    CHECK(nn_activate_output(
              invalid, 1, NN_TASK_REGRESSION) == -1,
          "Reject nonfinite regression output");

    CHECK(nn_activate_output(
              NULL, 1, NN_TASK_REGRESSION) == -1,
          "Reject null output");

    CHECK(nn_activate_output(
              scalar, 0, NN_TASK_REGRESSION) == -1,
          "Reject empty output");
}

static void test_classification_result(void)
{
    NNClassificationResult result;
    const float probabilities[] = {0.98f, 0.72f, 0.30f, 0.02f};
    for (int target = 0; target <= 1; target++) {
        for (int j = 0; j < 4; j++) {
            int predicted = j < 2;
            CHECK(nn_classification_result(&probabilities[j], 1,
                      NN_TASK_BINARY_CLASSIFICATION, target, 0.95f,
                      &result) == 0, "Valid binary prediction");
            CHECK(result.predictedClass == predicted &&
                  result.correct == (predicted == target) &&
                  result.confident == (j == 0 || j == 3),
                  "Independent binary correctness and confidence");
        }
    }
    float tie = 0.5f;
    CHECK(nn_classification_result(&tie, 1, NN_TASK_BINARY_CLASSIFICATION,
              1, 0.5f, &result) == 0 && result.correct && result.confident,
          "Binary tie and inclusive threshold");
    float multiclass[] = {0.125f, 0.75f, 0.125f};
    for (int target = 0; target < 3; target++) {
        CHECK(nn_classification_result(multiclass, 3,
                  NN_TASK_MULTICLASS_CLASSIFICATION, target, 0.75f,
                  &result) == 0 && result.predictedClass == 1 &&
              result.correct == (target == 1) && result.confident,
              "Multiclass confidence independent of ground truth");
        CHECK(nn_classification_result(multiclass, 3,
                  NN_TASK_MULTICLASS_CLASSIFICATION, target, 0.8f,
                  &result) == 0 && !result.confident,
              "Multiclass below confidence threshold");
    }
    float uniform[] = {0.25f, 0.25f, 0.25f, 0.25f};
    CHECK(nn_classification_result(uniform, 4,
              NN_TASK_MULTICLASS_CLASSIFICATION, 0, 0.25f,
              &result) == 0 && result.correct && result.confident,
          "Multiclass tie selects first class");
    float invalid = NAN;
    CHECK(nn_classification_result(&invalid, 1, NN_TASK_BINARY_CLASSIFICATION,
              0, 0.95f, &result) == -1, "Reject nonfinite probability");
    CHECK(nn_classification_result(&tie, 1, NN_TASK_BINARY_CLASSIFICATION,
              2, 0.95f, &result) == -1, "Reject invalid class");
    CHECK(nn_classification_result(&tie, 1, NN_TASK_BINARY_CLASSIFICATION,
              0, NAN, &result) == -1, "Reject invalid threshold");
    CHECK(nn_classification_result(&tie, 1, NN_TASK_REGRESSION,
              0, 0.95f, &result) == -1, "Regression has no confidence");
    float badSum[] = {0.5f, 0.75f};
    CHECK(nn_classification_result(badSum, 2, NN_TASK_MULTICLASS_CLASSIFICATION,
              0, 0.95f, &result) == -1, "Reject invalid probability sum");
}

int main(void)
{
    test_classification_result();
    test_task_type();
    test_output_activation();
    test_regression();
    test_binary();
    test_softmax();

    test_regression_derivative();
    test_binary_derivative();
    test_multiclass_derivative();

    printf("\nOutput mathematics: "
           "%d passed, %d failed, %d total\n",
           passed, failed, passed + failed);

    return failed ? EXIT_FAILURE : EXIT_SUCCESS;
}
