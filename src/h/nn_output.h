#ifndef NN_OUTPUT_H
#define NN_OUTPUT_H

#include <math.h>

typedef enum {
    NN_TASK_REGRESSION = 0,
    NN_TASK_BINARY_CLASSIFICATION = 1,
    NN_TASK_MULTICLASS_CLASSIFICATION = 2
} NNTaskType;


/*
 * Derive the mathematical task from the nature
 * and dimensionality of the expected output.
 *
 * Returns -1 for invalid arguments.
 */
static inline int nn_task_type(
    int categorical,
    int outputs)
{
    if (outputs <= 0 ||
        (categorical != 0 && categorical != 1))
        return -1;

    if (!categorical)
        return NN_TASK_REGRESSION;

    return outputs == 1
        ? NN_TASK_BINARY_CLASSIFICATION
        : NN_TASK_MULTICLASS_CLASSIFICATION;
}


/*
 * Numerically stable sigmoid.
 */
static inline float nn_output_sigmoid(float z)
{
    float e = expf(-fabsf(z));

    return z >= 0.0f
        ? 1.0f / (1.0f + e)
        : e / (1.0f + e);
}


/*
 * Numerically stable softmax.
 *
 * Supports in-place transformation.
 * Returns -1 for invalid or nonfinite logits.
 */
static inline int nn_output_softmax(
    const float *logits,
    float *probabilities,
    int outputs)
{
    if (!logits || !probabilities || outputs < 2)
        return -1;

    float maximum = logits[0];

    for (int j = 0; j < outputs; j++) {
        if (!isfinite(logits[j]))
            return -1;

        if (logits[j] > maximum)
            maximum = logits[j];
    }

    double sum = 0.0;

    for (int j = 0; j < outputs; j++) {
        probabilities[j] =
            expf(logits[j] - maximum);

        sum += probabilities[j];
    }

    for (int j = 0; j < outputs; j++)
        probabilities[j] =
            (float)(probabilities[j] / sum);

    return 0;
}


/*
 * Half squared error for linear regression.
 * Accumulate the loss in FP64.
 */
#ifdef __CUDACC__
__host__ __device__
#endif
static inline double nn_regression_loss(
    const float *prediction,
    const float *target,
    int outputs)
{
    double loss = 0.0;

    for (int j = 0; j < outputs; j++) {
        double error =
            (double)target[j] - prediction[j];

        loss += 0.5 * error * error;
    }

    return loss;
}


/*
 * Binary cross-entropy calculated from a logit.
 * The target must be either zero or one.
 */
#ifdef __CUDACC__
__host__ __device__
#endif
static inline double nn_binary_loss(
    float logit,
    float target)
{
    if (!isfinite(logit) ||
        (target != 0.0f && target != 1.0f))
        return NAN;

    double z = logit;

    return fmax(z, 0.0)
        - (double)target * z
        + log1p(exp(-fabs(z)));
}


/*
 * Categorical cross-entropy calculated directly
 * from logits using the log-sum-exp identity.
 */
#ifdef __CUDACC__
__host__ __device__
#endif
static inline double nn_multiclass_loss(
    const float *logits,
    int outputs,
    int correctClass)
{
    if (!logits || outputs < 2 ||
        correctClass < 0 || correctClass >= outputs)
        return NAN;

    double maximum = logits[0];

    for (int j = 0; j < outputs; j++) {
        if (!isfinite(logits[j]))
            return NAN;

        if (logits[j] > maximum)
            maximum = logits[j];
    }

    double sum = 0.0;
    int skippedMaximum = 0;
    for (int j = 0; j < outputs; j++) {
        if (!skippedMaximum && logits[j] == maximum) {
            skippedMaximum = 1;
            continue;
        }
        sum += exp((double)logits[j] - maximum);
    }

    return log1p(sum)
        - ((double)logits[correctClass] - maximum);
}


/*
 * Negative derivative of the loss with respect
 * to the output logit.
 *
 * Identical for all three supported combinations
 * of output activation and loss.
 */
static inline float nn_output_delta(
    float target,
    float prediction)
{
    return target - prediction;
}


/*
 * Transform the output logits according to the
 * intrinsic mathematical task of the network.
 *
 * Regression: identity.
 * Binary classification: sigmoid.
 * Multiclass classification: softmax.
 *
 * Transformation is performed in place.
 */
static inline int nn_activate_output(
    float *values,
    int outputs,
    NNTaskType task)
{
    if (!values || outputs <= 0)
        return -1;

    for (int j = 0; j < outputs; j++) {
        if (!isfinite(values[j]))
            return -1;
    }

    switch (task) {
    case NN_TASK_REGRESSION:
        return 0;

    case NN_TASK_BINARY_CLASSIFICATION:
        if (outputs != 1)
            return -1;

        values[0] = nn_output_sigmoid(values[0]);
        return 0;

    case NN_TASK_MULTICLASS_CLASSIFICATION:
        return nn_output_softmax(
            values, values, outputs);

    default:
        return -1;
    }
}

/* Loss is evaluated before output activation, using standardized targets. */
#ifdef __CUDACC__
__host__ __device__
#endif
static inline double nn_objective_loss(const float *logits,
    const float *target, int outputs, NNTaskType task)
{
    if (!logits || !target || outputs <= 0) return NAN;
    if (task == NN_TASK_REGRESSION)
        return nn_regression_loss(logits, target, outputs);
    if (task == NN_TASK_BINARY_CLASSIFICATION && outputs == 1)
        return nn_binary_loss(logits[0], target[0]);
    if (task != NN_TASK_MULTICLASS_CLASSIFICATION || outputs < 2)
        return NAN;
    int correctClass = -1;
    for (int j = 0; j < outputs; j++) {
        if (target[j] == 1.0f && correctClass < 0) correctClass = j;
        else if (target[j] != 0.0f) return NAN;
    }
    return nn_multiclass_loss(logits, outputs, correctClass);
}

#define NN_DEFAULT_CONFIDENCE_THRESHOLD 0.95f

/* Classification confidence is the probability of the predicted class,
 * not the probability of the ground-truth class. */
typedef struct {
    int predictedClass;
    int correct;
    int confident;
    float confidence;
} NNClassificationResult;

#ifdef __CUDACC__
__host__ __device__
#endif
static inline int nn_classification_result(
    const float *probabilities, int outputs, NNTaskType task,
    int correctClass, float confidenceThreshold,
    NNClassificationResult *result)
{
    if (!probabilities || !result ||
        !(confidenceThreshold >= 0.0f && confidenceThreshold <= 1.0f))
        return -1;

    int predictedClass = 0;
    float confidence;

    if (task == NN_TASK_BINARY_CLASSIFICATION && outputs == 1) {
        float probability = probabilities[0];
        if (!(probability >= 0.0f && probability <= 1.0f) ||
            correctClass < 0 || correctClass > 1)
            return -1;
        predictedClass = probability >= 0.5f;
        confidence = predictedClass ? probability : 1.0f - probability;
    } else if (task == NN_TASK_MULTICLASS_CLASSIFICATION && outputs >= 2) {
        if (correctClass < 0 || correctClass >= outputs)
            return -1;
        double sum = 0.0;
        for (int j = 0; j < outputs; j++) {
            if (!(probabilities[j] >= 0.0f && probabilities[j] <= 1.0f))
                return -1;
            sum += probabilities[j];
            if (probabilities[j] > probabilities[predictedClass])
                predictedClass = j;
        }
        if (fabs(sum - 1.0) > 1e-5)
            return -1;
        confidence = probabilities[predictedClass];
    } else {
        return -1;
    }

    result->predictedClass = predictedClass;
    result->correct = predictedClass == correctClass;
    result->confidence = confidence;
    result->confident = confidence >= confidenceThreshold;
    return 0;
}

#endif
