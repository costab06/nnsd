static int confident, correctAndConfident;
#define _POSIX_C_SOURCE 200809L

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <pthread.h>

#include "common.h"
#include "nn_globals.h"
#include "nn_math.h"
#include "packet.h"
#ifdef TEST_CPU_BACKEND
#include "nn_training.h"
#define BACKEND_NAME "CPU"
#else
#include "nn_cuda.h"
#define BACKEND_NAME "CUDA"
#endif

#ifndef TEST_CPU_BACKEND
/* Standalone test globals, matching the benchmark harness. */
ThreadStruct *threadInfoList = NULL;
pthread_mutex_t threadListMtx = PTHREAD_MUTEX_INITIALIZER;

int statusFlag = STATUS_RUN;
int runAsDaemon = 0;
int writeTrainingFailedFacts = 0;
int restPort = 0;

char *mountPoint = NULL;
char *networkInterface = NULL;
char *ipAddress = NULL;
#endif

enum {
    INPUTS = 2,
    HIDDEN = 3,
    OUTPUTS = 2,
    SAMPLES = 3
};

#define LR 0.1
#define TEST_BATCH_SIZE 512
#define WEIGHT_TOL 2e-6
#define SSE_TOL 2e-5

static const float inputs[SAMPLES][INPUTS] = {
    {0.2f, 0.7f},
    {0.9f, 0.1f},
    {0.4f, 0.6f}
};

static const float targets[SAMPLES][OUTPUTS] = {
    {0.8f, 0.2f},
    {0.1f, 0.9f},
    {0.6f, 0.4f}
};

/* Last row of each matrix contains bias weights. */
static const float initial_w0[INPUTS + 1][HIDDEN] = {
    { 0.15f, -0.20f,  0.35f},
    {-0.40f,  0.25f,  0.10f},
    { 0.05f, -0.10f,  0.20f}
};

static const float initial_w1[HIDDEN + 1][OUTPUTS] = {
    { 0.30f, -0.25f},
    {-0.15f,  0.40f},
    { 0.20f,  0.10f},
    {-0.05f,  0.15f}
};


#define REL_TOL 1e-6

/*
 * FP32 gradient cancellation can be amplified by
 * Adam normalization when gradients approach epsilon.
 *
 * Preserve strict SGD and original small-fixture
 * tolerances. Use an empirical regression tolerance
 * for larger Adam configurations.
 */
#define ADAM_WEIGHT_TOL 1e-5
#define EPOCHS 10

static int test_positive_int(
    const char *name, int default_value)
{
    const char *value = getenv(name);

    if (!value)
        return default_value;

    char *end = NULL;
    long n = strtol(value, &end, 10);

    if (end == value || *end != '\0' ||
        n <= 0 || n > 1000000) {
        fprintf(stderr, "Invalid %s\n", name);
        exit(EXIT_FAILURE);
    }

    return (int)n;
}


typedef struct {
    const char *name;
    int use_adam;
    float momentum;
    float decay;
} OptimizerConfig;

typedef struct {
    const char *name;
    int layers;
    int widths[MAX_LAYERS];
    int samples;
    int legacy;
    int batch_size;
    int standardized;
} TestCase;

typedef struct {
    double *weights[MAX_LAYERS];
    double *gradient[MAX_LAYERS];
    double *previous[MAX_LAYERS];
    double *m[MAX_LAYERS];
    double *v[MAX_LAYERS];
    double *activation[MAX_LAYERS];
    double *delta[MAX_LAYERS];
    long step;
} ReferenceState;

static void *checked_calloc(size_t n, size_t size)
{
    void *p = calloc(n, size);

    if (!p) {
        fprintf(stderr, "Allocation failed\n");
        exit(EXIT_FAILURE);
    }

    return p;
}

static uint32_t next_random(uint32_t *seed)
{
    uint32_t x = *seed;

    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;

    return *seed = x;
}

static float random_unit(uint32_t *seed)
{
    return (float)(next_random(seed) >> 8)
         / 16777216.0f;
}

static double sigmoid(double z)
{
    double e = exp(-fabs(z));

    return z >= 0.0
        ? 1.0 / (1.0 + e)
        : e / (1.0 + e);
}

static size_t weight_count(const NetStruct *net, int l)
{
    return (size_t)(net->neurons[l] + 1)
         * net->neurons[l + 1];
}

static float **allocate_matrix(int rows, int cols)
{
    float **m = checked_calloc(rows, sizeof(float *));

    for (int i = 0; i < rows; i++)
        m[i] = checked_calloc(cols, sizeof(float));

    return m;
}

static void free_matrix(float **m, int rows)
{
    if (!m)
        return;

    for (int i = 0; i < rows; i++)
        free(m[i]);

    free(m);
}

static void allocate_fixture(
    NetStruct *net,
    FileStruct *fs,
    const TestCase *tc,
    const OptimizerConfig *cfg)
{
    uint32_t weight_seed = 1234567u;
    uint32_t data_seed = 7654321u;

    net->layers = tc->layers;

    for (int l = 0; l < tc->layers; l++)
        net->neurons[l] = tc->widths[l];

    net->activationFunction = ACTIVATION_SIGMOID;
    net->learningRate = (float)LR;

    /*
     * Allow controlled Adam learning-rate experiments
     * on both CPU and CUDA backends.
     */
    if (cfg->use_adam) {
        /*
         * Standard Adam learning rate for numerical
         * correctness testing on both backends.
         *
         * Higher learning rates remain available
         * through NNSD_TEST_ADAM_LR for stress testing.
         */
        net->learningRate = 0.001f;

        const char *override = getenv("NNSD_TEST_ADAM_LR");

        if (override) {
            char *end = NULL;
            float value = strtof(override, &end);

            if (end == override || *end != '\0' ||
                !isfinite(value) || value <= 0.0f) {
                fprintf(stderr,
                        "Invalid NNSD_TEST_ADAM_LR\n");
                exit(EXIT_FAILURE);
            }

            net->learningRate = value;
        }
    }
    net->momentum = cfg->momentum;
    net->weightDecay = cfg->decay;
    net->dropoutRate = 0.0f;
    net->useAdam = cfg->use_adam;

    net->adamBeta1 = 0.9f;
    net->adamBeta2 = 0.999f;
    net->adamEpsilon = 1e-8f;

    for (int l = 0; l < net->layers - 1; l++) {
        int fan_in = net->neurons[l];
        int fan_out = net->neurons[l + 1];

        net->previousWeightChange[l] =
            allocate_matrix(fan_in + 1, fan_out);

        if (net->useAdam) {
            net->adamM[l] =
                allocate_matrix(fan_in + 1, fan_out);
            net->adamV[l] =
                allocate_matrix(fan_in + 1, fan_out);
        }

        float limit = sqrtf(
            6.0f / (fan_in + fan_out));

        net->weights[l] =
            checked_calloc(fan_in + 1, sizeof(float *));

        for (int i = 0; i <= fan_in; i++) {
            net->weights[l][i] =
                checked_calloc(fan_out, sizeof(float));

            for (int j = 0; j < fan_out; j++) {
                if (tc->legacy) {
                    net->weights[l][i][j] =
                        l == 0
                        ? initial_w0[i][j]
                        : initial_w1[i][j];
                } else {
                    net->weights[l][i][j] =
                        (2.0f * random_unit(&weight_seed)
                         - 1.0f) * limit;
                }
            }
        }
    }

    int in = net->neurons[0];
    int out = net->neurons[net->layers - 1];

    net->meanInputArray =
        checked_calloc(in, sizeof(double));
    net->scaleInputArray =
        checked_calloc(in, sizeof(double));
    net->meanOutputArray =
        checked_calloc(out, sizeof(double));
    net->scaleOutputArray =
        checked_calloc(out, sizeof(double));

    for (int i = 0; i < in; i++)
        net->scaleInputArray[i] = 1.0f;

    for (int j = 0; j < out; j++)
        net->scaleOutputArray[j] = 1.0f;

    net->standardizedOutputTolerances = checked_calloc(out, sizeof(double));
    fs->numInputRows = tc->samples;
    fs->categoricalOutput = 0;
    fs->groundTruthFirst = 0;

    fs->inputRows =
        checked_calloc(tc->samples, sizeof(RowStruct));

    for (int s = 0; s < tc->samples; s++) {
        float *row =
            checked_calloc(in + out, sizeof(float));

        fs->inputRows[s].rowData = row;

        if (tc->legacy) {
            memcpy(row, inputs[s % SAMPLES],
                   in * sizeof(float));

            memcpy(row + in, targets[s % SAMPLES],
                   out * sizeof(float));
        } else {
            for (int i = 0; i < in; i++)
                row[i] = random_unit(&data_seed);

            for (int j = 0; j < out; j++) {
                double x = row[j % in] - 0.5;
                double y = row[(j + 1) % in] - 0.5;

                row[in + j] =
                    (float)sigmoid(4.0*x + 2.0*y);
            }
        }
    }
}

static void free_fixture(NetStruct *net, FileStruct *fs)
{
    for (int l = 0; l < net->layers - 1; l++) {
        for (int i = 0; i <= net->neurons[l]; i++)
            free(net->weights[l][i]);

        free(net->weights[l]);

        free_matrix(net->previousWeightChange[l],
                    net->neurons[l] + 1);
        free_matrix(net->adamM[l],
                    net->neurons[l] + 1);
        free_matrix(net->adamV[l],
                    net->neurons[l] + 1);
    }

    for (int s = 0; s < fs->numInputRows; s++)
        free(fs->inputRows[s].rowData);

    free(fs->inputRows);

    free(net->meanInputArray);
    free(net->scaleInputArray);
    free(net->meanOutputArray);
    free(net->scaleOutputArray);
    free(net->standardizedOutputTolerances);
}

static void allocate_reference(
    ReferenceState *ref, const NetStruct *net)
{
    for (int l = 0; l < net->layers; l++) {
        ref->activation[l] =
            checked_calloc(net->neurons[l] + 1,
                           sizeof(double));

        ref->delta[l] =
            checked_calloc(net->neurons[l],
                           sizeof(double));

        if (l == net->layers - 1)
            continue;

        size_t n = weight_count(net, l);

        ref->weights[l] =
            checked_calloc(n, sizeof(double));
        ref->gradient[l] =
            checked_calloc(n, sizeof(double));
        ref->previous[l] =
            checked_calloc(n, sizeof(double));
        ref->m[l] =
            checked_calloc(n, sizeof(double));
        ref->v[l] =
            checked_calloc(n, sizeof(double));

        int cols = net->neurons[l + 1];

        for (int i = 0; i <= net->neurons[l]; i++)
            for (int j = 0; j < cols; j++)
                ref->weights[l][i * cols + j] =
                    net->weights[l][i][j];
    }
}

static void free_reference(
    ReferenceState *ref, const NetStruct *net)
{
    for (int l = 0; l < net->layers; l++) {
        free(ref->activation[l]);
        free(ref->delta[l]);
        free(ref->weights[l]);
        free(ref->gradient[l]);
        free(ref->previous[l]);
        free(ref->m[l]);
        free(ref->v[l]);
    }
}

/*
 * Independent scalar FP64 implementation.
 * No production math routines or CUDA dependencies.
 */
static double standardized_test_input(int sample, int feature)
{
    return ((sample * 3 + feature * 5) % 17 - 8) / 4.0;
}

static double reference_batch(
    ReferenceState *ref,
    const NetStruct *net,
    const FileStruct *fs,
    const TestCase *tc,
    int offset,
    int batch)
{
    int last = net->layers - 1;
    int in = net->neurons[0];
    int out = net->neurons[last];

    double sse = 0.0;


    for (int l = 0; l < last; l++)
        memset(ref->gradient[l], 0,
               weight_count(net, l) * sizeof(double));

    for (int s = offset; s < offset + batch; s++) {
        const float *row = fs->inputRows[s].rowData;

        for (int i = 0; i < in; i++)
            ref->activation[0][i] =
                tc->standardized
                ? standardized_test_input(s, i)
                : row[i];

        ref->activation[0][in] = 1.0;

        /* Forward propagation. */
        for (int l = 1; l <= last; l++) {
            int ni = net->neurons[l - 1];
            int no = net->neurons[l];

            for (int j = 0; j < no; j++) {
                double z = 0.0;

                for (int i = 0; i <= ni; i++)
                    z += ref->activation[l - 1][i]
                       * ref->weights[l - 1][i*no + j];

                ref->activation[l][j] = l == last ? z : sigmoid(z);
            }

            if (l < last)
                ref->activation[l][no] = 1.0;
        }

        /* Output deltas and SSE. */
        for (int j = 0; j < out; j++) {
            double a = ref->activation[last][j];
            double error = row[in + j] - a;

            sse += error * error;

            ref->delta[last][j] =
                error;
        }

        /* Hidden-layer backpropagation. */
        for (int l = last - 1; l >= 1; l--) {
            int ni = net->neurons[l];
            int no = net->neurons[l + 1];

            for (int i = 0; i < ni; i++) {
                double d = 0.0;

                for (int j = 0; j < no; j++)
                    d += ref->weights[l][i*no + j]
                       * ref->delta[l + 1][j];

                double a = ref->activation[l][i];

                ref->delta[l][i] =
                    d * a * (1.0 - a);
            }
        }


        /* Accumulate gradients, including bias rows. */
        for (int l = 0; l < last; l++) {
            int ni = net->neurons[l];
            int no = net->neurons[l + 1];

            for (int i = 0; i <= ni; i++)
                for (int j = 0; j < no; j++)
                    ref->gradient[l][i*no + j] +=
                        ref->activation[l][i]
                        * ref->delta[l + 1][j];
        }
    }


    /* One optimizer update per batch. */
    ref->step++;

    double lr = net->learningRate;
    double b1 = net->adamBeta1;
    double b2 = net->adamBeta2;
    double eps = net->adamEpsilon;
    double decay = net->weightDecay;
    double mom = net->momentum;

    double bc1 = 1.0 - pow(b1, ref->step);
    double bc2 = 1.0 - pow(b2, ref->step);

    for (int l = 0; l < last; l++) {
        size_t n = weight_count(net, l);

        for (size_t k = 0; k < n; k++) {
            double g = ref->gradient[l][k] / batch;
            double change;

            if (net->useAdam) {
                ref->m[l][k] =
                    b1 * ref->m[l][k] + (1.0-b1)*g;

                ref->v[l][k] =
                    b2 * ref->v[l][k] + (1.0-b2)*g*g;

                double mhat = ref->m[l][k] / bc1;
                double vhat = ref->v[l][k] / bc2;

                change =
                    lr * mhat / (sqrt(vhat) + eps);
            } else {
                change =
                    lr*g + mom*ref->previous[l][k];

                ref->previous[l][k] = change;
            }


            ref->weights[l][k] =
                ref->weights[l][k] * (1.0-decay)
                + change;
        }
    }

    return sse;
}

static int run_case(
    const TestCase *tc,
    const OptimizerConfig *cfg)
{
    NetStruct net = {0};
    FileStruct fs = {0};
    ThreadStruct ts = {0};
    ReferenceState ref = {0};

    int failures = 0;
    double max_error = 0.0;
    double max_ratio = 0.0;
    double max_mse_error = 0.0;

    allocate_fixture(&net, &fs, tc, cfg);

    if (tc->standardized) {
        net.meanInputArray[0] = 128.0;
        net.scaleInputArray[0] = 16.0;

        net.meanInputArray[1] = -32.0;
        net.scaleInputArray[1] = 0.25;

        for (int r = 0; r < tc->samples; r++) {
            float *row = fs.inputRows[r].rowData;

            for (int j = 0; j < net.neurons[0]; j++) {
                double x = standardized_test_input(r, j);

                row[j] = (float)(
                    x * net.scaleInputArray[j]
                    + net.meanInputArray[j]);
            }
        }
    }

    allocate_reference(&ref, &net);

    ts.netStructPtr = &net;
    ts.fileStructPtr = &fs;
    ts.networkType = TRAIN_PACKET;

    printf("\nConfiguration: %s, %s, samples=%d\n",
           tc->name, cfg->name, tc->samples);

    int batch_size;

#ifdef TEST_CPU_BACKEND
    batch_size = tc->batch_size;
    ts.statusFlag = STATUS_RUN;

    if (pthread_mutex_init(&ts.threadInfoHoldMtx, NULL) != 0) {
        fprintf(stderr, "FAIL: fixture mutex initialization\n");
        free_reference(&ref, &net);
        free_fixture(&net, &fs);
        return EXIT_FAILURE;
    }

    CpuContext *ctx = CpuInit(&ts, batch_size);
#else
    batch_size = TEST_BATCH_SIZE;
    void *ctx = CudaInit(&ts);
#endif

    printf("Backend: %s, batch size: %d\n",
           BACKEND_NAME, batch_size);

    if (!ctx) {
        fprintf(stderr, "FAIL: %s initialization\n",
                BACKEND_NAME);
#ifdef TEST_CPU_BACKEND
        pthread_mutex_destroy(&ts.threadInfoHoldMtx);
#endif
        free_reference(&ref, &net);
        free_fixture(&net, &fs);
        return EXIT_FAILURE;
    }

    int epochs = test_positive_int(
        "NNSD_TEST_EPOCHS", EPOCHS);

    for (int epoch = 1; epoch <= epochs; epoch++) {
        double expected_sse = 0.0;

        for (int offset = 0;
             offset < tc->samples;
             offset += batch_size) {

            int batch = tc->samples - offset;

            if (batch > batch_size)
                batch = batch_size;

            expected_sse += reference_batch(
                &ref, &net, &fs, tc, offset, batch);
        }

        float actual_sse = 0.0f;

#ifdef TEST_CPU_BACKEND
        CpuEpochResult result = {0};

        if (CpuTrainEpoch(ctx, &result) != 0) {
            fprintf(stderr, "FAIL CPU epoch %d\n", epoch);
            failures++;
            break;
        }

        if (!result.passComplete ||
            result.processedFacts != tc->samples ||
            result.failedFacts + result.correctFacts
                != tc->samples) {

            fprintf(stderr,
                "FAIL CPU epoch accounting: "
                "processed=%d failed=%d correct=%d complete=%d\n",
                result.processedFacts,
                result.failedFacts,
                result.correctFacts,
                result.passComplete);

            failures++;
        }

        actual_sse = result.sumSquaredError;
#else
        int correct = 0;

        if (CudaTrainEpoch(
                &ts, ctx, &correct, &actual_sse, &confident, &correctAndConfident, NULL) != 0) {
            fprintf(stderr, "FAIL CUDA epoch %d\n", epoch);
            failures++;
            break;
        }

        if (CudaSyncWeightsToHost(&ts, ctx) != 0) {
            fprintf(stderr, "FAIL CUDA weight synchronization\n");
            failures++;
            break;
        }
#endif

#ifndef TEST_CPU_BACKEND
        /* Recreate the device context from the synchronized checkpoint state. */
        if (epoch == 1 && epochs > 1) {
            CudaFree(ctx, net.layers);
            ctx = CudaInit(&ts);
            if (!ctx) {
                fprintf(stderr, "FAIL CUDA checkpoint restoration\n");
                failures++;
                break;
            }
        }
#endif

        if (cfg->use_adam && net.adamT != ref.step) {
            fprintf(stderr,
                    "FAIL Adam step: %ld expected %ld\n",
                    (long)net.adamT, ref.step);
            failures++;
        }

        double count =
            (double)tc->samples
            * net.neurons[net.layers - 1];

        double referenceMSE = expected_sse / count;

        double mse_error =
            fabs(actual_sse - expected_sse) / count;

        double mseTolerance =
            SSE_TOL / 6.0 + REL_TOL * fabs(referenceMSE);

        if (mse_error > max_mse_error)
            max_mse_error = mse_error;

        if (!isfinite(actual_sse)
            || !isfinite(expected_sse)
            || mse_error > mseTolerance) {

            fprintf(stderr,
                    "FAIL epoch=%d MSE error=%.12g tolerance=%.12g\n",
                    epoch, mse_error, mseTolerance);
            failures++;
        }

        for (int l = 0; l < net.layers - 1; l++) {
            int cols = net.neurons[l + 1];

            for (int i = 0; i <= net.neurons[l]; i++) {
                for (int j = 0; j < cols; j++) {
                    double actual = net.weights[l][i][j];
                    double expected =
                        ref.weights[l][i*cols + j];

                    double error = fabs(actual - expected);
                    double tolerance = WEIGHT_TOL;

                    if (cfg->use_adam && !tc->legacy)
                        tolerance = ADAM_WEIGHT_TOL;

                    /* Preserve strict original fixture. */
                    if (!(tc->legacy && tc->samples == 3))
                        tolerance += REL_TOL * fabs(expected);

                    double ratio = error / tolerance;

                    if (error > max_error)
                        max_error = error;

                    if (ratio > max_ratio)
                        max_ratio = ratio;

                    if (!isfinite(actual)
                        || !isfinite(expected)
                        || error > tolerance) {

                        if (failures < 20)
                            fprintf(stderr,
                                "FAIL epoch=%d W[%d][%d][%d]"
                                " actual=%.12g expected=%.12g"
                                " error=%.12g tol=%.12g\n",
                                epoch, l, i, j,
                                actual, expected,
                                error, tolerance);

                        failures++;
                    }
                }
            }
        }

        printf("Epoch %2d: %s SSE=%.9f "
               "reference SSE=%.9f\n",
               epoch, BACKEND_NAME,
               actual_sse, expected_sse);
    }

    printf("Maximum absolute weight error: %.12g\n",
           max_error);

    printf("Maximum tolerance utilization: %.3f%%\n",
           100.0 * max_ratio);

    printf("Maximum normalized SSE error: %.12g\n",
           max_mse_error);

#ifdef TEST_CPU_BACKEND
    CpuFree(ctx);
    pthread_mutex_destroy(&ts.threadInfoHoldMtx);
#else
    CudaFree(ctx, net.layers);
#endif
    free_reference(&ref, &net);
    free_fixture(&net, &fs);

    if (failures) {
        printf("%s numerical regression: FAIL (%d)\n",
               BACKEND_NAME, failures);
        return EXIT_FAILURE;
    }

    printf("%s numerical regression: PASS\n",
           BACKEND_NAME);
    return EXIT_SUCCESS;
}


/*
 * Verify regression convergence independently of
 * optimizer behavior and floating-point trajectory.
 */
static int test_regression_correctness(void)
{
    const TestCase tc = {
        "regression correctness",
        3, {2,3,2}, 3, 1, 3
    };

    const OptimizerConfig cfg = {
        "SGD", 0, 0.0f, 0.0f
    };

    const float targets[3][2] = {
        {0.000f, 0.000f},
        {0.125f, -0.125f},
        {0.000f, 0.250f}
    };

    const float tolerances[] = {
        0.0625f,
        0.125f,
        0.250f
    };

    const int expected_correct[] = {
        1, 2, 3
    };

    int failures = 0;

    for (int t = 0; t < 3; t++) {
        NetStruct net = {0};
        FileStruct fs = {0};
        ThreadStruct ts = {0};

        allocate_fixture(&net, &fs, &tc, &cfg);

        net.learningRate = 0.0f;
        for (int j = 0; j < net.neurons[net.layers - 1]; j++)
            net.standardizedOutputTolerances[j] = tolerances[t];

        fs.categoricalOutput = 0;

        ts.netStructPtr = &net;
        ts.fileStructPtr = &fs;
        ts.networkType = TRAIN_PACKET;
        ts.statusFlag = STATUS_RUN;

        /* Linear regression outputs are exactly zero. */
        for (int l = 0; l < net.layers - 1; l++)
            for (int i = 0; i <= net.neurons[l]; i++)
                for (int j = 0; j < net.neurons[l+1]; j++)
                    net.weights[l][i][j] = 0.0f;

        /* Respect the fixture's input/output ordering. */
        int out_offset = fs.groundTruthFirst
                         ? 0 : net.neurons[0];

        for (int i = 0; i < 3; i++)
            for (int j = 0; j < 2; j++)
                fs.inputRows[i].rowData[out_offset+j] =
                    targets[i][j];

        int correct = -1;
        int confident = -1, correctAndConfident = -1;
        double loss = -1.0;
        float sse = -1.0f;
        int rc = -1;

#ifdef TEST_CPU_BACKEND
        if (pthread_mutex_init(
                &ts.threadInfoHoldMtx, NULL) != 0) {
            free_fixture(&net, &fs);
            return EXIT_FAILURE;
        }

        CpuContext *ctx = CpuInit(&ts, 3);

        if (ctx) {
            CpuEpochResult result = {0};

            rc = CpuTrainEpoch(ctx, &result);

            correct = result.correctFacts;
            sse = result.sumSquaredError;
            loss = result.objectiveLoss;
            confident = result.confidentFacts;
            correctAndConfident = result.correctAndConfidentFacts;

            if (!result.passComplete ||
                result.processedFacts != 3 ||
                result.failedFacts !=
                    3 - expected_correct[t])
                rc = -1;

            CpuFree(ctx);
        }

        pthread_mutex_destroy(&ts.threadInfoHoldMtx);
#else
        void *ctx = CudaInit(&ts);

        if (ctx) {
            rc = CudaTrainEpoch(
                &ts, ctx, &correct, &sse, &confident, &correctAndConfident, &loss);

            CudaFree(ctx, net.layers);
        }
#endif

        int passed =
            rc == 0 &&
            correct == expected_correct[t] &&
            confident == 0 && correctAndConfident == 0 &&
            isfinite(loss) && fabs(loss - 0.046875) <= 1e-9 &&
            isfinite(sse) &&
            fabsf(sse - 0.09375f) <= 1e-7f;

        printf(
            "%s regression correctness: "
            "tolerance=%.4f correct=%d expected=%d "
            "SSE=%.8f loss=%.12g confident=%d joint=%d %s\n",
            BACKEND_NAME,
            tolerances[t],
            correct,
            expected_correct[t],
            sse, loss, confident, correctAndConfident,
            passed ? "PASS" : "FAIL");

        if (!passed)
            failures++;

        free_fixture(&net, &fs);
    }

    return failures ? EXIT_FAILURE : EXIT_SUCCESS;
}


/*
 * Training tolerance must affect convergence reporting,
 * not gradient selection or optimizer execution.
 */
static int test_gradient_selection(void)
{
    const TestCase tc = {
        "gradient selection",
        2, {1,1}, 2, 0, 2
    };

    const OptimizerConfig cfg = {
        "SGD", 0, 0.0f, 0.0f
    };

    const float tolerances[] = {
        0.0625f, 0.125f, 0.250f
    };

    const int expected_correct[] = {0, 1, 2};

    const float expected_weight = 0.01875f;
    const float expected_sse = 0.078125f;

    int failures = 0;

    for (int t = 0; t < 3; t++) {
        NetStruct net = {0};
        FileStruct fs = {0};
        ThreadStruct ts = {0};

        allocate_fixture(&net, &fs, &tc, &cfg);

        net.learningRate = 0.1f;
        for (int j = 0; j < net.neurons[net.layers - 1]; j++)
            net.standardizedOutputTolerances[j] = tolerances[t];
        net.momentum = 0.0f;
        net.weightDecay = 0.0f;
        net.dropoutRate = 0.0f;

        net.weights[0][0][0] = 0.0f;
        net.weights[0][1][0] = 0.0f;

        net.meanInputArray[0] = 0.0f;
        net.scaleInputArray[0] = 1.0f;
        net.meanOutputArray[0] = 0.0f;
        net.scaleOutputArray[0] = 1.0f;

        fs.categoricalOutput = 0;

        int in_offset = fs.groundTruthFirst ? 1 : 0;
        int out_offset = fs.groundTruthFirst ? 0 : 1;

        fs.inputRows[0].rowData[in_offset] = 1.0f;
        fs.inputRows[1].rowData[in_offset] = 1.0f;

        fs.inputRows[0].rowData[out_offset] = 0.125f;
        fs.inputRows[1].rowData[out_offset] = 0.250f;

        ts.netStructPtr = &net;
        ts.fileStructPtr = &fs;
        ts.networkType = TRAIN_PACKET;
        ts.statusFlag = STATUS_RUN;

        int correct = -1;
        int rc = -1;
        float sse = -1.0f;

#ifdef TEST_CPU_BACKEND
        if (pthread_mutex_init(
                &ts.threadInfoHoldMtx, NULL) != 0) {
            free_fixture(&net, &fs);
            return EXIT_FAILURE;
        }

        CpuContext *ctx = CpuInit(&ts, 2);

        if (ctx) {
            CpuEpochResult result = {0};

            rc = CpuTrainEpoch(ctx, &result);

            correct = result.correctFacts;
            sse = result.sumSquaredError;

            if (!result.passComplete ||
                result.processedFacts != 2 ||
                result.failedFacts !=
                    2 - expected_correct[t])
                rc = -1;

            CpuFree(ctx);
        }

        pthread_mutex_destroy(&ts.threadInfoHoldMtx);
#else
        void *ctx = CudaInit(&ts);

        if (ctx) {
            rc = CudaTrainEpoch(
                &ts, ctx, &correct, &sse, &confident, &correctAndConfident, NULL);

            if (rc == 0)
                rc = CudaSyncWeightsToHost(&ts, ctx);

            CudaFree(ctx, net.layers);
        }
#endif

        float weight = net.weights[0][0][0];
        float bias = net.weights[0][1][0];

        int passed =
            rc == 0 &&
            correct == expected_correct[t] &&
            isfinite(sse) &&
            isfinite(weight) &&
            isfinite(bias) &&
            fabsf(sse - expected_sse) <= 1e-7f &&
            fabsf(weight - expected_weight) <= 1e-7f &&
            fabsf(bias - expected_weight) <= 1e-7f;

        printf(
            "%s gradient selection: "
            "tolerance=%.4f correct=%d expected=%d "
            "weight=%.9f bias=%.9f SSE=%.8f %s\n",
            BACKEND_NAME,
            tolerances[t],
            correct,
            expected_correct[t],
            weight,
            bias,
            sse,
            passed ? "PASS" : "FAIL");

        if (!passed)
            failures++;

        free_fixture(&net, &fs);
    }

    return failures ? EXIT_FAILURE : EXIT_SUCCESS;
}


/*
 * Validate inverted dropout using analytically predictable
 * retained and dropped outcomes.
 *
 * CPU and CUDA need not generate identical random masks.
 */
static int test_dropout(void)
{
    const TestCase tc = {
        "dropout", 3, {1,1,1}, 1, 0, 1
    };

    const OptimizerConfig cfg = {
        "SGD", 0, 0.0f, 0.0f
    };

    const int activations[] = {
        ACTIVATION_SIGMOID,
        ACTIVATION_TANH
    };

    const char *names[] = {
        "sigmoid", "tanh"
    };

    int failures = 0;

    for (int a = 0; a < 2; a++) {
        int retained = 0;
        int dropped = 0;

        /*
         * Multiple samples in a single batch allow us to
         * observe different masks without repeatedly
         * initializing the production RNG.
         */
        TestCase fixture = tc;
        fixture.samples = 32;
        fixture.batch_size = 32;

        NetStruct net = {0};
        FileStruct fs = {0};
        ThreadStruct ts = {0};

        allocate_fixture(&net, &fs, &fixture, &cfg);

        net.activationFunction = activations[a];
        net.learningRate = 0.1f;
        net.dropoutRate = 0.5f;
        net.momentum = 0.0f;
        net.weightDecay = 0.0f;

        net.weights[0][0][0] = 0.0f;
        net.weights[0][1][0] = 0.0f;
        net.weights[1][0][0] = 1.0f;
        net.weights[1][1][0] = 0.0f;

        net.meanInputArray[0] = 0.0f;
        net.scaleInputArray[0] = 1.0f;
        net.meanOutputArray[0] = 0.0f;
        net.scaleOutputArray[0] = 1.0f;

        fs.categoricalOutput = 0;

        int in_offset = fs.groundTruthFirst ? 1 : 0;
        int out_offset = fs.groundTruthFirst ? 0 : 1;

        for (int i = 0; i < fixture.samples; i++) {
            fs.inputRows[i].rowData[in_offset] = 1.0f;
            fs.inputRows[i].rowData[out_offset] = 1.0f;
        }

        ts.netStructPtr = &net;
        ts.fileStructPtr = &fs;
        ts.networkType = TRAIN_PACKET;
        ts.statusFlag = STATUS_RUN;

        float sse = -1.0f;
        int rc = -1;

#ifdef TEST_CPU_BACKEND
        if (pthread_mutex_init(
                &ts.threadInfoHoldMtx, NULL) != 0) {
            free_fixture(&net, &fs);
            return EXIT_FAILURE;
        }

        CpuContext *ctx =
            CpuInit(&ts, fixture.batch_size);

        if (ctx) {
            CpuEpochResult result = {0};
            rc = CpuTrainEpoch(ctx, &result);
            sse = result.sumSquaredError;

            if (!result.passComplete ||
                result.processedFacts != fixture.samples)
                rc = -1;

            CpuFree(ctx);
        }

        pthread_mutex_destroy(&ts.threadInfoHoldMtx);
#else
        void *ctx = CudaInit(&ts);

        if (ctx) {
            int correct = 0;

            rc = CudaTrainEpoch(
                &ts, ctx, &correct, &sse, &confident, &correctAndConfident, NULL);

            if (rc == 0)
                rc = CudaSyncWeightsToHost(&ts, ctx);

            CudaFree(ctx, net.layers);
        }
#endif

        /*
         * Enumerate every possible retained-neuron count.
         * The measured weights and SSE must match one
         * analytically valid outcome.
         */
        int matched = 0;

        if (rc == 0) {
            for (int k = 0; k <= fixture.samples; k++) {
                double f =
                    (double)k / fixture.samples;

                double hidden_retained =
                    a == 0 ? 1.0 : 0.0;

                double y_retained = hidden_retained;
                double y_dropped = 0.0;
                double deriv_retained = 1.0;
                double deriv_dropped = 1.0;

                double hidden_deriv =
                    a == 0 ? 0.25 : 1.0;

                double dr =
                    (1.0-y_retained) * deriv_retained;

                double dd =
                    (1.0-y_dropped) * deriv_dropped;

                double expected_hidden =
                    0.1 * f * dr * hidden_deriv / 0.5;

                double expected_output =
                    1.0 + 0.1 * f * dr * hidden_retained;

                double expected_bias =
                    0.1 * (f*dr + (1.0-f)*dd);

                double expected_sse =
                    k * pow(1.0-y_retained, 2.0)
                    + (fixture.samples-k)
                      * pow(1.0-y_dropped, 2.0);

                if (
                    fabs(net.weights[0][0][0]
                         - expected_hidden) <= 2e-7 &&
                    fabs(net.weights[0][1][0]
                         - expected_hidden) <= 2e-7 &&
                    fabs(net.weights[1][0][0]
                         - expected_output) <= 2e-7 &&
                    fabs(net.weights[1][1][0]
                         - expected_bias) <= 2e-7 &&
                    fabs(sse-expected_sse) <= 2e-5
                ) {
                    retained = k;
                    dropped = fixture.samples-k;
                    matched = 1;
                    break;
                }
            }
        }

        int passed =
            matched && retained > 0 && dropped > 0;

        printf(
            "%s dropout %s: retained=%d dropped=%d "
            "hidden_weight=%.9f hidden_bias=%.9f "
            "output_weight=%.9f output_bias=%.9f "
            "SSE=%.9f %s\n",
            BACKEND_NAME, names[a],
            retained, dropped,
            net.weights[0][0][0],
            net.weights[0][1][0],
            net.weights[1][0][0],
            net.weights[1][1][0],
            sse,
            passed ? "PASS" : "FAIL");

        if (!passed)
            failures++;

        free_fixture(&net, &fs);
    }

    return failures ? EXIT_FAILURE : EXIT_SUCCESS;
}

static int test_classification(void)
{
    const OptimizerConfig cfg = {
        "SGD", 0, 0.0f, 0.0f
    };

    int failures = 0;
    int total = 0;

    for (int mode = 0; mode < 2; mode++) {
        int outputs = mode == 0 ? 1 : 3;
        int classes = mode == 0 ? 2 : 3;

        const TestCase tc = {
            "classification",
            2, {1, outputs}, 1, 0, 1
        };

        for (int strong = 0; strong <= 1; strong++)
    for (int first = 0; first <= 1; first++) {
            for (int label = 0; label < classes; label++) {

                NetStruct net = {0};
                FileStruct fs = {0};
                ThreadStruct ts = {0};

                allocate_fixture(&net, &fs, &tc, &cfg);

                net.learningRate = 0.1f;
                net.confidenceThreshold = 0.95f;

                net.meanInputArray[0] = 0.0f;
                net.scaleInputArray[0] = 1.0f;

                for (int j = 0; j < outputs; j++) {
                    net.weights[0][0][j] = 0.0f;
                    net.weights[0][1][j] = strong && j == 0 ? 5.0f : 0.0f;

                    /*
                     * Deliberately invalid for categorical
                     * scaling. Classification must ignore
                     * these regression parameters.
                     */
                    net.meanOutputArray[j] = 10.0f;
                    net.scaleOutputArray[j] = 20.0f;
                }

                fs.categoricalOutput = 1;
                free(net.standardizedOutputTolerances);
                net.standardizedOutputTolerances = NULL;
                net.taskType = outputs == 1 ? NN_TASK_BINARY_CLASSIFICATION : NN_TASK_MULTICLASS_CLASSIFICATION;
                fs.groundTruthFirst = first;

                fs.inputRows[0].numFields = 2;

                fs.inputRows[0].rowData[first ? 1 : 0]
                    = 1.0f;

                fs.inputRows[0].rowData[first ? 0 : 1]
                    = (float)label;

                ts.netStructPtr = &net;
                ts.fileStructPtr = &fs;
                ts.networkType = TRAIN_PACKET;
                ts.statusFlag = STATUS_RUN;

                int rc = -1;
                int correct = -1;
                float sse = -1.0f;
                int confident = -1, correctAndConfident = -1;
                double loss = -1.0;

#ifdef TEST_CPU_BACKEND
                if (pthread_mutex_init(
                        &ts.threadInfoHoldMtx, NULL) != 0) {
                    free_fixture(&net, &fs);
                    return EXIT_FAILURE;
                }

                CpuContext *ctx = CpuInit(&ts, 1);

                if (ctx) {
                    CpuEpochResult result = {0};

                    rc = CpuTrainEpoch(ctx, &result);

                    correct = result.correctFacts;
                    sse = result.sumSquaredError;
                    confident = result.confidentFacts;
                    correctAndConfident = result.correctAndConfidentFacts;
                    loss = result.objectiveLoss;

                    if (!result.passComplete ||
                        result.processedFacts != 1)
                        rc = -1;

                    CpuFree(ctx);
                }

                pthread_mutex_destroy(
                    &ts.threadInfoHoldMtx);
#else
                void *ctx = CudaInit(&ts);

                if (ctx) {
                    rc = CudaTrainEpoch(
                        &ts, ctx, &correct, &sse, &confident, &correctAndConfident, &loss);

                    if (rc == 0)
                        rc = CudaSyncWeightsToHost(&ts, ctx);

                    CudaFree(ctx, net.layers);
                }
#endif

                /*
                 * Binary threshold: 0.5 predicts class 1.
                 * Multiclass argmax ties select class 0.
                 */
                int expected_correct = outputs == 1
                    ? label == 1
                    : label == 0;

                double probabilities[3] = {0};
                double expected_sse = 0.0;
                double denominator = exp(strong ? 5.0 : 0.0) + classes - 1;
                for (int j = 0; j < outputs; j++) {
                    probabilities[j] = outputs == 1
                        ? 1.0 / (1.0 + exp(strong ? -5.0 : 0.0))
                        : exp(strong && j == 0 ? 5.0 : 0.0) / denominator;
                    double target = outputs == 1 ? label : (j == label);
                    double difference = target - probabilities[j];
                    expected_sse += difference * difference;
                }
                double expected_loss = outputs == 1
                    ? -log(label ? probabilities[0] : 1.0 - probabilities[0])
                    : -log(probabilities[label]);

                int passed =
                    rc == 0 &&
                    correct == expected_correct &&
                    confident == strong &&
                    correctAndConfident == strong * expected_correct &&
                    isfinite(loss) && fabs(loss - expected_loss) <= 1e-7 &&
                    isfinite(sse) &&
                    fabs(sse - expected_sse) <= 2e-7;

                float max_error = 0.0f;

                for (int j = 0; j < outputs; j++) {

                    float target = outputs == 1
                        ? (float)label
                        : (float)(j == label);

                    /*
                     * SGD update:
                     * 0.1 * (target - probability)
                     *
                     * Input and bias are both 1.
                     */
                    float expected =
                        0.1f * (target - (float)probabilities[j]);

                    for (int i = 0; i < 2; i++) {
                        float actual =
                            net.weights[0][i][j];

                        float error =
                            fabsf(actual - (expected + (i == 1 && strong && j == 0 ? 5.0f : 0.0f)));

                        if (!isfinite(actual) ||
                            error > 5e-7f)
                            passed = 0;

                        if (error > max_error)
                            max_error = error;
                    }
                }

                printf(
                    "%s classification: outputs=%d "
                    "label=%d first=%d correct=%d/%d "
                    "SSE=%.8f confidence=%d joint=%d loss=%.9g expected=%.9g max_error=%.9g %s\n",
                    BACKEND_NAME, outputs, label, first,
                    correct, expected_correct,
                    sse, confident, correctAndConfident, loss, expected_loss, max_error,
                    passed ? "PASS" : "FAIL");

                total++;

                if (!passed)
                    failures++;

                free_fixture(&net, &fs);
            }
        }
    }

    printf("%s classification: %d/%d passed\n",
           BACKEND_NAME, total-failures, total);

    return failures ? EXIT_FAILURE : EXIT_SUCCESS;
}


/*
 * Exercise production sigmoid mathematics across the
 * former clipping boundaries on both CPU and CUDA.
 */
static int test_sigmoid_boundaries(void)
{
    const TestCase tc = {
        "sigmoid boundaries", 2, {1,1}, 1, 0, 1
    };

    const OptimizerConfig cfg = {
        "SGD", 0, 0.0f, 0.0f
    };

    const float inputs[] = {
        -100.0f, -20.0f, -10.0f,
        -9.01f, -9.0f, -8.99f,
        -8.01f, -8.0f, -7.99f,
        -2.0f, 0.0f, 2.0f,
        7.99f, 8.0f, 8.01f,
        8.99f, 9.0f, 9.01f,
        10.0f, 20.0f, 100.0f
    };

    const int count = sizeof(inputs) / sizeof(inputs[0]);
    int failures = 0;
    int total = 0;

    for (int t = 0; t < count; t++) {
        for (int mode = 0; mode < 2; mode++) {
            NetStruct net = {0};
            FileStruct fs = {0};
            ThreadStruct ts = {0};

            allocate_fixture(&net, &fs, &tc, &cfg);

            float z = inputs[t];

            float target = mode == 0
                ? (z >= 0.0f ? 1.0f : 0.0f)
                : (z >= 0.0f ? 0.0f : 1.0f);

            net.activationFunction = ACTIVATION_SIGMOID;
            net.learningRate = 0.1f;
            net.momentum = 0.0f;
            net.weightDecay = 0.0f;
            net.dropoutRate = 0.0f;

            net.weights[0][0][0] = 0.0f;
            net.weights[0][1][0] = z;

            net.meanInputArray[0] = 0.0f;
            net.scaleInputArray[0] = 1.0f;
            net.meanOutputArray[0] = 0.0f;
            net.scaleOutputArray[0] = 1.0f;

            fs.categoricalOutput = 1;
            free(net.standardizedOutputTolerances);
            net.standardizedOutputTolerances = NULL;
            net.taskType = NN_TASK_BINARY_CLASSIFICATION;

            int in_offset = fs.groundTruthFirst ? 1 : 0;
            int out_offset = fs.groundTruthFirst ? 0 : 1;

            fs.inputRows[0].rowData[in_offset] = 1.0f;
            fs.inputRows[0].rowData[out_offset] = target;

            ts.netStructPtr = &net;
            ts.fileStructPtr = &fs;
            ts.networkType = TRAIN_PACKET;
            ts.statusFlag = STATUS_RUN;

            int rc = -1;
            float sse = -1.0f;

#ifdef TEST_CPU_BACKEND
            if (pthread_mutex_init(
                    &ts.threadInfoHoldMtx, NULL) != 0) {
                free_fixture(&net, &fs);
                return EXIT_FAILURE;
            }

            CpuContext *ctx = CpuInit(&ts, 1);

            if (ctx) {
                CpuEpochResult result = {0};

                rc = CpuTrainEpoch(ctx, &result);
                sse = result.sumSquaredError;

                if (!result.passComplete ||
                    result.processedFacts != 1)
                    rc = -1;

                CpuFree(ctx);
            }

            pthread_mutex_destroy(&ts.threadInfoHoldMtx);
#else
            int correct = -1;
            void *ctx = CudaInit(&ts);

            if (ctx) {
                rc = CudaTrainEpoch(
                    &ts, ctx, &correct, &sse, &confident, &correctAndConfident, NULL);

                if (rc == 0)
                    rc = CudaSyncWeightsToHost(&ts, ctx);

                CudaFree(ctx, net.layers);
            }
#endif

            /*
             * Reference activation rounded to FP32 because
             * production stores activations in FP32.
             */
            float a = (float)sigmoid((double)z);

            double diff = (double)target - a;
            double expected_sse = diff * diff;

            double expected_update =
                (double)net.learningRate *
                diff;

            double expected_bias =
                (double)z + expected_update;

            float weight = net.weights[0][0][0];
            float bias = net.weights[0][1][0];

            /*
             * Absolute floor accommodates FP32 underflow.
             * Relative tolerance preserves sensitivity to
             * small values near sigmoid saturation.
             */
            double sse_tol =
                1e-12 + 0.002 * expected_sse;

            double weight_tol =
                1e-9 + 0.002 * fabs(expected_update);

            double bias_tol =
                2e-7 * fmax(1.0, fabs(expected_bias));

            int passed =
                rc == 0 &&
                isfinite(sse) &&
                isfinite(weight) &&
                isfinite(bias) &&
                fabs((double)sse - expected_sse)
                    <= sse_tol &&
                fabs((double)weight - expected_update)
                    <= weight_tol &&
                fabs((double)bias - expected_bias)
                    <= bias_tol;

            printf(
                "%s sigmoid: z=%8.2f target=%.1f "
                "SSE=%.9g expected=%.9g "
                "update=%.9g expected=%.9g %s\n",
                BACKEND_NAME, z, target,
                sse, expected_sse,
                weight, expected_update,
                passed ? "PASS" : "FAIL");

            total++;

            if (!passed)
                failures++;

            free_fixture(&net, &fs);
        }
    }

    printf("%s sigmoid boundaries: %d/%d passed\n",
           BACKEND_NAME, total-failures, total);

    return failures ? EXIT_FAILURE : EXIT_SUCCESS;
}

int main(void)
{
    const OptimizerConfig configs[] = {
        {"SGD baseline",       0, 0.0f, 0.0f},
        {"SGD momentum",       0, 0.9f, 0.0f},
        {"SGD decay",          0, 0.0f, 0.001f},
        {"SGD momentum+decay", 0, 0.9f, 0.001f},
        {"Adam",               1, 0.0f, 0.0f},
        {"Adam+decay",         1, 0.0f, 0.001f}
    };

#ifdef TEST_CPU_BACKEND
    const TestCase cases[] = {
        {"standardized 2-3-2",
                         3, {2,3,2},       59, 0, 28, 1},
        {"2-1",         2, {2,1},          3, 0,  1},
        {"2-1",         2, {2,1},          3, 0,  3},
        {"2-3-2",       3, {2,3,2},        3, 1,  1},
        {"2-3-2",       3, {2,3,2},        3, 1,  3},
        {"2-3-2",       3, {2,3,2},       31, 1,  3},
        {"2-3-2",       3, {2,3,2},       31, 1, 28},
        {"15-16-17",    3, {15,16,17},    31, 0, 28},
        {"17-19-23-3",  4, {17,19,23,3},  59, 0, 28},
        {"64-128-64-1", 4, {64,128,64,1}, 59, 0, 28}
    };
#else
    const TestCase cases[] = {
        {"standardized 2-3-2",
                          3, {2,3,2},     1027, 0, 0, 1},
        {"2-3-2",        3, {2,3,2},        3, 1},
        {"2-3-2",        3, {2,3,2},      512, 1},
        {"2-3-2",        3, {2,3,2},      515, 1},
        {"2-3-2",        3, {2,3,2},     1027, 1},
        {"15-16-17",     3, {15,16,17},   515, 0},
        {"17-19-3",      3, {17,19,3},    515, 0},
        {"17-19-23-3",   4, {17,19,23,3},1027, 0},
        {"64-128-64-1",  4, {64,128,64,1},
         test_positive_int("NNSD_TEST_WIDE_SAMPLES", 515), 0}
    };

#endif

    size_t nc = sizeof(configs) / sizeof(configs[0]);
    size_t nt = sizeof(cases) / sizeof(cases[0]);

    int failures = 0;

    /* Prevent stdout/stderr interleaving in logs. */
    setvbuf(stdout, NULL, _IONBF, 0);

    pthread_mutex_init(&debugfileMtx, NULL);

    for (size_t t = 0; t < nt; t++)
        for (size_t c = 0; c < nc; c++)
            if (run_case(&cases[t], &configs[c])
                    != EXIT_SUCCESS)
                failures++;

    int policy_failed =
        test_regression_correctness() != EXIT_SUCCESS;

    if (test_gradient_selection() != EXIT_SUCCESS)
        policy_failed = 1;

    if (test_dropout() != EXIT_SUCCESS)
        policy_failed = 1;

    if (test_classification() != EXIT_SUCCESS)
        policy_failed = 1;

    if (test_sigmoid_boundaries() != EXIT_SUCCESS)
        policy_failed = 1;

    pthread_mutex_destroy(&debugfileMtx);

    printf("\nOptimizer configurations: %zu/%zu passed\n",
           nc*nt - failures, nc*nt);

    return (failures || policy_failed) ? EXIT_FAILURE : EXIT_SUCCESS;
}
