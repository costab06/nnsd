#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "test_harness.h"
#include "common.h"
#include "packet.h"
#include "log_utils.h"
#include "nnsd.h"
#include "nn_math.h"
#include "nn_network.h"

extern char *mountPoint;
extern int debugPackets;
extern int debugMath;
extern int debugEnterExit;

/* Function prototypes (defined in nnsd_test.o) */
int ScaleDownFact(float *v, int length, float *min, float *max);
int ScaleUpFact(float *v, int length, float *min, float *max);
int TestFact(ThreadStruct *netPtr, float *sumSquaredError);
int FeedForward(ThreadStruct *netPtr);
int AllocateWeightsAndVectors(ThreadStruct *netPtr);
int DeallocateNetwork(ThreadStruct *netPtr);
int InitMutexes(void);
void DestroyMutexes(void);

/* ------------------------------------------------------------------ */

static ThreadStruct *make_test_net(int in_n, int hid_n, int out_n)
{
    ThreadStruct *net = calloc(1, sizeof(ThreadStruct));
    if (!net) return NULL;

    net->netStructPtr = calloc(1, sizeof(NetStruct));
    if (!net->netStructPtr) { free(net); return NULL; }

    net->fileStructPtr = calloc(1, sizeof(FileStruct));
    if (!net->fileStructPtr) { free(net->netStructPtr); free(net); return NULL; }

    net->netID       = 1;
    net->networkType = MODE_TRAINING;
    net->src         = strdup("test");
    net->statusFlag  = STATUS_RUN;
    net->nudgeAmount = 0.1f;
    net->flink       = NULL;

    pthread_mutex_init(&net->threadInfoHoldMtx, NULL);

    net->netStructPtr->layers     = 3;
    net->netStructPtr->neurons[0] = in_n;
    net->netStructPtr->neurons[1] = hid_n;
    net->netStructPtr->neurons[2] = out_n;

    net->netStructPtr->learningRate              = 0.3f;
    net->netStructPtr->momentum                  = 0.1f;
    net->netStructPtr->trainingSuccessPercentage = 90.0f;

    net->fileStructPtr->mtxfile         = strdup("/tmp/test_math.mtx");
    net->fileStructPtr->infile          = strdup("/tmp/test_math.csv");
    net->fileStructPtr->outfile         = strdup("/tmp/test_math_out.csv");
    net->fileStructPtr->stsfile         = strdup("/tmp/test_math.sts");
    net->fileStructPtr->failedfactsfile = strdup("/tmp/test_math_failed.csv");

    AllocateWeightsAndVectors(net);
    double tolerances[out_n];
    for (int j = 0; j < out_n; j++) tolerances[j] = 0.1;
    if (InitializeOutputTolerances(net->netStructPtr, tolerances) != SUCCESS) {
        DeallocateNetwork(net);
        return NULL;
    }

    /* Set BIAS nodes */
    net->netStructPtr->vectors[0][in_n]  = 1.0f;
    net->netStructPtr->vectors[1][hid_n] = 1.0f;

    return net;
}

/* ------------------------------------------------------------------ */

static void test_sigmoid_zero(void)
{
    float v = 0.0f;
    v = nn_activate(v, ACTIVATION_SIGMOID);
    ASSERT_FLOAT_NEAR(v, 0.5f, 0.001f, "sigmoid(0) = 0.5");
}

static void test_sigmoid_large_positive(void)
{
    float v = 100.0f;
    v = nn_activate(v, ACTIVATION_SIGMOID);
    ASSERT_TRUE(v > 0.99f, "sigmoid(100) near 1.0");
}

static void test_sigmoid_large_negative(void)
{
    float v = -100.0f;
    v = nn_activate(v, ACTIVATION_SIGMOID);
    ASSERT_TRUE(v < 0.01f, "sigmoid(-100) near 0.0");
}

static void test_sigmoid_positive(void)
{
    float v = 2.0f;
    v = nn_activate(v, ACTIVATION_SIGMOID);
    ASSERT_TRUE(v > 0.5f && v < 1.0f, "sigmoid(2) in (0.5, 1.0)");
}

static void test_sigmoid_negative(void)
{
    float v = -2.0f;
    v = nn_activate(v, ACTIVATION_SIGMOID);
    ASSERT_TRUE(v > 0.0f && v < 0.5f, "sigmoid(-2) in (0.0, 0.5)");
}


static void test_sigmoid_accuracy(void)
{
    for (int i = -2000; i <= 2000; i++) {
        float z = i * 0.01f;

        double e = exp(-fabs((double)z));

        double expected = z >= 0.0f
            ? 1.0 / (1.0 + e)
            : e / (1.0 + e);

        float actual =
            nn_activate(z, ACTIVATION_SIGMOID);

        ASSERT_TRUE(
            isfinite(actual) &&
            fabs((double)actual - expected)
                <= 2e-7 * expected + 1e-44,
            "Sigmoid agrees with FP64 reference");
    }

    ASSERT_TRUE(
        nn_activate(-100.0f, ACTIVATION_SIGMOID)
            < 1e-40f,
        "Extreme negative activation");

    ASSERT_TRUE(
        nn_activate(100.0f, ACTIVATION_SIGMOID)
            == 1.0f,
        "Extreme positive activation");

    ASSERT_TRUE(
        nn_activate(-INFINITY, ACTIVATION_SIGMOID)
            == 0.0f,
        "Negative infinity limit");

    ASSERT_TRUE(
        nn_activate(INFINITY, ACTIVATION_SIGMOID)
            == 1.0f,
        "Positive infinity limit");

    ASSERT_TRUE(
        isnan(nn_activate(NAN, ACTIVATION_SIGMOID)),
        "NaN propagation");
}

static void test_sigmoid_monotonicity(void)
{
    float previous =
        nn_activate(-20.0f, ACTIVATION_SIGMOID);

    for (int i = -1999; i <= 2000; i++) {
        float z = i * 0.01f;

        float current =
            nn_activate(z, ACTIVATION_SIGMOID);

        ASSERT_TRUE(current >= previous,
                    "Sigmoid monotonically nondecreasing");

        previous = current;
    }
}

static void test_scale_down_at_min(void)
{
    float v[1]   = { 0.0f };
    float min[1] = { 0.0f };
    float max[1] = { 10.0f };
    ScaleDownFact(v, 1, min, max);
    ASSERT_FLOAT_NEAR(v[0], 0.0f, 0.001f, "scale_down min -> 0.0");
}

static void test_scale_down_at_max(void)
{
    float v[1]   = { 10.0f };
    float min[1] = { 0.0f };
    float max[1] = { 10.0f };
    ScaleDownFact(v, 1, min, max);
    ASSERT_FLOAT_NEAR(v[0], 1.0f, 0.001f, "scale_down max -> 1.0");
}

static void test_scale_down_midpoint(void)
{
    float v[1]   = { 5.0f };
    float min[1] = { 0.0f };
    float max[1] = { 10.0f };
    ScaleDownFact(v, 1, min, max);
    ASSERT_FLOAT_NEAR(v[0], 0.5f, 0.001f, "scale_down midpoint -> 0.5");
}

static void test_scale_down_multi(void)
{
    float v[2]   = { 2.0f, 8.0f };
    float min[2] = { 0.0f, 0.0f };
    float max[2] = { 10.0f, 10.0f };
    ScaleDownFact(v, 2, min, max);
    ASSERT_FLOAT_NEAR(v[0], 0.2f, 0.001f, "scale_down multi[0]");
    ASSERT_FLOAT_NEAR(v[1], 0.8f, 0.001f, "scale_down multi[1]");
}

static void test_scale_up_at_zero(void)
{
    float v[1]   = { 0.0f };
    float min[1] = { 0.0f };
    float max[1] = { 10.0f };
    ScaleUpFact(v, 1, min, max);
    ASSERT_FLOAT_NEAR(v[0], 0.0f, 0.001f, "scale_up 0.0 -> min");
}

static void test_scale_up_at_one(void)
{
    float v[1]   = { 1.0f };
    float min[1] = { 0.0f };
    float max[1] = { 10.0f };
    ScaleUpFact(v, 1, min, max);
    ASSERT_FLOAT_NEAR(v[0], 10.0f, 0.001f, "scale_up 1.0 -> max");
}

static void test_scale_round_trip(void)
{
    float orig[2] = { 3.0f, 7.0f };
    float min[2]  = { 0.0f, 0.0f };
    float max[2]  = { 10.0f, 10.0f };
    float v[2]    = { orig[0], orig[1] };
    ScaleDownFact(v, 2, min, max);
    ScaleUpFact(v, 2, min, max);
    ASSERT_FLOAT_NEAR(v[0], orig[0], 0.001f, "scale round-trip [0]");
    ASSERT_FLOAT_NEAR(v[1], orig[1], 0.001f, "scale round-trip [1]");
}

static void test_feedforward_linear_output(void)
{
    ThreadStruct *net = make_test_net(2, 2, 1);
    /* set all weights to 0.5 */
    int i, j, k;
    for (i = 0; i < net->netStructPtr->layers - 1; i++)
        for (j = 0; j < net->netStructPtr->neurons[i] + 1; j++)
            for (k = 0; k < net->netStructPtr->neurons[i + 1]; k++)
                net->netStructPtr->weights[i][j][k] = 0.5f;

    net->netStructPtr->vectors[0][0] = 0.8f;
    net->netStructPtr->vectors[0][1] = 0.3f;
    net->netStructPtr->vectors[0][2] = 1.0f; /* bias */

    FeedForward(net);

    float out = net->netStructPtr->vectors[2][0];
    ASSERT_FLOAT_NEAR(out, 0.5 + 1.0 / (1.0 + exp(-1.05)),
                      1e-6, "Linear output above one");

    DeallocateNetwork(net);
    /* DeallocateNetwork already frees net itself */
}

static void test_testfact_correct(void)
{
    ThreadStruct *net = make_test_net(2, 2, 1);
    net->networkType = MODE_TRAINING;
    net->netStructPtr->vectors[2][0]          = 0.8f;
    net->netStructPtr->expectedOutputArray[0] = 0.82f; /* diff=0.02 < tol=0.1 */

    float sse = 0.0f;
    int result = TestFact(net, &sse);
    ASSERT_EQ(result, TRUE, "TestFact correct within tolerance");
    ASSERT_TRUE(sse >= 0.0f, "SSE non-negative");

    DeallocateNetwork(net);
}

static void test_testfact_incorrect(void)
{
    ThreadStruct *net = make_test_net(2, 2, 1);
    net->networkType = MODE_TRAINING;
    net->netStructPtr->vectors[2][0]          = 0.2f;
    net->netStructPtr->expectedOutputArray[0] = 0.9f; /* diff=0.7 > tol=0.1 */

    float sse = 0.0f;
    int result = TestFact(net, &sse);
    ASSERT_EQ(result, FALSE, "TestFact incorrect outside tolerance");

    DeallocateNetwork(net);
}

static void test_testfact_testing_mode(void)
{
    ThreadStruct *net = make_test_net(2, 2, 1);
    net->networkType = MODE_TESTING;
    net->netStructPtr->vectors[2][0]          = 0.8f;
    net->netStructPtr->expectedOutputArray[0] = 0.82f; /* diff=0.02 < testingTol=0.1 */

    float sse = 0.0f;
    int result = TestFact(net, &sse);
    ASSERT_EQ(result, TRUE, "TestFact testing mode correct within tolerance");

    DeallocateNetwork(net);
}


static void test_testfact_multi_output_sse(void)
{
    ThreadStruct *net = make_test_net(2, 3, 3);

    ASSERT_NOT_NULL(net, "network allocated");
    if (!net) return;

    NetStruct *n = net->netStructPtr;

    n->vectors[2][0] = 0.5f;
    n->vectors[2][1] = 0.4f;
    n->vectors[2][2] = 0.2f;

    n->expectedOutputArray[0] = 1.0f;
    n->expectedOutputArray[1] = 0.0f;
    n->expectedOutputArray[2] = 1.0f;


    int modes[] = {
        TRAIN_PACKET,
        CONTINUE_TRAINING_PACKET,
        MODE_TESTING
    };

    for (int i = 0; i < 3; i++) {
        net->networkType = modes[i];

        float sse = -1.0f;
        int result = TestFact(net, &sse);

        ASSERT_EQ(result, FALSE,
                  "multi-output fact outside tolerance");

        ASSERT_FLOAT_NEAR(sse, 1.05f, 0.00001f,
                          "SSE includes every output");
    }

    DeallocateNetwork(net);
}

static void test_testfact_multi_output_correct(void)
{
    ThreadStruct *net = make_test_net(2, 3, 3);

    ASSERT_NOT_NULL(net, "network allocated");
    if (!net) return;

    NetStruct *n = net->netStructPtr;

    net->networkType = TRAIN_PACKET;

    for (int i = 0; i < 3; i++) {
        n->vectors[2][i] = 0.45f;
        n->expectedOutputArray[i] = 0.50f;
    }

    float sse = -1.0f;
    int result = TestFact(net, &sse);

    ASSERT_EQ(result, TRUE,
              "all outputs within tolerance");

    ASSERT_FLOAT_NEAR(sse, 0.0075f, 0.00001f,
                      "correct fact has complete SSE");

    DeallocateNetwork(net);
}



static void test_per_output_tolerances(void)
{
    ThreadStruct *net = make_test_net(2, 3, 3);
    ASSERT_NOT_NULL(net, "network allocated");
    if (!net) return;
    NetStruct *n = net->netStructPtr;
    free(n->outputTolerances);
    free(n->standardizedOutputTolerances);
    n->outputTolerances = n->standardizedOutputTolerances = NULL;
    double tolerances[] = {0.125, 0.03125, 0.0};
    ASSERT_EQ(InitializeOutputTolerances(n, tolerances), SUCCESS, "Initialize vector");
    n->vectors[2][0] = 0.125f;
    n->vectors[2][1] = 0.0625f;
    n->vectors[2][2] = 0.0f;
    for (int j = 0; j < 3; j++) n->expectedOutputArray[j] = 0.0f;
    int modes[] = {TRAIN_PACKET, CONTINUE_TRAINING_PACKET, MODE_TESTING};
    for (int i = 0; i < 3; i++) {
        net->networkType = modes[i];
        float sse;
        n->vectors[2][1] = 0.0625f;
        ASSERT_EQ(TestFact(net, &sse), FALSE, "second output fails");
        n->vectors[2][1] = 0.03125f;
        ASSERT_EQ(TestFact(net, &sse), TRUE, "all outputs pass at boundary");
    }
    DeallocateNetwork(net);
}

/* ------------------------------------------------------------------ */

int main(void)
{
    mountPoint = calloc(1, 1024);
    strcpy(mountPoint, "/tmp");

    InitMutexes();

    printf("=== test_math ===\n");
    RUN_TEST(test_sigmoid_zero);
    RUN_TEST(test_sigmoid_large_positive);
    RUN_TEST(test_sigmoid_large_negative);
    RUN_TEST(test_sigmoid_positive);
    RUN_TEST(test_sigmoid_negative);
    RUN_TEST(test_sigmoid_accuracy);
    RUN_TEST(test_sigmoid_monotonicity);
    RUN_TEST(test_scale_down_at_min);
    RUN_TEST(test_scale_down_at_max);
    RUN_TEST(test_scale_down_midpoint);
    RUN_TEST(test_scale_down_multi);
    RUN_TEST(test_scale_up_at_zero);
    RUN_TEST(test_scale_up_at_one);
    RUN_TEST(test_scale_round_trip);
    RUN_TEST(test_feedforward_linear_output);
    RUN_TEST(test_testfact_correct);
    RUN_TEST(test_testfact_incorrect);
    RUN_TEST(test_testfact_testing_mode);
    RUN_TEST(test_testfact_multi_output_sse);
    RUN_TEST(test_testfact_multi_output_correct);
    RUN_TEST(test_per_output_tolerances);
    PRINT_RESULTS();

    DestroyMutexes();
    free(mountPoint);
    return tests_failed > 0 ? 1 : 0;
}
