#include "nn_matrix_format.h"
#include <unistd.h>
#include <sys/stat.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "test_harness.h"
#include "common.h"
#include "packet.h"
#include "log_utils.h"
#include "nnsd.h"
#include "nn_network.h"
#include "nn_training.h"
#include "nn_fileio.h"
#include "nn_math.h"
#include "nn_packet.h"
extern void FreePacket(PacketStruct *);

extern char *mountPoint;
extern int debugPackets;
extern int debugMath;
extern int debugEnterExit;

/* Function prototypes (defined in nnsd_test.o) */
int AllocateWeightsAndVectors(ThreadStruct *netPtr);
int DeallocateNetwork(ThreadStruct *netPtr);
int WriteMatrixFile(ThreadStruct *netPtr);
int InitializeNetworkFromMatrixFile(PacketStruct *packet, ThreadStruct **netPtrAddr);
int InitMutexes(void);
void DestroyMutexes(void);

/* ------------------------------------------------------------------ */

static ThreadStruct *make_test_net_with_optimizer(int in_n, int hid_n, int out_n, int use_adam)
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

    net->fileStructPtr->mtxfile         = strdup("/tmp/test_network.mtx");
    net->fileStructPtr->infile          = strdup("/tmp/test_network.csv");
    net->fileStructPtr->outfile         = strdup("/tmp/test_network_out.csv");
    net->fileStructPtr->stsfile         = strdup("/tmp/test_network.sts");
    net->fileStructPtr->failedfactsfile = strdup("/tmp/test_network_failed.csv");

    net->netStructPtr->useAdam = use_adam;
    AllocateWeightsAndVectors(net);

    /* Set BIAS nodes */
    net->netStructPtr->vectors[0][in_n]  = 1.0f;
    net->netStructPtr->vectors[1][hid_n] = 1.0f;

    return net;
}

static ThreadStruct *make_test_net(int in_n, int hid_n, int out_n)
{
    return make_test_net_with_optimizer(in_n, hid_n, out_n, 0);
}

/* ------------------------------------------------------------------ */

static void test_initialize_output_tolerances(void)
{
    ThreadStruct *network = make_test_net(2, 3, 3);
    NetStruct *net = network->netStructPtr;
    double tolerances[] = {0.5, 2.0, 0.0};
    net->scaleOutputArray[0] = 4.0;
    net->scaleOutputArray[1] = 0.25;
    net->scaleOutputArray[2] = 1.0;

    net->taskType = NN_TASK_MULTICLASS_CLASSIFICATION;
    ASSERT_EQ(InitializeOutputTolerances(net, tolerances),
              PACKETVALIDATIONERROR, "Classification rejects tolerances");
    net->taskType = NN_TASK_REGRESSION;
    net->scaleOutputArray[2] = 0.0;
    ASSERT_EQ(InitializeOutputTolerances(net, tolerances),
              PACKETVALIDATIONERROR, "Invalid scale rejected");
    ASSERT_TRUE(!net->outputTolerances && !net->standardizedOutputTolerances,
                "Failed initialization leaves both vectors unset");
    net->scaleOutputArray[2] = 1.0;
    ASSERT_EQ(InitializeOutputTolerances(net, tolerances), SUCCESS,
              "Regression tolerances initialized");
    if (net->outputTolerances && net->standardizedOutputTolerances) {
        tolerances[0] = 99.0;
        ASSERT_TRUE(net->outputTolerances[0] == 0.5 &&
                    net->outputTolerances[1] == 2.0 &&
                    net->outputTolerances[2] == 0.0,
                    "Network owns an independent original-domain copy");
        ASSERT_TRUE(net->standardizedOutputTolerances[0] == 0.125 &&
                    net->standardizedOutputTolerances[1] == 8.0 &&
                    net->standardizedOutputTolerances[2] == 0.0,
                    "Each tolerance uses its own output scale");
        ASSERT_EQ(InitializeOutputTolerances(net, tolerances),
                  PACKETVALIDATIONERROR, "Cannot replace initialized criteria");
    }
    DeallocateNetwork(network);
}

static void test_allocate_weights_and_vectors(void)
{
    ThreadStruct *net = make_test_net(3, 4, 2);

    ASSERT_NOT_NULL(net->netStructPtr->vectors[0], "vectors[0] allocated");
    ASSERT_NOT_NULL(net->netStructPtr->vectors[1], "vectors[1] allocated");
    ASSERT_NOT_NULL(net->netStructPtr->vectors[2], "vectors[2] allocated");
    ASSERT_NOT_NULL(net->netStructPtr->weights[0], "weights[0] allocated");
    ASSERT_NOT_NULL(net->netStructPtr->weights[1], "weights[1] allocated");
    ASSERT_NOT_NULL(net->netStructPtr->weights[0][0], "weights[0][0] allocated");
    ASSERT_NOT_NULL(net->netStructPtr->meanInputArray, "meanInputArray allocated");
    ASSERT_NOT_NULL(net->netStructPtr->scaleInputArray, "scaleInputArray allocated");
    ASSERT_NOT_NULL(net->netStructPtr->expectedOutputArray, "expectedOutputArray allocated");

    DeallocateNetwork(net);
}








static void test_deallocate_network(void)
{
    ThreadStruct *net = make_test_net(2, 2, 1);
    ASSERT_NOT_NULL(net, "net allocated");
    DeallocateNetwork(net);
    /* net is now freed by DeallocateNetwork */
    ASSERT_TRUE(1, "DeallocateNetwork did not crash");
}

static void test_write_matrix_file(void)
{
    ThreadStruct *net = make_test_net(2, 3, 1);

    net->netStructPtr->weights[0][0][0] = 0.123f;
    net->netStructPtr->weights[0][1][2] = 0.456f;
    net->netStructPtr->weights[1][0][0] = 0.789f;
    net->netStructPtr->meanInputArray[0] = 0.0f;
    net->netStructPtr->scaleInputArray[0] = 1.0f;

    free(net->fileStructPtr->mtxfile);
    net->fileStructPtr->mtxfile = strdup("/tmp/test_nnsd_unit.mtx");

    ASSERT_EQ(WriteMatrixFile(net), FWRITEERROR, "Reject missing regression tolerances");
    const double tolerance = 0.1;
    ASSERT_EQ(InitializeOutputTolerances(net->netStructPtr, &tolerance),
              SUCCESS, "Initialize write fixture tolerance");
    int ccode = WriteMatrixFile(net);
    ASSERT_EQ(ccode, SUCCESS, "WriteMatrixFile returns SUCCESS");

    /* A failed checkpoint must leave the published matrix inode untouched. */
    struct stat before, after;
    ASSERT_EQ(stat(net->fileStructPtr->mtxfile, &before), 0, "Matrix exists");
    double *savedTolerances = net->netStructPtr->outputTolerances;
    net->netStructPtr->outputTolerances = NULL;
    int failedWrite = WriteMatrixFile(net);
    net->netStructPtr->outputTolerances = savedTolerances;
    ASSERT_EQ(failedWrite, FWRITEERROR, "Invalid checkpoint rejected");
    ASSERT_EQ(stat(net->fileStructPtr->mtxfile, &after), 0, "Matrix survives");
    ASSERT_TRUE(before.st_ino == after.st_ino && before.st_size == after.st_size,
                "Failed checkpoint preserves published matrix");

    ASSERT_EQ(WriteMatrixFile(net), SUCCESS, "Replace checkpoint");
    ASSERT_EQ(stat(net->fileStructPtr->mtxfile, &after), 0, "Replacement exists");
    ASSERT_TRUE(before.st_ino != after.st_ino, "Checkpoint replaces rather than truncates");
    unlink(net->fileStructPtr->mtxfile);

    DeallocateNetwork(net);
}

static void check_matrix_file_round_trip(int use_adam)
{
    /* Write a known network */
    ThreadStruct *net = make_test_net_with_optimizer(2, 3, 1, use_adam);

    net->netStructPtr->learningRate              = 0.25f;
    net->netStructPtr->momentum                  = 0.15f;
    net->netStructPtr->trainingSuccessPercentage = 85.0f;
    net->netStructPtr->weights[0][0][0] = 0.111f;
    net->netStructPtr->weights[0][0][1] = 0.222f;
    net->netStructPtr->weights[1][0][0] = 0.333f;
    net->netStructPtr->meanInputArray[0] =
        -1.23456789012345;
    net->netStructPtr->scaleInputArray[0] =
        0.98765432109876;
    net->netStructPtr->meanInputArray[1] =
        123.456789012345;
    net->netStructPtr->scaleInputArray[1] =
        10.1234567890123;
    net->netStructPtr->meanOutputArray[0] = 0.0f;
    net->netStructPtr->scaleOutputArray[0] = 4.0;
    const double tolerance = 0.123456789012345;
    ASSERT_EQ(InitializeOutputTolerances(net->netStructPtr, &tolerance),
              SUCCESS, "Initialize persisted tolerance");

    free(net->fileStructPtr->mtxfile);
    net->fileStructPtr->mtxfile = strdup("/tmp/test_nnsd_roundtrip.mtx");

    NetStruct *saved = net->netStructPtr;
    saved->adamBeta1 = 0.8f;
    saved->adamBeta2 = 0.95f;
    saved->adamEpsilon = 1e-7f;
    saved->adamT = use_adam ? 17 : 0;
    saved->numberOfPasses = 9;
    saved->weightDecay = 0.001f;
    saved->dropoutRate = use_adam ? 0.0f : 0.2f;
    saved->confidenceThreshold = 0.7f;
    for (int l = 0; l < saved->layers - 1; l++)
        for (int j = 0; j <= saved->neurons[l]; j++)
            for (int k = 0; k < saved->neurons[l+1]; k++) {
                saved->previousWeightChange[l][j][k] = 0.01f * (1+l+j+k);
                if (use_adam) {
                    saved->adamM[l][j][k] = -0.02f * (1+l+j+k);
                    saved->adamV[l][j][k] = 0.03f * (1+l+j+k);
                }
            }


    /* Read it back via InitializeNetworkFromMatrixFile */
    PacketStruct packet;
    memset(&packet, 0, sizeof(packet));
    packet.netID           = 42;
    packet.packetType      = CONTINUE_TRAINING_PACKET;
    packet.trainingSuccessPercentage = 12.0f;
    packet.useAdam         = !use_adam;
    packet.adamBeta1       = 0.9f;
    packet.adamBeta2       = 0.999f;
    packet.adamEpsilon     = 1e-8f;
    packet.src             = "roundtrip_test";
    packet.nudgeAmount     = 0.01f;
    packet.inputFileHasHeader = FALSE;
    packet.mtxfile         = "/tmp/test_nnsd_roundtrip.mtx";
    /* infile must exist for LoadAndValidateInputFile – create a minimal one */
    packet.infile          = "/tmp/test_nnsd_roundtrip_in.csv";
    packet.outfile         = "/tmp/test_nnsd_roundtrip_out.csv";
    packet.stsfile         = "/tmp/test_nnsd_roundtrip.sts";
    packet.failedfactsfile = "/tmp/test_nnsd_roundtrip_failed.csv";

    /* Create a minimal input CSV (2 inputs + 1 output for a 2-3-1 net) */
    FILE *csv = fopen("/tmp/test_nnsd_roundtrip_in.csv", "w");
    if (csv) {
        fprintf(csv, "0.1,0.2,0.9\n");
        fprintf(csv, "0.8,0.7,0.1\n");
        fclose(csv);
    }

    free(net->fileStructPtr->infile);
    net->fileStructPtr->infile = strdup(packet.infile);
    net->networkType = TRAIN_PACKET;
    ASSERT_EQ(LoadAndValidateInputFile(net), SUCCESS, "Load training fixture");
    saved->trainingPopulationFingerprint = TrainingPopulationFingerprint(net);
    ASSERT_EQ(WriteMatrixFile(net), SUCCESS, "WriteMatrixFile round-trip write");

    ThreadStruct *testNetwork = NULL;
    packet.packetType = TEST_PACKET;
    int testCode = InitializeNetworkFromMatrixFile(&packet, &testNetwork);
    ASSERT_EQ(testCode, SUCCESS, "Test matrix load succeeds");
    if (testNetwork != NULL) {
        ASSERT_TRUE(testNetwork->netStructPtr->trainingSuccessPercentage ==
                    net->netStructPtr->trainingSuccessPercentage,
                    "Testing preserves persisted success percentage");
        RemoveNetwork(testNetwork);
    }
    packet.packetType = CONTINUE_TRAINING_PACKET;

    csv = fopen(packet.infile, "w");
    if (csv) { fputs("0.1,0.2,0.8\n0.8,0.7,0.1\n", csv); fclose(csv); }
    ThreadStruct *changed = NULL;
    ASSERT_EQ(InitializeNetworkFromMatrixFile(&packet, &changed),
              PACKETVALIDATIONERROR, "Changed training population rejected");
    if (changed) RemoveNetwork(changed);
    csv = fopen(packet.infile, "w");
    if (csv) { fputs("0.10,0.20,0.90\n0.80,0.70,0.10\n", csv); fclose(csv); }

    ThreadStruct *net2 = NULL;
    int rcode = InitializeNetworkFromMatrixFile(&packet, &net2);
    ASSERT_EQ(rcode, SUCCESS, "InitializeNetworkFromMatrixFile returns SUCCESS");
    ASSERT_NOT_NULL(net2, "net2 not null after read");

    if (net2 != NULL && net2->netStructPtr != NULL) {
        ASSERT_EQ(net2->netStructPtr->layers, net->netStructPtr->layers, "layers round-trip");
        ASSERT_EQ(net2->netStructPtr->neurons[0], net->netStructPtr->neurons[0], "neurons[0] round-trip");
        ASSERT_EQ(net2->netStructPtr->neurons[1], net->netStructPtr->neurons[1], "neurons[1] round-trip");
        ASSERT_EQ(net2->netStructPtr->neurons[2], net->netStructPtr->neurons[2], "neurons[2] round-trip");
        ASSERT_FLOAT_NEAR(net2->netStructPtr->learningRate, net->netStructPtr->learningRate, 0.001f,
                          "learningRate round-trip");
        ASSERT_FLOAT_NEAR(net2->netStructPtr->momentum, net->netStructPtr->momentum, 0.001f,
                          "momentum round-trip");
        ASSERT_FLOAT_NEAR(net2->netStructPtr->weights[0][0][0], net->netStructPtr->weights[0][0][0], 0.001f,
                          "weight[0][0][0] round-trip");
        ASSERT_FLOAT_NEAR(net2->netStructPtr->weights[1][0][0], net->netStructPtr->weights[1][0][0], 0.001f,
                          "weight[1][0][0] round-trip");
        ASSERT_FLOAT_NEAR(net2->netStructPtr->meanInputArray[0], net->netStructPtr->meanInputArray[0], 0.001f,
                          "meanInputArray[0] round-trip");
        ASSERT_FLOAT_NEAR(net2->netStructPtr->scaleInputArray[0], net->netStructPtr->scaleInputArray[0], 0.001f,
                          "scaleInputArray[0] round-trip");
        NetStruct *loaded = net2->netStructPtr;
        NetStruct *original = net->netStructPtr;
        ASSERT_TRUE(loaded->trainingSuccessPercentage == original->trainingSuccessPercentage,
                    "Continuation preserves success percentage");
        ASSERT_NOT_NULL(loaded->outputTolerances, "Restore original tolerance");
        ASSERT_NOT_NULL(loaded->standardizedOutputTolerances, "Derive loaded tolerance");
        if (loaded->outputTolerances && loaded->standardizedOutputTolerances) {
            ASSERT_TRUE(loaded->outputTolerances[0] == tolerance,
                        "Original tolerance preserved exactly");
            ASSERT_TRUE(loaded->standardizedOutputTolerances[0] == tolerance / 4.0,
                        "Standardized tolerance derived from stored scale");
        }

        for (int j = 0; j < original->neurons[0]; j++) {
            ASSERT_TRUE(
                loaded->meanInputArray[j] ==
                original->meanInputArray[j],
                "FP64 input mean preserved exactly");

            ASSERT_TRUE(
                loaded->scaleInputArray[j] ==
                original->scaleInputArray[j],
                "FP64 input scale preserved exactly");
        }


        ASSERT_EQ(loaded->useAdam, use_adam,
                  "optimizer selection preserved");

        ASSERT_TRUE(loaded->adamT == original->adamT,
                    "optimizer step restored");

        ASSERT_TRUE(loaded->adamBeta1 == original->adamBeta1, "adamBeta1 restored");
        ASSERT_TRUE(loaded->adamBeta2 == original->adamBeta2, "adamBeta2 restored");
        ASSERT_TRUE(loaded->adamEpsilon == original->adamEpsilon, "adamEpsilon restored");
        ASSERT_TRUE(loaded->weightDecay == original->weightDecay, "weightDecay restored");
        ASSERT_TRUE(loaded->dropoutRate == original->dropoutRate, "dropoutRate restored");
        ASSERT_TRUE(loaded->numberOfPasses == original->numberOfPasses, "numberOfPasses restored");
        ASSERT_TRUE(loaded->confidenceThreshold == original->confidenceThreshold, "confidenceThreshold restored");
        int state_valid = 1;

        for (int l = 0; l < loaded->layers - 1; l++) {

            if (use_adam) {
                ASSERT_NOT_NULL(loaded->adamM[l],
                                "Adam first moment allocated");
                ASSERT_NOT_NULL(loaded->adamV[l],
                                "Adam second moment allocated");

                if (!loaded->adamM[l] || !loaded->adamV[l]) {
                    state_valid = 0;
                    continue;
                }
            } else {
                ASSERT_TRUE(loaded->adamM[l] == NULL,
                            "SGD does not allocate Adam M");
                ASSERT_TRUE(loaded->adamV[l] == NULL,
                            "SGD does not allocate Adam V");
            }

            for (int j = 0; j <= loaded->neurons[l]; j++) {

                if (use_adam) {
                    ASSERT_NOT_NULL(loaded->adamM[l][j],
                                    "Adam M row allocated");
                    ASSERT_NOT_NULL(loaded->adamV[l][j],
                                    "Adam V row allocated");

                    if (!loaded->adamM[l][j] ||
                        !loaded->adamV[l][j]) {
                        state_valid = 0;
                        continue;
                    }
                }

                for (int k = 0;
                     k < loaded->neurons[l+1]; k++) {

                    ASSERT_TRUE(
                        loaded->weights[l][j][k] ==
                        original->weights[l][j][k],
                        "matrix weight preserved exactly");

                    ASSERT_TRUE(loaded->previousWeightChange[l][j][k] ==
                                original->previousWeightChange[l][j][k],
                                "Momentum restored exactly");
                    if (use_adam) {
                        ASSERT_TRUE(
                            loaded->adamM[l][j][k] == original->adamM[l][j][k],
                            "Adam first moment restored exactly");

                        ASSERT_TRUE(
                            loaded->adamV[l][j][k] == original->adamV[l][j][k],
                            "Adam second moment restored exactly");
                    }
                }
            }
        }

        if (use_adam && state_valid && rcode == SUCCESS) {

            CpuContext *ctx = CpuInit(net2, 2);

            ASSERT_NOT_NULL(ctx,
                            "CPU Adam context initialized");

            if (ctx) {
                CpuEpochResult result = {0};

                int rc = CpuTrainEpoch(ctx, &result);

                ASSERT_EQ(rc, 0,
                          "CPU Adam epoch succeeded");

                ASSERT_TRUE(result.passComplete,
                            "CPU Adam epoch completed");

                ASSERT_EQ(result.processedFacts, 2,
                          "CPU Adam processed both samples");

                ASSERT_TRUE(
                    isfinite(result.sumSquaredError),
                    "CPU Adam SSE is finite");

                ASSERT_TRUE(loaded->adamT == original->adamT + 1,
                            "Adam advanced one optimizer step");

                int changed_weights = 0;
                int changed_m = 0;
                int changed_v = 0;

                for (int l = 0;
                     l < loaded->layers - 1; l++) {

                    for (int j = 0;
                         j <= loaded->neurons[l]; j++) {

                        for (int k = 0;
                             k < loaded->neurons[l+1]; k++) {

                            float w = loaded->weights[l][j][k];
                            float m = loaded->adamM[l][j][k];
                            float v = loaded->adamV[l][j][k];

                            ASSERT_TRUE(isfinite(w),
                                        "trained weight finite");
                            ASSERT_TRUE(isfinite(m),
                                        "Adam M finite");
                            ASSERT_TRUE(isfinite(v) && v >= 0.0f,
                                        "Adam V finite and nonnegative");

                            if (w != original->weights[l][j][k])
                                changed_weights++;

                            if (m != 0.0f)
                                changed_m++;

                            if (v != 0.0f)
                                changed_v++;
                        }
                    }
                }

                ASSERT_TRUE(changed_weights > 0,
                            "Adam updated loaded weights");

                ASSERT_TRUE(changed_m > 0,
                            "Adam updated first moments");

                ASSERT_TRUE(changed_v > 0,
                            "Adam updated second moments");

                printf(
                    "Adam matrix reload: steps=%ld "
                    "changed_weights=%d changed_m=%d "
                    "changed_v=%d SSE=%.9f\n",
                    (long)loaded->adamT,
                    changed_weights,
                    changed_m,
                    changed_v,
                    result.sumSquaredError);

                CpuFree(ctx);
            }
        }

        /* Compare an uninterrupted epoch with an epoch after checkpoint reload.
         * Exercise dropout for both optimizers using identical batch sizes. */
        loaded->dropoutRate = 0.25f;
        CpuContext *continuous = CpuInit(net2, 2);
        ASSERT_NOT_NULL(continuous, "Continuous CPU context");
        if (continuous) {
            CpuEpochResult first = {0}, next = {0}, resumed = {0};
            ASSERT_EQ(CpuTrainEpoch(continuous, &first), 0, "First epoch");
            ASSERT_TRUE(first.passComplete, "First epoch complete");
            loaded->numberOfPasses++;
            ASSERT_EQ(WriteMatrixFile(net2), SUCCESS, "Save recovery checkpoint");
            packet.netID = 43;
            ThreadStruct *recovered = NULL;
            ASSERT_EQ(InitializeNetworkFromMatrixFile(&packet, &recovered),
                      SUCCESS, "Reload recovery checkpoint");
            ASSERT_EQ(CpuTrainEpoch(continuous, &next), 0, "Uninterrupted epoch");
            if (recovered) {
                NetStruct *restored = recovered->netStructPtr;
                ASSERT_EQ(restored->numberOfPasses, loaded->numberOfPasses,
                          "Checkpoint epoch count");
                CpuContext *restart = CpuInit(recovered, 2);
                ASSERT_NOT_NULL(restart, "Recovered CPU context");
                if (restart) {
                    ASSERT_EQ(CpuTrainEpoch(restart, &resumed), 0, "Recovered epoch");
                    ASSERT_TRUE(next.passComplete && resumed.passComplete,
                                "Both epochs complete");
                    ASSERT_TRUE(next.objectiveLoss == resumed.objectiveLoss,
                                "Recovered objective loss matches");
                    ASSERT_TRUE(loaded->adamT == restored->adamT, "Optimizer step matches");
                    for (int l = 0; l < loaded->layers - 1; l++)
                        for (int j = 0; j <= loaded->neurons[l]; j++)
                            for (int k = 0; k < loaded->neurons[l+1]; k++) {
                                ASSERT_TRUE(loaded->weights[l][j][k] == restored->weights[l][j][k],
                                            "Recovered weight matches");
                                ASSERT_TRUE(loaded->previousWeightChange[l][j][k] == restored->previousWeightChange[l][j][k],
                                            "Recovered momentum matches");
                                if (use_adam) {
                                    ASSERT_TRUE(loaded->adamM[l][j][k] == restored->adamM[l][j][k],
                                                "Recovered first moment matches");
                                    ASSERT_TRUE(loaded->adamV[l][j][k] == restored->adamV[l][j][k],
                                                "Recovered second moment matches");
                                }
                            }
                    CpuFree(restart);
                }
                RemoveNetwork(recovered);
            }
            CpuFree(continuous);
            packet.netID = 42;
        }

        RemoveNetwork(net2);

        ASSERT_TRUE(GetNetwork(packet.netID) == NULL,
                    "loaded network removed from registry");
    }

    DeallocateNetwork(net);
    remove("/tmp/test_nnsd_roundtrip.mtx");
    remove("/tmp/test_nnsd_roundtrip_in.csv");
    remove("/tmp/test_nnsd_roundtrip_out.csv");
    remove("/tmp/test_nnsd_roundtrip.sts");
    remove("/tmp/test_nnsd_roundtrip_failed.csv");
}

/* ------------------------------------------------------------------ */

static void test_matrix_file_round_trip(void)
{
    check_matrix_file_round_trip(0);
}

static void test_adam_matrix_file_round_trip(void)
{
    check_matrix_file_round_trip(1);
}


static void check_task_persistence(
    NNTaskType taskType, int outputDimensions)
{
    ThreadStruct *network =
        make_test_net(2, 3, outputDimensions);

    NetStruct *net = network->netStructPtr;

    net->taskType = taskType;

    int categorical =
        taskType != NN_TASK_REGRESSION;

    network->fileStructPtr->categoricalOutput =
        categorical;

    char directory[] = "/tmp/nnsd_task_test_XXXXXX";

    if (!mkdtemp(directory)) {
        ASSERT_TRUE(0, "Create task test directory");
        DeallocateNetwork(network);
        return;
    }

    char matrix[256], input[256], output[256];
    char stats[256], failed[256];

    snprintf(matrix, sizeof(matrix),
             "%s/network.mtx", directory);
    snprintf(input, sizeof(input),
             "%s/input.csv", directory);
    snprintf(output, sizeof(output),
             "%s/output.csv", directory);
    snprintf(stats, sizeof(stats),
             "%s/stats.csv", directory);
    snprintf(failed, sizeof(failed),
             "%s/failed.csv", directory);

    free(network->fileStructPtr->mtxfile);
    network->fileStructPtr->mtxfile = strdup(matrix);

    if (!categorical) {
        double *tolerances = calloc((size_t)outputDimensions, sizeof(double));
        ASSERT_NOT_NULL(tolerances, "Allocate task tolerances");
        if (!tolerances) goto done;
        for (int j = 0; j < outputDimensions; j++) {
            tolerances[j] = j + 0.5;
            net->scaleOutputArray[j] = j + 2.0;
        }
        int initResult = InitializeOutputTolerances(net, tolerances);
        free(tolerances);
        ASSERT_EQ(initResult, SUCCESS, "Initialize task tolerances");
        if (initResult != SUCCESS) goto done;
    }
    int result = WriteMatrixFile(network);

    ASSERT_EQ(result, SUCCESS, "Write task matrix");

    if (result != SUCCESS)
        goto done;

    /*
     * RUN requests contain inputs only, allowing
     * the same input fixture for every task.
     */
    FILE *fp = fopen(input, "w");

    ASSERT_NOT_NULL(fp, "Create task input fixture");

    if (!fp)
        goto done;

    fputs("0.1,0.2\n", fp);
    fputs("0.8,0.7\n", fp);

    result = fclose(fp);

    ASSERT_EQ(result, 0, "Close task input fixture");

    if (result != 0)
        goto done;

    PacketStruct packet = {0};

    packet.netID = 44;
    packet.packetType = RUN_PACKET;
    packet.src = "task_persistence_test";
    packet.mtxfile = matrix;
    packet.infile = input;
    packet.outfile = output;
    packet.stsfile = stats;
    packet.failedfactsfile = failed;
    packet.categoricalOutput = categorical;

    ThreadStruct *loaded = NULL;

    result = InitializeNetworkFromMatrixFile(
        &packet, &loaded);

    ASSERT_EQ(result, SUCCESS,
              "Restore network with matching task");

    ASSERT_NOT_NULL(loaded, "Restored network");

    if (loaded) {
        ASSERT_EQ(loaded->netStructPtr->taskType,
                  taskType, "Persisted task type");

        NetStruct *restored = loaded->netStructPtr;
        if (categorical) {
            ASSERT_TRUE(!restored->outputTolerances &&
                        !restored->standardizedOutputTolerances,
                        "Classification has no tolerance vectors");
        } else {
            ASSERT_NOT_NULL(restored->outputTolerances, "Restore task tolerances");
            ASSERT_NOT_NULL(restored->standardizedOutputTolerances, "Derive task tolerances");
            if (restored->outputTolerances && restored->standardizedOutputTolerances)
                for (int j = 0; j < outputDimensions; j++) {
                    ASSERT_TRUE(restored->outputTolerances[j] == j + 0.5,
                                "Original task tolerance round-trip");
                    ASSERT_TRUE(restored->standardizedOutputTolerances[j] ==
                                (j + 0.5) / (j + 2.0), "Derived task tolerance");
                }
        }
        RemoveNetwork(loaded);
        loaded = NULL;
    }

    /*
     * The request cannot redefine the mathematical
     * task of an existing network.
     */
    packet.categoricalOutput = !categorical;

    result = InitializeNetworkFromMatrixFile(
        &packet, &loaded);

    ASSERT_EQ(result, PACKETVALIDATIONERROR,
              "Reject conflicting requested task");

    ASSERT_TRUE(loaded == NULL,
                "Conflicting request returns NULL");

    if (loaded) {
        RemoveNetwork(loaded);
        loaded = NULL;
    }

    ASSERT_TRUE(GetNetwork(packet.netID) == NULL,
                "Conflicting request not registered");

    packet.categoricalOutput = categorical;

    /*
     * Matrix format 2 stores taskType after the
     * header, five floats and activationFunction.
     */
    long taskOffset =
        NNSD_MATRIX_HEADER_SIZE +
        3 * sizeof(float) + sizeof(int);

    const int invalidTasks[] = {
        -1,
        99,
        outputDimensions == 1
            ? NN_TASK_MULTICLASS_CLASSIFICATION
            : NN_TASK_BINARY_CLASSIFICATION
    };

    for (int index = 0; index < 3; index++) {
        fp = fopen(matrix, "r+b");

        ASSERT_NOT_NULL(fp, "Open matrix for corruption");

        if (!fp)
            goto done;

        int seekResult = fseek(fp, taskOffset, SEEK_SET);

        size_t written = seekResult == 0
            ? fwrite(&invalidTasks[index],
                     sizeof(int), 1, fp)
            : 0;

        int closeResult = fclose(fp);

        ASSERT_TRUE(written == 1 && closeResult == 0,
                    "Write invalid stored task");

        if (written != 1 || closeResult != 0)
            goto done;

        result = InitializeNetworkFromMatrixFile(
            &packet, &loaded);

        ASSERT_EQ(result, FREADERROR,
                  "Reject invalid stored task");

        ASSERT_TRUE(loaded == NULL,
                    "Invalid task returns NULL");

        if (loaded) {
            RemoveNetwork(loaded);
            loaded = NULL;
        }

        ASSERT_TRUE(GetNetwork(packet.netID) == NULL,
                    "Invalid task not registered");
    }

    printf("Task persistence: task=%d outputs=%d tested\n",
           (int)taskType, outputDimensions);

done:
    DeallocateNetwork(network);

    remove(matrix);
    remove(input);
    remove(output);
    remove(stats);
    remove(failed);
    rmdir(directory);
}

static void test_task_persistence(void)
{
    check_task_persistence(NN_TASK_REGRESSION, 1);
    check_task_persistence(NN_TASK_REGRESSION, 3);

    check_task_persistence(
        NN_TASK_BINARY_CLASSIFICATION, 1);

    check_task_persistence(
        NN_TASK_MULTICLASS_CLASSIFICATION, 3);
}

static void test_matrix_failure_paths(void)
{
    ThreadStruct *net = make_test_net(2, 3, 1);

    char directory[] = "/tmp/nnsd_matrix_test_XXXXXX";

    if (!mkdtemp(directory)) {
        ASSERT_TRUE(0, "Create matrix test directory");
        DeallocateNetwork(net);
        return;
    }

    char matrix[256], damaged[256], input[256];
    char output[256], stats[256], failed[256];

    snprintf(matrix, sizeof(matrix),
             "%s/valid.mtx", directory);
    snprintf(damaged, sizeof(damaged),
             "%s/damaged.mtx", directory);
    snprintf(input, sizeof(input),
             "%s/input.csv", directory);
    snprintf(output, sizeof(output),
             "%s/output.csv", directory);
    snprintf(stats, sizeof(stats),
             "%s/stats.csv", directory);
    snprintf(failed, sizeof(failed),
             "%s/failed.csv", directory);

    unsigned char *data = NULL;
    FILE *fp = NULL;

    free(net->fileStructPtr->mtxfile);
    net->fileStructPtr->mtxfile = strdup(matrix);

    const double tolerance = 0.5;
    ASSERT_EQ(InitializeOutputTolerances(net->netStructPtr, &tolerance),
              SUCCESS, "Initialize failure fixture tolerance");
    int rc = WriteMatrixFile(net);

    ASSERT_EQ(rc, SUCCESS, "Write valid matrix fixture");

    if (rc != SUCCESS)
        goto done;

    fp = fopen(matrix, "rb");

    ASSERT_NOT_NULL(fp, "Open valid matrix fixture");

    if (!fp)
        goto done;

    if (fseek(fp, 0, SEEK_END) != 0) {
        ASSERT_TRUE(0, "Seek matrix end");
        goto done;
    }

    long length = ftell(fp);

    ASSERT_TRUE(length > 0, "Valid matrix is nonempty");

    if (length <= 0)
        goto done;

    rewind(fp);

    data = malloc((size_t)length);

    ASSERT_NOT_NULL(data, "Allocate matrix fixture buffer");

    if (!data)
        goto done;

    size_t bytes = fread(data, 1, (size_t)length, fp);

    fclose(fp);
    fp = NULL;

    ASSERT_TRUE(bytes == (size_t)length,
                "Read complete matrix fixture");

    if (bytes != (size_t)length)
        goto done;

    fp = fopen(input, "w");

    ASSERT_NOT_NULL(fp, "Create input fixture");

    if (!fp)
        goto done;

    fputs("0.1,0.2,0.9\n", fp);
    fputs("0.8,0.7,0.1\n", fp);

    rc = fclose(fp);
    fp = NULL;

    ASSERT_EQ(rc, 0, "Close input fixture");

    if (rc != 0)
        goto done;

    PacketStruct packet = {0};

    packet.netID = 43;
    packet.packetType = TRAIN_PACKET;
    packet.src = "matrix_failure_test";
    packet.mtxfile = damaged;
    packet.infile = input;
    packet.outfile = output;
    packet.stsfile = stats;
    packet.failedfactsfile = failed;
    packet.adamBeta1 = 0.9f;
    packet.adamBeta2 = 0.999f;
    packet.adamEpsilon = 1e-8f;

    int total = 0;
    int passed = 0;

    for (int adam = 0; adam <= 1; adam++) {

        packet.useAdam = adam;

        /*
         * Test every truncated prefix, including
         * an empty matrix file.
         */
        for (long cut = 0; cut < length; cut++) {

            fp = fopen(damaged, "wb");

            if (!fp) {
                ASSERT_TRUE(0, "Create truncated matrix");
                goto done;
            }

            size_t written =
                fwrite(data, 1, (size_t)cut, fp);

            int close_rc = fclose(fp);
            fp = NULL;

            if (written != (size_t)cut ||
                close_rc != 0) {
                ASSERT_TRUE(0, "Write truncated matrix");
                goto done;
            }

            ThreadStruct *loaded = NULL;

            rc = InitializeNetworkFromMatrixFile(
                &packet, &loaded);

            int valid_failure =
                rc != SUCCESS &&
                loaded == NULL &&
                GetNetwork(packet.netID) == NULL;

            total++;

            if (valid_failure) {
                passed++;
            } else {
                printf(
                    "FAIL truncated matrix: "
                    "adam=%d cut=%ld/%ld rc=%d\n",
                    adam, cut, length, rc);
            }

            ASSERT_TRUE(rc != SUCCESS,
                        "Reject truncated matrix");

            ASSERT_TRUE(loaded == NULL,
                        "Failed constructor returns NULL");

            ASSERT_TRUE(GetNetwork(packet.netID) == NULL,
                        "Failed constructor not registered");

            if (!valid_failure) {
                ThreadStruct *registered =
                    GetNetwork(packet.netID);

                if (registered)
                    RemoveNetwork(registered);
                else if (loaded)
                    DeallocateNetwork(loaded);

                goto done;
            }
        }
    }

    printf("Matrix truncation: %d/%d passed\n",
           passed, total);


    /*
     * Reject complete matrix files containing invalid
     * format identifiers or normalization statistics.
     *
     * Fixture architecture: 2-3-1.
     */
    const size_t meanOffset =
        (size_t)length - 6 * sizeof(double) - sizeof(int) - sizeof(double);

    const size_t scaleOffset =
        (size_t)length - 3 * sizeof(double) - sizeof(int) - sizeof(double);

    const struct {
        const char *name;
        size_t offset;
        int byteMutation;
        double value;
    } corruptions[] = {
        {"Invalid magic",       0, 1, 0.0},
        {"Unsupported version", 7, 1, 0.0},
        {"Invalid tolerance count", (size_t)length - sizeof(double) - sizeof(int), 1, 0.0},
        {"Negative tolerance", (size_t)length - sizeof(double), 0, -1.0},
        {"NaN tolerance", (size_t)length - sizeof(double), 0, NAN},
        {"Infinite tolerance", (size_t)length - sizeof(double), 0, INFINITY},

        {"NaN input mean", meanOffset, 0, NAN},
        {"Positive infinite mean", meanOffset, 0, INFINITY},
        {"Negative infinite mean", meanOffset, 0, -INFINITY},

        {"Zero input scale", scaleOffset, 0, 0.0},
        {"Negative input scale", scaleOffset, 0, -1.0},
        {"NaN input scale", scaleOffset, 0, NAN},
        {"Infinite input scale", scaleOffset, 0, INFINITY},
        {"Negative infinite scale", scaleOffset, 0, -INFINITY},

        {"Invalid second mean",
         meanOffset + sizeof(double), 0, NAN},

        {"Invalid second scale",
         scaleOffset + sizeof(double), 0, 0.0}
    };

    int corruptionTotal = 0;
    int corruptionPassed = 0;

    for (int adam = 0; adam <= 1; adam++) {
        packet.useAdam = adam;

        for (size_t k = 0;
             k < sizeof(corruptions) / sizeof(corruptions[0]);
             k++) {

            unsigned char *copy = malloc((size_t)length);

            ASSERT_NOT_NULL(copy, "Corruption fixture allocated");

            if (!copy)
                goto done;

            memcpy(copy, data, (size_t)length);

            if (corruptions[k].byteMutation) {
                copy[corruptions[k].offset] ^= 0xff;
            } else {
                memcpy(copy + corruptions[k].offset,
                       &corruptions[k].value,
                       sizeof(double));
            }

            fp = fopen(damaged, "wb");

            if (!fp) {
                free(copy);
                ASSERT_TRUE(0, "Open corrupt matrix fixture");
                goto done;
            }

            size_t written =
                fwrite(copy, 1, (size_t)length, fp);

            free(copy);

            int close_rc = fclose(fp);
            fp = NULL;

            if (written != (size_t)length || close_rc != 0) {
                ASSERT_TRUE(0, "Write corrupt matrix fixture");
                goto done;
            }

            ThreadStruct *candidate = NULL;

            rc = InitializeNetworkFromMatrixFile(
                &packet, &candidate);

            ThreadStruct *registered =
                GetNetwork(packet.netID);

            int rejected =
                rc == FREADERROR &&
                candidate == NULL &&
                registered == NULL;

            corruptionTotal++;
            corruptionPassed += rejected;

            printf("Matrix corruption: %s adam=%d %s\n",
                   corruptions[k].name,
                   adam,
                   rejected ? "PASS" : "FAIL");

            ASSERT_EQ(rc, FREADERROR,
                      "Reject corrupt matrix");

            ASSERT_TRUE(candidate == NULL,
                        "Corrupt matrix returns NULL");

            ASSERT_TRUE(registered == NULL,
                        "Corrupt matrix not registered");

            if (registered)
                RemoveNetwork(registered);
            else if (candidate)
                DeallocateNetwork(candidate);
        }
    }

    printf("Matrix corruption: %d/%d passed\n",
           corruptionPassed, corruptionTotal);

    /*
     * Missing matrix file.
     */
    remove(damaged);

    ThreadStruct *loaded = NULL;

    rc = InitializeNetworkFromMatrixFile(
        &packet, &loaded);

    ASSERT_TRUE(rc != SUCCESS,
                "Reject missing matrix");

    ASSERT_TRUE(loaded == NULL,
                "Missing matrix returns NULL");

    ASSERT_TRUE(GetNetwork(packet.netID) == NULL,
                "Missing matrix not registered");

    /*
     * Confirm a valid matrix still loads after all
     * the preceding constructor failures.
     */
    packet.mtxfile = matrix;

    rc = InitializeNetworkFromMatrixFile(
        &packet, &loaded);

    ASSERT_EQ(rc, SUCCESS,
              "Valid matrix loads after failures");

    ASSERT_NOT_NULL(loaded,
                    "Valid matrix returns network");

    if (loaded)
        RemoveNetwork(loaded);

    ASSERT_TRUE(GetNetwork(packet.netID) == NULL,
                "Valid network removed from registry");

done:
    if (fp)
        fclose(fp);

    free(data);
    DeallocateNetwork(net);

    remove(matrix);
    remove(damaged);
    remove(input);
    remove(output);
    remove(stats);
    remove(failed);
    rmdir(directory);
}


static void test_inference_forward(void)
{
    ThreadStruct *ts = make_test_net(2, 3, 1);
    NetStruct *net = ts->netStructPtr;

    net->activationFunction = ACTIVATION_SIGMOID;

    for (int l = 0; l < net->layers - 1; l++)
        for (int i = 0; i <= net->neurons[l]; i++)
            for (int j = 0; j < net->neurons[l+1]; j++)
                net->weights[l][i][j] = 0.0f;

    net->weights[0][0][0] = 0.4f;
    net->weights[0][1][0] = -0.2f;
    net->weights[0][2][0] = 0.3f;

    net->weights[1][0][0] = 0.8f;
    net->weights[1][3][0] = -0.1f;

    net->vectors[0][0] = 0.25f;
    net->vectors[0][1] = 0.75f;

    /* Deliberately invalidate both bias entries. */
    net->vectors[0][2] = 0.0f;
    net->vectors[1][3] = 0.0f;

    double hidden =
        1.0 / (1.0 + exp(-(0.4 * 0.25 -
                           0.2 * 0.75 + 0.3)));

    double expected =
        0.8 * hidden - 0.1;

    int rc = FeedForward(ts);

    ASSERT_EQ(rc, SUCCESS, "Inference forward pass");

    ASSERT_FLOAT_NEAR(net->vectors[0][2],
                      1.0f, 1e-7f,
                      "Input bias restored");

    ASSERT_FLOAT_NEAR(net->vectors[1][3],
                      1.0f, 1e-7f,
                      "Hidden bias restored");

    ASSERT_FLOAT_NEAR(net->vectors[1][0],
                      (float)hidden, 1e-6f,
                      "Hidden activation correct");

    ASSERT_FLOAT_NEAR(net->vectors[2][0],
                      (float)expected, 1e-6f,
                      "Inference output correct");

    DeallocateNetwork(ts);
}


static void test_inference_read_fact(void)
{
    ThreadStruct *ts = make_test_net(2, 3, 1);
    NetStruct *net = ts->netStructPtr;
    FileStruct *fs = ts->fileStructPtr;

    ts->networkType = RUN_PACKET;

    fs->numInputRows = 1;
    fs->inputRows = calloc(1, sizeof(RowStruct));

    fs->inputRows[0].numFields = 2;
    fs->inputRows[0].rowData =
        calloc(2, sizeof(float));

    fs->inputRows[0].rowData[0] = 0.25f;
    fs->inputRows[0].rowData[1] = 0.75f;

    for (int categorical = 0;
         categorical <= 1; categorical++) {

        for (int first = 0; first <= 1; first++) {

            fs->categoricalOutput = categorical;
            fs->groundTruthFirst = first;

            net->vectors[0][0] = -1.0f;
            net->vectors[0][1] = -1.0f;
            net->vectors[0][2] = 0.0f;

            net->expectedOutputArray[0] = -99.0f;

            int rc = ReadFact(ts, 0);

            ASSERT_EQ(rc, SUCCESS,
                      "Read unlabeled inference row");

            ASSERT_FLOAT_NEAR(net->vectors[0][0],
                              0.25f, 1e-7f,
                              "First inference input");

            ASSERT_FLOAT_NEAR(net->vectors[0][1],
                              0.75f, 1e-7f,
                              "Second inference input");

            ASSERT_FLOAT_NEAR(net->vectors[0][2],
                              1.0f, 1e-7f,
                              "Inference input bias");

            ASSERT_FLOAT_NEAR(
                net->expectedOutputArray[0],
                -99.0f, 1e-7f,
                "Inference does not read targets");
        }
    }

    DeallocateNetwork(ts);
}


static void test_output_serialization(void)
{
    struct OutputCase {
        int outputs;
        int categorical;
        int labelFirst;
        int mode;
        float prediction[3];
        float target[3];
        const char *expected;
    };

    static const struct OutputCase cases[] = {
        {1,1,0,MODE_RUNNING,
         {0.25f},{1},
         "0.250000,0.750000,0\n"},

        {1,1,0,MODE_RUNNING,
         {0.50f},{0},
         "0.250000,0.750000,1\n"},

        {1,1,1,MODE_RUNNING,
         {0.75f},{0},
         "1,0.250000,0.750000\n"},

        {1,1,0,MODE_TESTING,
         {0.75f},{0},
         "0.250000,0.750000,1,0\n"},

        {1,1,1,MODE_TESTING,
         {0.25f},{1},
         "0,1,0.250000,0.750000\n"},

        {3,1,0,MODE_RUNNING,
         {0.1f,0.2f,0.8f},{1,0,0},
         "0.250000,0.750000,2\n"},

        {3,1,1,MODE_RUNNING,
         {0.1f,0.8f,0.2f},{1,0,0},
         "1,0.250000,0.750000\n"},

        {3,1,0,MODE_TESTING,
         {0.1f,0.2f,0.8f},{0,1,0},
         "0.250000,0.750000,2,1\n"},

        {3,1,1,MODE_TESTING,
         {0.1f,0.8f,0.2f},{0,0,1},
         "1,2,0.250000,0.750000\n"},

        /* Argmax tie resolves to the first class. */
        {3,1,0,MODE_RUNNING,
         {0.5f,0.5f,0.5f},{0,0,1},
         "0.250000,0.750000,0\n"},

        {1,0,0,MODE_RUNNING,
         {0.625f},{0.125f},
         "0.250000,0.750000,0.625000\n"},

        {1,0,0,MODE_TESTING,
         {0.625f},{0.125f},
         "0.250000,0.750000,0.625000,0.125000\n"},

        {3,0,0,MODE_RUNNING,
         {0.125f,0.5f,0.875f},{0,0,0},
         "0.250000,0.750000,"
         "0.125000,0.500000,0.875000\n"},

        {3,0,0,MODE_TESTING,
         {0.125f,0.5f,0.875f},
         {0.25f,0.5f,0.75f},
         "0.250000,0.750000,"
         "0.125000,0.500000,0.875000,"
         "0.250000,0.500000,0.750000\n"}
    };

    int total = sizeof(cases) / sizeof(cases[0]);
    int passed = 0;

    for (int c = 0; c < total; c++) {

        const struct OutputCase *tc = &cases[c];

        ThreadStruct *ts =
            make_test_net(2, 3, tc->outputs);

        NetStruct *net = ts->netStructPtr;
        FileStruct *fs = ts->fileStructPtr;

        char path[] = "/tmp/nnsd_output_XXXXXX";

        int fd = mkstemp(path);

        if (fd < 0) {
            ASSERT_TRUE(0, "Create output fixture");
            DeallocateNetwork(ts);
            continue;
        }

        close(fd);

        free(fs->outfile);
        fs->outfile = strdup(path);

        fs->categoricalOutput = tc->categorical;
        fs->outputLabelFirst = tc->labelFirst;

        net->vectors[0][0] = 0.25f;
        net->vectors[0][1] = 0.75f;

        for (int j = 0; j < tc->outputs; j++) {
            net->vectors[2][j] = tc->prediction[j];
            net->expectedOutputArray[j] = tc->target[j];
        }

        int rc = WriteOutputFileLine(ts, tc->mode);

        ASSERT_EQ(rc, SUCCESS, "Serialize output row");

        FILE *fp = fopen(path, "r");
        char actual[512] = {0};
        int valid = 0;

        if (fp) {
            if (fgets(actual, sizeof(actual), fp)) {
                valid =
                    strcmp(actual, tc->expected) == 0 &&
                    fgetc(fp) == EOF;
            }

            fclose(fp);
        }

        ASSERT_TRUE(valid, "Exact serialized output");

        if (valid && rc == SUCCESS) {
            passed++;
        } else {
            printf("FAIL output case %d\n"
                   "Expected: %sActual: %s",
                   c, tc->expected, actual);
        }

        remove(path);
        DeallocateNetwork(ts);
    }

    printf("Output serialization: %d/%d passed\n",
           passed, total);
}



static void test_completion_packet_metadata(void)
{
    ThreadStruct *ts = make_test_net(2, 3, 1);

    ASSERT_NOT_NULL(ts, "Network allocated");
    if (!ts) return;

    NetStruct *net = ts->netStructPtr;
    FileStruct *fs = ts->fileStructPtr;

    ts->callbackPort = 12345;

    net->activationFunction = ACTIVATION_TANH;
    net->weightDecay = 0.002f;
    net->dropoutRate = 0.25f;
    net->useAdam = 1;
    net->adamBeta1 = 0.85f;
    net->adamBeta2 = 0.995f;
    net->adamEpsilon = 1e-7f;
    net->trainingTimeout = 600;
    net->trainingStartTime = time(NULL);

    fs->inputFileHasHeader = 1;
    fs->groundTruthFirst = 1;
    fs->categoricalOutput = 1;
    fs->outputLabelFirst = 1;

    int types[] = {
        STATS_PACKET,
        NETFINISHED_PACKET,
        ERROR_PACKET
    };

    for (int i = 0; i < 3; i++) {
        PacketStruct *p = CreatePacketFromThreadStruct(
            ts, types[i], SUCCESS, "Test");

        ASSERT_NOT_NULL(p, "Callback packet allocated");
        if (!p) continue;

        ASSERT_EQ(p->packetType, types[i], "Packet type");
        ASSERT_EQ(p->netID, ts->netID, "Network ID");

        ASSERT_EQ(p->activationFunction,
                  ACTIVATION_TANH, "Activation function");

        ASSERT_FLOAT_NEAR(p->weightDecay,
                          0.002f, 1e-8f, "Weight decay");

        ASSERT_FLOAT_NEAR(p->dropoutRate,
                          0.25f, 1e-7f, "Dropout");

        ASSERT_EQ(p->useAdam, 1, "Adam enabled");

        ASSERT_FLOAT_NEAR(p->adamBeta1,
                          0.85f, 1e-7f, "Adam beta1");

        ASSERT_FLOAT_NEAR(p->adamBeta2,
                          0.995f, 1e-7f, "Adam beta2");

        ASSERT_FLOAT_NEAR(p->adamEpsilon,
                          1e-7f, 1e-12f, "Adam epsilon");

        ASSERT_EQ(p->trainingTimeout, 600,
                  "Training timeout");

        ASSERT_EQ(p->callbackPort, 12345,
                  "Callback port");

        ASSERT_EQ(p->inputFileHasHeader, 1,
                  "Input header flag");

        ASSERT_EQ(p->groundTruthFirst, 1,
                  "Ground truth first");

        ASSERT_EQ(p->categoricalOutput, 1,
                  "Categorical output");

        ASSERT_EQ(p->outputLabelFirst, 1,
                  "Output label first");

        FreePacket(p);
    }

    DeallocateNetwork(ts);
}


/*
 * Configure a deterministic network whose prediction
 * depends on both nonidentity input transformations.
 */
static double configure_normalized_execution(NetStruct *net)
{
    net->meanInputArray[0] = 2.0;
    net->scaleInputArray[0] = 1.0;

    net->meanInputArray[1] = 0.25;
    net->scaleInputArray[1] = 0.125;

    net->weights[0][0][0] = 0.5f;
    net->weights[0][1][0] = -0.25f;
    net->weights[0][2][0] = -0.5f;

    net->weights[1][0][1] = 2.0f;
    net->weights[1][3][1] = -1.0f;

    /* Independent FP64 prediction for raw inputs 7, 0.75. */
    double hidden = 1.0 / (1.0 + exp(-1.0));

    return 100.0 * (2.0 * hidden - 1.0);
}

static void test_regression_execution(void)
{
    for (int first = 0; first <= 1; first++) {
        ThreadStruct *ts = make_test_net(2, 3, 2);

        ASSERT_NOT_NULL(ts, "Regression network allocated");
        if (!ts) continue;

        NetStruct *net = ts->netStructPtr;
        FileStruct *fs = ts->fileStructPtr;

        ts->networkType = TEST_PACKET;
        fs->categoricalOutput = 0;
        fs->groundTruthFirst = first;
        fs->outputLabelFirst = 0;

        net->activationFunction = ACTIVATION_SIGMOID;


        for (int l = 0; l < net->layers - 1; l++)
            for (int i = 0; i <= net->neurons[l]; i++)
                for (int j = 0; j < net->neurons[l+1]; j++)
                    net->weights[l][i][j] = 0.0f;

        /* First input was constant during training. */
        net->meanInputArray[0] = 2.0f;
        net->scaleInputArray[0] = 1.0;

        net->meanInputArray[1] = 0.0f;
        net->scaleInputArray[1] = 1.0f;

        /* First output was constant during training. */
        net->meanOutputArray[0] = 10.0f;
        net->scaleOutputArray[0] = 1.0;

        net->meanOutputArray[1] = 0.0f;
        net->scaleOutputArray[1] = 100.0f;
        double tolerances[] = {0.2, 20.0};
        ASSERT_EQ(InitializeOutputTolerances(net, tolerances), SUCCESS, "Initialize regression tolerances");
        net->weights[1][3][1] = 0.5f;

        fs->numInputRows = 1;
        fs->inputRows = calloc(1, sizeof(RowStruct));
        fs->inputRows[0].numFields = 4;
        fs->inputRows[0].rowData = calloc(4, sizeof(float));

        float *row = fs->inputRows[0].rowData;

        if (first) {
            row[0] = 15.0f;
            row[1] = 60.0f;
            row[2] = 7.0f;
            row[3] = 0.75f;
        } else {
            row[0] = 7.0f;
            row[1] = 0.75f;
            row[2] = 15.0f;
            row[3] = 60.0f;
        }

        int rc = ExecuteTest(ts);

        ASSERT_EQ(rc, SUCCESS, "Regression execution");

        ASSERT_FLOAT_NEAR(net->vectors[0][0],
                          7.0f, 1e-7f,
                          "Original constant input restored");

        ASSERT_FLOAT_NEAR(net->vectors[0][1],
                          0.75f, 1e-7f,
                          "Original varying input restored");

        ASSERT_FLOAT_NEAR(net->vectors[2][0],
                          10.0f, 1e-7f,
                          "Constant prediction");

        ASSERT_FLOAT_NEAR(net->vectors[2][1],
                          50.0f, 1e-6f,
                          "Nonconstant prediction");

        ASSERT_FLOAT_NEAR(net->expectedOutputArray[0],
                          15.0f, 1e-7f,
                          "Original constant-dimension target");

        ASSERT_FLOAT_NEAR(net->expectedOutputArray[1],
                          60.0f, 1e-7f,
                          "Original varying target");

        ASSERT_FLOAT_NEAR(net->mae,
                          7.5f, 1e-6f,
                          "Element-wise MAE");

        ASSERT_FLOAT_NEAR(net->rmse,
                          sqrtf(62.5f), 1e-6f,
                          "Element-wise RMSE");

        ASSERT_FLOAT_NEAR(net->meanSumSquaredError,
                          25.01f, 1e-5f,
                          "Normalized SSE");

        ASSERT_FLOAT_NEAR(net->percentFactsCorrect,
                          0.0f, 1e-7f,
                          "Constant-target mismatch fails record");

        ASSERT_FLOAT_NEAR(net->meanObjectiveLoss, 12.505, 1e-7,
                          "Half SSE summed across outputs");

        ASSERT_EQ(net->numberOfPasses, 1,
                  "Completed test pass");

        /* Now make the constant target correct. */
        row[first ? 0 : 2] = 10.0f;

        rc = ExecuteTest(ts);

        ASSERT_EQ(rc, SUCCESS, "Second regression execution");

        ASSERT_FLOAT_NEAR(net->percentFactsCorrect,
                          100.0f, 1e-6f,
                          "Both outputs satisfy correctness");

        ASSERT_FLOAT_NEAR(net->mae,
                          5.0f, 1e-6f,
                          "MAE with correct constant target");

        ASSERT_FLOAT_NEAR(net->rmse,
                          sqrtf(50.0f), 1e-6f,
                          "RMSE with correct constant target");

        ASSERT_FLOAT_NEAR(net->meanObjectiveLoss, 0.005, 1e-8,
                          "Loss independent of tolerance success");

        /*
         * Verify nonidentity input normalization through
         * the complete regression testing path.
         */
        double expected =
            configure_normalized_execution(net);

        rc = ExecuteTest(ts);

        ASSERT_EQ(rc, SUCCESS,
                  "Nonidentity regression execution");

        ASSERT_FLOAT_NEAR(net->vectors[2][1],
                          expected, 1e-5,
                          "Standardized regression prediction");

        ASSERT_FLOAT_NEAR(net->vectors[0][0],
                          7.0f, 1e-7f,
                          "Regression raw input 0 preserved");

        ASSERT_FLOAT_NEAR(net->vectors[0][1],
                          0.75f, 1e-7f,
                          "Regression raw input 1 preserved");

        ASSERT_FLOAT_NEAR(net->mae,
                          fabs(expected - 60.0) / 2.0,
                          1e-5,
                          "Standardized regression MAE");

        ASSERT_FLOAT_NEAR(net->rmse,
                          fabs(expected - 60.0) / sqrt(2.0),
                          1e-5,
                          "Standardized regression RMSE");

        ASSERT_FLOAT_NEAR(net->meanSumSquaredError,
                          pow(expected / 100.0 - 0.6, 2),
                          1e-6,
                          "Standardized regression SSE");

        ASSERT_FLOAT_NEAR(net->percentFactsCorrect,
                          100.0f, 1e-6f,
                          "Standardized regression correctness");

        ASSERT_FLOAT_NEAR(net->meanObjectiveLoss,
                          0.5 * pow(expected / 100.0 - 0.6, 2),
                          1e-7, "Standardized objective loss");

        /* Add a second fact with a different error; average per fact. */
        RowStruct *rows = realloc(fs->inputRows, 2 * sizeof(*rows));
        ASSERT_NOT_NULL(rows, "Second regression row allocated");
        if (rows) {
            fs->inputRows = rows;
            memset(&rows[1], 0, sizeof(rows[1]));
            rows[1].rowData = malloc(4 * sizeof(float));
            ASSERT_NOT_NULL(rows[1].rowData, "Second row data allocated");
            if (rows[1].rowData) {
                memcpy(rows[1].rowData, rows[0].rowData, 4 * sizeof(float));
                rows[1].numFields = 4;
                rows[1].rowData[first ? 0 : 2] = 12.0f;
                fs->numInputRows = 2;
                net->percentFactsConfident = 99.0f;
                net->percentFactsCorrectAndConfident = 98.0f;
                net->percentFactsIncorrectAndConfident = 1.0f;
                rc = ExecuteTest(ts);
                ASSERT_EQ(rc, SUCCESS, "Two-fact regression execution");
                ASSERT_FLOAT_NEAR(net->meanObjectiveLoss,
                    1.0 + 0.5 * pow(expected / 100.0 - 0.6, 2),
                    1e-7, "Mean objective loss per fact, not per output");
                ASSERT_FLOAT_NEAR(net->percentFactsCorrect, 50.0f, 1e-6f,
                                  "One of two facts satisfies tolerance");
                ASSERT_EQ(net->percentFactsConfident, 0, "No regression confidence");
                ASSERT_EQ(net->percentFactsCorrectAndConfident, 0, "No regression joint confidence");
                ASSERT_EQ(net->percentFactsIncorrectAndConfident, 0, "No regression confident errors");
            }
        }

        /* Training verification uses the same tolerance vector as testing,
         * and must preserve the epoch count, clock and learned weights. */
        ts->networkType = TRAIN_PACKET;
        net->numberOfPasses = 17;
        time_t originalStart = net->trainingStartTime;
        float originalWeight = net->weights[1][3][1];
        rc = EvaluateTrainingWeights(ts);
        ASSERT_EQ(rc, SUCCESS, "Fixed-weight training evaluation");
        ASSERT_EQ(net->numberOfPasses, 17, "Training epoch count preserved");
        ASSERT_EQ(net->trainingStartTime, originalStart, "Training clock preserved");
        ASSERT_FLOAT_NEAR(net->weights[1][3][1], originalWeight, 0.0f,
                          "Training weights unchanged");
        ASSERT_FLOAT_NEAR(net->percentFactsCorrect, fs->numInputRows == 2 ? 50.0f : 100.0f, 1e-7f,
                          "Same tolerance used for verification");
        ts->networkType = TEST_PACKET;

        /* Cancellation before processing any records. */
        ts->statusFlag = STATUS_SHUTDOWN;

        rc = ExecuteTest(ts);

        ASSERT_EQ(rc, NETWORKCANCELEDERROR,
                  "Canceled test returns error");

        ASSERT_EQ(net->numberOfPasses, 0,
                  "Canceled test is not a completed pass");

        ASSERT_FLOAT_NEAR(net->percentFactsCorrect,
                          0.0f, 1e-7f,
                          "Canceled test has no correct records");

        ASSERT_FLOAT_NEAR(net->meanSumSquaredError,
                          0.0f, 1e-7f,
                          "Canceled test has no accumulated SSE");

        ASSERT_FLOAT_NEAR(net->meanObjectiveLoss, 0.0, 1e-12,
                          "Canceled test has no objective loss");

        ASSERT_FLOAT_NEAR(net->mae,
                          0.0f, 1e-7f,
                          "Canceled test MAE");

        ASSERT_FLOAT_NEAR(net->rmse,
                          0.0f, 1e-7f,
                          "Canceled test RMSE");

        unlink(fs->outfile);
        unlink(fs->stsfile);
        unlink(fs->failedfactsfile);

        DeallocateNetwork(ts);
    }
}


static void test_inference_execution(void)
{
    ThreadStruct *ts = make_test_net(2, 3, 2);

    ASSERT_NOT_NULL(ts, "Inference network allocated");
    if (!ts) return;

    NetStruct *net = ts->netStructPtr;
    FileStruct *fs = ts->fileStructPtr;

    ts->networkType = RUN_PACKET;
    fs->categoricalOutput = 0;
    fs->groundTruthFirst = 1;
    fs->outputLabelFirst = 0;

    net->activationFunction = ACTIVATION_SIGMOID;

    for (int l = 0; l < net->layers - 1; l++)
        for (int i = 0; i <= net->neurons[l]; i++)
            for (int j = 0; j < net->neurons[l+1]; j++)
                net->weights[l][i][j] = 0.0f;

    net->meanInputArray[0] = 2.0f;
    net->scaleInputArray[0] = 1.0;

    net->meanInputArray[1] = 0.0f;
    net->scaleInputArray[1] = 1.0f;

    net->meanOutputArray[0] = 10.0f;
    net->scaleOutputArray[0] = 1.0;

    net->meanOutputArray[1] = 0.0f;
    net->scaleOutputArray[1] = 100.0f;
        net->weights[1][3][1] = 0.5f;

    net->expectedOutputArray[0] = -99.0f;
    net->expectedOutputArray[1] = -99.0f;

    fs->numInputRows = 1;
    fs->inputRows = calloc(1, sizeof(RowStruct));
    fs->inputRows[0].numFields = 2;
    fs->inputRows[0].rowData = calloc(2, sizeof(float));

    fs->inputRows[0].rowData[0] = 7.0f;
    fs->inputRows[0].rowData[1] = 0.75f;

    int rc = ExecuteInference(ts);

    ASSERT_EQ(rc, SUCCESS, "Inference execution");

    ASSERT_FLOAT_NEAR(net->vectors[0][0],
                      7.0f, 1e-7f,
                      "Constant input restored");

    ASSERT_FLOAT_NEAR(net->vectors[0][1],
                      0.75f, 1e-7f,
                      "Varying input restored");

    ASSERT_FLOAT_NEAR(net->vectors[2][0],
                      10.0f, 1e-7f,
                      "Constant prediction");

    ASSERT_FLOAT_NEAR(net->vectors[2][1],
                      50.0f, 1e-6f,
                      "Denormalized prediction");

    ASSERT_FLOAT_NEAR(net->expectedOutputArray[0],
                      -99.0f, 1e-7f,
                      "Inference does not read targets");

    ASSERT_FLOAT_NEAR(net->expectedOutputArray[1],
                      -99.0f, 1e-7f,
                      "Second target remains untouched");

    ASSERT_EQ(net->numberOfPasses, 1,
              "Inference pass completed");

    ASSERT_EQ(access(fs->outfile, R_OK), 0,
              "Output file exists");

    double expected =
        configure_normalized_execution(net);

    rc = ExecuteInference(ts);

    ASSERT_EQ(rc, SUCCESS,
              "Nonidentity inference execution");

    ASSERT_FLOAT_NEAR(net->vectors[2][1],
                      expected, 1e-5,
                      "Standardized inference prediction");

    ASSERT_FLOAT_NEAR(net->vectors[0][0],
                      7.0f, 1e-7f,
                      "Inference raw input 0 preserved");

    ASSERT_FLOAT_NEAR(net->vectors[0][1],
                      0.75f, 1e-7f,
                      "Inference raw input 1 preserved");

    ASSERT_FLOAT_NEAR(net->expectedOutputArray[0],
                      -99.0f, 1e-7f,
                      "Inference target 0 untouched");

    ASSERT_FLOAT_NEAR(net->expectedOutputArray[1],
                      -99.0f, 1e-7f,
                      "Inference target 1 untouched");

    /* Cancellation before execution. */
    ts->statusFlag = STATUS_SHUTDOWN;

    rc = ExecuteInference(ts);

    ASSERT_EQ(rc, NETWORKCANCELEDERROR,
              "Inference cancellation");

    ASSERT_EQ(net->numberOfPasses, 0,
              "Canceled inference is not a completed pass");

    ts->statusFlag = STATUS_RUN;

    /* Force output file creation to fail. */
    char *original = fs->outfile;
    fs->outfile = strdup("/dev/null/nnsd-output.csv");

    rc = ExecuteInference(ts);

    ASSERT_EQ(rc, FOPENERROR,
              "Inference propagates output open failure");

    free(fs->outfile);
    fs->outfile = original;

    double tolerances[] = {0.2, 20.0};
    ASSERT_EQ(InitializeOutputTolerances(net, tolerances), SUCCESS, "Initialize regression tolerances");
    /* Exercise the same failure with a valid test row. */
    ts->networkType = TEST_PACKET;

    float *testRow = calloc(4, sizeof(float));

    ASSERT_NOT_NULL(testRow, "Labeled test row allocated");

    if (!testRow) {
        DeallocateNetwork(ts);
        return;
    }

    testRow[0] = 10.0f;
    testRow[1] = 60.0f;
    testRow[2] = 7.0f;
    testRow[3] = 0.75f;

    free(fs->inputRows[0].rowData);
    fs->inputRows[0].rowData = testRow;
    fs->inputRows[0].numFields = 4;

    original = fs->outfile;
    fs->outfile = strdup("/dev/null/nnsd-output.csv");

    rc = ExecuteTest(ts);

    ASSERT_EQ(rc, FOPENERROR,
              "Testing propagates output open failure");

    free(fs->outfile);
    fs->outfile = original;

    unlink(fs->outfile);
    unlink(fs->stsfile);
    unlink(fs->failedfactsfile);

    DeallocateNetwork(ts);
}


static void test_output_file_errors(void)
{
    ThreadStruct *ts = make_test_net(2, 3, 2);

    ASSERT_NOT_NULL(ts, "File error test network");
    if (!ts) return;

    FileStruct *fs = ts->fileStructPtr;

    fs->categoricalOutput = 0;

    char *originalOut = fs->outfile;
    char *originalStats = fs->stsfile;
    char *originalFailed = fs->failedfactsfile;

    const char *paths[] = {
        "/dev/null/nnsd-output.csv",
        "/dev/full"
    };

    const int expected[] = {
        FOPENERROR,
        FWRITEERROR
    };

    for (int i = 0; i < 2; i++) {
        fs->outfile = strdup(paths[i]);
        fs->stsfile = strdup(paths[i]);
        fs->failedfactsfile = strdup(paths[i]);

        ASSERT_EQ(
            WriteOutputFileHeader(ts, MODE_TESTING),
            expected[i],
            "Output header error");

        ASSERT_EQ(
            WriteOutputFileLine(ts, MODE_TESTING),
            expected[i],
            "Output row error");

        ASSERT_EQ(
            WriteStatsFileHeader(ts),
            expected[i],
            "Statistics header error");

        ASSERT_EQ(
            WriteStatsFileLine(ts, 1, 1, 0.0f, 100.0f),
            expected[i],
            "Statistics row error");

        ASSERT_EQ(
            WriteFailedFactsFileHeader(ts),
            expected[i],
            "Failed facts header error");

        ASSERT_EQ(
            WriteFailedFactsFileLine(ts, 0, 0.1f),
            expected[i],
            "Failed facts row error");

        free(fs->outfile);
        free(fs->stsfile);
        free(fs->failedfactsfile);
    }

    fs->outfile = originalOut;
    fs->stsfile = originalStats;
    fs->failedfactsfile = originalFailed;

    DeallocateNetwork(ts);
}


static void test_weight_initialization(void)
{
    const struct {
        const char *name;
        int layers;
        int widths[MAX_LAYERS];
    } architectures[] = {
        {"2-3-1",          3, {2,3,1}},
        {"64-128-64-1",    4, {64,128,64,1}},
        {"784-256-128-10", 4, {784,256,128,10}},
        {"2048-128-32-1",  4, {2048,128,32,1}}
    };

    const struct {
        const char *name;
        int activation;
    } activations[] = {
        {"sigmoid",    ACTIVATION_SIGMOID},
        {"tanh",       ACTIVATION_TANH},
        {"relu",       ACTIVATION_RELU},
        {"leaky_relu", ACTIVATION_LEAKY_RELU}
    };

    char directory[] = "/tmp/nnsd-init-XXXXXX";

    char *created = mkdtemp(directory);

    ASSERT_NOT_NULL(created, "Initialization test directory");

    if (!created)
        return;

    char infile[256];
    char mtxfile[256];
    char outfile[256];
    char stsfile[256];
    char failedfile[256];

    snprintf(infile, sizeof(infile),
             "%s/input.csv", directory);

    snprintf(mtxfile, sizeof(mtxfile),
             "%s/model.mtx", directory);

    snprintf(outfile, sizeof(outfile),
             "%s/output.csv", directory);

    snprintf(stsfile, sizeof(stsfile),
             "%s/stats.csv", directory);

    snprintf(failedfile, sizeof(failedfile),
             "%s/failed.csv", directory);

    int total = 0;
    int passed = 0;

    for (size_t a = 0;
         a < sizeof(architectures)/sizeof(architectures[0]);
         a++) {

        int layers = architectures[a].layers;
        int inputs = architectures[a].widths[0];
        int outputs = architectures[a].widths[layers-1];

        FILE *fp = fopen(infile, "w");

        ASSERT_NOT_NULL(fp, "Initialization input CSV");

        if (!fp)
            break;

        /*
         * Alternating varying and constant input dimensions.
         * Output ranges remain nonconstant.
         */
        for (int row = 0; row < 2; row++) {
            for (int j = 0; j < inputs + outputs; j++) {
                int value;

                if (j >= inputs)
                    value = row;
                else if (j % 2)
                    value = -32;
                else
                    value = 100 + 8 * row;

                fprintf(fp, "%s%d", j ? "," : "", value);
            }

            fprintf(fp, "\n");
        }

        fclose(fp);

        for (size_t b = 0;
             b < sizeof(activations)/sizeof(activations[0]);
             b++) {

            PacketStruct packet = {0};

            packet.netID = 10000 + total * 2;
            packet.packetType = TRAIN_PACKET;
            packet.src = "initialization_test";

            packet.layers = layers;

            memcpy(packet.neurons,
                   architectures[a].widths,
                   sizeof(packet.neurons));

            packet.activationFunction =
                activations[b].activation;

            packet.learningRate = 0.001f;
            double tolerances[10];
            for (int j = 0; j < outputs; j++)
                tolerances[j] = 0.25 * (j + 1);
            packet.outputTolerances = tolerances;
            packet.outputToleranceCount = outputs;
            packet.trainingSuccessPercentage = 95.0f;

            packet.inputFileHasHeader = FALSE;
            packet.groundTruthFirst = FALSE;
            packet.categoricalOutput = FALSE;

            packet.mtxfile = mtxfile;
            packet.infile = infile;
            packet.outfile = outfile;
            packet.stsfile = stsfile;
            packet.failedfactsfile = failedfile;

            ThreadStruct *first = NULL;
            ThreadStruct *second = NULL;

            total++;

            int rc = InitializeNetworkFromPacket(
                &packet, &first);

            ASSERT_EQ(rc, SUCCESS,
                      "First network initialization");

            if (rc != SUCCESS || !first)
                continue;

            packet.netID++;

            rc = InitializeNetworkFromPacket(
                &packet, &second);

            ASSERT_EQ(rc, SUCCESS,
                      "Second network initialization");

            if (rc != SUCCESS || !second) {
                RemoveNetwork(first);
                continue;
            }

            char backup[sizeof(mtxfile) + 4];
            snprintf(backup, sizeof(backup), "%s.bak", mtxfile);
            PacketStruct continuation = packet;
            continuation.packetType = CONTINUE_TRAINING_PACKET;
            continuation.outputTolerances = NULL;
            continuation.outputToleranceCount = 0;
            continuation.mtxfile = backup;
            continuation.netID += 100000;
            ThreadStruct *restored = NULL;
            rc = InitializeNetworkFromMatrixFile(&continuation, &restored);
            ASSERT_EQ(rc, SUCCESS, "Backup is a readable matrix");
            if (restored) {
                ASSERT_TRUE(restored->netStructPtr->weights[0][0][0] ==
                            first->netStructPtr->weights[0][0][0],
                            "Backup preserves previous weights");
                RemoveNetwork(restored);
            }
            unlink(backup);
            ASSERT_EQ(mkdir(backup, 0700), 0, "Create backup failure fixture");
            ThreadStruct *rejected = NULL;
            rc = InitializeNetworkFromPacket(&packet, &rejected);
            ASSERT_TRUE(rc != SUCCESS && rejected == NULL,
                        "TRAIN fails when backup cannot be published");
            if (rejected) RemoveNetwork(rejected);
            rmdir(backup);
            continuation.mtxfile = mtxfile;
            restored = NULL;
            rc = InitializeNetworkFromMatrixFile(&continuation, &restored);
            ASSERT_EQ(rc, SUCCESS, "Live matrix survives backup failure");
            if (restored) {
                ASSERT_TRUE(restored->netStructPtr->weights[0][0][0] ==
                            second->netStructPtr->weights[0][0][0],
                            "Backup failure preserves live weights");
                RemoveNetwork(restored);
            }

            NetStruct *n1 = first->netStructPtr;
            NetStruct *n2 = second->netStructPtr;

            int valid = 1;
            int different = 0;

            int statistics_valid = 1;

            ASSERT_NOT_NULL(n1->outputTolerances, "Original tolerances");
            ASSERT_NOT_NULL(n1->standardizedOutputTolerances, "Standardized tolerances");
            if (n1->outputTolerances && n1->standardizedOutputTolerances) {
                for (int j = 0; j < outputs; j++) {
                    ASSERT_TRUE(n1->outputTolerances[j] == tolerances[j], "Original tolerance");
                    ASSERT_TRUE(n1->standardizedOutputTolerances[j] == 2.0 * tolerances[j],
                                "Tolerance uses fitted output scale");
                }
            }

            for (int j = 0; j < inputs; j++) {
                double expected_mean =
                    (j % 2) ? -32.0 : 104.0;

                double expected_scale =
                    (j % 2) ? 1.0 : 4.0;

                if (n1->meanInputArray[j] != expected_mean ||
                    n2->meanInputArray[j] != expected_mean ||
                    n1->scaleInputArray[j] != expected_scale ||
                    n2->scaleInputArray[j] != expected_scale)
                    statistics_valid = 0;
            }

            ASSERT_TRUE(statistics_valid,
                        "Population input statistics");

            if (!statistics_valid)
                valid = 0;

            printf("Input statistics %s %s: %s\n",
                   architectures[a].name,
                   activations[b].name,
                   statistics_valid ? "PASS" : "FAIL");


            for (int l = 0; l < layers - 1; l++) {

                int fan_in = n1->neurons[l];
                int fan_out = n1->neurons[l+1];

                /*
                 * Independently derive theoretical
                 * variance from the initialization policy.
                 */
                double variance;

                if (packet.activationFunction ==
                        ACTIVATION_RELU) {

                    variance = 2.0 / fan_in;

                } else if (packet.activationFunction ==
                               ACTIVATION_LEAKY_RELU) {

                    variance =
                        2.0 / (1.0001 * fan_in);

                } else {

                    variance =
                        2.0 / ((double)fan_in + fan_out);
                }

                double bound = sqrt(3.0 * variance);
                double sum = 0.0;
                double sumsq = 0.0;

                size_t count =
                    (size_t)fan_in * fan_out;

                int bounds_valid = 1;
                int biases_valid = 1;

                for (int i = 0; i < fan_in; i++) {
                    for (int j = 0; j < fan_out; j++) {

                        double w1 = n1->weights[l][i][j];
                        double w2 = n2->weights[l][i][j];

                        if (!isfinite(w1) ||
                            !isfinite(w2) ||
                            fabs(w1) > bound * 1.000001 ||
                            fabs(w2) > bound * 1.000001)
                            bounds_valid = 0;

                        if (w1 != w2)
                            different = 1;

                        sum += w1;
                        sumsq += w1 * w1;
                    }
                }

                for (int j = 0; j < fan_out; j++) {
                    if (n1->weights[l][fan_in][j] != 0.0f ||
                        n2->weights[l][fan_in][j] != 0.0f)
                        biases_valid = 0;
                }

                double mean = sum / count;
                double second_moment = sumsq / count;

                double mean_se =
                    sqrt(variance / count);

                double moment_se =
                    variance * sqrt(4.0 / (5.0 * count));

                double mean_z =
                    fabs(mean) / mean_se;

                double moment_z =
                    fabs(second_moment - variance) /
                    moment_se;

                int distribution_valid =
                    count < 256 ||
                    (mean_z <= 6.0 && moment_z <= 6.0);

                ASSERT_TRUE(bounds_valid,
                            "Finite weights within bounds");

                ASSERT_TRUE(biases_valid,
                            "Bias weights exactly zero");

                ASSERT_TRUE(distribution_valid,
                            "Initialization distribution");

                int layer_valid =
                    bounds_valid &&
                    biases_valid &&
                    distribution_valid;

                if (!layer_valid)
                    valid = 0;

                printf(
                    "Initialization %s %s layer=%d "
                    "N=%zu mean=%.8g "
                    "variance_ratio=%.6f "
                    "mean_z=%.3f moment_z=%.3f %s\n",
                    architectures[a].name,
                    activations[b].name,
                    l, count, mean,
                    second_moment / variance,
                    mean_z, moment_z,
                    layer_valid ? "PASS" : "FAIL");
            }

            ASSERT_TRUE(different,
                        "Independent initializations differ");

            if (valid && different)
                passed++;

            RemoveNetwork(second);
            RemoveNetwork(first);
        }
    }

    unlink(infile);
    unlink(mtxfile);
    unlink(outfile);
    unlink(stsfile);
    unlink(failedfile);
    rmdir(directory);

    printf("Initialization configurations: %d/%d passed\n",
           passed, total);

    ASSERT_EQ(total, 16,
              "All initialization configurations exercised");

    ASSERT_EQ(passed, 16,
              "All initialization configurations passed");
}

int main(void)
{
    mountPoint = calloc(1, 1024);
    strcpy(mountPoint, "/tmp");

    InitMutexes();

    printf("=== test_network ===\n");
    RUN_TEST(test_allocate_weights_and_vectors);
    RUN_TEST(test_initialize_output_tolerances);
    RUN_TEST(test_weight_initialization);
    RUN_TEST(test_deallocate_network);
    RUN_TEST(test_write_matrix_file);
    RUN_TEST(test_matrix_file_round_trip);
    RUN_TEST(test_task_persistence);
    RUN_TEST(test_adam_matrix_file_round_trip);
    RUN_TEST(test_matrix_failure_paths);
    RUN_TEST(test_inference_forward);
    RUN_TEST(test_inference_read_fact);
    RUN_TEST(test_output_serialization);
    RUN_TEST(test_completion_packet_metadata);
    RUN_TEST(test_regression_execution);
    RUN_TEST(test_inference_execution);
    RUN_TEST(test_output_file_errors);
    PRINT_RESULTS();

    DestroyMutexes();
    free(mountPoint);
    return tests_failed > 0 ? 1 : 0;
}
