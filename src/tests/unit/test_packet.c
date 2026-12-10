#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "test_harness.h"
#include "common.h"
#include "packet.h"
#include "log_utils.h"

extern int debugPackets;
extern int debugEnterExit;

/* tcp_utils.c references these globals/functions from nnsd.c; provide stubs */
int statusFlag = STATUS_RUN;

int GetStatusFlag(void) { return statusFlag; }

/* RPCServerSocket is declared extern in tcp_utils.c (used by ProcessPacketServer) */
int RPCServerSocket = -1;

/* ProcessPacketRPC is called by ProcessPacketServer; stub it out */
int ProcessPacketRPC(PacketStruct *p) { (void)p; return 0; }

/* Declare the functions under test (defined in tcp_utils.o) */
void         FreePacket(PacketStruct *);
char        *PacketToJSON(PacketStruct *);
PacketStruct *JSONToPacket(char *);

/* jSONParserMtx is defined in tcp_utils.c – it will be initialized when
   tcp_utils.o is linked.  We must call pthread_mutex_init on it ourselves
   since tcp_utils.c doesn't have an init function.  We access it via an
   extern declaration. */
#include <pthread.h>
extern pthread_mutex_t jSONParserMtx;

/* ------------------------------------------------------------------ */

static PacketStruct *make_full_packet(void)
{
    PacketStruct *p = calloc(1, sizeof(PacketStruct));
    if (!p) return NULL;

    p->netID                    = 1;
    p->packetType               = TRAIN_PACKET;
    p->ccode                    = 0;
    p->status                   = strdup("OK");
    p->src                      = strdup("testclient");
    p->dest                     = strdup("testserver");
    p->neurons[0] = 2;
    p->neurons[1] = 3;
    p->neurons[2] = 1;
    p->layers                   = 3;
    p->learningRate             = 0.3f;
    p->momentum                 = 0.1f;
    p->trainingSuccessPercentage = 90.0f;
    p->nudgeAmount              = 0.01f;
    p->mtxfile                  = strdup("net1.mtx");
    p->infile                   = strdup("net1.csv");
    p->outfile                  = strdup("net1_out.csv");
    p->stsfile                  = strdup("net1.sts");
    p->failedfactsfile          = strdup("net1_failed.csv");
    p->loadAvg                  = 1.5f;
    p->memFree                  = 1000000L;
    p->swapFree                 = 500000L;
    p->inputFileHasHeader       = 0;
    p->numInputRows             = 100;
    p->meanSumSquaredError      = 0.02f;
    p->percentFactsCorrect      = 95.0f;
    p->confidenceThreshold = 0.87f;
    p->maxEpochs = 123;
    p->meanObjectiveLoss = 0.123456789012345;
    p->percentFactsConfident = 90.0f;
    p->percentFactsCorrectAndConfident = 88.0f;
    p->percentFactsIncorrectAndConfident = 2.0f;
    p->numberOfPasses           = 50;
    return p;
}

/* ------------------------------------------------------------------ */

static void test_free_packet_valid(void)
{
    PacketStruct *p = make_full_packet();
    FreePacket(p);
    ASSERT_TRUE(1, "FreePacket valid did not crash");
}

static void test_free_packet_null_fields(void)
{
    PacketStruct *p = calloc(1, sizeof(PacketStruct));
    FreePacket(p);
    ASSERT_TRUE(1, "FreePacket null fields did not crash");
}

static void test_packet_to_json(void)
{
    PacketStruct *p = make_full_packet();
    char *json = PacketToJSON(p);
    ASSERT_NOT_NULL(json, "PacketToJSON returns non-null");
    ASSERT_TRUE(strstr(json, "netID") != NULL, "JSON contains netID");
    ASSERT_TRUE(strstr(json, "packetType") != NULL, "JSON contains packetType");
    ASSERT_TRUE(strstr(json, "learningRate") != NULL, "JSON contains learningRate");
    free(json);
    FreePacket(p);
}

static void test_json_to_packet(void)
{
    /* Build a minimal JSON string with all required fields */
    char json_buf[4096];
    snprintf(json_buf, sizeof(json_buf),
        "{"
        "\"netID\":7,"
        "\"packetType\":102,"
        "\"ccode\":0,"
        "\"status\":\"OK\","
        "\"src\":\"client\","
        "\"dest\":\"server\","
        "\"neurons\":[2,3,1,0,0,0,0,0],"
        "\"layers\":3,"
        "\"learningRate\":0.3,"
        "\"momentum\":0.1,"
        "\"trainingSuccessPercentage\":90.0,"
        "\"nudgeAmount\":0.01,"
        "\"mtxfile\":\"net.mtx\","
        "\"infile\":\"net.csv\","
        "\"outfile\":\"net_out.csv\","
        "\"stsfile\":\"net.sts\","
        "\"failedfactsfile\":\"net_failed.csv\","
        "\"inputFileHasHeader\":0,"
        "\"loadAvg\":1.0,"
        "\"memFree\":1000000,"
        "\"swapFree\":500000,"
        "\"numInputRows\":10,"
        "\"meanSumSquaredError\":0.01,"
        "\"percentFactsCorrect\":95.0,"
        "\"numberOfPasses\":5"
        "}");

    PacketStruct *p = JSONToPacket(json_buf);
    ASSERT_NOT_NULL(p, "JSONToPacket returns non-null");
    ASSERT_EQ(p->netID, 7, "netID parsed");
    ASSERT_EQ(p->packetType, TRAIN_PACKET, "packetType parsed");
    FreePacket(p);
}

static void test_packet_round_trip(void)
{
    PacketStruct *orig = make_full_packet();
    char *json = PacketToJSON(orig);
    ASSERT_NOT_NULL(json, "PacketToJSON returns non-null");

    if (json == NULL) {
        FreePacket(orig);
        return;
    }

    PacketStruct *copy = JSONToPacket(json);
    ASSERT_NOT_NULL(copy, "JSONToPacket returns non-null");

    if (copy != NULL) {
        ASSERT_EQ(copy->netID, orig->netID, "netID round-trip");
        ASSERT_EQ(copy->packetType, orig->packetType, "packetType round-trip");
        ASSERT_EQ(copy->layers, orig->layers, "layers round-trip");
        ASSERT_FLOAT_NEAR(copy->learningRate, orig->learningRate, 0.001f, "learningRate round-trip");
        ASSERT_FLOAT_NEAR(copy->momentum, orig->momentum, 0.001f, "momentum round-trip");
        ASSERT_EQ(copy->neurons[0], orig->neurons[0], "neurons[0] round-trip");
        ASSERT_EQ(copy->neurons[1], orig->neurons[1], "neurons[1] round-trip");
        ASSERT_STR_EQ(copy->mtxfile, orig->mtxfile, "mtxfile round-trip");
        ASSERT_STR_EQ(copy->stsfile, orig->stsfile, "stsfile round-trip");
        ASSERT_STR_EQ(copy->src, orig->src, "src round-trip");
        ASSERT_EQ(copy->maxEpochs, orig->maxEpochs, "maxEpochs round-trip");
        ASSERT_TRUE(copy->meanObjectiveLoss == orig->meanObjectiveLoss, "FP64 objective loss round-trip");
        ASSERT_FLOAT_NEAR(copy->confidenceThreshold, orig->confidenceThreshold, 1e-6f, "confidenceThreshold round-trip");
        ASSERT_FLOAT_NEAR(copy->percentFactsConfident, orig->percentFactsConfident, 1e-6f, "percentFactsConfident round-trip");
        ASSERT_FLOAT_NEAR(copy->percentFactsCorrectAndConfident, orig->percentFactsCorrectAndConfident, 1e-6f, "percentFactsCorrectAndConfident round-trip");
        ASSERT_FLOAT_NEAR(copy->percentFactsIncorrectAndConfident, orig->percentFactsIncorrectAndConfident, 1e-6f, "percentFactsIncorrectAndConfident round-trip");
        FreePacket(copy);
    }

    free(json);
    FreePacket(orig);
}

/* ------------------------------------------------------------------ */


static void test_oversized_neurons_array(void)
{
    char json[MAX_LAYERS * 16 + 128];

    size_t pos = snprintf(json, sizeof(json),
                          "{\"layers\":3,\"neurons\":[");

    for (int i = 0; i < MAX_LAYERS + 8; i++) {
        pos += snprintf(json + pos, sizeof(json) - pos,
                        "%s%d", i == 0 ? "" : ",", i + 1);
    }

    snprintf(json + pos, sizeof(json) - pos, "]}");

    PacketStruct *p = JSONToPacket(json);

    ASSERT_NOT_NULL(p, "oversized packet parsed safely");
    if (!p) return;

    ASSERT_EQ(p->layers, 3, "layers field preserved");

    for (int i = 0; i < MAX_LAYERS; i++) {
        ASSERT_EQ(p->neurons[i], i + 1,
                  "valid neuron entry preserved");
    }

    FreePacket(p);
}

static void test_output_tolerance_vector(void)
{
    PacketStruct *p = JSONToPacket("{\"outputTolerances\":[0,0.125,2.5]}");
    ASSERT_EQ(p->outputToleranceCount, 3, "vector length");
    ASSERT_NOT_NULL(p->outputTolerances, "vector allocated");
    if (p->outputTolerances) {
        ASSERT_TRUE(p->outputTolerances[0] == 0.0, "zero tolerance");
        ASSERT_TRUE(p->outputTolerances[1] == 0.125, "fractional tolerance");
        ASSERT_TRUE(p->outputTolerances[2] == 2.5, "third tolerance");
    }
    char *json = PacketToJSON(p);
    PacketStruct *copy = JSONToPacket(json);
    ASSERT_EQ(copy->outputToleranceCount, 3, "round-trip length");
    if (copy->outputTolerances && p->outputTolerances)
        for (int i = 0; i < 3; ++i)
            ASSERT_TRUE(copy->outputTolerances[i] == p->outputTolerances[i], "round-trip value");
    free(json);
    FreePacket(copy);
    FreePacket(p);

    const char *invalid[] = {"[]", "null", "1", "[-1]", "[\"1\"]", "[true]", "[1e999]"};
    for (size_t i = 0; i < sizeof(invalid)/sizeof(invalid[0]); ++i) {
        char input[128];
        snprintf(input, sizeof(input), "{\"outputTolerances\":%s}", invalid[i]);
        p = JSONToPacket(input);
        ASSERT_EQ(p->outputToleranceCount, -1, "invalid vector rejected");
        ASSERT_TRUE(p->outputTolerances == NULL, "invalid vector not retained");
        FreePacket(p);
    }
    p = JSONToPacket("{}");
    ASSERT_EQ(p->outputToleranceCount, 0, "absent vector");
    FreePacket(p);
}

int main(void)
{
    /* Initialize the JSON parser mutex that lives in tcp_utils.o */
    pthread_mutex_init(&jSONParserMtx, NULL);

    printf("=== test_packet ===\n");
    RUN_TEST(test_free_packet_valid);
    RUN_TEST(test_free_packet_null_fields);
    RUN_TEST(test_packet_to_json);
    RUN_TEST(test_json_to_packet);
    RUN_TEST(test_packet_round_trip);
    RUN_TEST(test_output_tolerance_vector);
    RUN_TEST(test_oversized_neurons_array);
    PRINT_RESULTS();

    pthread_mutex_destroy(&jSONParserMtx);
    return tests_failed > 0 ? 1 : 0;
}

/* Network configuration required by tcp_utils.c. */
char *networkInterface = NULL;
