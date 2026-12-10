#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <unistd.h>
#include <time.h>

#include "common.h"
#include "nn_globals.h"
#include "nn_packet.h"
#include "log_utils.h"

int main(void)
{
    struct {
        float rate;
        int expected;
        const char *name;
    } cases[] = {
        { -0.1f, PACKETVALIDATIONERROR, "negative" },
        {  0.0f, SUCCESS, "disabled" },
        {  0.5f, SUCCESS, "normal" },
        {  0.999f, SUCCESS, "near upper bound" },
        {  1.0f, PACKETVALIDATIONERROR, "upper bound" },
        {  1.1f, PACKETVALIDATIONERROR, "above upper bound" },
        {  NAN, PACKETVALIDATIONERROR, "NaN" },
        {  INFINITY, PACKETVALIDATIONERROR, "positive infinity" },
        { -INFINITY, PACKETVALIDATIONERROR, "negative infinity" }
    };

    const int packet_types[] = {
        TRAIN_PACKET,
        CONTINUE_TRAINING_PACKET,
        RUN_PACKET,
        TEST_PACKET
    };

    char path[] = "/tmp/nnsd-validation-XXXXXX";

    int fd = mkstemp(path);

    if (fd < 0) {
        perror("mkstemp");
        return EXIT_FAILURE;
    }

    close(fd);

    if (pthread_mutex_init(&debugfileMtx, NULL) != 0) {
        unlink(path);
        return EXIT_FAILURE;
    }

    int passed = 0;
    int failed = 0;

    for (size_t t = 0;
         t < sizeof(packet_types)/sizeof(packet_types[0]);
         t++) {

        for (size_t i = 0;
             i < sizeof(cases)/sizeof(cases[0]);
             i++) {

            PacketStruct packet = {0};

            packet.packetType = packet_types[t];
            packet.infile = path;
            packet.categoricalOutput = 1;
            packet.dropoutRate = cases[i].rate;

            int expected =
                packet.packetType == TRAIN_PACKET ||
                packet.packetType == CONTINUE_TRAINING_PACKET
                ? cases[i].expected : SUCCESS;

            int actual = ValidatePacket(&packet);
            int ok = actual == expected;

            printf(
                "packet=%d dropout=%g (%s): "
                "actual=%d expected=%d %s\n",
                packet.packetType,
                packet.dropoutRate,
                cases[i].name,
                actual,
                expected,
                ok ? "PASS" : "FAIL");

            if (ok)
                passed++;
            else
                failed++;
        }
    }

    for (size_t t = 0; t < sizeof(packet_types)/sizeof(packet_types[0]); t++) {
        for (int limit = -1; limit <= 1; limit++) {
            PacketStruct packet = {0};
            packet.packetType = packet_types[t];
            packet.infile = path;
            packet.categoricalOutput = 1;
            packet.maxEpochs = limit;
            int expected = limit < 0 && (packet.packetType == TRAIN_PACKET ||
                packet.packetType == CONTINUE_TRAINING_PACKET) ? PACKETVALIDATIONERROR : SUCCESS;
            if (ValidatePacket(&packet) == expected) passed++;
            else failed++;
        }
    }

    double tolerances[] = {0.0, 0.5};
    PacketStruct packet = {0};
    packet.infile = path;
    packet.packetType = TRAIN_PACKET;
    packet.layers = 2;
    packet.neurons[1] = 2;
    if (ValidatePacket(&packet) == PACKETVALIDATIONERROR) passed++; else failed++;
    packet.outputTolerances = tolerances;
    packet.outputToleranceCount = 2;
    if (ValidatePacket(&packet) == SUCCESS) passed++; else failed++;
    packet.outputToleranceCount = 1;
    if (ValidatePacket(&packet) == PACKETVALIDATIONERROR) passed++; else failed++;
    packet.outputToleranceCount = 2;
    packet.categoricalOutput = 1;
    if (ValidatePacket(&packet) == PACKETVALIDATIONERROR) passed++; else failed++;
    packet.categoricalOutput = 0;
    tolerances[1] = NAN;
    if (ValidatePacket(&packet) == PACKETVALIDATIONERROR) passed++; else failed++;
    tolerances[1] = 0.5;
    for (size_t t = 1; t < sizeof(packet_types)/sizeof(packet_types[0]); t++) {
        packet.packetType = packet_types[t];
        if (ValidatePacket(&packet) == PACKETVALIDATIONERROR) passed++; else failed++;
    }

    pthread_mutex_destroy(&debugfileMtx);
    unlink(path);

    printf("Packet validation: %d passed, %d failed\n",
           passed, failed);

    return failed ? EXIT_FAILURE : EXIT_SUCCESS;
}
