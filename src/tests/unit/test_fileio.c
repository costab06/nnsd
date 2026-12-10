#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <math.h>

#include "common.h"
#include "packet.h"
#include "nnsd.h"
#include "nn_fileio.h"
#include "log_utils.h"

extern int InitMutexes(void);
extern void DestroyMutexes(void);

static int passed = 0;
static int failed = 0;

typedef struct {
    const char *name;
    const char *csv;
    int packetType;
    int outputs;
    int categorical;
    int groundTruthFirst;
    int header;
    int expectedSuccess;
    int expectedRows;
} CsvCase;

static void release_dataset(FileStruct *fs)
{
    if (fs->headerFields) {
        for (int i = 0;
             i < fs->headerFields->numFields; i++)
            free(fs->headerFields->headerData[i]);

        free(fs->headerFields->headerData);
        free(fs->headerFields);
    }

    for (int i = 0; i < fs->numInputRows; i++)
        free(fs->inputRows[i].rowData);

    free(fs->inputRows);
}

static void record_result(const char *name, int success)
{
    printf("%-42s %s\n", name,
           success ? "PASS" : "FAIL");

    if (success)
        passed++;
    else
        failed++;
}

static void run_csv_case(const CsvCase *tc)
{
    char path[] = "/tmp/nnsd_fileio_XXXXXX";
    int fd = mkstemp(path);

    if (fd < 0) {
        record_result(tc->name, 0);
        return;
    }

    FILE *fp = fdopen(fd, "wb");

    if (!fp) {
        close(fd);
        unlink(path);
        record_result(tc->name, 0);
        return;
    }

    int write_ok = fputs(tc->csv, fp) != EOF;

    if (fclose(fp) != 0)
        write_ok = 0;

    if (!write_ok) {
        unlink(path);
        record_result(tc->name, 0);
        return;
    }

    NetStruct net = {0};
    FileStruct fs = {0};
    ThreadStruct ts = {0};

    net.layers = 2;
    net.neurons[0] = 2;
    net.neurons[1] = tc->outputs;

    fs.infile = path;
    fs.categoricalOutput = tc->categorical;
    fs.groundTruthFirst = tc->groundTruthFirst;
    fs.inputFileHasHeader = tc->header;

    ts.netStructPtr = &net;
    ts.fileStructPtr = &fs;
    ts.networkType = tc->packetType;

    int rc = LoadAndValidateInputFile(&ts);

    int ok = tc->expectedSuccess
        ? rc == SUCCESS
        : rc != SUCCESS;

    if (tc->expectedSuccess && rc == SUCCESS) {
        ok = ok && fs.numInputRows == tc->expectedRows;

        int columns = 2;

        if (tc->packetType != RUN_PACKET)
            columns += tc->categorical ? 1 : tc->outputs;

        if (tc->header) {
            ok = ok && fs.headerFields &&
                 fs.headerFields->numFields == columns;
        }

        for (int i = 0; i < fs.numInputRows; i++) {
            RowStruct *row = &fs.inputRows[i];

            if (!row->rowData ||
                row->numFields != columns) {
                ok = 0;
                continue;
            }

            for (int j = 0; j < columns; j++)
                ok = ok && isfinite(row->rowData[j]);
        }
    }

    if (!ok)
        printf("  rc=%d rows=%d expectedSuccess=%d\n",
               rc, fs.numInputRows, tc->expectedSuccess);

    release_dataset(&fs);
    unlink(path);

    record_result(tc->name, ok);
}

static void test_capacity(int rows)
{
    size_t capacity = (size_t)rows * 32 + 1;
    char *csv = malloc(capacity);

    if (!csv) {
        record_result("capacity fixture allocation", 0);
        return;
    }

    size_t used = 0;

    for (int i = 0; i < rows; i++) {
        int n = snprintf(csv + used, capacity - used,
                         "%d,0.25,0.75\n", i);

        if (n < 0 || (size_t)n >= capacity - used) {
            free(csv);
            record_result("capacity fixture generation", 0);
            return;
        }

        used += (size_t)n;
    }

    char name[80];
    snprintf(name, sizeof(name),
             "capacity expansion: %d rows", rows);

    CsvCase tc = {
        name, csv, TRAIN_PACKET,
        1, 0, 0, 0, 1, rows
    };

    run_csv_case(&tc);
    free(csv);
}

int main(void)
{
    InitMutexes();

    const CsvCase cases[] = {
        /* Regression */
        {"regression single output",
         "0.1,0.2,0.3\n0.4,0.5,0.6\n",
         TRAIN_PACKET, 1,0,0,0,1,2},

        {"regression multiple outputs",
         "0.1,0.2,0.3,0.4\n",
         TRAIN_PACKET, 2,0,0,0,1,1},

        {"regression targets first",
         "0.3,0.4,0.1,0.2\n",
         TRAIN_PACKET, 2,0,1,0,1,1},

        /* Binary classification */
        {"binary labels last",
         "0.1,0.2,0\n0.3,0.4,1\n",
         TRAIN_PACKET, 1,1,0,0,1,2},

        {"binary labels first",
         "0,0.1,0.2\n1,0.3,0.4\n",
         TRAIN_PACKET, 1,1,1,0,1,2},

        /* Multiclass classification */
        {"multiclass labels last",
         "0.1,0.2,0\n0.3,0.4,1\n0.5,0.6,2\n",
         TRAIN_PACKET, 3,1,0,0,1,3},

        {"multiclass labels first",
         "0,0.1,0.2\n1,0.3,0.4\n2,0.5,0.6\n",
         TRAIN_PACKET, 3,1,1,0,1,3},

        {"multiclass testing",
         "0.1,0.2,2\n",
         TEST_PACKET, 3,1,0,0,1,1},

        {"multiclass continuation",
         "0.1,0.2,2\n",
         CONTINUE_TRAINING_PACKET, 3,1,0,0,1,1},

        /* Inference never consumes target columns */
        {"inference inputs only",
         "0.1,0.2\n",
         RUN_PACKET, 1,0,0,0,1,1},

        {"inference groundTruthFirst",
         "0.1,0.2\n",
         RUN_PACKET, 1,0,1,0,1,1},

        {"categorical inference",
         "0.1,0.2\n",
         RUN_PACKET, 3,1,1,0,1,1},

        {"inference rejects extra target",
         "0.1,0.2,1\n",
         RUN_PACKET, 3,1,0,0,0,0},

        /* Headers */
        {"valid header",
         "x1,x2,y\n0.1,0.2,0.3\n",
         TRAIN_PACKET, 1,0,0,1,1,1},

        {"short header",
         "x1,x2\n0.1,0.2,0.3\n",
         TRAIN_PACKET, 1,0,0,1,0,0},

        {"long header",
         "x1,x2,y,z\n0.1,0.2,0.3\n",
         TRAIN_PACKET, 1,0,0,1,0,0},

        {"header only",
         "x1,x2,y\n",
         TRAIN_PACKET, 1,0,0,1,0,0},

        {"quoted header",
         "\"feature, one\",x2,y\n0.1,0.2,0.3\n",
         TRAIN_PACKET, 1,0,0,1,1,1},

        /* Numeric conversion */
        {"empty numeric field",
         "0.1,,0.3\n",
         TRAIN_PACKET, 1,0,0,0,0,0},

        {"numeric trailing junk",
         "0.1,12abc,0.3\n",
         TRAIN_PACKET, 1,0,0,0,0,0},

        {"invalid decimal",
         "0.1,1.2.3,0.3\n",
         TRAIN_PACKET, 1,0,0,0,0,0},

        {"NaN",
         "0.1,nan,0.3\n",
         TRAIN_PACKET, 1,0,0,0,0,0},

        {"positive infinity",
         "0.1,inf,0.3\n",
         TRAIN_PACKET, 1,0,0,0,0,0},

        {"negative infinity",
         "0.1,-inf,0.3\n",
         TRAIN_PACKET, 1,0,0,0,0,0},

        {"numeric overflow",
         "0.1,1e100,0.3\n",
         TRAIN_PACKET, 1,0,0,0,0,0},

        {"numeric underflow",
         "0.1,1e-100,0.3\n",
         TRAIN_PACKET, 1,0,0,0,0,0},

        {"numeric whitespace",
         " 0.1 , 0.2 , 0.3 \n",
         TRAIN_PACKET, 1,0,0,0,1,1},

        {"scientific notation",
         "1e-2,-2.5e3,+3e-1\n",
         TRAIN_PACKET, 1,0,0,0,1,1},

        /* Categorical validation */
        {"negative class",
         "0.1,0.2,-1\n",
         TRAIN_PACKET, 3,1,0,0,0,0},

        {"fractional class",
         "0.1,0.2,1.5\n",
         TRAIN_PACKET, 3,1,0,0,0,0},

        {"binary class out of range",
         "0.1,0.2,2\n",
         TRAIN_PACKET, 1,1,0,0,0,0},

        {"multiclass out of range",
         "0.1,0.2,3\n",
         TRAIN_PACKET, 3,1,0,0,0,0},

        {"invalid leading class",
         "3,0.1,0.2\n",
         TRAIN_PACKET, 3,1,1,0,0,0},

        /* CSV syntax and structure */
        {"quoted numeric fields",
         "\"0.1\",\"0.2\",\"0.3\"\n",
         TRAIN_PACKET, 1,0,0,0,1,1},

        {"space and tab around fields",
         " \t0.1 \t, \t0.2,0.3 \t\r\n",
         TRAIN_PACKET, 1,0,0,0,1,1},

        {"CR-only line endings",
         "0.1,0.2,0.3\r0.4,0.5,0.6\r",
         TRAIN_PACKET, 1,0,0,0,1,2},

        {"unterminated quote",
         "0.1,0.2,\"0.3",
         TRAIN_PACKET, 1,0,0,0,0,0},

        {"empty dataset",
         "",
         TRAIN_PACKET, 1,0,0,0,0,0},

        {"short numeric row",
         "0.1,0.2\n",
         TRAIN_PACKET, 1,0,0,0,0,0},

        {"long numeric row",
         "0.1,0.2,0.3,0.4\n",
         TRAIN_PACKET, 1,0,0,0,0,0},

        {"invalid row after valid row",
         "0.1,0.2,0.3\n0.4,abc,0.6\n",
         TRAIN_PACKET, 1,0,0,0,0,0},

        {"no final newline",
         "0.1,0.2,0.3",
         TRAIN_PACKET, 1,0,0,0,1,1},

        {"CRLF line endings",
         "0.1,0.2,0.3\r\n0.4,0.5,0.6\r\n",
         TRAIN_PACKET, 1,0,0,0,1,2},
    };

    printf("=== CSV ingestion regression ===\n");

    for (size_t i = 0;
         i < sizeof(cases) / sizeof(cases[0]); i++)
        run_csv_case(&cases[i]);

    test_capacity(255);
    test_capacity(256);
    test_capacity(257);
    test_capacity(513);
    test_capacity(10000);

    printf("\nFile I/O: %d passed, %d failed\n",
           passed, failed);

    DestroyMutexes();

    return failed ? EXIT_FAILURE : EXIT_SUCCESS;
}
