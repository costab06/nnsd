static int confident, correctAndConfident;
#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <time.h>
#include <math.h>
#include <pthread.h>
#include <unistd.h>
#include "common.h"
#include "nn_globals.h"
#include "nn_math.h"
#include "packet.h"
#ifdef USE_CUDA
#include "nn_cuda.h"
#endif

/* Link-compatible logging/global state, benchmarked code never starts the daemon. */
ThreadStruct *threadInfoList = NULL;
pthread_mutex_t threadListMtx = PTHREAD_MUTEX_INITIALIZER;
int statusFlag = STATUS_RUN, runAsDaemon = 0, writeTrainingFailedFacts = 0, restPort = 0;
char *mountPoint = NULL, *networkInterface = NULL, *ipAddress = NULL;

/* Keep the setup deterministic. The CUDA epoch consumes its own data copy. */
static double clock_ms(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC_RAW, &t);
    return t.tv_sec * 1000.0 + t.tv_nsec / 1e6;
}
static uint32_t next_u32(uint32_t *s) {
    uint32_t x = *s;
    x ^= x << 13; x ^= x >> 17; x ^= x << 5;
    *s = x; return x;
}
static float prng_float(uint32_t *s) { return (float)(next_u32(s) % 10000u) / 10000.0f; }
static void fail(const char *where) { fprintf(stderr, "benchmark error: %s\n", where); exit(2); }
static void emit(const char *mode, const char *arch, int n, int epochs,
                 double init_ms, double elapsed_ms, double checksum) {
    double samples = (double)n * epochs;
    printf("%s,\"%s\",%d,%d,%.6f,%.6f,%.3f,%.9g\n", mode, arch, n, epochs,
           init_ms, elapsed_ms, elapsed_ms > 0 ? 1000.0 * samples / elapsed_ms : 0.0, checksum);
}
static void allocate_model(NetStruct *net) {
    for(int l=0;l<net->layers;l++) {
        net->vectors[l]=calloc((size_t)net->neurons[l]+1,sizeof(float));
        net->deltas[l]=calloc((size_t)net->neurons[l]+1,sizeof(float));
        if(!net->vectors[l] || !net->deltas[l]) fail("layer allocation");
        if(l>0 && l<net->layers-1) net->vectors[l][net->neurons[l]]=1.0f;
    }
    for(int l=0;l<net->layers-1;l++) {
        size_t rows=(size_t)net->neurons[l]+1;
        net->weights[l]=calloc(rows,sizeof(float*));
        net->previousWeightChange[l]=calloc(rows,sizeof(float*));
        if(!net->weights[l] || !net->previousWeightChange[l]) fail("weight pointers");
        for(size_t k=0;k<rows;k++) {
            net->weights[l][k]=calloc((size_t)net->neurons[l+1],sizeof(float));
            net->previousWeightChange[l][k]=calloc((size_t)net->neurons[l+1],sizeof(float));
            if(!net->weights[l][k] || !net->previousWeightChange[l][k]) fail("weights");
        }
    }
    net->meanInputArray=calloc((size_t)net->neurons[0],sizeof(double));
    net->scaleInputArray=calloc((size_t)net->neurons[0],sizeof(double));
    net->meanOutputArray=calloc((size_t)net->neurons[net->layers-1],sizeof(double));
    net->scaleOutputArray=calloc((size_t)net->neurons[net->layers-1],sizeof(double));
    net->expectedOutputArray=calloc((size_t)net->neurons[net->layers-1],sizeof(float));
    if(!net->meanInputArray || !net->scaleInputArray || !net->meanOutputArray ||
       !net->scaleOutputArray || !net->expectedOutputArray) fail("scaling arrays");
}
static void usage(const char *p) {
    fprintf(stderr,"Usage: %s --mode cpu-infer|gpu-train --arch 32,64,1 [--samples 8192] [--epochs 3] [--warmup 1]\n",p);
    exit(2);
}
int main(int argc, char **argv) {
    const char *mode = NULL, *arch = NULL;
    int n = 8192, epochs = 3, warmup = 1;
    for (int i=1;i<argc;i++) {
        if (i+1>=argc) usage(argv[0]);
        if (!strcmp(argv[i],"--mode")) mode=argv[++i];
        else if (!strcmp(argv[i],"--arch")) arch=argv[++i];
        else if (!strcmp(argv[i],"--samples")) n=atoi(argv[++i]);
        else if (!strcmp(argv[i],"--epochs")) epochs=atoi(argv[++i]);
        else if (!strcmp(argv[i],"--warmup")) warmup=atoi(argv[++i]);
        else usage(argv[0]);
    }
    if (!mode || !arch || n < 1 || epochs < 1 || warmup < 0) usage(argv[0]);
    NetStruct *net = calloc(1, sizeof(*net));
    ThreadStruct *ts = calloc(1, sizeof(*ts));
    FileStruct *fs = calloc(1, sizeof(*fs));
    if (!net || !ts || !fs) fail("alloc structs");
    pthread_mutex_init(&debugfileMtx,NULL);
    ts->netStructPtr=net; ts->fileStructPtr=fs;
    ts->networkType=TRAIN_PACKET;
    net->activationFunction=ACTIVATION_SIGMOID;
    net->learningRate=0.1f;
    net->adamBeta1=0.9f;
    net->adamBeta2=0.999f; net->adamEpsilon=1e-8f;
    char *copy=strdup(arch), *save=NULL;
    if (!copy) fail("arch strdup");
    for (char *tok=strtok_r(copy,",",&save);tok;tok=strtok_r(NULL,",",&save)) {
        if (net->layers >= MAX_LAYERS) fail("too many layers");
        char *end=NULL;
        long value=strtol(tok,&end,10);
        if (!end || *end || value < 1 || value > 16384) fail("invalid layer width");
        net->neurons[net->layers++]=(int)value;
    }
    free(copy);
    if (net->layers < 2) fail("arch needs input/output");
    uint32_t seed=1234567;
    double t0=clock_ms();
    allocate_model(net);
    /* Xavier uniform initialization; zero bias weights. */
    for (int l = 0; l < net->layers - 1; l++) {
        int fan_in = net->neurons[l];
        int fan_out = net->neurons[l + 1];

        float limit = sqrtf(6.0f / (fan_in + fan_out));

        for (int k = 0; k < fan_in; k++)
            for (int j = 0; j < fan_out; j++)
                net->weights[l][k][j] =
                    (2.0f * prng_float(&seed) - 1.0f) * limit;

        for (int j = 0; j < fan_out; j++)
            net->weights[l][fan_in][j] = 0.0f;
    }
    for(int j=0;j<net->neurons[0];j++) {
        net->meanInputArray[j]=0.0f; net->scaleInputArray[j]=1.0f;
    }
    for(int j=0;j<net->neurons[net->layers-1];j++) {
        net->meanOutputArray[j]=0.0f; net->scaleOutputArray[j]=1.0f;
    }
    const int in=net->neurons[0], out=net->neurons[net->layers-1];
    net->standardizedOutputTolerances = calloc(out, sizeof(double));
    if (!net->standardizedOutputTolerances) fail("tolerance allocation");
    for (int j=0; j<out; j++) net->standardizedOutputTolerances[j]=0.01;
    float *data=malloc((size_t)n*in*sizeof(float));
    if (!data) fail("input array allocation");
    for(size_t i=0;i<(size_t)n*in;i++) data[i]=prng_float(&seed);
    double init_ms=clock_ms()-t0;
    double checksum=0;
    if (!strcmp(mode,"cpu-infer")) {
        double t=0;
        for(int e=-warmup;e<epochs;e++) {
            if(e==0) t=clock_ms();
            for(int i=0;i<n;i++) {
                memcpy(net->vectors[0],data+(size_t)i*in,(size_t)in*sizeof(float));
                net->vectors[0][in]=1.0f;
                if(FeedForward(ts)!=SUCCESS) fail("FeedForward");
                if(e>=0) {
                    float prediction = net->vectors[net->layers-1][i % out];
                    if (!isfinite(prediction))
                        fail("nonfinite CPU prediction");
                    checksum += prediction;
                }
            }
        }
        emit(mode,arch,n,epochs,init_ms,clock_ms()-t,checksum);
    } else if (!strcmp(mode,"gpu-train")) {
#ifdef USE_CUDA
        fs->numInputRows=n;
        fs->inputRows=calloc((size_t)n,sizeof(RowStruct));
        if(!fs->inputRows) fail("rows alloc");
        for(int i=0;i<n;i++) {
            fs->inputRows[i].rowData=malloc((size_t)(in+out)*sizeof(float));
            if(!fs->inputRows[i].rowData) fail("row alloc");
            memcpy(fs->inputRows[i].rowData,data+(size_t)i*in,(size_t)in*sizeof(float));
            for(int j=0;j<out;j++) {
                float x1 = data[(size_t)i * in + (j % in)];
                float x2 = data[(size_t)i * in + ((j + 1) % in)];
                float z = 4.0f * (x1 - 0.5f)
                        + 2.0f * (x2 - 0.5f);
                fs->inputRows[i].rowData[in+j] =
                    1.0f / (1.0f + expf(-z));
            }
        }
        double start=clock_ms();
        void *ctx=CudaInit(ts);
        if(!ctx) fail("CudaInit returned NULL (not a CPU fallback)");
        init_ms += clock_ms()-start;
        int correct=0; float sse=0;
        for(int e=0;e<warmup;e++) if(CudaTrainEpoch(ts,ctx,&correct,&sse, &confident, &correctAndConfident, NULL)) fail("CUDA warmup");
        double t=clock_ms();
        for(int e=0;e<epochs;e++) {
            if(CudaTrainEpoch(ts,ctx,&correct,&sse, &confident, &correctAndConfident, NULL)) fail("CudaTrainEpoch");
            if (!isfinite(sse))
                fail("nonfinite GPU SSE");
            fprintf(stderr,
                    "GPU epoch %d: SSE=%.9g MSE=%.9g correct=%d/%d\n",
                    e + 1, sse, (double)sse / ((double)n * out),
                    correct, n);
            checksum += sse + correct * 0.0001;
        }
        emit(mode,arch,n,epochs,init_ms,clock_ms()-t,checksum);
        CudaFree(ctx,net->layers);
#else
        fail("GPU support not compiled");
#endif
    } else usage(argv[0]);
    for(int i=0;i<fs->numInputRows;i++) free(fs->inputRows[i].rowData);
    free(fs->inputRows);
    /* Owned by this benchmark; do not invoke daemon list-management paths. */
    for(int l=0;l<net->layers;l++) { free(net->vectors[l]); free(net->deltas[l]); }
    for(int l=0;l<net->layers-1;l++) {
        for(int k=0;k<=net->neurons[l];k++) {
            free(net->weights[l][k]); free(net->previousWeightChange[l][k]);
        }
        free(net->weights[l]); free(net->previousWeightChange[l]);
    }
    free(net->meanInputArray); free(net->scaleInputArray);
    free(net->meanOutputArray); free(net->scaleOutputArray);
    free(net->expectedOutputArray);
    free(net->standardizedOutputTolerances);
    free(data); free(fs); free(net); free(ts);
    pthread_mutex_destroy(&debugfileMtx);
    return 0;
}
