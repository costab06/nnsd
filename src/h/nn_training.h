#ifndef NN_TRAINING_H
#define NN_TRAINING_H

#include <semaphore.h>
#include "nnsd.h"
#include "common.h"

#define FOUR_SECONDS  4
#define SIXTY_SECONDS 60

typedef struct {
    ThreadStruct *netPtr;
    /* Dispatch (semaphore-based, no spinning) */
    sem_t         work_sem;
    sem_t         done_sem;
    pthread_t     thread;
    int           factIndex;        /* -1 = shutdown signal */
    /* Thread-local activation buffers */
    float        *vectors[MAX_LAYERS];
    float        *deltas[MAX_LAYERS];
    float        *expectedOutput;
    /* Per-worker gradient accumulator (mirrors weights layout) */
    float       **localGrad[MAX_LAYERS];
    /* Dropout masks for hidden layers (1 = kept, 0 = dropped) */
    float        *dropout_mask[MAX_LAYERS];
    unsigned int  rng_state;    /* per-worker PRNG seed for rand_r() */
    /* Results written back before posting done_sem */
    double        objectiveLoss;
    float         sumSquaredError;
    int           factCorrect;          /* regression tolerance or classification correctness */
    int           factConfident;
} PoolWorker;


typedef struct CpuContext CpuContext;

typedef struct {
    int processedFacts;
    int failedFacts;
    int correctFacts;
    int confidentFacts;
    int correctAndConfidentFacts;
    double objectiveLoss;
    float sumSquaredError;
    int passComplete;
} CpuEpochResult;

/*
 * CpuInit owns the worker pool and shared gradient buffers.
 * The caller retains ownership of ThreadStruct and NetStruct.
 *
 * CpuTrainEpoch processes one pass, unless interrupted by
 * the network status flag. Results include completed samples.
 *
 * CpuFree must be called by the context owner when no epoch
 * is executing.
 */
CpuContext *CpuInit(ThreadStruct *netPtr, int batchSize);
int CpuTrainEpoch(CpuContext *ctx, CpuEpochResult *result);
void CpuFree(CpuContext *ctx);

/*
 * Synchronous execution. The caller retains network ownership.
 * No callbacks, thread detachment or registry removal.
 */
int ExecuteInference(ThreadStruct *netPtr);
int ExecuteTest(ThreadStruct *netPtr);
/* Host weights must be current; no files, optimizer updates or epoch reset. */
int EvaluateTrainingWeights(ThreadStruct *netPtr);

void *RunNetwork(void *arg);
void *TrainNetwork(void *arg);
void *TestNetwork(void *arg);

#endif /* NN_TRAINING_H */
