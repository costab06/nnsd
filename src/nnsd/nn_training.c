/***************************************************************************
 *                      NNSD Training / Run / Test Threads                  *
 **************************************************************************/
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <unistd.h>
#include <stdint.h>
#include <inttypes.h>

#include "common.h"
#include "log_utils.h"
#include "nn_globals.h"
#include "nn_math.h"
#include "nn_normalization.h"
#include "nn_fileio.h"
#include "nn_network.h"
#include "nn_packet.h"
#include "nn_training.h"
#ifdef USE_CUDA
#include "nn_cuda.h"
#endif


static void SetConfidenceStatistics(NetStruct *net, int total,
                                    int confident, int correctAndConfident)
{
  float scale = total > 0 && net->taskType != NN_TASK_REGRESSION
      ? 100.0f / (float)total : 0.0f;
  net->percentFactsConfident = scale * confident;
  net->percentFactsCorrectAndConfident = scale * correctAndConfident;
  net->percentFactsIncorrectAndConfident = scale * (confident - correctAndConfident);
}

/* ── AllocGradAccum / FreeGradAccum: shared gradAccum on NetStruct ── */

static void AllocGradAccum(ThreadStruct *netPtr) {
  NetStruct *net = netPtr->netStructPtr;
  int i, j;
  for (i = 0; i < net->layers - 1; i++) {
    net->gradAccum[i] = calloc(net->neurons[i] + 1, sizeof(float *));
    for (j = 0; j < net->neurons[i] + 1; j++)
      net->gradAccum[i][j] = calloc(net->neurons[i + 1], sizeof(float));
  }
}

static void FreeGradAccum(ThreadStruct *netPtr) {
  NetStruct *net = netPtr->netStructPtr;
  int i, j;
  if (net == NULL || net->gradAccum[0] == NULL) return;
  for (i = 0; i < net->layers - 1; i++) {
    if (net->gradAccum[i] == NULL) continue;
    for (j = 0; j < net->neurons[i] + 1; j++)
      if (net->gradAccum[i][j]) { free(net->gradAccum[i][j]); net->gradAccum[i][j] = NULL; }
    free(net->gradAccum[i]);
    net->gradAccum[i] = NULL;
  }
}


/* ── ApplyBatchGradients: sum per-worker grads, apply with momentum ── */

static void ApplyBatchGradients(ThreadStruct *netPtr,
                                PoolWorker *pool, int poolSize) {
  NetStruct *net = netPtr->netStructPtr;
  int i, j, k, b;
  if (poolSize <= 0) return;

  for (b = 0; b < poolSize; b++) {
    for (i = 0; i < net->layers - 1; i++)
      for (k = 0; k < net->neurons[i] + 1; k++)
        for (j = 0; j < net->neurons[i + 1]; j++)
          net->gradAccum[i][k][j] += pool[b].localGrad[i][k][j];
  }

  float scale = 1.0f / (float)poolSize;

  if (net->useAdam) {
    net->adamT++;
    float bc1 = (float)(1.0 - pow((double)net->adamBeta1, (double)net->adamT));
    float bc2 = (float)(1.0 - pow((double)net->adamBeta2, (double)net->adamT));
    float lr  = net->learningRate;
    for (i = 0; i < net->layers - 1; i++)
      for (k = 0; k < net->neurons[i] + 1; k++)
        for (j = 0; j < net->neurons[i + 1]; j++) {
          float g  = net->gradAccum[i][k][j] * scale;
          float m  = net->adamBeta1 * net->adamM[i][k][j] + (1.0f - net->adamBeta1) * g;
          float v  = net->adamBeta2 * net->adamV[i][k][j] + (1.0f - net->adamBeta2) * g * g;
          net->adamM[i][k][j] = m;
          net->adamV[i][k][j] = v;
          float mhat = m / bc1;
          float vhat = v / bc2;
          float dw   = lr * mhat / (sqrtf(vhat) + net->adamEpsilon);
          net->weights[i][k][j] = net->weights[i][k][j] * (1.0f - net->weightDecay) + dw;
          net->gradAccum[i][k][j] = 0.0f;
        }
  } else {
    for (i = 0; i < net->layers - 1; i++)
      for (j = 0; j < net->neurons[i + 1]; j++)
        for (k = 0; k < net->neurons[i] + 1; k++) {
          float dw = net->learningRate * net->gradAccum[i][k][j] * scale
                   + net->momentum * net->previousWeightChange[i][k][j];
          net->previousWeightChange[i][k][j] = dw;
          net->weights[i][k][j] = net->weights[i][k][j] * (1.0f - net->weightDecay) + dw;
          net->gradAccum[i][k][j] = 0.0f;
        }
  }
}


/* ── PoolWorkerThread: fully inlined, zero mutex calls in hot path ── */

static void *PoolWorkerThread(void *arg) {
  PoolWorker   *w      = (PoolWorker *)arg;
  ThreadStruct *netPtr = w->netPtr;
  NetStruct    *net    = netPtr->netStructPtr;
  int i, layer, j, k;

  while (1) {
    sem_wait(&w->work_sem);
    if (w->factIndex < 0) { sem_post(&w->done_sem); return NULL; }

    int fIdx = w->factIndex;

    /* 1. Read inputs into thread-local vectors[0] */
    int labelCols   = netPtr->fileStructPtr->categoricalOutput
                        ? 1 : net->neurons[net->layers - 1];
    int inputOffset  = netPtr->fileStructPtr->groundTruthFirst ? labelCols : 0;
    int outputOffset = netPtr->fileStructPtr->groundTruthFirst ? 0 : net->neurons[0];

    for (i = 0; i < net->neurons[0]; i++)
      w->vectors[0][i] =
        netPtr->fileStructPtr->inputRows[fIdx].rowData[inputOffset + i];
    w->vectors[0][net->neurons[0]] = 1.0f;   /* BIAS */

    /* 2. Read expected output (one-hot if categorical) */
    int numOut = net->neurons[net->layers - 1];
    if (netPtr->fileStructPtr->categoricalOutput) {
      int label = (int)netPtr->fileStructPtr->inputRows[fIdx].rowData[outputOffset];
      for (i = 0; i < numOut; i++)
        w->expectedOutput[i] = (numOut == 1)
          ? (float)label
          : ((i == label) ? 1.0f : 0.0f);
    } else {
      for (i = 0; i < numOut; i++)
        w->expectedOutput[i] =
          netPtr->fileStructPtr->inputRows[fIdx].rowData[outputOffset + i];
    }

    /* 3. ScaleDown (inlined) */
    nn_standardize_vector(
        w->vectors[0], net->neurons[0],
        net->meanInputArray, net->scaleInputArray);
    /* Categorical targets are already in the output domain. */
    if (!netPtr->fileStructPtr->categoricalOutput) {
      nn_standardize_vector(w->expectedOutput, numOut,
                            net->meanOutputArray, net->scaleOutputArray);
    }

    /* 4. FeedForward (inlined SAXPY) */
    for (layer = 1; layer < net->layers; layer++) {
      int n_out = net->neurons[layer];
      int n_in1 = net->neurons[layer - 1] + 1;
      for (j = 0; j < n_out; j++) w->vectors[layer][j] = 0.0f;
      for (k = 0; k < n_in1; k++) {
        float vk    = w->vectors[layer - 1][k];
        float *wrow = net->weights[layer - 1][k];
        for (j = 0; j < n_out; j++)
          w->vectors[layer][j] += vk * wrow[j];
      }
      if (layer == net->layers - 1) {
        w->objectiveLoss = nn_objective_loss(w->vectors[layer],
            w->expectedOutput, n_out, net->taskType);
        if (nn_activate_output(w->vectors[layer], n_out, net->taskType) != 0)
          for (j = 0; j < n_out; j++) w->vectors[layer][j] = NAN;
      } else for (j = 0; j < n_out; j++)
        w->vectors[layer][j] = nn_activate(w->vectors[layer][j], net->activationFunction);

      /* Hidden-layer bias is constant and is not activated
       * or subjected to dropout. */
      if (layer < net->layers - 1)
        w->vectors[layer][n_out] = 1.0f;
      /* Inverted dropout on hidden layers only */
      if (net->dropoutRate > 0.0f && layer > 0 && layer < net->layers - 1) {
        float keep = 1.0f - net->dropoutRate;
        for (j = 0; j < n_out; j++) {
          float r = (float)rand_r(&w->rng_state) / (float)RAND_MAX;
          if (r < net->dropoutRate) {
            w->vectors[layer][j]     = 0.0f;
            w->dropout_mask[layer][j] = 0.0f;
          } else {
            w->vectors[layer][j]     /= keep;
            w->dropout_mask[layer][j] = 1.0f;
          }
        }
      }
    }

    /* 5. TestFact */
    float sse = 0.0f;
    for (i = 0; i < numOut; i++) {
      float diff = w->expectedOutput[i] - w->vectors[net->layers - 1][i];
      sse += diff * diff;
    }
    w->sumSquaredError = sse;

    w->factCorrect = 1;
    for (i = 0; net->taskType == NN_TASK_REGRESSION && i < numOut; i++) {
      if (!nn_regression_output_correct(w->expectedOutput[i], w->vectors[net->layers - 1][i],
          net->standardizedOutputTolerances[i])) {
        w->factCorrect = 0; break;
      }
    }

    w->factConfident = 0;
    if (net->taskType != NN_TASK_REGRESSION) {
      int expectedClass = numOut == 1 ? (int)w->expectedOutput[0] : 0;
      for (i = 1; i < numOut; i++)
        if (w->expectedOutput[i] > w->expectedOutput[expectedClass])
          expectedClass = i;
      NNClassificationResult classification;
      int valid = nn_classification_result(w->vectors[net->layers - 1],
          numOut, net->taskType, expectedClass,
          net->confidenceThreshold, &classification) == 0;
      w->factCorrect = valid && classification.correct;
      w->factConfident = valid && classification.confident;
    }

    /* Training tolerance controls convergence reporting,
     * not gradient selection. Every sample contributes. */
    {
      /* 6. Compute output deltas */
      for (i = 0; i < numOut; i++) {
        float err = w->expectedOutput[i] - w->vectors[net->layers - 1][i];
        w->deltas[net->layers - 1][i] =
          err;
      }
      /* 7. Backpropagate deltas through hidden layers */
      for (layer = net->layers - 2; layer >= 1; layer--) {
        for (j = 0; j < net->neurons[layer]; j++) {
          float d = 0.0f;
          for (k = 0; k < net->neurons[layer + 1]; k++)
            d += w->deltas[layer + 1][k] * net->weights[layer][j][k];
          /* Undo inverted-dropout scaling before computing the derivative so
           * that sigmoid's a*(1-a) is not evaluated on a value outside [0,1]. */
          float a_for_deriv = w->vectors[layer][j];
          if (net->dropoutRate > 0.0f && layer > 0 && layer < net->layers - 1
              && w->dropout_mask[layer][j] > 0.0f)
            a_for_deriv *= (1.0f - net->dropoutRate);
          w->deltas[layer][j] =
            d * nn_deriv(a_for_deriv, net->activationFunction);
          /* Differentiate inverted dropout: mask / keep probability. */
          if (net->dropoutRate > 0.0f && layer > 0 && layer < net->layers - 1)
            w->deltas[layer][j] *=
              w->dropout_mask[layer][j] / (1.0f - net->dropoutRate);
        }
      }
      /* 8. Accumulate into per-worker localGrad */
      for (layer = 0; layer < net->layers - 1; layer++) {
        int n_out  = net->neurons[layer + 1];
        int n_in1  = net->neurons[layer] + 1;
        float *delta_next = w->deltas[layer + 1];
        for (k = 0; k < n_in1; k++) {
          float vk       = w->vectors[layer][k];
          float *grad_row = w->localGrad[layer][k];
          for (j = 0; j < n_out; j++)
            grad_row[j] += delta_next[j] * vk;
        }
      }
    }

    sem_post(&w->done_sem);
  }
  return NULL;
}



/* CPU execution context: one owner, persistent worker pool. */

struct CpuContext {
  ThreadStruct *netPtr;
  PoolWorker *pool;
  int batchSize;
  unsigned int epochCount;
};

CpuContext *CpuInit(ThreadStruct *netPtr, int batchSize)
{
  if (!netPtr || !netPtr->netStructPtr
      || !netPtr->fileStructPtr || batchSize < 1)
    return NULL;

  if (netPtr->netStructPtr->taskType == NN_TASK_REGRESSION &&
      !netPtr->netStructPtr->standardizedOutputTolerances)
    return NULL;

  CpuContext *ctx = calloc(1, sizeof(*ctx));
  if (!ctx)
    return NULL;

  AllocGradAccum(netPtr);

  PoolWorker *pool = calloc(batchSize, sizeof(PoolWorker));
  {
    int b, layer, jj;
    for (b = 0; b < batchSize; b++) {
      PoolWorker *pw = &pool[b];
      pw->netPtr = netPtr;
      sem_init(&pw->work_sem, 0, 0);
      sem_init(&pw->done_sem, 0, 0);
      for (layer = 0; layer < netPtr->netStructPtr->layers; layer++) {
        pw->vectors[layer] =
          calloc(netPtr->netStructPtr->neurons[layer] + 1, sizeof(float));
        pw->deltas[layer] =
          calloc(netPtr->netStructPtr->neurons[layer] + 1, sizeof(float));
      }
      pw->expectedOutput =
        calloc(netPtr->netStructPtr->neurons[netPtr->netStructPtr->layers - 1],
               sizeof(float));
      for (layer = 0; layer < netPtr->netStructPtr->layers; layer++)
        pw->dropout_mask[layer] =
          calloc(netPtr->netStructPtr->neurons[layer] + 1, sizeof(float));
      for (layer = 0; layer < netPtr->netStructPtr->layers - 1; layer++) {
        pw->localGrad[layer] =
          calloc(netPtr->netStructPtr->neurons[layer] + 1, sizeof(float *));
        for (jj = 0; jj < netPtr->netStructPtr->neurons[layer] + 1; jj++)
          pw->localGrad[layer][jj] =
            calloc(netPtr->netStructPtr->neurons[layer + 1], sizeof(float));
      }
      pthread_create(&pw->thread, NULL, PoolWorkerThread, pw);
    }
  }


  ctx->netPtr = netPtr;
  ctx->pool = pool;
  ctx->batchSize = batchSize;
  ctx->epochCount = (unsigned int)netPtr->netStructPtr->numberOfPasses;

  return ctx;
}

int CpuTrainEpoch(CpuContext *ctx, CpuEpochResult *result)
{
  if (!ctx || !result)
    return -1;

  ThreadStruct *netPtr = ctx->netPtr;
  PoolWorker *pool = ctx->pool;
  int batchSize = ctx->batchSize;

  /* Reconstruct dropout streams at each epoch boundary from the checkpoint. */
  for (int b = 0; b < batchSize; b++)
    pool[b].rng_state = (unsigned int)(b + 1) * 1234567u
                      + ctx->epochCount * 2654435761u;

  int i, failedFacts, correctFacts;
  float sumSquaredError;
  double objectiveLoss = 0.0;

  failedFacts = 0;
  correctFacts = 0;
  int confidentFacts = 0, correctAndConfidentFacts = 0;
  sumSquaredError = 0.0;

  for (i = 0;
       i < netPtr->fileStructPtr->numInputRows && GetNetStatusFlag(netPtr) == STATUS_RUN;
       i += batchSize) {

    int thisBatch = batchSize;
    if (i + thisBatch > netPtr->fileStructPtr->numInputRows)
      thisBatch = netPtr->fileStructPtr->numInputRows - i;

    int b;
    for (b = 0; b < thisBatch; b++) {
      pool[b].factIndex       = i + b;
      pool[b].factCorrect     = 1;
      pool[b].sumSquaredError = 0.0f;
      {
        int layer, jj;
        for (layer = 0; layer < netPtr->netStructPtr->layers - 1; layer++)
          for (jj = 0; jj < netPtr->netStructPtr->neurons[layer] + 1; jj++)
            memset(pool[b].localGrad[layer][jj], 0,
                   netPtr->netStructPtr->neurons[layer + 1] * sizeof(float));
      }
      sem_post(&pool[b].work_sem);
    }

    for (b = 0; b < thisBatch; b++) {
      sem_wait(&pool[b].done_sem);
      sumSquaredError += pool[b].sumSquaredError;
      objectiveLoss += pool[b].objectiveLoss;
      if (!pool[b].factCorrect) {
        failedFacts++;
      }
      if (pool[b].factCorrect)
        correctFacts++;
      confidentFacts += pool[b].factConfident;
      correctAndConfidentFacts += pool[b].factCorrect && pool[b].factConfident;
    }

    if (!isfinite(objectiveLoss)) return -1;
    ApplyBatchGradients(netPtr, pool, thisBatch);

  } /* end mini-batch loop */

  int total = netPtr->fileStructPtr->numInputRows;

  result->processedFacts = i < total ? i : total;
  result->failedFacts = failedFacts;
  result->correctFacts = correctFacts;
  result->confidentFacts = confidentFacts;
  result->correctAndConfidentFacts = correctAndConfidentFacts;
  result->sumSquaredError = sumSquaredError;
  result->objectiveLoss = objectiveLoss;
  result->passComplete = (i >= total);
  if (result->passComplete)
    ctx->epochCount++;

  return 0;
}

void CpuFree(CpuContext *ctx)
{
  if (!ctx)
    return;

  ThreadStruct *netPtr = ctx->netPtr;
  PoolWorker *pool = ctx->pool;
  int batchSize = ctx->batchSize;

  /* Shutdown pool workers and free resources */
  {
    int b, layer, jj;
    for (b = 0; b < batchSize; b++) {
      pool[b].factIndex = -1;
      sem_post(&pool[b].work_sem);
      sem_wait(&pool[b].done_sem);
      pthread_join(pool[b].thread, NULL);
      sem_destroy(&pool[b].work_sem);
      sem_destroy(&pool[b].done_sem);
      for (layer = 0; layer < netPtr->netStructPtr->layers; layer++) {
        free(pool[b].vectors[layer]);
        free(pool[b].deltas[layer]);
        free(pool[b].dropout_mask[layer]);
      }
      free(pool[b].expectedOutput);
      for (layer = 0; layer < netPtr->netStructPtr->layers - 1; layer++) {
        for (jj = 0; jj < netPtr->netStructPtr->neurons[layer] + 1; jj++)
          free(pool[b].localGrad[layer][jj]);
        free(pool[b].localGrad[layer]);
      }
    }
    free(pool);
  }
  FreeGradAccum(netPtr);

  free(ctx);
}

/************************** RunNetwork ***********************************/
/* Monotonic wall time, independent of system clock adjustments. */
static double InferenceClock(void)
{
  struct timespec now;
  clock_gettime(CLOCK_MONOTONIC, &now);
  return (double)now.tv_sec + (double)now.tv_nsec * 1e-9;
}

#ifndef CUDA_INFERENCE_ACTIVATION_THRESHOLD
#define CUDA_INFERENCE_ACTIVATION_THRESHOLD UINT64_C(33280)
#endif

int
ExecuteInference(ThreadStruct *netPtr)
{
  int i = 0;
  enum { outputBlockCapacity = 4096 };
  int outputRows = 0;
  float *outputBlock = NULL;
  int outputColumns = netPtr->netStructPtr->neurons[netPtr->netStructPtr->layers - 1];
#ifdef USE_CUDA
  enum { inferenceBatchCapacity = 256 };
  void *cudaContext = NULL;
  float *batchInputs = NULL, *batchOutputs = NULL;
  int batchStart = 0, batchRows = 0;
  int inputWidth = netPtr->netStructPtr->neurons[0];
  int outputWidth = netPtr->netStructPtr->neurons[netPtr->netStructPtr->layers - 1];
#endif
  char func[] = "ExecuteInference";
  ENTER (func);
  int ccode;
  double prepare = 0, forward = 0, restore = 0, serialize = 0;
  double started = InferenceClock();
  double mark;

  netPtr->netStructPtr->trainingStartTime = time(NULL);

  char outputBuffer[256 * 1024];
  FILE *outFile = fopen(netPtr->fileStructPtr->outfile, "w");
  if (outFile == NULL) {
    EXIT(func);
    return FOPENERROR;
  }
  if (setvbuf(outFile, outputBuffer, _IOFBF, sizeof(outputBuffer)) != 0) {
    fclose(outFile);
    EXIT(func);
    return FWRITEERROR;
  }
  ccode = WriteOutputFileHeaderToStream(netPtr, MODE_RUNNING, outFile);
  if (ccode != SUCCESS) {
    goto close_output;
  }

  pthread_mutex_lock (&(netPtr->threadInfoHoldMtx));
  netPtr->netStructPtr->meanSumSquaredError = 0.0;
  netPtr->netStructPtr->meanObjectiveLoss = 0.0;
  netPtr->netStructPtr->percentFactsCorrect = 0.0;
  SetConfidenceStatistics(netPtr->netStructPtr, 0, 0, 0);
  netPtr->netStructPtr->numberOfPasses = 0;
  pthread_mutex_unlock (&(netPtr->threadInfoHoldMtx));

  uint64_t activationsPerFact = 0;
  for (int layer = 1; layer < netPtr->netStructPtr->layers; layer++)
    activationsPerFact += (uint64_t)netPtr->netStructPtr->neurons[layer];
  uint64_t rows = (uint64_t)netPtr->fileStructPtr->numInputRows;
  uint64_t activationCount = rows && activationsPerFact > UINT64_MAX / rows
      ? UINT64_MAX : activationsPerFact * rows;
  const char *mode = getenv("NNSD_INFERENCE_BACKEND");
  if (!mode || !*mode) mode = "AUTO";
  if (strcmp(mode, "AUTO") && strcmp(mode, "CPU") && strcmp(mode, "CUDA")) {
    LOG_INFO("Invalid NNSD_INFERENCE_BACKEND; expected AUTO, CPU or CUDA");
    ccode = CUDAEXECUTIONERROR;
    goto close_output;
  }
  int forceCuda = strcmp(mode, "CUDA") == 0;
  int wantCuda = forceCuda || (strcmp(mode, "AUTO") == 0 &&
      activationCount >= CUDA_INFERENCE_ACTIVATION_THRESHOLD);
  const char *backend = "CPU";
  const char *reason = wantCuda ? "CUDA unavailable" : "CPU selected";
#ifdef USE_CUDA
  if (wantCuda && rows > 0) {
    mark = InferenceClock();
    batchInputs = malloc((size_t)inferenceBatchCapacity * (inputWidth + 1) * sizeof(float));
    batchOutputs = malloc((size_t)inferenceBatchCapacity * outputWidth * sizeof(float));
    if (batchInputs && batchOutputs)
      cudaContext = CudaInferenceInit(netPtr, inferenceBatchCapacity);
    forward += InferenceClock() - mark;
  }
  if (cudaContext) {
    backend = "CUDA";
    reason = "batch_capacity=256";
  }
#endif
  if (forceCuda && strcmp(backend, "CUDA") != 0) {
    LOG_INFO("RUN forced CUDA unavailable");
    ccode = CUDAEXECUTIONERROR;
    goto close_output;
  }
  char backendMessage[256];
  snprintf(backendMessage, sizeof(backendMessage),
      "RUN backend=%s mode=%s activations=%" PRIu64 " threshold=%" PRIu64 " %s",
      backend, mode, activationCount,
      (uint64_t)CUDA_INFERENCE_ACTIVATION_THRESHOLD, reason);
  LOG_INFO(backendMessage);

  /* Keep small jobs on the existing sequential path. */
  if (rows >= outputBlockCapacity &&
      (size_t)outputColumns <= SIZE_MAX / outputBlockCapacity / sizeof(float))
    outputBlock = malloc((size_t)outputBlockCapacity * outputColumns * sizeof(float));
  LOG_INFO(outputBlock ? "RUN serialization=PARALLEL workers=8 block_rows=4096"
                       : "RUN serialization=SEQUENTIAL");

  for (i=0;i<netPtr->fileStructPtr->numInputRows && GetNetStatusFlag(netPtr) == STATUS_RUN; i++) {
#ifdef USE_CUDA
    if (cudaContext) {
      if (i == batchStart + batchRows) {
        batchStart = i;
        batchRows = netPtr->fileStructPtr->numInputRows - i;
        if (batchRows > inferenceBatchCapacity) batchRows = inferenceBatchCapacity;
        mark = InferenceClock();
        for (int row = 0; row < batchRows; row++) {
          ReadFact(netPtr, i + row);
          float *input = batchInputs + (size_t)row * (inputWidth + 1);
          memcpy(input, netPtr->netStructPtr->vectors[0], (size_t)inputWidth * sizeof(float));
          nn_standardize_vector(input, inputWidth, netPtr->netStructPtr->meanInputArray,
                                netPtr->netStructPtr->scaleInputArray);
          input[inputWidth] = 1.0f;
        }
        prepare += InferenceClock() - mark;
        mark = InferenceClock();
        int result = CudaInferenceBatch(cudaContext, batchInputs, batchRows, batchOutputs);
        forward += InferenceClock() - mark;
        if (result != 0) {
          LOG_INFO("RUN CUDA inference batch failed");
          ccode = CUDAEXECUTIONERROR;
          goto close_output;
        }
      }
      mark = InferenceClock();
      memcpy(netPtr->netStructPtr->vectors[netPtr->netStructPtr->layers - 1],
             batchOutputs + (size_t)(i - batchStart) * outputWidth,
             (size_t)outputWidth * sizeof(float));
      forward += InferenceClock() - mark;
    } else
#endif
    {
    mark = InferenceClock();
    ReadFact (netPtr,i);

    nn_standardize_vector(
        netPtr->netStructPtr->vectors[0],
        netPtr->netStructPtr->neurons[0],
        netPtr->netStructPtr->meanInputArray,
        netPtr->netStructPtr->scaleInputArray);

    prepare += InferenceClock() - mark;
    mark = InferenceClock();
    ccode = FeedForward (netPtr);
    forward += InferenceClock() - mark;
    if (ccode != SUCCESS) goto close_output;
    }

    mark = InferenceClock();
    /* Restore original input values for serialization. */
    ReadFact(netPtr, i);

    if (!netPtr->fileStructPtr->categoricalOutput) {
      nn_destandardize_vector (netPtr->netStructPtr->vectors[netPtr->netStructPtr->layers - 1],
                   netPtr->netStructPtr->neurons[netPtr->netStructPtr->layers - 1],
                   netPtr->netStructPtr->meanOutputArray,
                   netPtr->netStructPtr->scaleOutputArray);
    }

    restore += InferenceClock() - mark;
    mark = InferenceClock();
    if (outputBlock) {
      memcpy(outputBlock + (size_t)outputRows * outputColumns,
             netPtr->netStructPtr->vectors[netPtr->netStructPtr->layers - 1],
             (size_t)outputColumns * sizeof(float));
      outputRows++;
      if (outputRows == outputBlockCapacity) {
        ccode = WriteInferenceOutputBlock(netPtr, outFile, i + 1 - outputRows,
                                         outputRows, outputBlock);
        outputRows = 0;
      }
    } else {
      ccode = WriteOutputFileLineToStream(netPtr, MODE_RUNNING, outFile);
    }
    serialize += InferenceClock() - mark;
    if (ccode != SUCCESS) goto close_output;
  }

  if (outputRows) {
    mark = InferenceClock();
    ccode = WriteInferenceOutputBlock(netPtr, outFile, i - outputRows,
                                     outputRows, outputBlock);
    serialize += InferenceClock() - mark;
  }

close_output:
  free(outputBlock);
#ifdef USE_CUDA
  mark = InferenceClock();
  CudaInferenceFree(cudaContext);
  free(batchInputs);
  free(batchOutputs);
  forward += InferenceClock() - mark;
#endif
  mark = InferenceClock();
  if (fflush(outFile) != 0 && ccode == SUCCESS) ccode = FWRITEERROR;
  if (fclose(outFile) != 0 && ccode == SUCCESS) ccode = FCLOSEERROR;
  serialize += InferenceClock() - mark;
  if (ccode != SUCCESS) {
    EXIT(func);
    return ccode;
  }

  pthread_mutex_lock (&(netPtr->threadInfoHoldMtx));
  netPtr->netStructPtr->numberOfPasses =
      i == netPtr->fileStructPtr->numInputRows ? 1 : 0;
  pthread_mutex_unlock (&(netPtr->threadInfoHoldMtx));

  ccode = WriteStatsFileLine(netPtr, netPtr->netStructPtr->numberOfPasses, 0, 0.0, 0);
  if (ccode != SUCCESS) {
    EXIT(func);
    return ccode;
  }

  char timing[512];
  snprintf(timing, sizeof(timing),
      "RUN TIMING netID=%d rows=%d prepare_ms=%.3f forward_ms=%.3f "
      "restore_ms=%.3f serialize_ms=%.3f total_ms=%.3f",
      netPtr->netID, i, prepare*1000, forward*1000, restore*1000,
      serialize*1000, (InferenceClock()-started)*1000);
  LOG_INFO(timing);
  EXIT (func);
  return i == netPtr->fileStructPtr->numInputRows
      ? SUCCESS : NETWORKCANCELEDERROR;
}

void *
RunNetwork(void *arg)
{
  ThreadStruct *netPtr = (ThreadStruct *)arg;

  int ccode = ExecuteInference(netPtr);

  SendStatsPacket(netPtr);

  if (ccode == SUCCESS)
    SendNetFinishedPacket(netPtr);
  else
    SendErrorPacket(
        netPtr, ccode,
        ccode == NETWORKCANCELEDERROR
            ? "Execution canceled"
            : "Execution failed");

  pthread_detach(pthread_self());
  RemoveNetwork(netPtr);

  return NULL;
}



/* Verify only candidate convergence epochs and the final saved model. */
static int VerifyTrainingCandidate(ThreadStruct *netPtr, int *verified)
{
  *verified = FALSE;
  NetStruct *net = netPtr->netStructPtr;
  if (net->percentFactsCorrect < net->trainingSuccessPercentage)
    return SUCCESS;
#ifdef USE_CUDA
  if (net->cudaCtx && CudaSyncWeightsToHost(netPtr, net->cudaCtx) != 0)
    return CUDAEXECUTIONERROR;
#endif
  int code = EvaluateTrainingWeights(netPtr);
  if (code == SUCCESS)
    *verified = net->percentFactsCorrect >= net->trainingSuccessPercentage;
  return code;
}

/************************** TrainNetwork ***********************************/
void *
TrainNetwork (void *arg) {
  ThreadStruct *netPtr = (ThreadStruct *) arg;

  int ccode = SUCCESS, failedFacts = 1;
  char *errorStatus = NULL;
  CpuContext *cpuCtx = NULL;
  int correctFacts = 0;
  int verified = FALSE;
  float sumSquaredError = 0.0;
  time_t s1, t1;
  char msg_buff[EIGHT_KB];
  char func[] = "TrainNetwork";

  ENTER (func);

  s1 = time (NULL);
  t1 = time (NULL);

  WriteStatsFileHeader(netPtr);

  if (writeTrainingFailedFacts == TRUE) {
    WriteFailedFactsFileHeader(netPtr);
  }

  WriteOutputFileHeader(netPtr,MODE_TRAINING);

  pthread_mutex_lock (&(netPtr->threadInfoHoldMtx));
  netPtr->netStructPtr->meanSumSquaredError = 0.0;
  netPtr->netStructPtr->meanObjectiveLoss = 0.0;
  netPtr->netStructPtr->percentFactsCorrect = 0.0;
  SetConfidenceStatistics(netPtr->netStructPtr, 0, 0, 0);
  /* New networks start at zero; continuation retains the checkpoint count. */
  netPtr->netStructPtr->trainingStartTime = time(NULL);
  pthread_mutex_unlock (&(netPtr->threadInfoHoldMtx));

  /* One-line start record: easy to grep, contains everything needed to triage. */
  sprintf(msg_buff,
          "TRAIN START  netID=%d arch=%d-%d-%d-%d-%d-%d-%d-%d layers=%d "
          "file=%s tsp=%.1f timeout=%lds dropout=%.2f adam=%d",
          netPtr->netID,
          netPtr->netStructPtr->neurons[0], netPtr->netStructPtr->neurons[1],
          netPtr->netStructPtr->neurons[2], netPtr->netStructPtr->neurons[3],
          netPtr->netStructPtr->neurons[4], netPtr->netStructPtr->neurons[5],
          netPtr->netStructPtr->neurons[6], netPtr->netStructPtr->neurons[7],
          netPtr->netStructPtr->layers,
          netPtr->fileStructPtr->infile,
          netPtr->netStructPtr->trainingSuccessPercentage,
          netPtr->netStructPtr->trainingTimeout,
          netPtr->netStructPtr->dropoutRate,
          netPtr->netStructPtr->useAdam);
  LOG_INFO(msg_buff);

  SendStatsPacket(netPtr);

#ifdef USE_CUDA
  if (netPtr->netStructPtr->cudaCtx != NULL) {
    /* ── GPU training path ─────────────────────────────────────────── */
    void *ctx = netPtr->netStructPtr->cudaCtx;

    while (!verified && GetNetStatusFlag(netPtr) == STATUS_RUN)
      {
        if (netPtr->netStructPtr->maxEpochs > 0 &&
            netPtr->netStructPtr->numberOfPasses >= netPtr->netStructPtr->maxEpochs) {
          LOG_INFO("Maximum training epochs reached");
          break;
        }
        if (netPtr->netStructPtr->trainingTimeout > 0) {
          long elapsed = (long)difftime(time(NULL),
                                        netPtr->netStructPtr->trainingStartTime);
          if (elapsed >= netPtr->netStructPtr->trainingTimeout) {
            sprintf(msg_buff,
                    "Net %d: training timeout reached (%lds), stopping.",
                    netPtr->netID, netPtr->netStructPtr->trainingTimeout);
            LOG_INFO(msg_buff);
            break;
          }
        }

        /* Nudge: sync to host, perturb, push back to device */
        if (netPtr->nudgeAmount != 0.0) {
          if (CudaSyncWeightsToHost(netPtr, ctx) != 0) {
            ccode = CUDAEXECUTIONERROR;
            errorStatus = "CUDA weight synchronization to host failed";
            goto cleanup;
          }
          NudgeWeights(netPtr);
          if (CudaSyncWeightsToDevice(netPtr, ctx) != 0) {
            ccode = CUDAEXECUTIONERROR;
            errorStatus = "CUDA weight synchronization to device failed";
            goto cleanup;
          }
          netPtr->nudgeAmount = 0.0;
        }

        int   gpu_correct = 0;
        float gpu_sse     = 0.0f;
        double gpu_loss = 0.0;
        int gpu_confident = 0, gpu_correct_and_confident = 0;
        if (CudaTrainEpoch(netPtr, ctx, &gpu_correct, &gpu_sse,
                           &gpu_confident, &gpu_correct_and_confident, &gpu_loss) != 0) {
          ccode = CUDAEXECUTIONERROR;
          errorStatus = "CudaTrainEpoch failed";
          goto cleanup;
        }

        pthread_mutex_lock(&(netPtr->threadInfoHoldMtx));
        netPtr->netStructPtr->numberOfPasses++;
        netPtr->netStructPtr->meanObjectiveLoss = gpu_loss / netPtr->fileStructPtr->numInputRows;
        netPtr->netStructPtr->meanSumSquaredError =
          gpu_sse / (float)netPtr->fileStructPtr->numInputRows;
        netPtr->netStructPtr->percentFactsCorrect =
          100.0f * (float)gpu_correct / (float)netPtr->fileStructPtr->numInputRows;
        SetConfidenceStatistics(netPtr->netStructPtr, netPtr->fileStructPtr->numInputRows,
                                gpu_confident, gpu_correct_and_confident);
        pthread_mutex_unlock(&(netPtr->threadInfoHoldMtx));

        if (debugWeights) {
          if (CudaSyncWeightsToHost(netPtr, ctx) != 0) {
            ccode = CUDAEXECUTIONERROR;
            errorStatus = "CUDA weight synchronization to host failed";
            goto cleanup;
          }
          float w00 = netPtr->netStructPtr->weights[0][0][0];
          float w10 = netPtr->netStructPtr->weights[
              netPtr->netStructPtr->layers - 2][0][0];
          sprintf(msg_buff, "pass=%d correct=%d/%.1f%% w[0][0][0]=%.9f w[last][0][0]=%.9f",
                  netPtr->netStructPtr->numberOfPasses, gpu_correct,
                  netPtr->netStructPtr->percentFactsCorrect, w00, w10);
          LOG_DEBUG_WEIGHTS(msg_buff);
        }

        ccode = VerifyTrainingCandidate(netPtr, &verified);
        if (ccode != SUCCESS) {
          errorStatus = "Fixed-weight convergence evaluation failed";
          goto cleanup;
        }

        WriteStatsFileLine(netPtr,
                           netPtr->netStructPtr->numberOfPasses,
                           verified,
                           netPtr->netStructPtr->meanSumSquaredError,
                           netPtr->netStructPtr->percentFactsCorrect);

        if ((unsigned int)difftime(time(NULL), t1) > FOUR_SECONDS) {
          SendStatsPacket(netPtr);
          t1 = time(NULL);
        }

        if ((unsigned int)difftime(time(NULL), s1) > SIXTY_SECONDS) {
          if (CudaSyncWeightsToHost(netPtr, ctx) != 0) {
            ccode = CUDAEXECUTIONERROR;
            errorStatus = "CUDA weight synchronization to host failed";
            goto cleanup;
          }
          int checkpointCode = WriteMatrixFile(netPtr);
          if (checkpointCode != SUCCESS) {
            sprintf(msg_buff, "Error writing matrix file, ccode: %d", checkpointCode);
            LOG_ERROR(msg_buff);
          }
          s1 = time(NULL);
        }
      }

    if (GetNetStatusFlag(netPtr) != STATUS_RUN) {
      ccode = NETWORKCANCELEDERROR;
      errorStatus = "Training cancelled";
      goto cleanup;
    }

    /* Final weight sync and save */
    if (CudaSyncWeightsToHost(netPtr, ctx) != 0) {
      ccode = CUDAEXECUTIONERROR;
      errorStatus = "CUDA weight synchronization to host failed";
      goto cleanup;
    }
    goto gpu_write_matrix;
  }
#endif

  int batchSize = (int)sysconf(_SC_NPROCESSORS_ONLN);
  if (batchSize < 1) batchSize = 1;

  cpuCtx = CpuInit(netPtr, batchSize);

  if (cpuCtx == NULL) {
    ccode = CPUEXECUTIONERROR;
    errorStatus = "CpuInit failed";
    goto cleanup;
  }

  while (!verified && GetNetStatusFlag(netPtr) == STATUS_RUN)
    {
      if (netPtr->netStructPtr->maxEpochs > 0 &&
            netPtr->netStructPtr->numberOfPasses >= netPtr->netStructPtr->maxEpochs) {
          LOG_INFO("Maximum training epochs reached");
          break;
        }
        if (netPtr->netStructPtr->trainingTimeout > 0) {
        long elapsed = (long)difftime(time(NULL), netPtr->netStructPtr->trainingStartTime);
        if (elapsed >= netPtr->netStructPtr->trainingTimeout) {
          sprintf(msg_buff, "Net %d: training timeout reached (%lds), stopping.",
                  netPtr->netID, netPtr->netStructPtr->trainingTimeout);
          LOG_INFO(msg_buff);
          break;
        }
      }

      if (netPtr->nudgeAmount != 0.0)
        {
          NudgeWeights (netPtr);
          netPtr->nudgeAmount = 0.0;
        }

      CpuEpochResult epoch = {0};

      if (CpuTrainEpoch(cpuCtx, &epoch) != 0) {
        ccode = CPUEXECUTIONERROR;
        errorStatus = "CpuTrainEpoch failed";
        goto cleanup;
      }

      failedFacts = epoch.failedFacts;
      correctFacts = epoch.correctFacts;
      sumSquaredError = epoch.sumSquaredError;


      if (debugWeights) {
        float w00 = netPtr->netStructPtr->weights[0][0][0];
        float w10 = netPtr->netStructPtr->weights[
              netPtr->netStructPtr->layers - 2][0][0];
        sprintf(msg_buff, "pass=%d failedFacts=%d w[0][0][0]=%.9f w[last][0][0]=%.9f",
                netPtr->netStructPtr->numberOfPasses,
                failedFacts, w00, w10);
        LOG_DEBUG_WEIGHTS(msg_buff);
      }

      if (!epoch.passComplete) {
        ccode = NETWORKCANCELEDERROR;
        errorStatus = "Training interrupted before epoch completion";
        goto cleanup;
      }

      int passComplete = epoch.passComplete;
      pthread_mutex_lock (&(netPtr->threadInfoHoldMtx));
      if (passComplete) {
        netPtr->netStructPtr->numberOfPasses++;
        netPtr->netStructPtr->meanObjectiveLoss = epoch.objectiveLoss / epoch.processedFacts;
        netPtr->netStructPtr->meanSumSquaredError = (float)sumSquaredError/(float)netPtr->fileStructPtr->numInputRows;
        netPtr->netStructPtr->percentFactsCorrect = 100.0f * (float)correctFacts /
          (float)(netPtr->fileStructPtr->numInputRows);
        SetConfidenceStatistics(netPtr->netStructPtr, epoch.processedFacts,
                                epoch.confidentFacts, epoch.correctAndConfidentFacts);
      }
      pthread_mutex_unlock (&(netPtr->threadInfoHoldMtx));

      ccode = VerifyTrainingCandidate(netPtr, &verified);
      if (ccode != SUCCESS) {
        errorStatus = "Fixed-weight convergence evaluation failed";
        goto cleanup;
      }

      WriteStatsFileLine(netPtr,
                         netPtr->netStructPtr->numberOfPasses, verified,
                         netPtr->netStructPtr->meanSumSquaredError,
                         netPtr->netStructPtr->percentFactsCorrect);

      if (failedFacts==0) {
        SendStatsPacket(netPtr);
      } else {
        if ((unsigned int) difftime (time (NULL), t1) > FOUR_SECONDS) {
          SendStatsPacket(netPtr);
          t1 = time(NULL);
        }
      }

      if ((unsigned int) difftime (time (NULL), s1) > SIXTY_SECONDS) {
        int checkpointCode = WriteMatrixFile(netPtr);
          if (checkpointCode != SUCCESS)
          {
            sprintf(msg_buff,"Error writing matrix file, ccode: %d", checkpointCode);
            LOG_ERROR(msg_buff);
          }
        s1 = time (NULL);
      }

    }


#ifdef USE_CUDA
gpu_write_matrix:
#endif
  if (GetNetStatusFlag(netPtr) != STATUS_RUN) {
    ccode = NETWORKCANCELEDERROR;
    errorStatus = "Training cancelled";
    goto cleanup;
  }

  if (!verified) {
    ccode = EvaluateTrainingWeights(netPtr);
    if (ccode != SUCCESS) {
      errorStatus = "Final fixed-weight evaluation failed";
      goto cleanup;
    }
  }

  ccode = WriteMatrixFile(netPtr);

  if (ccode != SUCCESS) {
    errorStatus = "Final matrix write failed";
    goto cleanup;
  }


  {
    long elapsed = (long)difftime(time(NULL), netPtr->netStructPtr->trainingStartTime);
    sprintf(msg_buff,
            "TRAIN FINISH netID=%d passes=%d mse=%.6f pct=%.2f elapsed=%lds file=%s",
            netPtr->netID,
            netPtr->netStructPtr->numberOfPasses,
            netPtr->netStructPtr->meanSumSquaredError,
            netPtr->netStructPtr->percentFactsCorrect,
            elapsed,
            netPtr->fileStructPtr->infile);
    LOG_INFO(msg_buff);
  }

cleanup:

  if (cpuCtx != NULL)
    CpuFree(cpuCtx);

  if (ccode == SUCCESS) {
    if (SendNetFinishedPacket(netPtr) != SUCCESS)
      LOG_ERROR("Training completion callback failed");
  } else {
    snprintf(msg_buff, sizeof(msg_buff),
             "TRAIN ERROR netID=%d ccode=%d status=%s",
             netPtr->netID, ccode,
             errorStatus ? errorStatus : "Unknown error");

    LOG_ERROR(msg_buff);

    if (SendErrorPacket(
            netPtr, ccode,
            errorStatus ? errorStatus : "Unknown error")
        != SUCCESS)
      LOG_ERROR("Training error callback failed");
  }

  pthread_detach(pthread_self());
  RemoveNetwork(netPtr);

  EXIT (func);
  return NULL;
}


/************************** TestNetwork ***********************************/
static int
EvaluateFixedWeights(ThreadStruct *netPtr, int writeFiles)
{

  int i, failedFacts = 0;
  int confidentFacts = 0, correctAndConfidentFacts = 0;
  float sumSquaredError = 0.0;
  float sumSquaredErrorThisFact = 0.0;
  double objectiveLoss = 0.0;
  double sumAbsErrorOrig = 0.0;
  double sumSqErrorOrig = 0.0;
  char func[] = "ExecuteTest";
  ENTER (func);
  int ccode;

  if (netPtr->netStructPtr->taskType == NN_TASK_REGRESSION &&
      !netPtr->netStructPtr->standardizedOutputTolerances)
    return MATHERROR;

  if (writeFiles) {
    netPtr->netStructPtr->trainingStartTime = time(NULL);

    ccode = WriteStatsFileHeader(netPtr);
    if (ccode != SUCCESS) {
      EXIT(func);
      return ccode;
    }
    ccode = WriteFailedFactsFileHeader(netPtr);
    if (ccode != SUCCESS) {
      EXIT(func);
      return ccode;
    }
    ccode = WriteOutputFileHeader(netPtr,MODE_TESTING);
    if (ccode != SUCCESS) {
      EXIT(func);
      return ccode;
    }

    pthread_mutex_lock (&(netPtr->threadInfoHoldMtx));
    netPtr->netStructPtr->meanSumSquaredError = 0.0;
    netPtr->netStructPtr->meanObjectiveLoss = 0.0;
    netPtr->netStructPtr->percentFactsCorrect = 0.0;
    SetConfidenceStatistics(netPtr->netStructPtr, 0, 0, 0);
    netPtr->netStructPtr->numberOfPasses = 0;
    pthread_mutex_unlock (&(netPtr->threadInfoHoldMtx));

  }

  for (i=0;i<netPtr->fileStructPtr->numInputRows && GetNetStatusFlag(netPtr) == STATUS_RUN; i++) {
    ReadFact (netPtr,i);

    nn_standardize_vector(
        netPtr->netStructPtr->vectors[0],
        netPtr->netStructPtr->neurons[0],
        netPtr->netStructPtr->meanInputArray,
        netPtr->netStructPtr->scaleInputArray);

    if (!netPtr->fileStructPtr->categoricalOutput) {
      nn_standardize_vector (netPtr->netStructPtr->expectedOutputArray,
                     netPtr->netStructPtr->neurons[netPtr->netStructPtr->layers - 1],
                     netPtr->netStructPtr->meanOutputArray,
                     netPtr->netStructPtr->scaleOutputArray);
    }

    double factLoss;
    ccode = FeedForwardWithLoss(netPtr, &factLoss);
    if (ccode != SUCCESS) return ccode;
    objectiveLoss += factLoss;

    NetStruct *net = netPtr->netStructPtr;
    int nOut = net->neurons[net->layers - 1];

    int factCorrect = TRUE;
    sumSquaredErrorThisFact = 0.0f;

    for (int oi = 0; oi < nOut; oi++) {

      float diff = net->expectedOutputArray[oi] -
                   net->vectors[net->layers - 1][oi];

      sumSquaredErrorThisFact += diff * diff;

      if (net->taskType == NN_TASK_REGRESSION &&
          !nn_regression_output_correct(net->expectedOutputArray[oi],
          net->vectors[net->layers - 1][oi],
          net->standardizedOutputTolerances[oi]))
        factCorrect = FALSE;
    }

    sumSquaredError += sumSquaredErrorThisFact;

    if (net->taskType != NN_TASK_REGRESSION) {
      int expectedClass = nOut == 1 ? (int)net->expectedOutputArray[0] : 0;
      for (int j = 1; j < nOut; j++)
        if (net->expectedOutputArray[j] > net->expectedOutputArray[expectedClass])
          expectedClass = j;
      NNClassificationResult classification;
      if (nn_classification_result(net->vectors[net->layers - 1], nOut,
          net->taskType, expectedClass, net->confidenceThreshold,
          &classification) != 0) return MATHERROR;
      factCorrect = classification.correct;
      confidentFacts += classification.confident;
      correctAndConfidentFacts += classification.correct && classification.confident;
    }

    /* Restore original inputs and expected outputs. */
    ReadFact(netPtr, i);

    if (!netPtr->fileStructPtr->categoricalOutput) {
      nn_destandardize_vector (netPtr->netStructPtr->vectors[netPtr->netStructPtr->layers - 1],
                   netPtr->netStructPtr->neurons[netPtr->netStructPtr->layers - 1],
                   netPtr->netStructPtr->meanOutputArray,
                   netPtr->netStructPtr->scaleOutputArray);

    }

    if (!netPtr->fileStructPtr->categoricalOutput) {
      int nOut = netPtr->netStructPtr->neurons[netPtr->netStructPtr->layers - 1];
      int oi;
      for (oi = 0; oi < nOut; oi++) {
        double diff = (double)netPtr->netStructPtr->vectors[netPtr->netStructPtr->layers - 1][oi]
                   - netPtr->netStructPtr->expectedOutputArray[oi];
        sumAbsErrorOrig += fabs(diff);
        sumSqErrorOrig  += diff * diff;

      }
    }

    if (!factCorrect)
      {
        failedFacts++;
        ccode = writeFiles ? WriteFailedFactsFileLine(netPtr,i, sumSquaredErrorThisFact) : SUCCESS;
        if (ccode != SUCCESS) {
          EXIT(func);
          return ccode;
        }
      }

    ccode = writeFiles ? WriteOutputFileLine(netPtr,MODE_TESTING) : SUCCESS;
    if (ccode != SUCCESS) {
      EXIT(func);
      return ccode;
    }

  }

  pthread_mutex_lock (&(netPtr->threadInfoHoldMtx));
  netPtr->netStructPtr->meanObjectiveLoss = i > 0 ? objectiveLoss / i : 0.0;
  netPtr->netStructPtr->meanSumSquaredError =
      i > 0 ? sumSquaredError / (float)i : 0.0f;

  netPtr->netStructPtr->percentFactsCorrect =
      i > 0 ? 100.0f * (float)(i - failedFacts) / (float)i
            : 0.0f;

  SetConfidenceStatistics(netPtr->netStructPtr, i, confidentFacts, correctAndConfidentFacts);
  if (writeFiles)
    netPtr->netStructPtr->numberOfPasses =
        i == netPtr->fileStructPtr->numInputRows ? 1 : 0;
  {
    double n = (double)i *
        netPtr->netStructPtr->neurons[
            netPtr->netStructPtr->layers - 1];

    netPtr->netStructPtr->mae =
        (n > 0) ? (float)(sumAbsErrorOrig / n) : 0.0f;
    netPtr->netStructPtr->rmse =
        (n > 0) ? (float)sqrt(sumSqErrorOrig / n) : 0.0f;
  }
  pthread_mutex_unlock (&(netPtr->threadInfoHoldMtx));

  ccode = !writeFiles ? SUCCESS : WriteStatsFileLine(netPtr,
                     netPtr->netStructPtr->numberOfPasses, (i == netPtr->fileStructPtr->numInputRows &&
                      failedFacts == 0) ? 1 : 0,
                     netPtr->netStructPtr->meanSumSquaredError,
                     netPtr->netStructPtr->percentFactsCorrect);
  if (ccode != SUCCESS) {
    EXIT(func);
    return ccode;
  }

  EXIT (func);
  return i == netPtr->fileStructPtr->numInputRows
      ? SUCCESS : NETWORKCANCELEDERROR;
}

int ExecuteTest(ThreadStruct *netPtr)
{
  return EvaluateFixedWeights(netPtr, TRUE);
}

int EvaluateTrainingWeights(ThreadStruct *netPtr)
{
  return EvaluateFixedWeights(netPtr, FALSE);
}

void *
TestNetwork(void *arg)
{
  ThreadStruct *netPtr = (ThreadStruct *)arg;

  int ccode = ExecuteTest(netPtr);

  SendStatsPacket(netPtr);

  if (ccode == SUCCESS)
    SendNetFinishedPacket(netPtr);
  else
    SendErrorPacket(
        netPtr, ccode,
        ccode == NETWORKCANCELEDERROR
            ? "Execution canceled"
            : "Execution failed");

  pthread_detach(pthread_self());
  RemoveNetwork(netPtr);

  return NULL;
}
