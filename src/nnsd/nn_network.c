#include "nn_matrix_format.h"
#include "nn_normalization.h"
/***************************************************************************
 *                      NNSD Network Lifecycle                              *
 **************************************************************************/
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <errno.h>
#include <assert.h>
#include <limits.h>
#include <math.h>
#include <stdint.h>
#include <time.h>
#include <sys/random.h>
#include <sys/stat.h>
#include <fcntl.h>

#include "common.h"
#include "log_utils.h"
#include "nn_globals.h"
#include "nn_network.h"
#include "nn_fileio.h"
#include "packet.h"
#ifdef USE_CUDA
#include "nn_cuda.h"
#endif



/* Initialize once, after output normalization has been fitted or loaded.
 * The caller supplies one original-domain tolerance per output. */
int InitializeOutputTolerances(NetStruct *net, const double *tolerances)
{
  if (!net || net->taskType != NN_TASK_REGRESSION || !tolerances ||
      net->layers < 2 || net->layers > MAX_LAYERS ||
      net->outputTolerances || net->standardizedOutputTolerances)
    return PACKETVALIDATIONERROR;

  int outputCount = net->neurons[net->layers - 1];
  if (outputCount <= 0 || !net->scaleOutputArray)
    return PACKETVALIDATIONERROR;

  double *original = calloc((size_t)outputCount, sizeof(double));
  double *standardized = calloc((size_t)outputCount, sizeof(double));
  if (!original || !standardized) {
    free(original);
    free(standardized);
    return MALLOCERROR;
  }

  if (!nn_standardize_tolerances(tolerances, net->scaleOutputArray,
                                 standardized, outputCount)) {
    free(original);
    free(standardized);
    return PACKETVALIDATIONERROR;
  }

  memcpy(original, tolerances, (size_t)outputCount * sizeof(double));
  net->outputTolerances = original;
  net->standardizedOutputTolerances = standardized;
  return SUCCESS;
}

/*
 * Local PRNG for network initialization.
 * No shared mutable random-number state.
 */
static uint32_t NextWeightRandom(uint32_t *state)
{
    uint32_t x = *state;

    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;

    *state = x;
    return x;
}

static int InitializeNetworkWeights(NetStruct *net)
{
    uint32_t state = 0;

    /*
     * Obtain an independent seed for each new network.
     * Retry interrupted or partial reads.
     */
    size_t offset = 0;

    while (offset < sizeof(state)) {
        ssize_t n = getrandom(
            (unsigned char *)&state + offset,
            sizeof(state) - offset, 0);

        if (n < 0 && errno == EINTR)
            continue;

        if (n <= 0)
            return NETWORKERROR;

        offset += (size_t)n;
    }

    /* Xorshift32 requires a nonzero state. */
    if (state == 0)
        state = 0x6d2b79f5u;

    for (int l = 0; l < net->layers - 1; l++) {
        int fan_in = net->neurons[l];
        int fan_out = net->neurons[l + 1];

        float limit;

        switch (l == net->layers - 2 ? ACTIVATION_TANH : net->activationFunction) {
        case ACTIVATION_RELU:
            limit = sqrtf(6.0f / (float)fan_in);
            break;

        case ACTIVATION_LEAKY_RELU: {
            const float alpha = 0.01f;

            limit = sqrtf(
                6.0f /
                ((1.0f + alpha * alpha) *
                 (float)fan_in));
            break;
        }

        case ACTIVATION_SIGMOID:
        case ACTIVATION_TANH:
        default:
            limit = sqrtf(
                6.0f /
                ((float)fan_in + (float)fan_out));
            break;
        }

        /*
         * Initialize non-bias weights uniformly
         * over approximately [-limit, +limit].
         */
        for (int i = 0; i < fan_in; i++) {
            for (int j = 0; j < fan_out; j++) {
                float u =
                    (float)(NextWeightRandom(&state) >> 8)
                    * 0x1p-24f;

                net->weights[l][i][j] =
                    limit * (2.0f * u - 1.0f);
            }
        }

        /* Biases are excluded from fan-in and start at zero. */
        for (int j = 0; j < fan_out; j++)
            net->weights[l][fan_in][j] = 0.0f;
    }

    return SUCCESS;
}


/*********************** GetNetwork **************************************/
ThreadStruct *GetNetwork(int netID) {

  ThreadStruct *temp;

  pthread_mutex_lock (&threadListMtx);
  temp = threadInfoList;

  while (temp != NULL) {
    if (temp->netID != netID) {
      temp = temp->flink;
    } else {
      break;
    }
  }
  pthread_mutex_unlock (&threadListMtx);

  return temp;
}


/*************************** RemoveNetwork ******************************/
void
RemoveNetwork (ThreadStruct *netPtr)
{
  ThreadStruct *temp;
  char func[] = "RemoveNetwork";
  ENTER (func);

  DebugThreadList ("Before Remove");

  if (netPtr != NULL) {
    pthread_mutex_lock (&threadListMtx);

    if (netPtr == threadInfoList) {
      threadInfoList = netPtr->flink;
      netPtr->flink = NULL;
      DeallocateNetwork(netPtr);
    }
    else {
      temp = threadInfoList;
      while (temp != NULL) {
        if (temp->flink == netPtr) {
          temp->flink = netPtr->flink;
          netPtr->flink = NULL;
          DeallocateNetwork(netPtr);
          break;
        }
        temp = temp->flink;
      }
      if (temp == NULL) {
        LOG_ERROR("Network not found in list\n");
      }
    }

    pthread_mutex_unlock (&threadListMtx);

    DebugThreadList ("After Remove");
  }
  EXIT(func);
}


/*************************** DebugThreadList ******************************/
void
DebugThreadList (char *str)
{
  ThreadStruct *temp;
  char msg_buff[EIGHT_KB];
  char func[] = "DebugThreadList";
  ENTER (func);

  pthread_mutex_lock (&threadListMtx);

  temp = threadInfoList;

  if (temp == NULL) {
    sprintf(msg_buff,"%s: List is empty, threadInfoList is NULL\n",str);
    LOG_DEBUG_LEVEL1(msg_buff);
  }
  else {
    sprintf(msg_buff,"%s: List NOT empty, threadInfoList is %p\n",str,(void*)threadInfoList);
    LOG_DEBUG_LEVEL1(msg_buff);
    sprintf(msg_buff,"%s: threadInfoList->flink is %p\n",str,(void*)threadInfoList->flink);
    LOG_DEBUG_LEVEL1(msg_buff);

    int i=0;
    while (temp != NULL) {
      i++;
      if (temp->flink == NULL) {
        sprintf(msg_buff,"%s: Found network %d -> netID = %d, last in list - flink is NULL\n",str,i,temp->netID);
      } else {
        sprintf(msg_buff,"%s: Found network %d -> netID = %d\n",str,i,temp->netID);
      }
      LOG_DEBUG_LEVEL1(msg_buff);
      temp = temp->flink;
    }
  }

  pthread_mutex_unlock (&threadListMtx);

  EXIT(func);
}


/************************** ShutdownNetworks ******************************/
void
ShutdownNetworks ()
{
  char msg_buff[EIGHT_KB];
  char *func = "ShutdownNetworks";
  ENTER(func);

  pthread_mutex_lock (&threadListMtx);
  ThreadStruct* temp = threadInfoList;

  while (temp != NULL)
    {
      pthread_mutex_lock (&(temp->threadInfoHoldMtx));
      sprintf(msg_buff,"Setting statusFlag for netID %d to STATUS_SHUTDOWN\n",temp->netID);
      temp->statusFlag = STATUS_SHUTDOWN;
      pthread_mutex_unlock (&(temp->threadInfoHoldMtx));
      temp = temp->flink;
    }
  pthread_mutex_unlock (&threadListMtx);

  do
    {
      sleep(1);
    } while (threadInfoList != NULL);

  LOG_INFO("All networks/threads completed\n");
  EXIT(func);
}


/************************** AllocateWeightsAndVectors ***********************/
static int ValidateArchitecture(const NetStruct *net)
{
  if (!net || net->layers < 2 || net->layers > MAX_LAYERS)
    return PACKETVALIDATIONERROR;

  for (int i = 0; i < net->layers; i++) {
    if (net->neurons[i] <= 0 || net->neurons[i] == INT_MAX)
      return PACKETVALIDATIONERROR;
  }

  return SUCCESS;
}

static int AllocateWeightMatrix(float ***matrix, int rows, int cols)
{
  *matrix = calloc((size_t)rows, sizeof(float *));

  if (!*matrix)
    return MALLOCERROR;

  for (int j = 0; j < rows; j++) {
    (*matrix)[j] = calloc((size_t)cols, sizeof(float));

    if (!(*matrix)[j])
      return MALLOCERROR;
  }

  return SUCCESS;
}

int AllocateWeightsAndVectors(ThreadStruct *netPtr)
{
  if (!netPtr || !netPtr->netStructPtr)
    return PACKETVALIDATIONERROR;

  NetStruct *net = netPtr->netStructPtr;

  int ccode = ValidateArchitecture(net);

  if (ccode != SUCCESS)
    return ccode;

  for (int i = 0; i < net->layers; i++) {
    size_t width = (size_t)net->neurons[i] + 1;

    net->vectors[i] = calloc(width, sizeof(float));
    net->deltas[i] = calloc(width, sizeof(float));

    if (!net->vectors[i] || !net->deltas[i])
      return MALLOCERROR;

    if (i < net->layers - 1)
      net->vectors[i][net->neurons[i]] = 1.0f;
  }

  for (int i = 0; i < net->layers - 1; i++) {
    int rows = net->neurons[i] + 1;
    int cols = net->neurons[i + 1];

    if (AllocateWeightMatrix(&net->weights[i],
                             rows, cols) != SUCCESS)
      return MALLOCERROR;

    if (AllocateWeightMatrix(&net->previousWeightChange[i],
                             rows, cols) != SUCCESS)
      return MALLOCERROR;

    if (net->useAdam) {
      if (AllocateWeightMatrix(&net->adamM[i],
                               rows, cols) != SUCCESS)
        return MALLOCERROR;

      if (AllocateWeightMatrix(&net->adamV[i],
                               rows, cols) != SUCCESS)
        return MALLOCERROR;
    }
  }

  size_t numIn = (size_t)net->neurons[0];
  size_t numOut = (size_t)net->neurons[net->layers - 1];

  net->meanInputArray = calloc(numIn, sizeof(double));
  net->scaleInputArray = calloc(numIn, sizeof(double));
  net->meanOutputArray = calloc(numOut, sizeof(double));
  net->scaleOutputArray = calloc(numOut, sizeof(double));
  net->expectedOutputArray = calloc(numOut, sizeof(float));

  if (net->scaleOutputArray)
    for (size_t j = 0; j < numOut; j++)
      net->scaleOutputArray[j] = 1.0;

  if (net->scaleInputArray)
    for (size_t i = 0; i < numIn; i++)
      net->scaleInputArray[i] = 1.0;

  if (!net->meanInputArray ||
      !net->scaleInputArray ||
      !net->meanOutputArray ||
      !net->scaleOutputArray ||
      !net->expectedOutputArray)
    return MALLOCERROR;

  return SUCCESS;
}


/************************** DeallocateNetwork *****************************/
static void FreeWeightMatrix(float **matrix, int rows)
{
  if (!matrix)
    return;

  for (int j = 0; j < rows; j++)
    free(matrix[j]);

  free(matrix);
}

int DeallocateNetwork(ThreadStruct *netPtr)
{
  if (!netPtr)
    return SUCCESS;

  char *func = "DeallocateNetwork";
  ENTER(func);

  NetStruct *net = netPtr->netStructPtr;
  FileStruct *fs = netPtr->fileStructPtr;

#ifdef USE_CUDA
  if (net && net->cudaCtx) {
    CudaFree(net->cudaCtx, net->layers);
    net->cudaCtx = NULL;
  }
#endif

  if (fs) {
    free(fs->mtxfile);
    free(fs->infile);
    free(fs->outfile);
    free(fs->stsfile);
    free(fs->failedfactsfile);

    if (fs->headerFields) {
      if (fs->headerFields->headerData) {
        for (int i = 0; i < fs->headerFields->numFields; i++)
          free(fs->headerFields->headerData[i]);
      }

      free(fs->headerFields->headerData);
      free(fs->headerFields);
    }

    if (fs->inputRows) {
      for (int i = 0; i < fs->numInputRows; i++)
        free(fs->inputRows[i].rowData);

      free(fs->inputRows);
    }

    free(fs);
  }

  if (net) {
    free(net->meanInputArray);
    free(net->scaleInputArray);
    free(net->meanOutputArray);
    free(net->scaleOutputArray);
    free(net->outputTolerances);
    free(net->standardizedOutputTolerances);
    free(net->expectedOutputArray);

    for (int i = 0; i < MAX_LAYERS; i++) {
      free(net->vectors[i]);
      free(net->deltas[i]);

      if (net->weights[i] ||
          net->previousWeightChange[i] ||
          net->adamM[i] ||
          net->adamV[i]) {

        int rows = net->neurons[i] + 1;

        FreeWeightMatrix(net->weights[i], rows);
        FreeWeightMatrix(net->previousWeightChange[i], rows);
        FreeWeightMatrix(net->adamM[i], rows);
        FreeWeightMatrix(net->adamV[i], rows);
      }
    }

    free(net);
  }

  free(netPtr->src);
  pthread_mutex_destroy(&netPtr->threadInfoHoldMtx);
  free(netPtr);

  EXIT(func);
  return SUCCESS;
}


/*************************** InitializeNetworkFromPacket *****************************/
static int AllocateNetworkFromPacket(
    const PacketStruct *packet,
    ThreadStruct **result)
{
  *result = NULL;

  if (!packet ||
      !packet->src ||
      !packet->mtxfile ||
      !packet->infile ||
      !packet->outfile ||
      !packet->stsfile ||
      !packet->failedfactsfile)
    return PACKETVALIDATIONERROR;

  ThreadStruct *ts = calloc(1, sizeof(ThreadStruct));

  if (!ts)
    return MALLOCERROR;

  if (pthread_mutex_init(&ts->threadInfoHoldMtx, NULL) != 0) {
    free(ts);
    return CREATEMTXERROR;
  }

  ts->netStructPtr = calloc(1, sizeof(NetStruct));
  ts->fileStructPtr = calloc(1, sizeof(FileStruct));

  if (!ts->netStructPtr || !ts->fileStructPtr)
    goto allocation_failed;

  ts->netID = packet->netID;
  ts->networkType = packet->packetType;
  ts->callbackPort = packet->callbackPort > 0
      ? packet->callbackPort : NNCD_TCP_PORT;
  ts->statusFlag = STATUS_RUN;
  ts->nudgeAmount = packet->nudgeAmount;
  ts->src = strdup(packet->src);

  FileStruct *fs = ts->fileStructPtr;

  fs->mtxfile = strdup(packet->mtxfile);
  fs->infile = strdup(packet->infile);
  fs->outfile = strdup(packet->outfile);
  fs->stsfile = strdup(packet->stsfile);
  fs->failedfactsfile = strdup(packet->failedfactsfile);

  if (!ts->src ||
      !fs->mtxfile ||
      !fs->infile ||
      !fs->outfile ||
      !fs->stsfile ||
      !fs->failedfactsfile)
    goto allocation_failed;

  fs->inputFileHasHeader = packet->inputFileHasHeader;
  fs->groundTruthFirst = packet->groundTruthFirst;
  fs->categoricalOutput = packet->categoricalOutput;
  fs->outputLabelFirst = packet->outputLabelFirst;

  NetStruct *net = ts->netStructPtr;

  net->trainingTimeout = packet->trainingTimeout;
  net->maxEpochs = packet->maxEpochs;
  net->dropoutRate = packet->dropoutRate;
  net->confidenceThreshold = packet->confidenceThreshold;
  net->weightDecay = packet->weightDecay;
  net->useAdam = packet->useAdam;
  net->adamBeta1 = packet->adamBeta1 > 0.0f
      ? packet->adamBeta1 : 0.9f;
  net->adamBeta2 = packet->adamBeta2 > 0.0f
      ? packet->adamBeta2 : 0.999f;
  net->adamEpsilon = packet->adamEpsilon > 0.0f
      ? packet->adamEpsilon : 1e-8f;
  net->adamT = 0L;

  *result = ts;
  return SUCCESS;

allocation_failed:
  DeallocateNetwork(ts);
  return MALLOCERROR;
}


/*
 * Fit independent population normalization statistics
 * for each dimension of a contiguous group of CSV columns.
 *
 * Accumulate in FP64, traversing the dataset in row order.
 */
static int FitNormalizationStatistics(
    const FileStruct *fs,
    int offset,
    int dimensions,
    double *means,
    double *scales)
{
  if (!fs || !means || !scales ||
      fs->numInputRows <= 0 ||
      offset < 0 || dimensions <= 0)
    return PACKETVALIDATIONERROR;

  NormalizationStats *stats =
      calloc((size_t)dimensions, sizeof(*stats));

  if (!stats)
    return MALLOCERROR;

  for (int r = 0; r < fs->numInputRows; r++) {
    const RowStruct *row = &fs->inputRows[r];

    if (!row->rowData ||
        offset > row->numFields ||
        dimensions > row->numFields - offset) {
      free(stats);
      return MALFORMEDINPUTFILEERROR;
    }

    const float *values = row->rowData + offset;

    for (int j = 0; j < dimensions; j++) {
      if (!isfinite(values[j])) {
        free(stats);
        return MALFORMEDINPUTFILEERROR;
      }

      nn_stats_add(&stats[j], values[j]);
    }
  }

  for (int j = 0; j < dimensions; j++) {
    means[j] = stats[j].mean;
    scales[j] = nn_stats_scale(&stats[j]);

    if (!isfinite(means[j]) ||
        !isfinite(scales[j]) ||
        scales[j] <= 0.0) {
      free(stats);
      return MATHERROR;
    }
  }

  free(stats);
  return SUCCESS;
}

/* Keep an independent backup. Publish it only after its contents are durable. */
static int BackupMatrixFile(const char *path)
{
  struct stat info;
  if (lstat(path, &info) != 0)
    return errno == ENOENT ? SUCCESS : FOPENERROR;
  if (!S_ISREG(info.st_mode))
    return FOPENERROR;

  size_t length = strlen(path);
  char *backup = malloc(length + sizeof(".bak"));
  char *temporary = malloc(length + sizeof(".bak.XXXXXX"));
  char *directory = strdup(path);
  int result = MALLOCERROR;
  FILE *source = NULL, *destination = NULL;
  int directoryFd = -1;
  int temporaryExists = 0;
  if (!backup || !temporary || !directory)
    goto cleanup;

  sprintf(backup, "%s.bak", path);
  sprintf(temporary, "%s.bak.XXXXXX", path);
  char *slash = strrchr(directory, '/');
  if (!slash)
    strcpy(directory, ".");
  else if (slash == directory)
    slash[1] = '\0';
  else
    *slash = '\0';

  result = FOPENERROR;
  directoryFd = open(directory, O_RDONLY | O_DIRECTORY);
  source = fopen(path, "rb");
  if (directoryFd < 0 || !source)
    goto cleanup;
  int fd = mkstemp(temporary);
  if (fd < 0)
    goto cleanup;
  temporaryExists = 1;
  destination = fdopen(fd, "wb");
  if (!destination) {
    close(fd);
    goto cleanup;
  }

  unsigned char buffer[65536];
  size_t count;
  result = FWRITEERROR;
  while ((count = fread(buffer, 1, sizeof(buffer), source)) != 0) {
    if (fwrite(buffer, 1, count, destination) != count)
      goto cleanup;
  }
  if (ferror(source)) {
    result = FREADERROR;
    goto cleanup;
  }
  if (fflush(destination) != 0 || fsync(fd) != 0)
    goto cleanup;
  int closeResult = fclose(destination);
  destination = NULL;
  if (closeResult != 0 || rename(temporary, backup) != 0)
    goto cleanup;
  temporaryExists = 0;
  if (fsync(directoryFd) != 0)
    goto cleanup;
  result = SUCCESS;

cleanup:
  if (source) fclose(source);
  if (destination) fclose(destination);
  if (temporaryExists) unlink(temporary);
  if (directoryFd >= 0) close(directoryFd);
  free(directory);
  free(temporary);
  free(backup);
  return result;
}

int InitializeNetworkFromPacket (PacketStruct * packet, ThreadStruct **netPtrAddr) {

  int ccode = SUCCESS;
  char msg_buff[EIGHT_KB];
  char *func = "InitializeNetworkFromPacket";
  ENTER (func);
  assert(packet != NULL);

  ccode = AllocateNetworkFromPacket(packet, netPtrAddr);

  if (ccode != SUCCESS) {
    EXIT(func);
    return ccode;
  }

  ThreadStruct *tempNetPtr = *netPtrAddr;

  memcpy(tempNetPtr->netStructPtr->neurons,packet->neurons,sizeof(packet->neurons));
  tempNetPtr->netStructPtr->layers = packet->layers;
  tempNetPtr->netStructPtr->learningRate = packet->learningRate;
  tempNetPtr->netStructPtr->momentum =  packet->momentum;
  tempNetPtr->netStructPtr->trainingSuccessPercentage = packet->trainingSuccessPercentage;
  tempNetPtr->netStructPtr->activationFunction = packet->activationFunction;

  ccode = AllocateWeightsAndVectors(tempNetPtr);

  if (ccode != SUCCESS) {
    DeallocateNetwork(tempNetPtr);
    *netPtrAddr = NULL;
    EXIT(func);
    return ccode;
  }

  int taskType = nn_task_type(
      tempNetPtr->fileStructPtr->categoricalOutput,
      tempNetPtr->netStructPtr->neurons[
          tempNetPtr->netStructPtr->layers - 1]);

  if (taskType < 0) {
    DeallocateNetwork(tempNetPtr);
    *netPtrAddr = NULL;
    EXIT(func);
    return PACKETVALIDATIONERROR;
  }

  tempNetPtr->netStructPtr->taskType =
      (NNTaskType)taskType;

  if ((taskType == NN_TASK_REGRESSION || packet->outputToleranceCount != 0 ||
       packet->outputTolerances) &&
      (packet->packetType != TRAIN_PACKET || taskType != NN_TASK_REGRESSION ||
       !packet->outputTolerances || packet->outputToleranceCount !=
           tempNetPtr->netStructPtr->neurons[packet->layers - 1])) {
    DeallocateNetwork(tempNetPtr);
    *netPtrAddr = NULL;
    EXIT(func);
    return PACKETVALIDATIONERROR;
  }


  ccode = InitializeNetworkWeights(
      tempNetPtr->netStructPtr);

  if (ccode != SUCCESS) {
    DeallocateNetwork(tempNetPtr);
    *netPtrAddr = NULL;
    EXIT(func);
    return ccode;
  }

  ccode = LoadAndValidateInputFile(tempNetPtr);

  if (ccode != SUCCESS) {
    DeallocateNetwork(tempNetPtr);
    *netPtrAddr = NULL;
    EXIT(func);
    return ccode;
  }

  int gtfLabelCols    = tempNetPtr->fileStructPtr->categoricalOutput
                          ? 1
                          : tempNetPtr->netStructPtr->neurons[tempNetPtr->netStructPtr->layers - 1];
  int gtfInputOffset  = tempNetPtr->fileStructPtr->groundTruthFirst ? gtfLabelCols : 0;
  int gtfOutputOffset = tempNetPtr->fileStructPtr->groundTruthFirst
                          ? 0
                          : tempNetPtr->netStructPtr->neurons[0];

  NetStruct *net = tempNetPtr->netStructPtr;
  FileStruct *fs = tempNetPtr->fileStructPtr;

  ccode = FitNormalizationStatistics(
      fs, gtfInputOffset, net->neurons[0],
      net->meanInputArray, net->scaleInputArray);

  if (ccode != SUCCESS) {
    DeallocateNetwork(tempNetPtr);
    *netPtrAddr = NULL;
    EXIT(func);
    return ccode;
  }

  if (net->taskType == NN_TASK_REGRESSION) {
    ccode = FitNormalizationStatistics(fs, gtfOutputOffset,
        net->neurons[net->layers - 1], net->meanOutputArray,
        net->scaleOutputArray);
    if (ccode != SUCCESS) {
      DeallocateNetwork(tempNetPtr);
      *netPtrAddr = NULL;
      EXIT(func);
      return ccode;
    }
  }

  if (packet->outputTolerances) {
    ccode = InitializeOutputTolerances(net, packet->outputTolerances);
    if (ccode != SUCCESS) {
      DeallocateNetwork(tempNetPtr);
      *netPtrAddr = NULL;
      EXIT(func);
      return ccode;
    }
  }

  net->trainingPopulationFingerprint = TrainingPopulationFingerprint(tempNetPtr);
  ccode = BackupMatrixFile(fs->mtxfile);
  if (ccode == SUCCESS)
    ccode = WriteMatrixFile(tempNetPtr);

  if (ccode != SUCCESS) {
    DeallocateNetwork(tempNetPtr);
    *netPtrAddr = NULL;
    EXIT(func);
    return ccode;
  }

#ifdef USE_CUDA
  if (tempNetPtr->networkType == TRAIN_PACKET ||
      tempNetPtr->networkType == CONTINUE_TRAINING_PACKET) {
    tempNetPtr->netStructPtr->cudaCtx = CudaInit(tempNetPtr);
  }
#endif

  DebugThreadList("Before Add");

  pthread_mutex_lock (&threadListMtx);
  tempNetPtr->flink = threadInfoList;
  threadInfoList = tempNetPtr;
  pthread_mutex_unlock (&threadListMtx);

  DebugThreadList("After Add");

  EXIT(func);
  return ccode;
}


/*************************** InitializeNetworkFromMatrixFile *****************************/
int InitializeNetworkFromMatrixFile (PacketStruct * packet, ThreadStruct **netPtrAddr) {

  struct timespec start, matrixLoaded, inputLoaded;
  clock_gettime(CLOCK_MONOTONIC, &start);
  int ccode = SUCCESS;
  char *mode="rb";
  FILE *mfp = NULL;
  char msg_buff[EIGHT_KB];

  char *func = "InitializeNetworkFromMatrixFile";
  ENTER (func);
  assert(packet != NULL);

  if (packet->outputToleranceCount != 0 || packet->outputTolerances) {
    *netPtrAddr = NULL;
    EXIT(func);
    return PACKETVALIDATIONERROR;
  }

  ccode = AllocateNetworkFromPacket(packet, netPtrAddr);

  if (ccode != SUCCESS) {
    EXIT(func);
    return ccode;
  }

  ThreadStruct *network = *netPtrAddr;
  NetStruct *net = network->netStructPtr;
  FileStruct *file = network->fileStructPtr;

  mfp=fopen(file->mtxfile, mode);
  if ( mfp == NULL) {
    sprintf (msg_buff, "file open error for %s, mode %s - errno: %d\n",
             file->mtxfile, mode, errno);
    LOG_ERROR (msg_buff);
    ccode = FOPENERROR;
    goto failed;
  }

  unsigned char header[NNSD_MATRIX_HEADER_SIZE];

  if (fread(header, 1, sizeof(header), mfp)
          != sizeof(header) ||
      memcmp(header, NNSD_MATRIX_HEADER,
             sizeof(header)) != 0) {
    LOG_ERROR("Invalid or unsupported matrix format");
    ccode = FREADERROR;
    goto failed;
  }

  if (fread (&(net->learningRate), sizeof(float), 1, mfp) != 1) {
    LOG_ERROR ("Cannot read learningRate\n");
    ccode = FREADERROR; goto failed;
  }
  if (fread (&(net->momentum), sizeof(float), 1, mfp) != 1) {
    LOG_ERROR ("Cannot read Momentum\n");
    ccode = FREADERROR; goto failed;
  }
  if (fread (&(net->trainingSuccessPercentage), sizeof(float), 1, mfp) != 1) {
    LOG_ERROR ("Cannot read trainingSuccessPercentage\n");
    ccode = FREADERROR; goto failed;
  }
  if (fread (&(net->activationFunction), sizeof(int), 1, mfp) != 1) {
    ccode = FREADERROR;
    goto failed;
  }
  int storedTaskType;

  if (fread(&storedTaskType, sizeof(int), 1, mfp) != 1) {
    ccode = FREADERROR;
    goto failed;
  }

  if (fread (&(net->layers), sizeof(int), 1, mfp) != 1) {
    LOG_ERROR ("cannot read layers\n");
    ccode = FREADERROR; goto failed;
  }
  if (fread (&(net->neurons), sizeof(int)*MAX_LAYERS, 1, mfp) != 1) {
    LOG_ERROR ("cannot read neurons\n");
    ccode = FREADERROR; goto failed;
  }

  sprintf (msg_buff,
           "Read in Matrix File values:\n learningRate = %f\n momentum = %f\n trainingSuccessPercentage = %f\n layers = %d\n neurons: %d %d %d %d %d %d %d %d\n",
           net->learningRate,
           net->momentum,
           net->trainingSuccessPercentage,
           net->layers,
           net->neurons[0],
           net->neurons[1],
           net->neurons[2],
           net->neurons[3],
           net->neurons[4],
           net->neurons[5],
           net->neurons[6],
           net->neurons[7]);

  ccode = ValidateArchitecture(net);

  if (ccode != SUCCESS) {
    ccode = FREADERROR;
    goto failed;
  }

  int outputDimensions = net->neurons[net->layers - 1];

  /* Validate the stored task independently of the request. */
  if (storedTaskType != NN_TASK_REGRESSION &&
      storedTaskType != NN_TASK_BINARY_CLASSIFICATION &&
      storedTaskType != NN_TASK_MULTICLASS_CLASSIFICATION) {
    LOG_ERROR("Invalid stored network task type");
    ccode = FREADERROR;
    goto failed;
  }

  int storedCategorical =
      storedTaskType != NN_TASK_REGRESSION;

  if (nn_task_type(storedCategorical, outputDimensions)
      != storedTaskType) {
    LOG_ERROR("Stored task conflicts with network architecture");
    ccode = FREADERROR;
    goto failed;
  }

  int requestedTaskType =
      nn_task_type(file->categoricalOutput, outputDimensions);

  if (requestedTaskType != storedTaskType) {
    LOG_ERROR("Requested task conflicts with stored network task");
    ccode = PACKETVALIDATIONERROR;
    goto failed;
  }

  net->taskType = (NNTaskType)storedTaskType;

  /* Read optimizer selection before allocating its state matrices. */
#define READ_FIELD(field) \
  do { \
    if (fread(&net->field, sizeof(net->field), 1, mfp) != 1) { \
      ccode = FREADERROR; goto failed; \
    } \
  } while (0)
  READ_FIELD(useAdam);
  READ_FIELD(adamBeta1);
  READ_FIELD(adamBeta2);
  READ_FIELD(adamEpsilon);
  READ_FIELD(adamT);
  READ_FIELD(weightDecay);
  READ_FIELD(dropoutRate);
  READ_FIELD(numberOfPasses);
  READ_FIELD(confidenceThreshold);
  READ_FIELD(trainingPopulationFingerprint);
#undef READ_FIELD

  if ((net->useAdam != 0 && net->useAdam != 1) ||
      net->adamT < 0 || net->numberOfPasses < 0 ||
      !isfinite(net->weightDecay) || net->weightDecay < 0.0f ||
      !(net->dropoutRate >= 0.0f && net->dropoutRate < 1.0f) ||
      !(net->confidenceThreshold >= 0.0f && net->confidenceThreshold <= 1.0f) ||
      (net->useAdam &&
       (!(net->adamBeta1 > 0.0f && net->adamBeta1 < 1.0f) ||
        !(net->adamBeta2 > 0.0f && net->adamBeta2 < 1.0f) ||
        !isfinite(net->adamEpsilon) || net->adamEpsilon <= 0.0f))) {
    ccode = FREADERROR;
    goto failed;
  }

  ccode = AllocateWeightsAndVectors(*netPtrAddr);

  if (ccode != SUCCESS)
    goto failed;

  for (int layer = 0; layer < net->layers - 1; layer++) {
    size_t width = (size_t)net->neurons[layer + 1];
    for (int row = 0; row <= net->neurons[layer]; row++) {
      if (fread(net->previousWeightChange[layer][row], sizeof(float), width, mfp) != width ||
          (net->useAdam &&
           (fread(net->adamM[layer][row], sizeof(float), width, mfp) != width ||
            fread(net->adamV[layer][row], sizeof(float), width, mfp) != width))) {
        ccode = FREADERROR;
        goto failed;
      }
      for (size_t col = 0; col < width; col++) {
        if (!isfinite(net->previousWeightChange[layer][row][col]) ||
            (net->useAdam &&
             (!isfinite(net->adamM[layer][row][col]) ||
              !isfinite(net->adamV[layer][row][col]) ||
              net->adamV[layer][row][col] < 0.0f))) {
          ccode = FREADERROR;
          goto failed;
        }
      }
    }
  }

  int i; for (i = 0; i < net->layers - 1; i++) {
    int j; for (j = 0; j < (net->neurons[i]+1); j++) {
      if (fread (net->weights[i][j],
                 sizeof (float),
                 (size_t)(net->neurons[i+1]),
                 mfp) != (size_t)(net->neurons[i+1])) {
        sprintf (msg_buff, "Error reading weights from matrix file: %s with mode %s: %d\n",
                 file->mtxfile, mode, errno);
        LOG_ERROR (msg_buff);
        ccode = FREADERROR;
        goto failed;
      }
    }
  }

  for (i = 0; i < net->neurons[0]; i++) {
    if (fread(&(net->meanInputArray[i]), sizeof (double), 1, mfp) != 1)
      { ccode = FREADERROR; goto failed; }
  }
  for (i = 0;i < net->neurons[net->layers - 1]; i++) {
    if (fread (&(net->meanOutputArray[i]), sizeof (double), 1, mfp) != 1)
      { ccode = FREADERROR; goto failed; }
  }
  for (i = 0; i < net->neurons[0]; i++) {
    if (fread(&(net->scaleInputArray[i]), sizeof (double), 1, mfp) != 1)
      { ccode = FREADERROR; goto failed; }
  }
  for (i = 0;i < net->neurons[net->layers - 1]; i++) {
    if (fread (&(net->scaleOutputArray[i]), sizeof (double), 1, mfp) != 1)
      { ccode = FREADERROR; goto failed; }
  }

  for (int j = 0;
       j < net->neurons[0]; j++) {

    if (!isfinite(net->meanInputArray[j]) ||
        !isfinite(net->scaleInputArray[j]) ||
        net->scaleInputArray[j] <= 0.0) {
      ccode = FREADERROR;
      goto failed;
    }
  }

  for (int j = 0; j < outputDimensions; j++) {
    if (!isfinite(net->meanOutputArray[j]) ||
        !isfinite(net->scaleOutputArray[j]) || net->scaleOutputArray[j] <= 0.0) {
      ccode = FREADERROR;
      goto failed;
    }
  }

  int toleranceCount;
  if (fread(&toleranceCount, sizeof(toleranceCount), 1, mfp) != 1 ||
      toleranceCount != (net->taskType == NN_TASK_REGRESSION ? outputDimensions : 0)) {
    ccode = FREADERROR;
    goto failed;
  }

  if (toleranceCount) {
    double *tolerances = calloc((size_t)toleranceCount, sizeof(double));
    if (!tolerances) {
      ccode = MALLOCERROR;
      goto failed;
    }
    if (fread(tolerances, sizeof(double), (size_t)toleranceCount, mfp) !=
        (size_t)toleranceCount) {
      free(tolerances);
      ccode = FREADERROR;
      goto failed;
    }
    ccode = InitializeOutputTolerances(net, tolerances);
    free(tolerances);
    if (ccode != SUCCESS) {
      if (ccode == PACKETVALIDATIONERROR)
        ccode = FREADERROR;
      goto failed;
    }
  }

  if (fclose(mfp) != 0) {
    mfp = NULL;
    ccode = FCLOSEERROR;
    goto failed;
  }

  mfp = NULL;


  clock_gettime(CLOCK_MONOTONIC, &matrixLoaded);
  ccode = LoadAndValidateInputFile(*netPtrAddr);
  clock_gettime(CLOCK_MONOTONIC, &inputLoaded);

  if (ccode != SUCCESS)
    goto failed;

  if (network->networkType == CONTINUE_TRAINING_PACKET &&
      TrainingPopulationFingerprint(network) != net->trainingPopulationFingerprint) {
    LOG_ERROR("Training population differs from checkpoint");
    ccode = PACKETVALIDATIONERROR;
    goto failed;
  }

#ifdef USE_CUDA
  if (network->networkType == TRAIN_PACKET ||
      network->networkType == CONTINUE_TRAINING_PACKET) {
    net->cudaCtx = CudaInit(*netPtrAddr);
  }
#endif

  pthread_mutex_lock (&threadListMtx);
  network->flink = threadInfoList;
  threadInfoList = (*netPtrAddr);
  pthread_mutex_unlock (&threadListMtx);

  if (network->networkType == RUN_PACKET) {
    snprintf(msg_buff, sizeof(msg_buff),
        "RUN SETUP netID=%d matrix_setup_ms=%.3f input_load_ms=%.3f",
        network->netID,
        (matrixLoaded.tv_sec-start.tv_sec)*1000.0 +
            (matrixLoaded.tv_nsec-start.tv_nsec)*1e-6,
        (inputLoaded.tv_sec-matrixLoaded.tv_sec)*1000.0 +
            (inputLoaded.tv_nsec-matrixLoaded.tv_nsec)*1e-6);
    LOG_INFO(msg_buff);
  }
  EXIT(func);
  return SUCCESS;

failed:
  if (mfp)
    fclose(mfp);

  DeallocateNetwork(*netPtrAddr);
  *netPtrAddr = NULL;

  EXIT(func);
  return ccode;
}
