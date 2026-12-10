#include "nn_matrix_format.h"
#include <stdint.h>
#include <limits.h>
#include <math.h>
/***************************************************************************
 *                          NNSD File I/O                                   *
 **************************************************************************/
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#include <ctype.h>
#include <time.h>
#include <unistd.h>
#include <fcntl.h>
#include <sys/stat.h>

#include "common.h"
#include "log_utils.h"
#include "nn_globals.h"
#include "nn_fileio.h"
#include "csv.h"
#include "packet.h"


/* ── CSV helper functions ───────────────────────────────────────────────── */

typedef struct {
  FileStruct *fs;
  size_t rowCapacity;
  int headerIsDone;
  int columns;
  int categorical;
  int labelOffset;
  int numClasses;
  int error;
  RowStruct current;
} CsvLoadContext;


static void CsvLoadError(CsvLoadContext *ctx,
                         int error,
                         const char *reason)
{
  if (ctx->error != SUCCESS)
    return;

  ctx->error = error;

  char msg[EIGHT_KB];

  snprintf(msg, sizeof(msg),
           "CSV row %zu: %s",
           (size_t)ctx->fs->numInputRows + 1, reason);

  LOG_ERROR(msg);
}


static int CsvReadingHeader(const CsvLoadContext *ctx)
{
  return ctx->fs->inputFileHasHeader &&
         !ctx->headerIsDone;
}


static void EndOfFieldCallback(void *s,
                               size_t len,
                               void *data)
{
  CsvLoadContext *ctx = data;

  if (ctx->error != SUCCESS)
    return;

  const char *field = s;

  if (!field || memchr(field, '\0', len)) {
    CsvLoadError(ctx, MALFORMEDINPUTFILEERROR,
                 "invalid field contents");
    return;
  }

  if (CsvReadingHeader(ctx)) {
    HeaderStruct *header = ctx->fs->headerFields;

    if (header->numFields >= ctx->columns) {
      CsvLoadError(ctx, MALFORMEDINPUTFILEERROR,
                   "too many header fields");
      return;
    }

    char *value = strdup(field);

    if (!value) {
      CsvLoadError(ctx, MALLOCERROR,
                   "cannot allocate header field");
      return;
    }

    header->headerData[header->numFields++] = value;
    return;
  }

  RowStruct *row = &ctx->current;

  if (row->numFields >= ctx->columns) {
    CsvLoadError(ctx, MALFORMEDINPUTFILEERROR,
                 "too many numeric fields");
    return;
  }

  char *endp = NULL;

  errno = 0;
  float value = strtof(field, &endp);

  if (endp == field ||
      errno == ERANGE ||
      !isfinite(value)) {
    CsvLoadError(ctx, MALFORMEDINPUTFILEERROR,
                 "invalid numeric field");
    return;
  }

  while (endp < field + len &&
         isspace((unsigned char)*endp))
    endp++;

  if (endp != field + len) {
    CsvLoadError(ctx, MALFORMEDINPUTFILEERROR,
                 "trailing characters in numeric field");
    return;
  }

  if (ctx->categorical &&
      row->numFields == ctx->labelOffset) {

    if (value < 0.0f ||
        (double)value >= (double)ctx->numClasses ||
        truncf(value) != value) {
      CsvLoadError(ctx, MALFORMEDINPUTFILEERROR,
                   "invalid categorical label");
      return;
    }
  }

  if (!row->rowData) {
    /* Every element is assigned before a completed row is published. */
    row->rowData = malloc((size_t)ctx->columns * sizeof(float));

    if (!row->rowData) {
      CsvLoadError(ctx, MALLOCERROR,
                   "cannot allocate numeric row");
      return;
    }
  }

  row->rowData[row->numFields++] = value;
}


static void EndOfRowCallback(int c, void *data)
{
  CsvLoadContext *ctx = data;

  if (ctx->error != SUCCESS)
    return;

  FileStruct *fs = ctx->fs;

  if (CsvReadingHeader(ctx)) {
    if (fs->headerFields->numFields != ctx->columns) {
      CsvLoadError(ctx, MALFORMEDINPUTFILEERROR,
                   "incorrect header field count");
      return;
    }

    ctx->headerIsDone = TRUE;
    return;
  }

  if (ctx->current.numFields != ctx->columns) {
    CsvLoadError(ctx, MALFORMEDINPUTFILEERROR,
                 "incorrect numeric field count");
    return;
  }

  if (fs->numInputRows == INT_MAX) {
    CsvLoadError(ctx, MALLOCERROR,
                 "dataset exceeds row limit");
    return;
  }

  if ((size_t)fs->numInputRows == ctx->rowCapacity) {

    size_t capacity = ctx->rowCapacity
        ? ctx->rowCapacity * 2
        : 256;

    if (capacity > INT_MAX)
      capacity = INT_MAX;

    if (capacity <= ctx->rowCapacity ||
        capacity > SIZE_MAX / sizeof(RowStruct)) {
      CsvLoadError(ctx, MALLOCERROR,
                   "row capacity overflow");
      return;
    }

    RowStruct *rows = realloc(
        fs->inputRows,
        capacity * sizeof(RowStruct));

    if (!rows) {
      CsvLoadError(ctx, MALLOCERROR,
                   "cannot expand dataset");
      return;
    }

    fs->inputRows = rows;
    ctx->rowCapacity = capacity;
  }

  ctx->current.terminationChar = c;

  /* Transfer ownership of the completed row. */
  fs->inputRows[fs->numInputRows++] = ctx->current;

  ctx->current = (RowStruct){0};
}


/* Plain LF-delimited CSV can be split at physical line boundaries.
 * Quoted fields and CR line endings retain the original streaming parser. */
typedef struct {
  CsvLoadContext context;
  FileStruct file;
  const char *data;
  size_t length;
} InputBlock;

static void *ParseInputBlock(void *arg)
{
  InputBlock *block = arg;
  CsvLoadContext *ctx = &block->context;
  struct csv_parser parser;
  if (csv_init(&parser, CSV_APPEND_NULL | CSV_STRICT | CSV_STRICT_FINI) != 0) {
    ctx->error = FREADERROR;
    return NULL;
  }
  if (csv_parse(&parser, block->data, block->length,
                EndOfFieldCallback, EndOfRowCallback, ctx) != block->length &&
      ctx->error == SUCCESS)
    ctx->error = FREADERROR;
  if (ctx->error == SUCCESS &&
      csv_fini(&parser, EndOfFieldCallback, EndOfRowCallback, ctx) != 0 &&
      ctx->error == SUCCESS)
    ctx->error = FREADERROR;
  free(ctx->current.rowData);
  csv_free(&parser);
  return NULL;
}

/* Return 0 to use the streaming path, 1 when the job has been handled.
 * Limit additional memory and keep the original parser for unusual CSV. */
static int TryParallelInput(FILE *fp, CsvLoadContext *ctx)
{
  enum { workers = 8, minBytes = 1024 * 1024, maxBytes = 256 * 1024 * 1024 };
  struct stat st;
  if (fstat(fileno(fp), &st) != 0 || !S_ISREG(st.st_mode) ||
      st.st_size < minBytes || st.st_size > maxBytes)
    return 0;
  size_t length = (size_t)st.st_size;
  char *data = malloc(length);
  if (!data) return 0;
  if (fread(data, 1, length, fp) != length || fgetc(fp) != EOF || ferror(fp)) {
    free(data);
    ctx->error = FREADERROR;
    return 1;
  }
  if (memchr(data, '"', length) || memchr(data, '\r', length)) {
    free(data);
    if (fseek(fp, 0, SEEK_SET) != 0) {
      ctx->error = FREADERROR;
      return 1;
    }
    return 0;
  }

  InputBlock blocks[workers] = {0};
  pthread_t threads[workers];
  int started[workers] = {0};
  size_t first = 0;
  int count = 0;
  for (int i = 0; i < workers && first < length; i++) {
    size_t end = length * (size_t)(i + 1) / workers;
    if (end <= first) continue;
    if (end < length && data[end - 1] != '\n') {
      const char *newline = memchr(data + end, '\n', length - end);
      end = newline ? (size_t)(newline - data) + 1 : length;
    }
    InputBlock *block = &blocks[count++];
    block->data = data + first;
    block->length = end - first;
    block->context = *ctx;
    block->context.fs = &block->file;
    first = end;
  }
  LOG_INFO("RUN input=PARALLEL workers<=8");
  for (int i = 0; i < count; i++) {
    if (pthread_create(&threads[i], NULL, ParseInputBlock, &blocks[i]) == 0)
      started[i] = 1;
    else
      ParseInputBlock(&blocks[i]);
  }
  size_t total = 0;
  for (int i = 0; i < count; i++) {
    if (started[i]) pthread_join(threads[i], NULL);
    if (ctx->error == SUCCESS) ctx->error = blocks[i].context.error;
    total += (size_t)blocks[i].file.numInputRows;
  }
  if (ctx->error == SUCCESS && (total > INT_MAX || total > SIZE_MAX / sizeof(RowStruct)))
    ctx->error = MALLOCERROR;
  if (ctx->error == SUCCESS && total) {
    ctx->fs->inputRows = malloc(total * sizeof(RowStruct));
    if (!ctx->fs->inputRows) ctx->error = MALLOCERROR;
  }
  for (int i = 0; i < count; i++) {
    FileStruct *file = &blocks[i].file;
    if (ctx->error == SUCCESS && file->numInputRows) {
      memcpy(ctx->fs->inputRows + ctx->fs->numInputRows, file->inputRows,
             (size_t)file->numInputRows * sizeof(RowStruct));
      ctx->fs->numInputRows += file->numInputRows;
    } else {
      for (int row = 0; row < file->numInputRows; row++) free(file->inputRows[row].rowData);
    }
    free(file->inputRows);
  }
  free(data);
  return 1;
}


int LoadAndValidateInputFile(ThreadStruct *netPtr)
{
  char *func = "LoadAndValidateInputFile";
  ENTER(func);

  if (!netPtr ||
      !netPtr->netStructPtr ||
      !netPtr->fileStructPtr)
    return PACKETVALIDATIONERROR;

  NetStruct *net = netPtr->netStructPtr;
  FileStruct *fs = netPtr->fileStructPtr;

  if (net->layers < 2 || net->layers > MAX_LAYERS)
    return PACKETVALIDATIONERROR;

  int numIn = net->neurons[0];
  int numOut = net->neurons[net->layers - 1];

  if (numIn <= 0 || numOut <= 0)
    return PACKETVALIDATIONERROR;

  int hasTargets =
      netPtr->networkType == TRAIN_PACKET ||
      netPtr->networkType == CONTINUE_TRAINING_PACKET ||
      netPtr->networkType == TEST_PACKET;

  int categorical = hasTargets && fs->categoricalOutput;

  int labelCols = hasTargets
      ? (categorical ? 1 : numOut)
      : 0;

  if (numIn > INT_MAX - labelCols ||
      (size_t)(numIn + labelCols) > SIZE_MAX / sizeof(float))
    return PACKETVALIDATIONERROR;

  CsvLoadContext ctx = {
    .fs = fs,
    .columns = numIn + labelCols,
    .categorical = categorical,
    .labelOffset = fs->groundTruthFirst ? 0 : numIn,
    .numClasses = numOut == 1 ? 2 : numOut,
    .error = SUCCESS
  };

  struct csv_parser parser;

  if (csv_init(&parser,
               CSV_APPEND_NULL |
               CSV_STRICT |
               CSV_STRICT_FINI) != 0) {
    LOG_ERROR("Cannot initialize CSV parser");
    EXIT(func);
    return FREADERROR;
  }

  /* libcsv defaults already recognize space/tab and CR/LF.
   * Avoid indirect predicate calls for every input character. */

  FILE *fp = fopen(fs->infile, "rb");

  if (!fp) {
    csv_free(&parser);
    EXIT(func);
    return FOPENERROR;
  }

  if (fs->inputFileHasHeader) {

    fs->headerFields = calloc(1, sizeof(HeaderStruct));

    if (!fs->headerFields) {
      ctx.error = MALLOCERROR;
      goto cleanup;
    }

    fs->headerFields->headerData =
        calloc((size_t)ctx.columns, sizeof(char *));

    if (!fs->headerFields->headerData) {
      ctx.error = MALLOCERROR;
      goto cleanup;
    }
  }

  if (netPtr->networkType == RUN_PACKET && !fs->inputFileHasHeader &&
      TryParallelInput(fp, &ctx))
    goto validateRows;

  char buf[65536];
  size_t bytesRead;

  while (ctx.error == SUCCESS &&
         (bytesRead = fread(buf, 1, sizeof(buf), fp)) > 0) {

    size_t parsed = csv_parse(
        &parser, buf, bytesRead,
        EndOfFieldCallback, EndOfRowCallback, &ctx);

    if (parsed != bytesRead && ctx.error == SUCCESS) {
      ctx.error = FREADERROR;
      LOG_ERROR("CSV parsing failed");
    }
  }

  if (ctx.error == SUCCESS && ferror(fp))
    ctx.error = FREADERROR;

  if (ctx.error == SUCCESS) {
    if (csv_fini(&parser,
                 EndOfFieldCallback,
                 EndOfRowCallback, &ctx) != 0 &&
        ctx.error == SUCCESS)
      ctx.error = FREADERROR;
  }

validateRows:
  if (ctx.error == SUCCESS && fs->numInputRows == 0)
    CsvLoadError(&ctx, MALFORMEDINPUTFILEERROR,
                 "dataset contains no data rows");

cleanup:
  /* The unfinished row is owned exclusively by the parser. */
  free(ctx.current.rowData);

  csv_free(&parser);

  if (fclose(fp) != 0 && ctx.error == SUCCESS)
    ctx.error = FCLOSEERROR;

  EXIT(func);
  return ctx.error;
}


/* FNV-1a over parsed FP32 values, in logical input/target order.
 * This detects accidental dataset changes, not adversarial collisions. */
uint64_t TrainingPopulationFingerprint(const ThreadStruct *netPtr)
{
  const FileStruct *fs = netPtr->fileStructPtr;
  const NetStruct *net = netPtr->netStructPtr;
  int inputs = net->neurons[0];
  int targets = fs->categoricalOutput ? 1 : net->neurons[net->layers - 1];
  uint64_t hash = UINT64_C(14695981039346656037);
  for (int row = 0; row < fs->numInputRows; row++) {
    for (int col = 0; col < inputs + targets; col++) {
      int offset = fs->groundTruthFirst
          ? (col < inputs ? col + targets : col - inputs) : col;
      float value = fs->inputRows[row].rowData[offset];
      uint32_t bits;
      memcpy(&bits, &value, sizeof(bits));
      for (int byte = 0; byte < 4; byte++) {
        hash ^= (bits >> (8 * byte)) & UINT32_C(255);
        hash *= UINT64_C(1099511628211);
      }
    }
  }
  return hash;
}

/*********************** WriteMatrixFile ***************************************/
int WriteMatrixFile(ThreadStruct *netPtr)
{
  char *func = "WriteMatrixFile";
  ENTER(func);

  if (!netPtr ||
      !netPtr->netStructPtr ||
      !netPtr->fileStructPtr ||
      !netPtr->fileStructPtr->mtxfile)
    return PACKETVALIDATIONERROR;

  NetStruct *net = netPtr->netStructPtr;
  const char *path = netPtr->fileStructPtr->mtxfile;

  if (net->layers < 2 || net->layers > MAX_LAYERS)
    return PACKETVALIDATIONERROR;

  size_t pathLen = strlen(path);

  if (pathLen > SIZE_MAX - sizeof(".tmp.XXXXXX"))
    return MALLOCERROR;

  char *tmpPath = malloc(pathLen + sizeof(".tmp.XXXXXX"));

  if (!tmpPath)
    return MALLOCERROR;

  sprintf(tmpPath, "%s.tmp.XXXXXX", path);

  /* Open the parent before publishing anything, so an inaccessible
   * directory cannot turn a failed checkpoint into a replacement. */
  char *directory = strdup(path);
  if (!directory) {
    free(tmpPath);
    return MALLOCERROR;
  }
  char *slash = strrchr(directory, '/');
  if (!slash) {
    free(directory);
    directory = strdup(".");
    if (!directory) {
      free(tmpPath);
      return MALLOCERROR;
    }
  } else if (slash == directory) {
    slash[1] = '\0';
  } else {
    *slash = '\0';
  }
  int directoryFd = open(directory, O_RDONLY | O_DIRECTORY);
  free(directory);
  if (directoryFd < 0) {
    free(tmpPath);
    LOG_ERROR("Cannot open matrix directory");
    return FOPENERROR;
  }

  int fd = mkstemp(tmpPath);

  if (fd < 0) {
    close(directoryFd);
    free(tmpPath);
    LOG_ERROR("Cannot create temporary matrix file");
    return FOPENERROR;
  }

  FILE *mfp = fdopen(fd, "wb");

  if (!mfp) {
    close(fd);
    close(directoryFd);
    unlink(tmpPath);
    free(tmpPath);
    return FOPENERROR;
  }

  int ccode = SUCCESS;

#define WRITE_FIELD(field)                                  \
  do {                                                      \
    if (fwrite(&(net->field), sizeof(net->field), 1, mfp)    \
        != 1) {                                             \
      ccode = FWRITEERROR;                                  \
      goto cleanup;                                         \
    }                                                       \
  } while (0)

#define WRITE_ARRAY(ptr, count)                             \
  do {                                                      \
    size_t n = (size_t)(count);                              \
    if (fwrite((ptr), sizeof(*(ptr)), n, mfp) != n) {        \
      ccode = FWRITEERROR;                                  \
      goto cleanup;                                         \
    }                                                       \
  } while (0)

  WRITE_ARRAY(NNSD_MATRIX_HEADER,
              NNSD_MATRIX_HEADER_SIZE);

  WRITE_FIELD(learningRate);
  WRITE_FIELD(momentum);
  WRITE_FIELD(trainingSuccessPercentage);
  WRITE_FIELD(activationFunction);

  /* Persist the mathematical task as an integer. */
  int taskType = (int)net->taskType;
  WRITE_ARRAY(&taskType, 1);

  WRITE_FIELD(layers);

  WRITE_ARRAY(net->neurons, MAX_LAYERS);

  WRITE_FIELD(useAdam);
  WRITE_FIELD(adamBeta1);
  WRITE_FIELD(adamBeta2);
  WRITE_FIELD(adamEpsilon);
  WRITE_FIELD(adamT);
  WRITE_FIELD(weightDecay);
  WRITE_FIELD(dropoutRate);
  WRITE_FIELD(numberOfPasses);
  WRITE_FIELD(confidenceThreshold);
  WRITE_FIELD(trainingPopulationFingerprint);

  /* Optimizer state uses the same row layout as the weights. */
  for (int i = 0; i < net->layers - 1; i++) {
    for (int j = 0; j <= net->neurons[i]; j++) {
      WRITE_ARRAY(net->previousWeightChange[i][j], net->neurons[i + 1]);
      if (net->useAdam) {
        WRITE_ARRAY(net->adamM[i][j], net->neurons[i + 1]);
        WRITE_ARRAY(net->adamV[i][j], net->neurons[i + 1]);
      }
    }
  }


  for (int i = 0; i < net->layers - 1; i++) {
    for (int j = 0; j <= net->neurons[i]; j++) {
      WRITE_ARRAY(net->weights[i][j],
                  net->neurons[i + 1]);
    }
  }

  int numIn = net->neurons[0];
  int numOut = net->neurons[net->layers - 1];

  WRITE_ARRAY(net->meanInputArray, numIn);
  WRITE_ARRAY(net->meanOutputArray, numOut);
  WRITE_ARRAY(net->scaleInputArray, numIn);
  WRITE_ARRAY(net->scaleOutputArray, numOut);

  /* Regression requires one tolerance per output; classification has none. */
  int toleranceCount = net->outputTolerances ? numOut : 0;
  if (toleranceCount != (net->taskType == NN_TASK_REGRESSION ? numOut : 0) ||
      (net->standardizedOutputTolerances != NULL) != (toleranceCount != 0)) {
    ccode = FWRITEERROR;
    goto cleanup;
  }
  WRITE_ARRAY(&toleranceCount, 1);
  if (toleranceCount)
    WRITE_ARRAY(net->outputTolerances, toleranceCount);

#undef WRITE_FIELD
#undef WRITE_ARRAY

  if (fflush(mfp) != 0) {
    ccode = FWRITEERROR;
    goto cleanup;
  }

  if (fsync(fd) != 0) {
    ccode = FWRITEERROR;
    goto cleanup;
  }

cleanup:

  if (fclose(mfp) != 0 && ccode == SUCCESS)
    ccode = FCLOSEERROR;

  if (ccode == SUCCESS) {
    if (rename(tmpPath, path) != 0) {
      ccode = FWRITEERROR;
    } else if (fsync(directoryFd) != 0) {
      /* The new file is visible, but its name is not confirmed durable. */
      LOG_ERROR("Matrix replacement directory synchronization failed");
      ccode = FWRITEERROR;
    }
  }

  if (ccode != SUCCESS) {
    unlink(tmpPath);
    LOG_ERROR("Matrix file write failed");
  }

  close(directoryFd);
  free(tmpPath);

  EXIT(func);
  return ccode;
}


/************************** WriteStatsFileHeader ******************************/
/*
 * Check both immediate and buffered output errors.
 * Always close the stream, even after a write failure.
 */
static int FinishOutputFile(FILE *fp)
{
  int ccode = SUCCESS;

  if (ferror(fp))
    ccode = FWRITEERROR;

  if (fflush(fp) != 0)
    ccode = FWRITEERROR;

  if (fclose(fp) != 0 && ccode == SUCCESS)
    ccode = FCLOSEERROR;

  return ccode;
}

int WriteStatsFileHeader(ThreadStruct *netPtr) {

  char *func="WriteStatsFileHeader";
  ENTER(func);

  FILE *outFile=fopen(netPtr->fileStructPtr->stsfile,"w");
  if (outFile == NULL) {
    EXIT(func);
    return FOPENERROR;
  }

  fprintf(outFile,"Date,Time,FilePass,PassFail,SumSquaredError,PercentFactsCorrect\n");

  int ccode = FinishOutputFile(outFile);

  EXIT(func);
  return ccode;
}


/************************** WriteFailedFactsFileHeader ************************/
int WriteFailedFactsFileHeader(ThreadStruct *netPtr) {

  char *func="WriteFailedFactsFileHeader";
  ENTER(func);

  FILE *outFile=fopen(netPtr->fileStructPtr->failedfactsfile,"w");
  if (outFile == NULL) {
    EXIT(func);
    return FOPENERROR;
  }

  fprintf(outFile,"Date,Time,FilePass,FactNum,SumSquaredError,");

  int i; for(i=0;i<netPtr->netStructPtr->neurons[netPtr->netStructPtr->layers-1];i++) {
    fprintf(outFile,"Output%d,",i);
  }
  for(i=0;i<netPtr->netStructPtr->neurons[netPtr->netStructPtr->layers-1];i++) {
    if (i == netPtr->netStructPtr->neurons[netPtr->netStructPtr->layers-1]-1)
      fprintf(outFile,"ExpectedOutput%d",i);
    else
      fprintf(outFile,"ExpectedOutput%d,",i);
  }

  fprintf(outFile,"\n");
  int ccode = FinishOutputFile(outFile);

  EXIT(func);
  return ccode;
}


/************************** WriteOutputFileHeader *****************************/
int WriteOutputFileHeaderToStream(ThreadStruct *netPtr, int mode, FILE *outFile) {
  int i;
  int nIn    = netPtr->netStructPtr->neurons[0];
  int nOut   = netPtr->netStructPtr->neurons[netPtr->netStructPtr->layers - 1];
  int catOut = netPtr->fileStructPtr->categoricalOutput;
  int lblFirst = netPtr->fileStructPtr->outputLabelFirst && catOut;
  int hasExpected = (mode == MODE_TRAINING || mode == MODE_TESTING);

  if (lblFirst) {
    if (hasExpected)
      fprintf(outFile,"PredictedClass,ExpectedClass,");
    else
      fprintf(outFile,"PredictedClass,");
    for (i = 0; i < nIn - 1; i++) fprintf(outFile,"Input%d,",i);
    fprintf(outFile,"Input%d\n", nIn - 1);
  } else {
    for (i = 0; i < nIn; i++) fprintf(outFile,"Input%d,",i);

    if (catOut) {
      if (hasExpected)
        fprintf(outFile,"PredictedClass,ExpectedClass\n");
      else
        fprintf(outFile,"PredictedClass\n");
    } else {
      for (i = 0; i < nOut - 1; i++) fprintf(outFile,"Output%d,",i);
      fprintf(outFile,"Output%d", nOut - 1);
      if (hasExpected) {
        fprintf(outFile,",");
        for (i = 0; i < nOut - 1; i++) fprintf(outFile,"ExpectedOutput%d,",i);
        fprintf(outFile,"ExpectedOutput%d", nOut - 1);
      }
      fprintf(outFile,"\n");
    }
  }

  return ferror(outFile) ? FWRITEERROR : SUCCESS;
}

int WriteOutputFileHeader(ThreadStruct *netPtr, int mode) {
  FILE *outFile = fopen(netPtr->fileStructPtr->outfile, "w");
  if (outFile == NULL) return FOPENERROR;
  int ccode = WriteOutputFileHeaderToStream(netPtr, mode, outFile);
  int closeCode = FinishOutputFile(outFile);
  return ccode == SUCCESS ? closeCode : ccode;
}


/************************** WriteStatsFileLine ********************************/
int WriteStatsFileLine(ThreadStruct *netPtr, int filePass, int passFail, float sumSquaredError, float percentCorrect) {

  char *passFailString;
  char *func="WriteStatsFileLine";
  ENTER(func);

  char sdate[1000];
  char stime[1000];
  time_t t = time(NULL);
  struct tm * p = localtime(&t);
  strftime(sdate, 1000, "%Y-%m-%d", p);
  strftime(stime, 1000, "%H:%M:%S", p);

  FILE *outFile=fopen(netPtr->fileStructPtr->stsfile,"a");
  if (outFile == NULL) {
    EXIT(func);
    return FOPENERROR;
  }

  passFailString = (passFail > 0 ? "pass" : "fail");

  fprintf(outFile,"\"%s\",\"%s\",%d,\"%s\",%f,%f\n", sdate, stime, filePass, passFailString, sumSquaredError, percentCorrect);
  int ccode = FinishOutputFile(outFile);

  EXIT(func);
  return ccode;
}


/************************** WriteOutputFileLine *******************************/
/* Group input fields to amortize formatted stream calls while preserving %f. */
static void WriteInputFields(FILE *outFile, const float *inputs, int count) {
  int i = 0;
  for (; count - i >= 8; i += 8) {
    fprintf(outFile, "%f,%f,%f,%f,%f,%f,%f,%f,",
            inputs[i], inputs[i + 1], inputs[i + 2], inputs[i + 3],
            inputs[i + 4], inputs[i + 5], inputs[i + 6], inputs[i + 7]);
  }
  for (; i < count; i++)
    fprintf(outFile, "%f,", inputs[i]);
}

static int WriteOutputFields(FILE *outFile, const float *inputs, int nIn,
                             const float *outputs, int nOut, int catOut,
                             int lblFirst, const float *expected) {
  int i;
  int hasExpected = expected != NULL;
  int pred = 0, expLabel = 0;
  if (catOut) {
    if (nOut == 1) {
      /* Binary classification: output >= 0.5 represents class 1. */
      pred = (outputs[0] >= 0.5f) ? 1 : 0;
      if (hasExpected)
        expLabel = (expected[0] >= 0.5f) ? 1 : 0;
    } else {
      float best = outputs[0];
      for (i = 1; i < nOut; i++) {
        if (outputs[i] > best) {
          best = outputs[i];
          pred = i;
        }
      }
      if (hasExpected) {
        for (i = 1; i < nOut; i++)
          if (expected[i] > expected[expLabel])
            expLabel = i;
      }
    }
  }

  if (lblFirst) {
    if (hasExpected)
      fprintf(outFile,"%d,%d,", pred, expLabel);
    else
      fprintf(outFile,"%d,", pred);
    WriteInputFields(outFile, inputs, nIn - 1);
    fprintf(outFile,"%f", inputs[nIn - 1]);
  } else {
    WriteInputFields(outFile, inputs, nIn);

    if (catOut) {
      if (hasExpected)
        fprintf(outFile,"%d,%d", pred, expLabel);
      else
        fprintf(outFile,"%d", pred);
    } else {
      for (i = 0; i < nOut - 1; i++)
        fprintf(outFile,"%f,", outputs[i]);
      fprintf(outFile,"%f", outputs[nOut - 1]);
      if (hasExpected) {
        fprintf(outFile,",");
        for (i = 0; i < nOut - 1; i++) fprintf(outFile,"%f,", expected[i]);
        fprintf(outFile,"%f", expected[nOut - 1]);
      }
    }
  }

  fputc('\n', outFile);
  return ferror(outFile) ? FWRITEERROR : SUCCESS;
}

int WriteOutputFileLineToStream(ThreadStruct *netPtr, int mode, FILE *outFile) {
  NetStruct *net = netPtr->netStructPtr;
  int catOut = netPtr->fileStructPtr->categoricalOutput;
  return WriteOutputFields(outFile, net->vectors[0], net->neurons[0],
      net->vectors[net->layers - 1], net->neurons[net->layers - 1], catOut,
      netPtr->fileStructPtr->outputLabelFirst && catOut,
      (mode == MODE_TRAINING || mode == MODE_TESTING) ? net->expectedOutputArray : NULL);
}

/* Each worker owns its stream and buffer; the coordinator writes in row order. */
typedef struct {
  const RowStruct *inputs;
  const float *outputs;
  int rows, inputWidth, outputWidth, categorical, labelFirst;
  char *buffer;
  size_t length;
  int result;
} OutputBlock;

static void *FormatOutputBlock(void *arg) {
  OutputBlock *block = arg;
  FILE *stream = open_memstream(&block->buffer, &block->length);
  if (!stream) {
    block->result = MALLOCERROR;
    return NULL;
  }
  for (int row = 0; row < block->rows && block->result == SUCCESS; row++)
    block->result = WriteOutputFields(stream, block->inputs[row].rowData,
        block->inputWidth, block->outputs + (size_t)row * block->outputWidth,
        block->outputWidth, block->categorical, block->labelFirst, NULL);
  if (fclose(stream) != 0 && block->result == SUCCESS)
    block->result = FWRITEERROR;
  return NULL;
}

int WriteInferenceOutputBlock(ThreadStruct *netPtr, FILE *outFile, int first,
                              int rows, const float *outputs) {
  enum { maxWorkers = 8 };
  OutputBlock blocks[maxWorkers] = {0};
  pthread_t threads[maxWorkers];
  int started[maxWorkers] = {0};
  int workers = rows < maxWorkers ? rows : maxWorkers;
  int offset = 0, result = SUCCESS;
  int width = netPtr->netStructPtr->neurons[netPtr->netStructPtr->layers - 1];
  for (int i = 0; i < workers; i++) {
    OutputBlock *block = &blocks[i];
    block->rows = rows / workers + (i < rows % workers);
    block->inputs = netPtr->fileStructPtr->inputRows + first + offset;
    block->outputs = outputs + (size_t)offset * width;
    block->inputWidth = netPtr->netStructPtr->neurons[0];
    block->outputWidth = width;
    block->categorical = netPtr->fileStructPtr->categoricalOutput;
    block->labelFirst = block->categorical && netPtr->fileStructPtr->outputLabelFirst;
    block->result = SUCCESS;
    offset += block->rows;
    if (pthread_create(&threads[i], NULL, FormatOutputBlock, block) == 0)
      started[i] = 1;
    else
      FormatOutputBlock(block);
  }
  for (int i = 0; i < workers; i++) {
    if (started[i]) pthread_join(threads[i], NULL);
    if (result == SUCCESS && blocks[i].result != SUCCESS) result = blocks[i].result;
  }
  for (int i = 0; i < workers; i++) {
    if (result == SUCCESS && fwrite(blocks[i].buffer, 1, blocks[i].length, outFile) != blocks[i].length)
      result = FWRITEERROR;
    free(blocks[i].buffer);
  }
  return result;
}

int WriteOutputFileLine(ThreadStruct *netPtr, int mode) {
  FILE *outFile = fopen(netPtr->fileStructPtr->outfile, "a");
  if (outFile == NULL) return FOPENERROR;
  int ccode = WriteOutputFileLineToStream(netPtr, mode, outFile);
  int closeCode = FinishOutputFile(outFile);
  return ccode == SUCCESS ? closeCode : ccode;
}


/************************** WriteFailedFactsFileLine **************************/
int WriteFailedFactsFileLine(ThreadStruct *netPtr, int factNumber, float sumSquaredErrorThisFact) {

  char *func="WriteFailedFactsFileLine";
  ENTER(func);

  char sdate[1000];
  char stime[1000];
  time_t t = time(NULL);
  struct tm * p = localtime(&t);
  strftime(sdate, 1000, "%Y-%m-%d", p);
  strftime(stime, 1000, "%H:%M:%S", p);

  FILE *outFile=fopen(netPtr->fileStructPtr->failedfactsfile,"a");
  if (outFile == NULL) {
    EXIT(func);
    return FOPENERROR;
  }

  fprintf(outFile,"\"%s\",\"%s\",%d,%d,%f,", sdate, stime, netPtr->netStructPtr->numberOfPasses, factNumber, sumSquaredErrorThisFact);

  int i;
  if (netPtr->fileStructPtr->categoricalOutput) {
    int numOut = netPtr->netStructPtr->neurons[netPtr->netStructPtr->layers - 1];
    int pred = 0, expLabel = 0;
    if (numOut == 1) {
      pred     = (netPtr->netStructPtr->vectors[netPtr->netStructPtr->layers - 1][0] >= 0.5f) ? 1 : 0;
      expLabel = (netPtr->netStructPtr->expectedOutputArray[0] >= 0.5f) ? 1 : 0;
    } else {
      for (i = 1; i < numOut; i++) {
        if (netPtr->netStructPtr->vectors[netPtr->netStructPtr->layers - 1][i] >
            netPtr->netStructPtr->vectors[netPtr->netStructPtr->layers - 1][pred]) pred = i;
        if (netPtr->netStructPtr->expectedOutputArray[i] >
            netPtr->netStructPtr->expectedOutputArray[expLabel]) expLabel = i;
      }
    }
    fprintf(outFile,"%d,%d", pred, expLabel);
  } else {
    for(i=0;i<netPtr->netStructPtr->neurons[netPtr->netStructPtr->layers-1];i++) {
      fprintf(outFile,"%f,",netPtr->netStructPtr->vectors[netPtr->netStructPtr->layers-1][i]);
    }
    for(i=0;i<netPtr->netStructPtr->neurons[netPtr->netStructPtr->layers-1];i++) {
      if (i == netPtr->netStructPtr->neurons[netPtr->netStructPtr->layers-1]-1)
        fprintf(outFile,"%f",netPtr->netStructPtr->expectedOutputArray[i]);
      else
        fprintf(outFile,"%f,",netPtr->netStructPtr->expectedOutputArray[i]);
    }
  }

  fprintf(outFile,"\n");
  int ccode = FinishOutputFile(outFile);

  EXIT(func);
  return ccode;
}
