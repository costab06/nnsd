#ifndef NN_FILEIO_H
#define NN_FILEIO_H

#include "nnsd.h"
#include <stdio.h>

int LoadAndValidateInputFile(ThreadStruct *netPtr);
uint64_t TrainingPopulationFingerprint(const ThreadStruct *netPtr);
int WriteMatrixFile(ThreadStruct *netPtr);
int WriteStatsFileHeader(ThreadStruct *netPtr);
int WriteStatsFileLine(ThreadStruct *netPtr, int filePass, int passFail, float sumSquaredError, float percentCorrect);
int WriteOutputFileHeaderToStream(ThreadStruct *netPtr, int mode, FILE *outFile);
int WriteOutputFileLineToStream(ThreadStruct *netPtr, int mode, FILE *outFile);
int WriteInferenceOutputBlock(ThreadStruct *netPtr, FILE *outFile, int first,
                              int rows, const float *outputs);
int WriteOutputFileHeader(ThreadStruct *netPtr, int mode);
int WriteOutputFileLine(ThreadStruct *netPtr, int mode);
int WriteFailedFactsFileHeader(ThreadStruct *netPtr);
int WriteFailedFactsFileLine(ThreadStruct *netPtr, int factNumber, float sumSquaredErrorThisFact);

#endif /* NN_FILEIO_H */
