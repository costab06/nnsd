/***************************************************************************
 *                          NNSD Math / Inference                           *
 **************************************************************************/
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "common.h"
#include "log_utils.h"
#include "nn_globals.h"
#include "nn_math.h"
#include "nn_normalization.h"
#include "packet.h"


/***************************** FeedForward  ****************************/
int
FeedForwardWithLoss (ThreadStruct * netPtr, double *objectiveLoss)
{
  int ccode = 0;

  char func[] = "FeedForward";
  ENTER (func);

  /* SAXPY form: k (input) outer, j (output) inner.
   * weights[layer][k] is a contiguous float row of length neurons[layer+1],
   * so the inner j loop accesses wrow[j] sequentially — AVX2 auto-vectorizable. */
  int i; for (i = 1; i < netPtr->netStructPtr->layers; i++) {
    int n_out = netPtr->netStructPtr->neurons[i];
    int n_in1 = netPtr->netStructPtr->neurons[i-1] + 1; /* +1 for BIAS */

    /* Every non-output layer has a constant bias activation. */
    netPtr->netStructPtr->vectors[i-1][n_in1-1] = 1.0f;

    int j; for (j = 0; j < n_out; j++)
      netPtr->netStructPtr->vectors[i][j] = 0.0f;

    int k; for (k = 0; k < n_in1; k++) {
      float vk    = netPtr->netStructPtr->vectors[i-1][k];
      float *wrow = netPtr->netStructPtr->weights[i-1][k];
      for (j = 0; j < n_out; j++)
        netPtr->netStructPtr->vectors[i][j] += vk * wrow[j];
    }

    if (i == netPtr->netStructPtr->layers - 1) {
      if (objectiveLoss) {
        *objectiveLoss = nn_objective_loss(netPtr->netStructPtr->vectors[i],
            netPtr->netStructPtr->expectedOutputArray, n_out,
            netPtr->netStructPtr->taskType);
        if (!isfinite(*objectiveLoss)) return MATHERROR;
      }
      if (nn_activate_output(netPtr->netStructPtr->vectors[i], n_out,
                             netPtr->netStructPtr->taskType) != 0)
        return MATHERROR;
    } else for (j = 0; j < n_out; j++)
      netPtr->netStructPtr->vectors[i][j] =
        nn_activate(netPtr->netStructPtr->vectors[i][j],
                    netPtr->netStructPtr->activationFunction);
  }

  EXIT (func);
  return ccode;
}


int FeedForward(ThreadStruct *netPtr)
{
  return FeedForwardWithLoss(netPtr, NULL);
}

/******************************** BackProp *********************************/



/****************************** TestFact **********************************/
int
TestFact (ThreadStruct * netPtr, float *sumSquaredError)
{
  int i, factCorrect = TRUE;
  float difference, sse=0.0;
  char func[] = "TestFact";
  ENTER (func);

  for (i = 0; i <
       netPtr->netStructPtr->neurons[netPtr->netStructPtr->layers - 1]; i++) {

    difference = netPtr->netStructPtr->expectedOutputArray[i] - netPtr->netStructPtr->vectors[netPtr->netStructPtr->layers -1][i];
    sse += difference * difference;
    if (netPtr->netStructPtr->taskType == NN_TASK_REGRESSION &&
        (!netPtr->netStructPtr->standardizedOutputTolerances ||
         !nn_regression_output_correct(netPtr->netStructPtr->expectedOutputArray[i],
          netPtr->netStructPtr->vectors[netPtr->netStructPtr->layers - 1][i],
          netPtr->netStructPtr->standardizedOutputTolerances[i])))
      factCorrect = FALSE;
  }

  if (netPtr->netStructPtr->taskType != NN_TASK_REGRESSION) {
    NetStruct *net = netPtr->netStructPtr;
    int outputCount = net->neurons[net->layers - 1];
    int expectedClass = outputCount == 1 ? (int)net->expectedOutputArray[0] : 0;
    for (i = 1; i < outputCount; i++)
      if (net->expectedOutputArray[i] > net->expectedOutputArray[expectedClass])
        expectedClass = i;
    NNClassificationResult classification;
    factCorrect = nn_classification_result(net->vectors[net->layers - 1],
        outputCount, net->taskType, expectedClass, net->confidenceThreshold,
        &classification) == 0 && classification.correct;
  }
  *sumSquaredError = sse;

  EXIT(func);
  return factCorrect;
}


/*********************************** ReadFact ***************************/
int
ReadFact (ThreadStruct * netPtr, int factNum)
{
  int ccode = 0;
  char func[] = "ReadFact";
  ENTER (func);

  int hasTargets = netPtr->networkType == TRAIN_PACKET ||
                   netPtr->networkType == TEST_PACKET ||
                   netPtr->networkType == CONTINUE_TRAINING_PACKET;

  int labelCols = hasTargets
      ? (netPtr->fileStructPtr->categoricalOutput
          ? 1
          : netPtr->netStructPtr->neurons[netPtr->netStructPtr->layers - 1])
      : 0;
  int inputOffset  = netPtr->fileStructPtr->groundTruthFirst ? labelCols : 0;
  int outputOffset = netPtr->fileStructPtr->groundTruthFirst
                       ? 0
                       : netPtr->netStructPtr->neurons[0];

  int i; for (i=0;i<netPtr->netStructPtr->neurons[0];i++) {
    netPtr->netStructPtr->vectors[0][i] = netPtr->fileStructPtr->inputRows[factNum].rowData[inputOffset + i];
  }

  netPtr->netStructPtr->vectors[0][netPtr->netStructPtr->neurons[0]] = 1.0;

  if (hasTargets) {
    if (netPtr->fileStructPtr->categoricalOutput) {
      int label  = (int)netPtr->fileStructPtr->inputRows[factNum].rowData[outputOffset];
      int numOut = netPtr->netStructPtr->neurons[netPtr->netStructPtr->layers - 1];
      for (i = 0; i < numOut; i++)
        netPtr->netStructPtr->expectedOutputArray[i] =
          (numOut == 1) ? (float)label
                        : ((i == label) ? 1.0f : 0.0f);
    } else {
      for (i=0;i<netPtr->netStructPtr->neurons[netPtr->netStructPtr->layers-1];i++) {
        netPtr->netStructPtr->expectedOutputArray[i] =
          netPtr->fileStructPtr->inputRows[factNum].rowData[outputOffset + i];
      }
    }
  }

  EXIT (func);
  return ccode;
}


/**************************** ScaleDownFact *********************************/
int
ScaleDownFact (float *v, int length, float *min, float *max)
{
  int i, ccode = 0;
  char func[] = "ScaleDownFact";
  ENTER (func);

  for (i = 0; i < length; i++)
    {
      if (max[i] == min[i])
        v[i] = 0.0f;
      else
        v[i] = (v[i] - min[i]) / (max[i] - min[i]);
    }

  EXIT (func);
  return ccode;
}


/**************************** ScaleUpFact *********************************/
int
ScaleUpFact (float *v, int length, float *min, float *max)
{
  float temp;
  int i, ccode = 0;
  char func[] = "ScaleUpFact";
  ENTER (func);

  for (i = 0; i < length; i++)
    {
      temp = v[i] * (max[i] - min[i]) + min[i];
      v[i] = temp;
    }

  EXIT(func);
  return ccode;
}


/****************************** NudgeWeights *****************************/
void
NudgeWeights (ThreadStruct * netPtr)
{
  int i, j, k;
  char func[] = "NudgeWeights";
  ENTER (func);

  pthread_mutex_lock (&(netPtr->threadInfoHoldMtx));

  for (i = 0; i < netPtr->netStructPtr->layers - 1; i++)
    {
      for (j = 0; j < netPtr->netStructPtr->neurons[i]; j++)
        {
          for (k = 0; k < netPtr->netStructPtr->neurons[i+1]; k++)
            {
              if ((rand () % 10) < 5)
                netPtr->nudgeAmount *= -1;

              (netPtr->netStructPtr->weights[i][j][k]) +=
                ((netPtr->netStructPtr->weights[i][j][k]) *
                 netPtr->nudgeAmount);
            }
        }
    }

  pthread_mutex_unlock (&(netPtr->threadInfoHoldMtx));
  EXIT(func);
}








int PrintVectors(ThreadStruct *netPtr) {
  char msg_buff[EIGHT_KB];
  int i; for (i = 0; i < netPtr->netStructPtr->layers; i++) {
    int j; for(j=0;j<netPtr->netStructPtr->neurons[i]+1;j++) {
      sprintf(msg_buff,"vector[%d][%d]=%f\n",i,j,netPtr->netStructPtr->vectors[i][j]);
    }
  }
  return SUCCESS;
}


int PrintWeights(ThreadStruct *netPtr) {
  char msg_buff[EIGHT_KB];
  int i; for (i = 0; i < netPtr->netStructPtr->layers -1; i++) {
    int j; for(j=0;j<netPtr->netStructPtr->neurons[i]+1;j++) {
      int k; for (k=0;k<netPtr->netStructPtr->neurons[i+1];k++) {
        sprintf(msg_buff,"weights[%d][%d][%d]=%f\n",i,j,k,netPtr->netStructPtr->weights[i][j][k]);
      }
    }
  }
  return SUCCESS;
}
