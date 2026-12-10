#ifndef NN_MATRIX_FORMAT_H
#define NN_MATRIX_FORMAT_H

/*
 * Matrix format 7:
 * FP64 input means and scales.
 * Intrinsic network task type.
 * Original-domain regression tolerances.
 *
 * CPU optimizer configuration, moments, momentum and epoch count.
 *
 * Training population fingerprint.
 * Only the current format is supported.
 */
#define NNSD_MATRIX_HEADER_SIZE 8

static const unsigned char
NNSD_MATRIX_HEADER[NNSD_MATRIX_HEADER_SIZE] = {
    'N', 'N', 'S', 'D', 0, 0, 0, 7
};

#endif
