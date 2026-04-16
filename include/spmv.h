#ifndef SIMD_SPARSE_CORE_SPMV_H
#define SIMD_SPARSE_CORE_SPMV_H

#include "sparse_formats.h"

#ifdef __cplusplus
extern "C" {
#endif

int spmv_csr_naive(const csr_matrix_t *matrix, const double *x, double *y);
int spmv_csc_naive(const csc_matrix_t *matrix, const double *x, double *y);

int spmv_csr_simd(const csr_matrix_t *matrix, const double *x, double *y);
int spmv_csc_simd(const csc_matrix_t *matrix, const double *x, double *y);

#ifdef __cplusplus
}
#endif

#endif
