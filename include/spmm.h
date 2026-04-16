#ifndef SIMD_SPARSE_CORE_SPMM_H
#define SIMD_SPARSE_CORE_SPMM_H

#include <stddef.h>

#include "sparse_formats.h"

#ifdef __cplusplus
extern "C" {
#endif

int spmm_csr_naive(const csr_matrix_t *matrix, const double *b, size_t b_cols, double *c);
int spmm_csc_naive(const csc_matrix_t *matrix, const double *b, size_t b_cols, double *c);

int spmm_csr_simd(const csr_matrix_t *matrix, const double *b, size_t b_cols, double *c);
int spmm_csc_simd(const csc_matrix_t *matrix, const double *b, size_t b_cols, double *c);

#ifdef __cplusplus
}
#endif

#endif
