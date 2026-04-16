#ifndef SIMD_SPARSE_CORE_SPARSE_FORMATS_H
#define SIMD_SPARSE_CORE_SPARSE_FORMATS_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    size_t rows;
    size_t cols;
    size_t nnz;
    double *values;
    size_t *col_indices;
    size_t *row_ptr;
} csr_matrix_t;

typedef struct {
    size_t rows;
    size_t cols;
    size_t nnz;
    double *values;
    size_t *row_indices;
    size_t *col_ptr;
} csc_matrix_t;

int csr_matrix_init(csr_matrix_t *matrix, size_t rows, size_t cols, size_t nnz);
int csc_matrix_init(csc_matrix_t *matrix, size_t rows, size_t cols, size_t nnz);

csr_matrix_t *csr_matrix_create(size_t rows, size_t cols, size_t nnz);
csc_matrix_t *csc_matrix_create(size_t rows, size_t cols, size_t nnz);

void csr_matrix_deinit(csr_matrix_t *matrix);
void csc_matrix_deinit(csc_matrix_t *matrix);

void csr_matrix_free(csr_matrix_t *matrix);
void csc_matrix_free(csc_matrix_t *matrix);

#ifdef __cplusplus
}
#endif

#endif
