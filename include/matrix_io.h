#ifndef SIMD_SPARSE_CORE_MATRIX_IO_H
#define SIMD_SPARSE_CORE_MATRIX_IO_H

#include <stddef.h>

#include "sparse_formats.h"

#ifdef __cplusplus
extern "C" {
#endif

int load_matrix_market_as_csr(const char *file_path, csr_matrix_t *out_matrix);
int load_matrix_market_as_csc(const char *file_path, csc_matrix_t *out_matrix);

void csr_matrix_print_dense(const csr_matrix_t *matrix, size_t max_rows, size_t max_cols);
void csc_matrix_print_dense(const csc_matrix_t *matrix, size_t max_rows, size_t max_cols);

#ifdef __cplusplus
}
#endif

#endif
