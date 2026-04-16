#include "sparse_formats.h"

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static int safe_size_mul(size_t lhs, size_t rhs, size_t *result)
{
    if (result == NULL) {
        return 0;
    }

    if (lhs != 0U && rhs > (SIZE_MAX / lhs)) {
        return 0;
    }

    *result = lhs * rhs;
    return 1;
}

static void *safe_calloc(size_t count, size_t element_size)
{
    size_t total_bytes = 0U;

    if (count == 0U || element_size == 0U) {
        return NULL;
    }

    if (!safe_size_mul(count, element_size, &total_bytes)) {
        return NULL;
    }

    return calloc(1U, total_bytes);
}

int csr_matrix_init(csr_matrix_t *matrix, size_t rows, size_t cols, size_t nnz)
{
    if (matrix == NULL) {
        return -1;
    }

    memset(matrix, 0, sizeof(*matrix));

    matrix->rows = rows;
    matrix->cols = cols;
    matrix->nnz = nnz;

    if (nnz > 0U) {
        matrix->values = (double *)safe_calloc(nnz, sizeof(*matrix->values));
        matrix->col_indices = (size_t *)safe_calloc(nnz, sizeof(*matrix->col_indices));
        if (matrix->values == NULL || matrix->col_indices == NULL) {
            csr_matrix_deinit(matrix);
            return -1;
        }
    }

    matrix->row_ptr = (size_t *)safe_calloc(rows + 1U, sizeof(*matrix->row_ptr));
    if (matrix->row_ptr == NULL) {
        csr_matrix_deinit(matrix);
        return -1;
    }

    return 0;
}

int csc_matrix_init(csc_matrix_t *matrix, size_t rows, size_t cols, size_t nnz)
{
    if (matrix == NULL) {
        return -1;
    }

    memset(matrix, 0, sizeof(*matrix));

    matrix->rows = rows;
    matrix->cols = cols;
    matrix->nnz = nnz;

    if (nnz > 0U) {
        matrix->values = (double *)safe_calloc(nnz, sizeof(*matrix->values));
        matrix->row_indices = (size_t *)safe_calloc(nnz, sizeof(*matrix->row_indices));
        if (matrix->values == NULL || matrix->row_indices == NULL) {
            csc_matrix_deinit(matrix);
            return -1;
        }
    }

    matrix->col_ptr = (size_t *)safe_calloc(cols + 1U, sizeof(*matrix->col_ptr));
    if (matrix->col_ptr == NULL) {
        csc_matrix_deinit(matrix);
        return -1;
    }

    return 0;
}

csr_matrix_t *csr_matrix_create(size_t rows, size_t cols, size_t nnz)
{
    csr_matrix_t *matrix = (csr_matrix_t *)calloc(1U, sizeof(*matrix));
    if (matrix == NULL) {
        return NULL;
    }

    if (csr_matrix_init(matrix, rows, cols, nnz) != 0) {
        free(matrix);
        return NULL;
    }

    return matrix;
}

csc_matrix_t *csc_matrix_create(size_t rows, size_t cols, size_t nnz)
{
    csc_matrix_t *matrix = (csc_matrix_t *)calloc(1U, sizeof(*matrix));
    if (matrix == NULL) {
        return NULL;
    }

    if (csc_matrix_init(matrix, rows, cols, nnz) != 0) {
        free(matrix);
        return NULL;
    }

    return matrix;
}

void csr_matrix_deinit(csr_matrix_t *matrix)
{
    if (matrix == NULL) {
        return;
    }

    free(matrix->values);
    free(matrix->col_indices);
    free(matrix->row_ptr);

    matrix->values = NULL;
    matrix->col_indices = NULL;
    matrix->row_ptr = NULL;
    matrix->rows = 0U;
    matrix->cols = 0U;
    matrix->nnz = 0U;
}

void csc_matrix_deinit(csc_matrix_t *matrix)
{
    if (matrix == NULL) {
        return;
    }

    free(matrix->values);
    free(matrix->row_indices);
    free(matrix->col_ptr);

    matrix->values = NULL;
    matrix->row_indices = NULL;
    matrix->col_ptr = NULL;
    matrix->rows = 0U;
    matrix->cols = 0U;
    matrix->nnz = 0U;
}

void csr_matrix_free(csr_matrix_t *matrix)
{
    if (matrix == NULL) {
        return;
    }

    csr_matrix_deinit(matrix);
    free(matrix);
}

void csc_matrix_free(csc_matrix_t *matrix)
{
    if (matrix == NULL) {
        return;
    }

    csc_matrix_deinit(matrix);
    free(matrix);
}
