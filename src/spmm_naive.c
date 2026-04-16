#include "spmm.h"

#include <stdint.h>
#include <string.h>

static int validate_spmm_dims(size_t outer_dim, size_t inner_dim, size_t cols)
{
    (void)inner_dim;
    if (outer_dim != 0U && cols > (SIZE_MAX / outer_dim)) {
        return -1;
    }
    return 0;
}

int spmm_csr_naive(const csr_matrix_t *matrix, const double *b, size_t b_cols, double *c)
{
    if (matrix == NULL || b == NULL || c == NULL || matrix->row_ptr == NULL ||
        (matrix->nnz > 0U && (matrix->values == NULL || matrix->col_indices == NULL))) {
        return -1;
    }

    if (validate_spmm_dims(matrix->rows, matrix->cols, b_cols) != 0) {
        return -1;
    }

    memset(c, 0, matrix->rows * b_cols * sizeof(*c));

    for (size_t row = 0U; row < matrix->rows; ++row) {
        double *c_row = c + (row * b_cols);
        for (size_t idx = matrix->row_ptr[row]; idx < matrix->row_ptr[row + 1U]; ++idx) {
            const size_t col_idx = matrix->col_indices[idx];
            const double val = matrix->values[idx];
            const double *b_row = b + (col_idx * b_cols);
            for (size_t j = 0U; j < b_cols; ++j) {
                c_row[j] += val * b_row[j];
            }
        }
    }

    return 0;
}

int spmm_csc_naive(const csc_matrix_t *matrix, const double *b, size_t b_cols, double *c)
{
    if (matrix == NULL || b == NULL || c == NULL || matrix->col_ptr == NULL ||
        (matrix->nnz > 0U && (matrix->values == NULL || matrix->row_indices == NULL))) {
        return -1;
    }

    if (validate_spmm_dims(matrix->rows, matrix->cols, b_cols) != 0) {
        return -1;
    }

    memset(c, 0, matrix->rows * b_cols * sizeof(*c));

    for (size_t col = 0U; col < matrix->cols; ++col) {
        const double *b_row = b + (col * b_cols);
        for (size_t idx = matrix->col_ptr[col]; idx < matrix->col_ptr[col + 1U]; ++idx) {
            const size_t row = matrix->row_indices[idx];
            const double val = matrix->values[idx];
            double *c_row = c + (row * b_cols);
            for (size_t j = 0U; j < b_cols; ++j) {
                c_row[j] += val * b_row[j];
            }
        }
    }

    return 0;
}
