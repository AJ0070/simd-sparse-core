#include "spmv.h"

#include <string.h>

int spmv_csr_naive(const csr_matrix_t *matrix, const double *x, double *y)
{
    if (matrix == NULL || x == NULL || y == NULL || matrix->row_ptr == NULL ||
        (matrix->nnz > 0U && (matrix->values == NULL || matrix->col_indices == NULL))) {
        return -1;
    }

    for (size_t row = 0U; row < matrix->rows; ++row) {
        double sum = 0.0;
        for (size_t idx = matrix->row_ptr[row]; idx < matrix->row_ptr[row + 1U]; ++idx) {
            sum += matrix->values[idx] * x[matrix->col_indices[idx]];
        }
        y[row] = sum;
    }

    return 0;
}

int spmv_csc_naive(const csc_matrix_t *matrix, const double *x, double *y)
{
    if (matrix == NULL || x == NULL || y == NULL || matrix->col_ptr == NULL ||
        (matrix->nnz > 0U && (matrix->values == NULL || matrix->row_indices == NULL))) {
        return -1;
    }

    memset(y, 0, matrix->rows * sizeof(*y));

    for (size_t col = 0U; col < matrix->cols; ++col) {
        const double x_col = x[col];
        for (size_t idx = matrix->col_ptr[col]; idx < matrix->col_ptr[col + 1U]; ++idx) {
            y[matrix->row_indices[idx]] += matrix->values[idx] * x_col;
        }
    }

    return 0;
}
