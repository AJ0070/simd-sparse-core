#include "spmm.h"

#include <stdint.h>
#include <string.h>

#if defined(__AVX2__)
#include <immintrin.h>
#define SIMD_SPARSE_CORE_AVX2 1
#elif defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
#define SIMD_SPARSE_CORE_NEON 1
#else
#define SIMD_SPARSE_CORE_SCALAR_FALLBACK 1
#endif

static int validate_spmm_dims(size_t rows, size_t cols)
{
    if (rows != 0U && cols > (SIZE_MAX / rows)) {
        return -1;
    }
    return 0;
}

int spmm_csr_simd(const csr_matrix_t *matrix, const double *b, size_t b_cols, double *c)
{
    if (matrix == NULL || b == NULL || c == NULL || matrix->row_ptr == NULL ||
        (matrix->nnz > 0U && (matrix->values == NULL || matrix->col_indices == NULL))) {
        return -1;
    }

    if (validate_spmm_dims(matrix->rows, b_cols) != 0) {
        return -1;
    }

    memset(c, 0, matrix->rows * b_cols * sizeof(*c));

    for (size_t row = 0U; row < matrix->rows; ++row) {
        double *c_row = c + (row * b_cols);

        for (size_t idx = matrix->row_ptr[row]; idx < matrix->row_ptr[row + 1U]; ++idx) {
            const size_t col_idx = matrix->col_indices[idx];
            const double value = matrix->values[idx];
            const double *b_row = b + (col_idx * b_cols);
            size_t j = 0U;

#if defined(SIMD_SPARSE_CORE_AVX2)
            /*
             * AVX2 path updates 4 output columns per loop:
             *   c[row, j:j+4] += value * b[col_idx, j:j+4]
             * Dense RHS/LHS row slices are contiguous, so loads/stores are efficient.
             */
            const __m256d v_value = _mm256_set1_pd(value);
            for (; j + 4U <= b_cols; j += 4U) {
                __m256d v_c = _mm256_loadu_pd(c_row + j);
                __m256d v_b = _mm256_loadu_pd(b_row + j);
                __m256d v_mul = _mm256_mul_pd(v_value, v_b);
                v_c = _mm256_add_pd(v_c, v_mul);
                _mm256_storeu_pd(c_row + j, v_c);
            }
#elif defined(SIMD_SPARSE_CORE_NEON)
            /*
             * NEON path updates 2 output columns per loop for double precision.
             */
            const float64x2_t v_value = vdupq_n_f64(value);
            for (; j + 2U <= b_cols; j += 2U) {
                float64x2_t v_c = vld1q_f64(c_row + j);
                float64x2_t v_b = vld1q_f64(b_row + j);
                v_c = vaddq_f64(v_c, vmulq_f64(v_value, v_b));
                vst1q_f64(c_row + j, v_c);
            }
#endif

            for (; j < b_cols; ++j) {
                c_row[j] += value * b_row[j];
            }
        }
    }

    return 0;
}

int spmm_csc_simd(const csc_matrix_t *matrix, const double *b, size_t b_cols, double *c)
{
    if (matrix == NULL || b == NULL || c == NULL || matrix->col_ptr == NULL ||
        (matrix->nnz > 0U && (matrix->values == NULL || matrix->row_indices == NULL))) {
        return -1;
    }

    if (validate_spmm_dims(matrix->rows, b_cols) != 0) {
        return -1;
    }

    memset(c, 0, matrix->rows * b_cols * sizeof(*c));

    for (size_t col = 0U; col < matrix->cols; ++col) {
        const double *b_row = b + (col * b_cols);
        for (size_t idx = matrix->col_ptr[col]; idx < matrix->col_ptr[col + 1U]; ++idx) {
            const size_t row = matrix->row_indices[idx];
            const double value = matrix->values[idx];
            double *c_row = c + (row * b_cols);
            size_t j = 0U;

#if defined(SIMD_SPARSE_CORE_AVX2)
            const __m256d v_value = _mm256_set1_pd(value);
            for (; j + 4U <= b_cols; j += 4U) {
                __m256d v_c = _mm256_loadu_pd(c_row + j);
                __m256d v_b = _mm256_loadu_pd(b_row + j);
                __m256d v_mul = _mm256_mul_pd(v_value, v_b);
                v_c = _mm256_add_pd(v_c, v_mul);
                _mm256_storeu_pd(c_row + j, v_c);
            }
#elif defined(SIMD_SPARSE_CORE_NEON)
            const float64x2_t v_value = vdupq_n_f64(value);
            for (; j + 2U <= b_cols; j += 2U) {
                float64x2_t v_c = vld1q_f64(c_row + j);
                float64x2_t v_b = vld1q_f64(b_row + j);
                v_c = vaddq_f64(v_c, vmulq_f64(v_value, v_b));
                vst1q_f64(c_row + j, v_c);
            }
#endif

            for (; j < b_cols; ++j) {
                c_row[j] += value * b_row[j];
            }
        }
    }

    return 0;
}
