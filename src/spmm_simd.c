#include "spmm.h"

#include <stdint.h>

#if defined(__AVX2__)
#include <immintrin.h>
#define SIMD_SPARSE_CORE_AVX2 1
#elif defined(__ARM_NEON) || defined(__ARM_NEON__)
#include <arm_neon.h>
#define SIMD_SPARSE_CORE_NEON 1
#elif defined(__riscv_vector)
#include <riscv_vector.h>
#define SIMD_SPARSE_CORE_RVV 1
#define RVV_SETVL_E64M1(n) __riscv_vsetvl_e64m1(n)
#define RVV_VLE64_V_F64M1(base, vl) __riscv_vle64_v_f64m1((base), (vl))
#define RVV_VFMUL_VF_F64M1(vec, scalar, vl) __riscv_vfmul_vf_f64m1((vec), (scalar), (vl))
#define RVV_VFADD_VV_F64M1(lhs, rhs, vl) __riscv_vfadd_vv_f64m1((lhs), (rhs), (vl))
#define RVV_VSE64_V_F64M1(base, vec, vl) __riscv_vse64_v_f64m1((base), (vec), (vl))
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

    for (size_t idx = 0U; idx < matrix->rows * b_cols; ++idx) {
        c[idx] = 0.0;
    }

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
#elif defined(SIMD_SPARSE_CORE_RVV)
            /*
             * RVV path updates an implementation-defined chunk each iteration.
             * For each chunk:
             *   c[row, j:j+vl] += value * b[col_idx, j:j+vl]
             */
            while (j < b_cols) {
                const size_t vl = RVV_SETVL_E64M1(b_cols - j);
                vfloat64m1_t v_c = RVV_VLE64_V_F64M1(c_row + j, vl);
                const vfloat64m1_t v_b = RVV_VLE64_V_F64M1(b_row + j, vl);
                const vfloat64m1_t v_mul = RVV_VFMUL_VF_F64M1(v_b, value, vl);
                v_c = RVV_VFADD_VV_F64M1(v_c, v_mul, vl);
                RVV_VSE64_V_F64M1(c_row + j, v_c, vl);
                j += vl;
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

    for (size_t idx = 0U; idx < matrix->rows * b_cols; ++idx) {
        c[idx] = 0.0;
    }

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
#elif defined(SIMD_SPARSE_CORE_RVV)
            while (j < b_cols) {
                const size_t vl = RVV_SETVL_E64M1(b_cols - j);
                vfloat64m1_t v_c = RVV_VLE64_V_F64M1(c_row + j, vl);
                const vfloat64m1_t v_b = RVV_VLE64_V_F64M1(b_row + j, vl);
                const vfloat64m1_t v_mul = RVV_VFMUL_VF_F64M1(v_b, value, vl);
                v_c = RVV_VFADD_VV_F64M1(v_c, v_mul, vl);
                RVV_VSE64_V_F64M1(c_row + j, v_c, vl);
                j += vl;
            }
#endif

            for (; j < b_cols; ++j) {
                c_row[j] += value * b_row[j];
            }
        }
    }

    return 0;
}
