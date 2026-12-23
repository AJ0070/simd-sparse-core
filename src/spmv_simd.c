#include "spmv.h"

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
#define RVV_SETVLMAX_E64M1() __riscv_vsetvlmax_e64m1()
#define RVV_VFMV_V_F_F64M1(val, vl) __riscv_vfmv_v_f_f64m1((val), (vl))
#define RVV_VLE64_V_F64M1(base, vl) __riscv_vle64_v_f64m1((base), (vl))
#define RVV_VLE64_V_U64M1(base, vl) __riscv_vle64_v_u64m1((base), (vl))
#define RVV_VSLL_VX_U64M1(v, sh, vl) __riscv_vsll_vx_u64m1((v), (sh), (vl))
#define RVV_VLOXEI64_V_F64M1(base, offsets, vl) __riscv_vloxei64_v_f64m1((base), (offsets), (vl))
#define RVV_VFMACC_VV_F64M1_TU(acc, lhs, rhs, vl) __riscv_vfmacc_vv_f64m1_tu((acc), (lhs), (rhs), (vl))
#define RVV_VFREDUSUM_VS_F64M1_F64M1(vec, scalar, vl) __riscv_vfredusum_vs_f64m1_f64m1((vec), (scalar), (vl))
#define RVV_VFMV_F_S_F64M1_F64(v) __riscv_vfmv_f_s_f64m1_f64((v))
#else
#define SIMD_SPARSE_CORE_SCALAR_FALLBACK 1
#endif

int spmv_csr_simd(const csr_matrix_t *matrix, const double *x, double *y)
{
    if (matrix == NULL || x == NULL || y == NULL || matrix->row_ptr == NULL ||
        (matrix->nnz > 0U && (matrix->values == NULL || matrix->col_indices == NULL))) {
        return -1;
    }

    for (size_t row = 0U; row < matrix->rows; ++row) {
        double sum = 0.0;
        const size_t start = matrix->row_ptr[row];
        const size_t end = matrix->row_ptr[row + 1U];
        size_t idx = start;

#if defined(SIMD_SPARSE_CORE_AVX2) && SIZE_MAX == UINT64_MAX
        /*
         * AVX2 path processes 4 nonzeros per iteration:
         *  - values are loaded as a packed vector.
         *  - x elements are fetched via 64-bit gather from sparse column indices.
         *  - products are accumulated and horizontally reduced.
         * Gather is latency-heavy, but still beneficial for rows with sufficient nnz.
         */
        for (; idx + 4U <= end; idx += 4U) {
            __m256d v_vals = _mm256_loadu_pd(&matrix->values[idx]);
            __m256i v_cols = _mm256_loadu_si256((const __m256i *)&matrix->col_indices[idx]);
            __m256d v_x = _mm256_i64gather_pd(x, v_cols, 8);
            __m256d v_prod = _mm256_mul_pd(v_vals, v_x);
            double partial[4];
            _mm256_storeu_pd(partial, v_prod);
            sum += partial[0] + partial[1] + partial[2] + partial[3];
        }
#elif defined(SIMD_SPARSE_CORE_NEON)
        /*
         * NEON lacks native gather for arbitrary indices.
         * We still vectorize arithmetic by packing two gathered x-values manually,
         * then applying vector multiply-add for each pair.
         */
        float64x2_t v_acc = vdupq_n_f64(0.0);
        for (; idx + 2U <= end; idx += 2U) {
            float64x2_t v_vals = vld1q_f64(&matrix->values[idx]);
            float64x2_t v_x = vdupq_n_f64(0.0);
            v_x = vsetq_lane_f64(x[matrix->col_indices[idx]], v_x, 0);
            v_x = vsetq_lane_f64(x[matrix->col_indices[idx + 1U]], v_x, 1);
            v_acc = vaddq_f64(v_acc, vmulq_f64(v_vals, v_x));
        }
        sum += vgetq_lane_f64(v_acc, 0) + vgetq_lane_f64(v_acc, 1);
#elif defined(SIMD_SPARSE_CORE_RVV) && SIZE_MAX == UINT64_MAX
        /*
         * RVV path (RV64):
         *  - Uses vsetvl to adapt vector width dynamically per chunk.
         *  - Loads sparse values and column indices.
         *  - Gathers x[col] via indexed load with byte offsets.
         *  - Accumulates products in a vector register and reduces to scalar.
         */
        if (idx < end) {
            const size_t vl_init = RVV_SETVL_E64M1(end - idx);
            vfloat64m1_t v_sum = RVV_VFMV_V_F_F64M1(0.0, vl_init);

            while (idx < end) {
                const size_t vl = RVV_SETVL_E64M1(end - idx);
                const vfloat64m1_t v_vals = RVV_VLE64_V_F64M1(&matrix->values[idx], vl);
                const vuint64m1_t v_cols =
                    RVV_VLE64_V_U64M1((const uint64_t *)&matrix->col_indices[idx], vl);
                const vuint64m1_t v_byte_offsets = RVV_VSLL_VX_U64M1(v_cols, 3U, vl);
                const vfloat64m1_t v_x = RVV_VLOXEI64_V_F64M1(x, v_byte_offsets, vl);

                v_sum = RVV_VFMACC_VV_F64M1_TU(v_sum, v_vals, v_x, vl);
                idx += vl;
            }

            {
                const vfloat64m1_t v_zero = RVV_VFMV_V_F_F64M1(0.0, 1);
                const vfloat64m1_t v_red = RVV_VFREDUSUM_VS_F64M1_F64M1(v_sum, v_zero, vl_init);
                sum += RVV_VFMV_F_S_F64M1_F64(v_red);
            }
        }
#endif

        for (; idx < end; ++idx) {
            sum += matrix->values[idx] * x[matrix->col_indices[idx]];
        }

        y[row] = sum;
    }

    return 0;
}

int spmv_csc_simd(const csc_matrix_t *matrix, const double *x, double *y)
{
    if (matrix == NULL || x == NULL || y == NULL || matrix->col_ptr == NULL ||
        (matrix->nnz > 0U && (matrix->values == NULL || matrix->row_indices == NULL))) {
        return -1;
    }

    for (size_t row = 0U; row < matrix->rows; ++row) {
        y[row] = 0.0;
    }

    /*
     * CSC SpMV requires scattered updates into y[row].
     * Without a portable SIMD scatter primitive (AVX2 lacks scatter stores),
     * this kernel uses scalar updates while keeping the SIMD API surface uniform.
     */
    for (size_t col = 0U; col < matrix->cols; ++col) {
        const double x_col = x[col];
        for (size_t idx = matrix->col_ptr[col]; idx < matrix->col_ptr[col + 1U]; ++idx) {
            y[matrix->row_indices[idx]] += matrix->values[idx] * x_col;
        }
    }

    return 0;
}
