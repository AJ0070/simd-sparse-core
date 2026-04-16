#include <stdio.h>
#include <string.h>

#include "spmm.h"
#include "spmv.h"

static int g_test_failed = 0;

#define CHECK_TRUE(cond, msg)                          \
    do {                                               \
        if (!(cond)) {                                 \
            fprintf(stderr, "CHECK FAILED: %s\n", msg); \
            g_test_failed = 1;                         \
        }                                              \
    } while (0)

static void build_reference_csr(csr_matrix_t *csr)
{
    int status = csr_matrix_init(csr, 3U, 4U, 6U);
    CHECK_TRUE(status == 0, "csr_matrix_init failed");

    csr->row_ptr[0] = 0U;
    csr->row_ptr[1] = 2U;
    csr->row_ptr[2] = 4U;
    csr->row_ptr[3] = 6U;

    csr->col_indices[0] = 0U;
    csr->col_indices[1] = 2U;
    csr->col_indices[2] = 1U;
    csr->col_indices[3] = 3U;
    csr->col_indices[4] = 0U;
    csr->col_indices[5] = 2U;

    csr->values[0] = 1.0;
    csr->values[1] = 2.0;
    csr->values[2] = 3.0;
    csr->values[3] = 4.0;
    csr->values[4] = 5.0;
    csr->values[5] = 6.0;
}

static void build_reference_csc(csc_matrix_t *csc)
{
    int status = csc_matrix_init(csc, 3U, 4U, 6U);
    CHECK_TRUE(status == 0, "csc_matrix_init failed");

    csc->col_ptr[0] = 0U;
    csc->col_ptr[1] = 2U;
    csc->col_ptr[2] = 3U;
    csc->col_ptr[3] = 5U;
    csc->col_ptr[4] = 6U;

    csc->row_indices[0] = 0U;
    csc->row_indices[1] = 2U;
    csc->row_indices[2] = 1U;
    csc->row_indices[3] = 0U;
    csc->row_indices[4] = 2U;
    csc->row_indices[5] = 1U;

    csc->values[0] = 1.0;
    csc->values[1] = 5.0;
    csc->values[2] = 3.0;
    csc->values[3] = 2.0;
    csc->values[4] = 6.0;
    csc->values[5] = 4.0;
}

static void assert_equal_vector(const double *lhs, const double *rhs, size_t n)
{
    for (size_t i = 0U; i < n; ++i) {
        CHECK_TRUE(lhs[i] == rhs[i], "vector mismatch");
    }
}

static void test_spmv(const csr_matrix_t *csr, const csc_matrix_t *csc)
{
    const double x[4] = {1.0, 2.0, 3.0, 4.0};
    const double expected[3] = {7.0, 22.0, 23.0};
    double y_csr_naive[3] = {0.0, 0.0, 0.0};
    double y_csr_simd[3] = {0.0, 0.0, 0.0};
    double y_csc_naive[3] = {0.0, 0.0, 0.0};
    double y_csc_simd[3] = {0.0, 0.0, 0.0};

    CHECK_TRUE(spmv_csr_naive(csr, x, y_csr_naive) == 0, "spmv_csr_naive failed");
    CHECK_TRUE(spmv_csr_simd(csr, x, y_csr_simd) == 0, "spmv_csr_simd failed");
    CHECK_TRUE(spmv_csc_naive(csc, x, y_csc_naive) == 0, "spmv_csc_naive failed");
    CHECK_TRUE(spmv_csc_simd(csc, x, y_csc_simd) == 0, "spmv_csc_simd failed");

    assert_equal_vector(y_csr_naive, expected, 3U);
    assert_equal_vector(y_csr_simd, expected, 3U);
    assert_equal_vector(y_csc_naive, expected, 3U);
    assert_equal_vector(y_csc_simd, expected, 3U);
    assert_equal_vector(y_csr_naive, y_csr_simd, 3U);
    assert_equal_vector(y_csc_naive, y_csc_simd, 3U);
}

static void test_spmm(const csr_matrix_t *csr, const csc_matrix_t *csc)
{
    const size_t b_cols = 3U;
    const double b[12] = {
        1.0, 2.0, 3.0,
        4.0, 5.0, 6.0,
        7.0, 8.0, 9.0,
        10.0, 11.0, 12.0
    };
    const double expected[9] = {
        15.0, 18.0, 21.0,
        52.0, 59.0, 66.0,
        47.0, 58.0, 69.0
    };

    double c_csr_naive[9];
    double c_csr_simd[9];
    double c_csc_naive[9];
    double c_csc_simd[9];

    memset(c_csr_naive, 0, sizeof(c_csr_naive));
    memset(c_csr_simd, 0, sizeof(c_csr_simd));
    memset(c_csc_naive, 0, sizeof(c_csc_naive));
    memset(c_csc_simd, 0, sizeof(c_csc_simd));

    CHECK_TRUE(spmm_csr_naive(csr, b, b_cols, c_csr_naive) == 0, "spmm_csr_naive failed");
    CHECK_TRUE(spmm_csr_simd(csr, b, b_cols, c_csr_simd) == 0, "spmm_csr_simd failed");
    CHECK_TRUE(spmm_csc_naive(csc, b, b_cols, c_csc_naive) == 0, "spmm_csc_naive failed");
    CHECK_TRUE(spmm_csc_simd(csc, b, b_cols, c_csc_simd) == 0, "spmm_csc_simd failed");

    assert_equal_vector(c_csr_naive, expected, 9U);
    assert_equal_vector(c_csr_simd, expected, 9U);
    assert_equal_vector(c_csc_naive, expected, 9U);
    assert_equal_vector(c_csc_simd, expected, 9U);
    assert_equal_vector(c_csr_naive, c_csr_simd, 9U);
    assert_equal_vector(c_csc_naive, c_csc_simd, 9U);
}

int main(void)
{
    csr_matrix_t csr;
    csc_matrix_t csc;

    build_reference_csr(&csr);
    build_reference_csc(&csc);

    test_spmv(&csr, &csc);
    test_spmm(&csr, &csc);

    csr_matrix_deinit(&csr);
    csc_matrix_deinit(&csc);

    if (g_test_failed) {
        fprintf(stderr, "Sparse kernel tests failed.\n");
        return 1;
    }

    printf("All sparse kernel tests passed.\n");
    return 0;
}
