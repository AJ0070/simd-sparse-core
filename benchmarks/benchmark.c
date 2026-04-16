#ifndef _POSIX_C_SOURCE
#define _POSIX_C_SOURCE 200809L
#endif

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "matrix_io.h"
#include "spmm.h"
#include "spmv.h"

static volatile double benchmark_sink = 0.0;

static void consume_benchmark_output(const double *buffer, size_t length, size_t iter)
{
    if (buffer != NULL && length > 0U) {
        benchmark_sink += buffer[iter % length];
    }
}

static double monotonic_time_sec(void)
{
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) != 0) {
        return 0.0;
    }
    return (double)ts.tv_sec + ((double)ts.tv_nsec * 1e-9);
}

static void initialize_vector(double *vec, size_t n)
{
    for (size_t i = 0U; i < n; ++i) {
        vec[i] = (double)((i % 13U) + 1U) / 13.0;
    }
}

static void initialize_matrix(double *mat, size_t rows, size_t cols)
{
    for (size_t i = 0U; i < rows; ++i) {
        for (size_t j = 0U; j < cols; ++j) {
            mat[i * cols + j] = (double)(((i + 3U * j) % 17U) + 1U) / 17.0;
        }
    }
}

static int run_spmv_benchmark_csr(const csr_matrix_t *csr, const double *x, double *y,
                                  size_t iterations, double *naive_avg, double *simd_avg)
{
    double t0;
    double t1;

    if (spmv_csr_naive(csr, x, y) != 0 || spmv_csr_simd(csr, x, y) != 0) {
        return -1;
    }

    t0 = monotonic_time_sec();
    for (size_t i = 0U; i < iterations; ++i) {
        if (spmv_csr_naive(csr, x, y) != 0) {
            return -1;
        }
        consume_benchmark_output(y, csr->rows, i);
    }
    t1 = monotonic_time_sec();
    *naive_avg = (t1 - t0) / (double)iterations;

    t0 = monotonic_time_sec();
    for (size_t i = 0U; i < iterations; ++i) {
        if (spmv_csr_simd(csr, x, y) != 0) {
            return -1;
        }
        consume_benchmark_output(y, csr->rows, i);
    }
    t1 = monotonic_time_sec();
    *simd_avg = (t1 - t0) / (double)iterations;

    return 0;
}

static int run_spmv_benchmark_csc(const csc_matrix_t *csc, const double *x, double *y,
                                  size_t iterations, double *naive_avg, double *simd_avg)
{
    double t0;
    double t1;

    if (spmv_csc_naive(csc, x, y) != 0 || spmv_csc_simd(csc, x, y) != 0) {
        return -1;
    }

    t0 = monotonic_time_sec();
    for (size_t i = 0U; i < iterations; ++i) {
        if (spmv_csc_naive(csc, x, y) != 0) {
            return -1;
        }
        consume_benchmark_output(y, csc->rows, i);
    }
    t1 = monotonic_time_sec();
    *naive_avg = (t1 - t0) / (double)iterations;

    t0 = monotonic_time_sec();
    for (size_t i = 0U; i < iterations; ++i) {
        if (spmv_csc_simd(csc, x, y) != 0) {
            return -1;
        }
        consume_benchmark_output(y, csc->rows, i);
    }
    t1 = monotonic_time_sec();
    *simd_avg = (t1 - t0) / (double)iterations;

    return 0;
}

static int run_spmm_benchmark_csr(const csr_matrix_t *csr, const double *b, size_t b_cols, double *c,
                                  size_t iterations, double *naive_avg, double *simd_avg)
{
    double t0;
    double t1;

    if (spmm_csr_naive(csr, b, b_cols, c) != 0 || spmm_csr_simd(csr, b, b_cols, c) != 0) {
        return -1;
    }

    t0 = monotonic_time_sec();
    for (size_t i = 0U; i < iterations; ++i) {
        if (spmm_csr_naive(csr, b, b_cols, c) != 0) {
            return -1;
        }
        consume_benchmark_output(c, csr->rows * b_cols, i);
    }
    t1 = monotonic_time_sec();
    *naive_avg = (t1 - t0) / (double)iterations;

    t0 = monotonic_time_sec();
    for (size_t i = 0U; i < iterations; ++i) {
        if (spmm_csr_simd(csr, b, b_cols, c) != 0) {
            return -1;
        }
        consume_benchmark_output(c, csr->rows * b_cols, i);
    }
    t1 = monotonic_time_sec();
    *simd_avg = (t1 - t0) / (double)iterations;

    return 0;
}

static int run_spmm_benchmark_csc(const csc_matrix_t *csc, const double *b, size_t b_cols, double *c,
                                  size_t iterations, double *naive_avg, double *simd_avg)
{
    double t0;
    double t1;

    if (spmm_csc_naive(csc, b, b_cols, c) != 0 || spmm_csc_simd(csc, b, b_cols, c) != 0) {
        return -1;
    }

    t0 = monotonic_time_sec();
    for (size_t i = 0U; i < iterations; ++i) {
        if (spmm_csc_naive(csc, b, b_cols, c) != 0) {
            return -1;
        }
        consume_benchmark_output(c, csc->rows * b_cols, i);
    }
    t1 = monotonic_time_sec();
    *naive_avg = (t1 - t0) / (double)iterations;

    t0 = monotonic_time_sec();
    for (size_t i = 0U; i < iterations; ++i) {
        if (spmm_csc_simd(csc, b, b_cols, c) != 0) {
            return -1;
        }
        consume_benchmark_output(c, csc->rows * b_cols, i);
    }
    t1 = monotonic_time_sec();
    *simd_avg = (t1 - t0) / (double)iterations;

    return 0;
}

int main(int argc, char **argv)
{
    const char *matrix_path;
    size_t iterations = 5000U;
    const size_t b_cols = 32U;

    csr_matrix_t csr;
    csc_matrix_t csc;

    double *x;
    double *y;
    double *b;
    double *c;

    double naive_time;
    double simd_time;

    if (argc < 2) {
        fprintf(stderr, "Usage: %s <matrix.mtx> [iterations]\n", argv[0]);
        return 1;
    }

    matrix_path = argv[1];
    if (argc >= 3) {
        char *end = NULL;
        unsigned long long parsed = strtoull(argv[2], &end, 10);
        if (end == argv[2] || *end != '\0' || parsed == 0ULL) {
            fprintf(stderr, "Invalid iterations value: %s\n", argv[2]);
            return 1;
        }
        iterations = (size_t)parsed;
    }

    if (load_matrix_market_as_csr(matrix_path, &csr) != 0) {
        fprintf(stderr, "Failed to load CSR matrix from %s\n", matrix_path);
        return 1;
    }

    if (load_matrix_market_as_csc(matrix_path, &csc) != 0) {
        fprintf(stderr, "Failed to load CSC matrix from %s\n", matrix_path);
        csr_matrix_deinit(&csr);
        return 1;
    }

    x = (double *)malloc(csr.cols * sizeof(*x));
    y = (double *)malloc(csr.rows * sizeof(*y));
    b = (double *)malloc(csr.cols * b_cols * sizeof(*b));
    c = (double *)malloc(csr.rows * b_cols * sizeof(*c));

    if (x == NULL || y == NULL || b == NULL || c == NULL) {
        fprintf(stderr, "Failed to allocate benchmark buffers\n");
        free(x);
        free(y);
        free(b);
        free(c);
        csr_matrix_deinit(&csr);
        csc_matrix_deinit(&csc);
        return 1;
    }

    initialize_vector(x, csr.cols);
    initialize_matrix(b, csr.cols, b_cols);
    memset(y, 0, csr.rows * sizeof(*y));
    memset(c, 0, csr.rows * b_cols * sizeof(*c));

    if (run_spmv_benchmark_csr(&csr, x, y, iterations, &naive_time, &simd_time) != 0) {
        fprintf(stderr, "CSR SpMV benchmark failed\n");
        free(x);
        free(y);
        free(b);
        free(c);
        csr_matrix_deinit(&csr);
        csc_matrix_deinit(&csc);
        return 1;
    }
    printf("CSR SpMV  naive: %.9f s  simd: %.9f s  speedup: %.3fx\n", naive_time, simd_time,
           (simd_time > 0.0) ? (naive_time / simd_time) : 0.0);

    if (run_spmv_benchmark_csc(&csc, x, y, iterations, &naive_time, &simd_time) != 0) {
        fprintf(stderr, "CSC SpMV benchmark failed\n");
        free(x);
        free(y);
        free(b);
        free(c);
        csr_matrix_deinit(&csr);
        csc_matrix_deinit(&csc);
        return 1;
    }
    printf("CSC SpMV  naive: %.9f s  simd: %.9f s  speedup: %.3fx\n", naive_time, simd_time,
           (simd_time > 0.0) ? (naive_time / simd_time) : 0.0);

    if (run_spmm_benchmark_csr(&csr, b, b_cols, c, iterations, &naive_time, &simd_time) != 0) {
        fprintf(stderr, "CSR SpMM benchmark failed\n");
        free(x);
        free(y);
        free(b);
        free(c);
        csr_matrix_deinit(&csr);
        csc_matrix_deinit(&csc);
        return 1;
    }
    printf("CSR SpMM  naive: %.9f s  simd: %.9f s  speedup: %.3fx\n", naive_time, simd_time,
           (simd_time > 0.0) ? (naive_time / simd_time) : 0.0);

    if (run_spmm_benchmark_csc(&csc, b, b_cols, c, iterations, &naive_time, &simd_time) != 0) {
        fprintf(stderr, "CSC SpMM benchmark failed\n");
        free(x);
        free(y);
        free(b);
        free(c);
        csr_matrix_deinit(&csr);
        csc_matrix_deinit(&csc);
        return 1;
    }
    printf("CSC SpMM  naive: %.9f s  simd: %.9f s  speedup: %.3fx\n", naive_time, simd_time,
           (simd_time > 0.0) ? (naive_time / simd_time) : 0.0);

    printf("Benchmark sink (ignore): %.5f\n", benchmark_sink);

    free(x);
    free(y);
    free(b);
    free(c);
    csr_matrix_deinit(&csr);
    csc_matrix_deinit(&csc);
    return 0;
}
