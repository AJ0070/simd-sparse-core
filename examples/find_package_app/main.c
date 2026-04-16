#include <stdio.h>

#include "sparse_formats.h"
#include "spmv.h"

int main(void)
{
    csr_matrix_t a;
    double x[2] = {1.0, 2.0};
    double y[2] = {0.0, 0.0};

    if (csr_matrix_init(&a, 2U, 2U, 2U) != 0) {
        fprintf(stderr, "failed to initialize matrix\n");
        return 1;
    }

    a.row_ptr[0] = 0U;
    a.row_ptr[1] = 1U;
    a.row_ptr[2] = 2U;

    a.col_indices[0] = 0U;
    a.col_indices[1] = 1U;

    a.values[0] = 3.0;
    a.values[1] = 4.0;

    if (spmv_csr_naive(&a, x, y) != 0) {
        fprintf(stderr, "spmv failed\n");
        csr_matrix_deinit(&a);
        return 1;
    }

    printf("result=[%.2f, %.2f]\n", y[0], y[1]);

    csr_matrix_deinit(&a);
    return 0;
}
