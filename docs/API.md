# API Reference

## Package Consumption

After installing `simd-sparse-core`, a consumer project can use:

```cmake
find_package(simd_sparse_core CONFIG REQUIRED)
target_link_libraries(my_app PRIVATE simd_sparse_core::simd_sparse_core)
```

Installed package files are placed under:

- `lib/cmake/simd_sparse_core/simd_sparse_coreConfig.cmake`
- `lib/cmake/simd_sparse_core/simd_sparse_coreConfigVersion.cmake`
- `lib/cmake/simd_sparse_core/simd_sparse_core_targets.cmake`

## Data Structures

### `csr_matrix_t`
Compressed Sparse Row format:

- `rows`, `cols`, `nnz`
- `values[nnz]`
- `col_indices[nnz]`
- `row_ptr[rows + 1]`

### `csc_matrix_t`
Compressed Sparse Column format:

- `rows`, `cols`, `nnz`
- `values[nnz]`
- `row_indices[nnz]`
- `col_ptr[cols + 1]`

## Memory Lifecycle (`include/sparse_formats.h`)

### Initialization / Deinitialization

- `int csr_matrix_init(csr_matrix_t *matrix, size_t rows, size_t cols, size_t nnz)`
- `int csc_matrix_init(csc_matrix_t *matrix, size_t rows, size_t cols, size_t nnz)`
- `void csr_matrix_deinit(csr_matrix_t *matrix)`
- `void csc_matrix_deinit(csc_matrix_t *matrix)`

Use these when objects are stack-allocated or embedded in other structs.

### Heap Construction / Destruction

- `csr_matrix_t *csr_matrix_create(size_t rows, size_t cols, size_t nnz)`
- `csc_matrix_t *csc_matrix_create(size_t rows, size_t cols, size_t nnz)`
- `void csr_matrix_free(csr_matrix_t *matrix)`
- `void csc_matrix_free(csc_matrix_t *matrix)`

Use these when the matrix object itself is dynamically allocated.

## Matrix I/O and Debug (`include/matrix_io.h`)

- `int load_matrix_market_as_csr(const char *file_path, csr_matrix_t *out_matrix)`
- `int load_matrix_market_as_csc(const char *file_path, csc_matrix_t *out_matrix)`
- `void csr_matrix_print_dense(const csr_matrix_t *matrix, size_t max_rows, size_t max_cols)`
- `void csc_matrix_print_dense(const csc_matrix_t *matrix, size_t max_rows, size_t max_cols)`

`load_matrix_market_*` supports Matrix Market coordinate format with:

- field: `real`, `integer`, or `pattern`
- symmetry: `general` or `symmetric`

## SpMV Kernels (`include/spmv.h`)

- `int spmv_csr_naive(const csr_matrix_t *matrix, const double *x, double *y)`
- `int spmv_csc_naive(const csc_matrix_t *matrix, const double *x, double *y)`
- `int spmv_csr_simd(const csr_matrix_t *matrix, const double *x, double *y)`
- `int spmv_csc_simd(const csc_matrix_t *matrix, const double *x, double *y)`

Inputs:

- `x` has length `matrix->cols`
- `y` has length `matrix->rows`

Returns `0` on success, non-zero on invalid inputs.

## SpMM Kernels (`include/spmm.h`)

- `int spmm_csr_naive(const csr_matrix_t *matrix, const double *b, size_t b_cols, double *c)`
- `int spmm_csc_naive(const csc_matrix_t *matrix, const double *b, size_t b_cols, double *c)`
- `int spmm_csr_simd(const csr_matrix_t *matrix, const double *b, size_t b_cols, double *c)`
- `int spmm_csc_simd(const csc_matrix_t *matrix, const double *b, size_t b_cols, double *c)`

Dense matrix layout assumptions:

- `b` is row-major with shape `[matrix->cols x b_cols]`
- `c` is row-major with shape `[matrix->rows x b_cols]`

Returns `0` on success, non-zero on invalid inputs.
