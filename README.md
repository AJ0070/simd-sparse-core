# simd-sparse-core

`simd-sparse-core` is a lightweight C11 library for sparse linear algebra kernels:

- SpMV (Sparse Matrix-Vector Multiply)
- SpMM (Sparse Matrix-Matrix Multiply)
- CSR and CSC storage formats
- Baseline naive kernels and SIMD-accelerated kernels (AVX2 or ARM NEON)

## Features

- Production-oriented memory lifecycle APIs for CSR/CSC
- Matrix Market (`.mtx`) parser with CSR/CSC conversion
- SIMD intrinsics implementation with scalar fallback paths
- Unit tests comparing naive and SIMD outputs
- Benchmark harness for speedup measurement

## Build

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

## Run Tests

```bash
ctest --test-dir build --output-on-failure
```

## Install

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
cmake --install build --prefix "$HOME/.local"
```

## Consume via `find_package`

After install, consumers can discover the package with:

```bash
cmake -S . -B build -DCMAKE_PREFIX_PATH="$HOME/.local"
```

Then in consumer `CMakeLists.txt`:

```cmake
find_package(simd_sparse_core CONFIG REQUIRED)
target_link_libraries(my_app PRIVATE simd_sparse_core::simd_sparse_core)
```

A complete consumer example is available in [examples/find_package_app](examples/find_package_app).

## Run Benchmark

```bash
./build/simd_sparse_core_benchmark tests/data/smoke.mtx 5000
```

or using the helper script:

```bash
./benchmarks/run_benchmark.sh tests/data/smoke.mtx 5000
```

## Basic Usage Example (SpMV CSR)

```c
#include <stdio.h>

#include "sparse_formats.h"
#include "spmv.h"

int main(void)
{
    csr_matrix_t csr;
    double x[4] = {1.0, 2.0, 3.0, 4.0};
    double y[3] = {0.0, 0.0, 0.0};

    if (csr_matrix_init(&csr, 3, 4, 6) != 0) {
        return 1;
    }

    csr.row_ptr[0] = 0; csr.row_ptr[1] = 2; csr.row_ptr[2] = 4; csr.row_ptr[3] = 6;
    csr.col_indices[0] = 0; csr.col_indices[1] = 2;
    csr.col_indices[2] = 1; csr.col_indices[3] = 3;
    csr.col_indices[4] = 0; csr.col_indices[5] = 2;
    csr.values[0] = 1.0; csr.values[1] = 2.0;
    csr.values[2] = 3.0; csr.values[3] = 4.0;
    csr.values[4] = 5.0; csr.values[5] = 6.0;

    if (spmv_csr_simd(&csr, x, y) != 0) {
        csr_matrix_deinit(&csr);
        return 1;
    }

    printf("y = [%f, %f, %f]\n", y[0], y[1], y[2]);

    csr_matrix_deinit(&csr);
    return 0;
}
```

## API Documentation

See [docs/API.md](docs/API.md).

## SIMD Notes

- AVX2 path is used when compiled with AVX2 support (`__AVX2__`).
- ARM NEON path is used when compiled with NEON support (`__ARM_NEON` / `__ARM_NEON__`).
- RISC-V RVV path is used when compiled with vector extension support (`__riscv_vector`).
- Scalar fallback remains available for portability.
