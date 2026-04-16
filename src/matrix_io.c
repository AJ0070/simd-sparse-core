#include "matrix_io.h"

#include <ctype.h>
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    size_t row;
    size_t col;
    double value;
} triplet_t;

static int safe_size_mul(size_t lhs, size_t rhs, size_t *result)
{
    if (result == NULL) {
        return 0;
    }
    if (lhs != 0U && rhs > (SIZE_MAX / lhs)) {
        return 0;
    }
    *result = lhs * rhs;
    return 1;
}

static int is_blank_line(const char *line)
{
    if (line == NULL) {
        return 1;
    }
    while (*line != '\0') {
        if (!isspace((unsigned char)*line)) {
            return 0;
        }
        ++line;
    }
    return 1;
}

static int read_next_data_line(FILE *stream, char *buffer, size_t buffer_size)
{
    if (stream == NULL || buffer == NULL || buffer_size == 0U) {
        return 0;
    }

    while (fgets(buffer, (int)buffer_size, stream) != NULL) {
        if (buffer[0] == '%') {
            continue;
        }
        if (is_blank_line(buffer)) {
            continue;
        }
        return 1;
    }

    return 0;
}

static int parse_matrix_market_header(FILE *stream, size_t *rows, size_t *cols, size_t *nnz,
                                      int *is_pattern, int *is_symmetric)
{
    char line[1024];
    char object[32];
    char format[32];
    char field[32];
    char symmetry[32];

    if (stream == NULL || rows == NULL || cols == NULL || nnz == NULL || is_pattern == NULL ||
        is_symmetric == NULL) {
        return -1;
    }

    if (fgets(line, (int)sizeof(line), stream) == NULL) {
        return -1;
    }

    if (sscanf(line, "%%%%MatrixMarket %31s %31s %31s %31s", object, format, field, symmetry) != 4) {
        return -1;
    }

    if (strcmp(object, "matrix") != 0 || strcmp(format, "coordinate") != 0) {
        return -1;
    }

    if (strcmp(field, "real") == 0 || strcmp(field, "integer") == 0) {
        *is_pattern = 0;
    } else if (strcmp(field, "pattern") == 0) {
        *is_pattern = 1;
    } else {
        return -1;
    }

    if (strcmp(symmetry, "general") == 0) {
        *is_symmetric = 0;
    } else if (strcmp(symmetry, "symmetric") == 0) {
        *is_symmetric = 1;
    } else {
        return -1;
    }

    if (!read_next_data_line(stream, line, sizeof(line))) {
        return -1;
    }

    if (sscanf(line, "%zu %zu %zu", rows, cols, nnz) != 3) {
        return -1;
    }

    return 0;
}

static int build_csr_from_triplets(csr_matrix_t *matrix, const triplet_t *entries, size_t entry_count,
                                   size_t rows, size_t cols)
{
    size_t idx;
    size_t row;
    size_t *write_offsets = NULL;

    if (matrix == NULL || (entry_count > 0U && entries == NULL)) {
        return -1;
    }

    if (csr_matrix_init(matrix, rows, cols, entry_count) != 0) {
        return -1;
    }

    for (idx = 0U; idx < entry_count; ++idx) {
        if (entries[idx].row >= rows || entries[idx].col >= cols) {
            csr_matrix_deinit(matrix);
            return -1;
        }
        matrix->row_ptr[entries[idx].row + 1U] += 1U;
    }

    for (row = 0U; row < rows; ++row) {
        matrix->row_ptr[row + 1U] += matrix->row_ptr[row];
    }

    write_offsets = (size_t *)malloc(rows * sizeof(*write_offsets));
    if (rows > 0U && write_offsets == NULL) {
        csr_matrix_deinit(matrix);
        return -1;
    }

    for (row = 0U; row < rows; ++row) {
        write_offsets[row] = matrix->row_ptr[row];
    }

    for (idx = 0U; idx < entry_count; ++idx) {
        const size_t write_index = write_offsets[entries[idx].row]++;
        matrix->col_indices[write_index] = entries[idx].col;
        matrix->values[write_index] = entries[idx].value;
    }

    free(write_offsets);
    return 0;
}

static int build_csc_from_triplets(csc_matrix_t *matrix, const triplet_t *entries, size_t entry_count,
                                   size_t rows, size_t cols)
{
    size_t idx;
    size_t col;
    size_t *write_offsets = NULL;

    if (matrix == NULL || (entry_count > 0U && entries == NULL)) {
        return -1;
    }

    if (csc_matrix_init(matrix, rows, cols, entry_count) != 0) {
        return -1;
    }

    for (idx = 0U; idx < entry_count; ++idx) {
        if (entries[idx].row >= rows || entries[idx].col >= cols) {
            csc_matrix_deinit(matrix);
            return -1;
        }
        matrix->col_ptr[entries[idx].col + 1U] += 1U;
    }

    for (col = 0U; col < cols; ++col) {
        matrix->col_ptr[col + 1U] += matrix->col_ptr[col];
    }

    write_offsets = (size_t *)malloc(cols * sizeof(*write_offsets));
    if (cols > 0U && write_offsets == NULL) {
        csc_matrix_deinit(matrix);
        return -1;
    }

    for (col = 0U; col < cols; ++col) {
        write_offsets[col] = matrix->col_ptr[col];
    }

    for (idx = 0U; idx < entry_count; ++idx) {
        const size_t write_index = write_offsets[entries[idx].col]++;
        matrix->row_indices[write_index] = entries[idx].row;
        matrix->values[write_index] = entries[idx].value;
    }

    free(write_offsets);
    return 0;
}

static int parse_triplets_from_mtx(const char *file_path, triplet_t **entries_out, size_t *entry_count_out,
                                   size_t *rows_out, size_t *cols_out)
{
    FILE *stream = NULL;
    char line[1024];
    triplet_t *entries = NULL;
    size_t rows = 0U;
    size_t cols = 0U;
    size_t nnz = 0U;
    size_t capacity = 0U;
    size_t used = 0U;
    size_t i;
    int is_pattern = 0;
    int is_symmetric = 0;

    if (file_path == NULL || entries_out == NULL || entry_count_out == NULL || rows_out == NULL ||
        cols_out == NULL) {
        return -1;
    }

    stream = fopen(file_path, "r");
    if (stream == NULL) {
        return -1;
    }

    if (parse_matrix_market_header(stream, &rows, &cols, &nnz, &is_pattern, &is_symmetric) != 0) {
        fclose(stream);
        return -1;
    }

    if (is_symmetric) {
        if (!safe_size_mul(nnz, 2U, &capacity)) {
            fclose(stream);
            return -1;
        }
    } else {
        capacity = nnz;
    }

    if (capacity > 0U) {
        entries = (triplet_t *)malloc(capacity * sizeof(*entries));
        if (entries == NULL) {
            fclose(stream);
            return -1;
        }
    }

    for (i = 0U; i < nnz; ++i) {
        size_t row_1b = 0U;
        size_t col_1b = 0U;
        double value = 1.0;

        if (!read_next_data_line(stream, line, sizeof(line))) {
            free(entries);
            fclose(stream);
            return -1;
        }

        if (is_pattern) {
            if (sscanf(line, "%zu %zu", &row_1b, &col_1b) != 2) {
                free(entries);
                fclose(stream);
                return -1;
            }
        } else {
            if (sscanf(line, "%zu %zu %lf", &row_1b, &col_1b, &value) != 3) {
                free(entries);
                fclose(stream);
                return -1;
            }
        }

        if (row_1b == 0U || col_1b == 0U || row_1b > rows || col_1b > cols) {
            free(entries);
            fclose(stream);
            return -1;
        }

        entries[used].row = row_1b - 1U;
        entries[used].col = col_1b - 1U;
        entries[used].value = value;
        used += 1U;

        if (is_symmetric && row_1b != col_1b) {
            if (used >= capacity) {
                free(entries);
                fclose(stream);
                return -1;
            }
            entries[used].row = col_1b - 1U;
            entries[used].col = row_1b - 1U;
            entries[used].value = value;
            used += 1U;
        }
    }

    fclose(stream);

    *entries_out = entries;
    *entry_count_out = used;
    *rows_out = rows;
    *cols_out = cols;
    return 0;
}

int load_matrix_market_as_csr(const char *file_path, csr_matrix_t *out_matrix)
{
    triplet_t *entries = NULL;
    size_t entry_count = 0U;
    size_t rows = 0U;
    size_t cols = 0U;
    int status;

    if (out_matrix == NULL) {
        return -1;
    }

    status = parse_triplets_from_mtx(file_path, &entries, &entry_count, &rows, &cols);
    if (status != 0) {
        return -1;
    }

    status = build_csr_from_triplets(out_matrix, entries, entry_count, rows, cols);
    free(entries);
    return status;
}

int load_matrix_market_as_csc(const char *file_path, csc_matrix_t *out_matrix)
{
    triplet_t *entries = NULL;
    size_t entry_count = 0U;
    size_t rows = 0U;
    size_t cols = 0U;
    int status;

    if (out_matrix == NULL) {
        return -1;
    }

    status = parse_triplets_from_mtx(file_path, &entries, &entry_count, &rows, &cols);
    if (status != 0) {
        return -1;
    }

    status = build_csc_from_triplets(out_matrix, entries, entry_count, rows, cols);
    free(entries);
    return status;
}

void csr_matrix_print_dense(const csr_matrix_t *matrix, size_t max_rows, size_t max_cols)
{
    size_t rows_to_print;
    size_t cols_to_print;
    size_t dense_count;
    double *dense = NULL;
    size_t row;

    if (matrix == NULL) {
        return;
    }

    rows_to_print = (matrix->rows < max_rows) ? matrix->rows : max_rows;
    cols_to_print = (matrix->cols < max_cols) ? matrix->cols : max_cols;

    if (!safe_size_mul(rows_to_print, cols_to_print, &dense_count)) {
        return;
    }

    if (dense_count > 0U) {
        dense = (double *)calloc(dense_count, sizeof(*dense));
        if (dense == NULL) {
            return;
        }
    }

    for (row = 0U; row < rows_to_print; ++row) {
        size_t idx;
        for (idx = matrix->row_ptr[row]; idx < matrix->row_ptr[row + 1U]; ++idx) {
            const size_t col = matrix->col_indices[idx];
            if (col < cols_to_print) {
                dense[row * cols_to_print + col] += matrix->values[idx];
            }
        }
    }

    printf("CSR dense preview (%zux%zu of %zux%zu):\n", rows_to_print, cols_to_print, matrix->rows,
           matrix->cols);
    for (row = 0U; row < rows_to_print; ++row) {
        size_t col;
        for (col = 0U; col < cols_to_print; ++col) {
            printf("%10.4f ", dense[row * cols_to_print + col]);
        }
        if (cols_to_print < matrix->cols) {
            printf("...");
        }
        printf("\n");
    }
    if (rows_to_print < matrix->rows) {
        printf("...\n");
    }

    free(dense);
}

void csc_matrix_print_dense(const csc_matrix_t *matrix, size_t max_rows, size_t max_cols)
{
    size_t rows_to_print;
    size_t cols_to_print;
    size_t dense_count;
    double *dense = NULL;
    size_t col;

    if (matrix == NULL) {
        return;
    }

    rows_to_print = (matrix->rows < max_rows) ? matrix->rows : max_rows;
    cols_to_print = (matrix->cols < max_cols) ? matrix->cols : max_cols;

    if (!safe_size_mul(rows_to_print, cols_to_print, &dense_count)) {
        return;
    }

    if (dense_count > 0U) {
        dense = (double *)calloc(dense_count, sizeof(*dense));
        if (dense == NULL) {
            return;
        }
    }

    for (col = 0U; col < cols_to_print; ++col) {
        size_t idx;
        for (idx = matrix->col_ptr[col]; idx < matrix->col_ptr[col + 1U]; ++idx) {
            const size_t row = matrix->row_indices[idx];
            if (row < rows_to_print) {
                dense[row * cols_to_print + col] += matrix->values[idx];
            }
        }
    }

    printf("CSC dense preview (%zux%zu of %zux%zu):\n", rows_to_print, cols_to_print, matrix->rows,
           matrix->cols);
    for (size_t row = 0U; row < rows_to_print; ++row) {
        for (col = 0U; col < cols_to_print; ++col) {
            printf("%10.4f ", dense[row * cols_to_print + col]);
        }
        if (cols_to_print < matrix->cols) {
            printf("...");
        }
        printf("\n");
    }
    if (rows_to_print < matrix->rows) {
        printf("...\n");
    }

    free(dense);
}
