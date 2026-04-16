cmake_minimum_required(VERSION 3.16)
project(simd_sparse_core_consumer LANGUAGES C)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)

find_package(simd_sparse_core CONFIG REQUIRED)

add_executable(simd_sparse_core_consumer main.c)
target_link_libraries(simd_sparse_core_consumer PRIVATE simd_sparse_core::simd_sparse_core)
