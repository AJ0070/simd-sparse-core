cmake_minimum_required(VERSION 3.16)

project(simd_sparse_core
    VERSION 0.1.0
    DESCRIPTION "Lightweight high-performance sparse linear algebra core in C"
    LANGUAGES C
)

include(CheckCCompilerFlag)
include(CMakePackageConfigHelpers)
include(GNUInstallDirs)
include(CTest)

set(CMAKE_C_STANDARD 11)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_C_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(SIMD_SPARSE_CORE_ENABLE_WARNINGS "Enable strict warnings" ON)
option(SIMD_SPARSE_CORE_ENABLE_NATIVE_ARCH "Enable -march=native when supported" ON)
option(SIMD_SPARSE_CORE_BUILD_BENCHMARKS "Build benchmark executable" ON)

# Discover all current library source files (future commits will populate src/)
file(GLOB SIMD_SPARSE_CORE_SOURCES CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/src/*.c"
)

if(SIMD_SPARSE_CORE_SOURCES)
    add_library(simd_sparse_core STATIC ${SIMD_SPARSE_CORE_SOURCES})
    set(SIMD_SPARSE_CORE_TARGET_SCOPE PRIVATE)
else()
    # Keeps configuration/build functional during early scaffold commits.
    add_library(simd_sparse_core INTERFACE)
    set(SIMD_SPARSE_CORE_TARGET_SCOPE INTERFACE)
endif()

add_library(simd_sparse_core::simd_sparse_core ALIAS simd_sparse_core)

target_include_directories(simd_sparse_core
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)

if(SIMD_SPARSE_CORE_ENABLE_WARNINGS)
    if(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
        target_compile_options(simd_sparse_core ${SIMD_SPARSE_CORE_TARGET_SCOPE}
            -Wall
            -Wextra
            -Wpedantic
            -Wshadow
            -Wconversion
            -Wstrict-prototypes
        )
    elseif(MSVC)
        target_compile_options(simd_sparse_core ${SIMD_SPARSE_CORE_TARGET_SCOPE} /W4)
    endif()
endif()

if(CMAKE_C_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(simd_sparse_core ${SIMD_SPARSE_CORE_TARGET_SCOPE}
        $<$<CONFIG:Release>:-O3>
        $<$<CONFIG:RelWithDebInfo>:-O3>
    )

    if(SIMD_SPARSE_CORE_ENABLE_NATIVE_ARCH)
        check_c_compiler_flag("-march=native" HAS_MARCH_NATIVE)
        if(HAS_MARCH_NATIVE)
            target_compile_options(simd_sparse_core ${SIMD_SPARSE_CORE_TARGET_SCOPE}
                $<$<CONFIG:Release>:-march=native>
                $<$<CONFIG:RelWithDebInfo>:-march=native>
            )
        endif()
    endif()
elseif(MSVC)
    target_compile_options(simd_sparse_core ${SIMD_SPARSE_CORE_TARGET_SCOPE}
        $<$<CONFIG:Release>:/O2>
        $<$<CONFIG:RelWithDebInfo>:/O2>
    )
endif()

# Math library for kernels that use math routines.
if(UNIX)
    target_link_libraries(simd_sparse_core ${SIMD_SPARSE_CORE_TARGET_SCOPE} m)
endif()

install(DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/include/"
    DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
    PATTERN ".gitkeep" EXCLUDE)

install(TARGETS simd_sparse_core
        EXPORT simd_sparse_core_targets
        ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}"
        LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}"
        RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}")

install(EXPORT simd_sparse_core_targets
        FILE simd_sparse_core_targets.cmake
        NAMESPACE simd_sparse_core::
        DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/simd_sparse_core")

configure_package_config_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/cmake/simd_sparse_coreConfig.cmake.in"
    "${CMAKE_CURRENT_BINARY_DIR}/simd_sparse_coreConfig.cmake"
    INSTALL_DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/simd_sparse_core"
)

write_basic_package_version_file(
    "${CMAKE_CURRENT_BINARY_DIR}/simd_sparse_coreConfigVersion.cmake"
    VERSION ${PROJECT_VERSION}
    COMPATIBILITY SameMajorVersion
)

install(FILES
    "${CMAKE_CURRENT_BINARY_DIR}/simd_sparse_coreConfig.cmake"
    "${CMAKE_CURRENT_BINARY_DIR}/simd_sparse_coreConfigVersion.cmake"
    DESTINATION "${CMAKE_INSTALL_LIBDIR}/cmake/simd_sparse_core"
)

if(BUILD_TESTING)
    add_executable(simd_sparse_core_tests
        tests/test_sparse_core.c
    )
    target_link_libraries(simd_sparse_core_tests PRIVATE simd_sparse_core::simd_sparse_core)
    add_test(NAME simd_sparse_core_tests COMMAND simd_sparse_core_tests)
endif()

if(SIMD_SPARSE_CORE_BUILD_BENCHMARKS)
    add_executable(simd_sparse_core_benchmark
        benchmarks/benchmark.c
    )
    target_link_libraries(simd_sparse_core_benchmark PRIVATE simd_sparse_core::simd_sparse_core)
endif()
