# Copyright 2023 Intel Corporation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

include(FetchContent)

# Do wide printing for the console logger for Catch2
# Reference: https://github.com/catchorg/Catch2/issues/1348
set(CATCH_CONFIG_CONSOLE_WIDTH "100" CACHE STRING "" FORCE)
set(CATCH_BUILD_TESTING OFF CACHE BOOL "" FORCE)
set(CATCH_CONFIG_ENABLE_BENCHMARKING OFF CACHE BOOL "" FORCE)
set(CATCH_CONFIG_FAST_COMPILE OFF CACHE BOOL "" FORCE)

# If we don't configure the prefix version of the Catch2 macros, then we get compiler
# errors about repeated definitions of the macro `INFO`
set(CATCH_CONFIG_PREFIX_ALL ON CACHE BOOL "" FORCE)

# Download the Catch2 unit testing suite.
# Reference: https://github.com/catchorg/Catch2/blob/devel/docs/cmake-integration.md
#
# Catch2 compiles using the compiler default (something like C++14).
# Unfortunately - this means we miss out on `std::string_view` for stringification.
# Since Catch2 does not provide a mechanism for building with a specific C++ version,
# we need to use this hack.
set(PRESET_CMAKE_CXX_STANDARD ${CMAKE_CXX_STANDARD})
set(CMAKE_CXX_STANDARD ${SVS_CXX_STANDARD})
FetchContent_Declare(
    Catch2
    GIT_REPOSITORY https://github.com/catchorg/Catch2.git
    GIT_TAG v3.11.0
)

FetchContent_MakeAvailable(Catch2)
set(CMAKE_CXX_STANDARD ${PRESET_CMAKE_CXX_STANDARD})

# Add top level test executable and link with the unit test library.
set(TEST_DIR ${CMAKE_CURRENT_LIST_DIR})
set(TEST_SOURCES
    # Testing Utilities
    ${TEST_DIR}/utils/utils.cpp
    ${TEST_DIR}/utils/benchmarks.cpp
    ${TEST_DIR}/utils/generators.cpp
    ${TEST_DIR}/utils/inverted_reference.cpp
    ${TEST_DIR}/utils/require_error.cpp
    ${TEST_DIR}/utils/schemas.cpp
    ${TEST_DIR}/utils/test_dataset.cpp
    ${TEST_DIR}/utils/vamana_reference.cpp
    # Lib
    ${TEST_DIR}/svs/lib/algorithms.cpp
    ${TEST_DIR}/svs/lib/array.cpp
    ${TEST_DIR}/svs/lib/datatype.cpp
    ${TEST_DIR}/svs/lib/dispatcher.cpp
    ${TEST_DIR}/svs/lib/exception.cpp
    ${TEST_DIR}/svs/lib/expected.cpp
    ${TEST_DIR}/svs/lib/invoke.cpp
    ${TEST_DIR}/svs/lib/file.cpp
    ${TEST_DIR}/svs/lib/file_iterator.cpp
    ${TEST_DIR}/svs/lib/bfloat16.cpp
    ${TEST_DIR}/svs/lib/float16.cpp
    ${TEST_DIR}/svs/lib/memory.cpp
    ${TEST_DIR}/svs/lib/meta.cpp
    ${TEST_DIR}/svs/lib/misc.cpp
    ${TEST_DIR}/svs/lib/narrow.cpp
    ${TEST_DIR}/svs/lib/neighbor.cpp
    # ${TEST_DIR}/svs/lib/numa.cpp -- requires SVS_EXPERIMENTAL_ENABLE_NUMA
    ${TEST_DIR}/svs/lib/prefetch.cpp
    ${TEST_DIR}/svs/lib/preprocessor.cpp
    ${TEST_DIR}/svs/lib/readwrite.cpp
    ${TEST_DIR}/svs/lib/saveload.cpp
    ${TEST_DIR}/svs/lib/saveload/load.cpp
    ${TEST_DIR}/svs/lib/scopeguard.cpp
    ${TEST_DIR}/svs/lib/spinlock.cpp
    ${TEST_DIR}/svs/lib/static.cpp
    ${TEST_DIR}/svs/lib/timing.cpp
    ${TEST_DIR}/svs/lib/tuples.cpp
    ${TEST_DIR}/svs/lib/threads/types.cpp
    ${TEST_DIR}/svs/lib/threads/thunks.cpp
    ${TEST_DIR}/svs/lib/threads/thread.cpp
    ${TEST_DIR}/svs/lib/threads/threadlocal.cpp
    ${TEST_DIR}/svs/lib/threads/threadpool.cpp
    ${TEST_DIR}/svs/lib/type_traits.cpp
    ${TEST_DIR}/svs/lib/version.cpp
    ${TEST_DIR}/svs/lib/uuid.cpp
    ${TEST_DIR}/svs/lib/concurrency/readwrite_protected.cpp
    ${TEST_DIR}/svs/lib/segmented_vector.cpp
    ${TEST_DIR}/svs/lib/avx_detection.cpp
    # Third Party
    ${TEST_DIR}/svs/third-party/fmt.cpp
    ${TEST_DIR}/svs/third-party/toml.cpp
    # Benchmark
    ${TEST_DIR}/benchmark/benchmark.cpp
    # Concepts
    ${TEST_DIR}/svs/concepts/distance.cpp
    # Core
    ${TEST_DIR}/svs/core/allocator.cpp
    ${TEST_DIR}/svs/core/compact.cpp
    ${TEST_DIR}/svs/core/data.cpp
    ${TEST_DIR}/svs/core/data/block.cpp
    ${TEST_DIR}/svs/core/data/simple.cpp
    ${TEST_DIR}/svs/core/data/serialization.cpp
    ${TEST_DIR}/svs/core/data/view.cpp
    ${TEST_DIR}/svs/core/data/vector_set_view.cpp
    ${TEST_DIR}/svs/core/data/vector_set.cpp
    ${TEST_DIR}/svs/core/data/int8_scaled_vector_set.cpp
    ${TEST_DIR}/svs/core/distance.cpp
    ${TEST_DIR}/svs/core/distances/simd_utils.cpp
    ${TEST_DIR}/svs/core/distances/distance_euclidean.cpp
    ${TEST_DIR}/svs/core/distances/inner_product.cpp
    ${TEST_DIR}/svs/core/distances/inner_product_matrix.cpp
    ${TEST_DIR}/svs/core/distances/inner_product_matrix_int8.cpp
    ${TEST_DIR}/svs/core/distances/cosine.cpp
    ${TEST_DIR}/svs/core/distances/gem.cpp
    ${TEST_DIR}/svs/core/distances/gem_router.cpp
    ${TEST_DIR}/svs/core/distances/maxsim.cpp
    ${TEST_DIR}/svs/core/distances/maxsim_int8.cpp
    ${TEST_DIR}/svs/core/filter.cpp
    ${TEST_DIR}/svs/core/graph.cpp
    ${TEST_DIR}/svs/core/io/vecs.cpp
    ${TEST_DIR}/svs/core/io/binary.cpp
    ${TEST_DIR}/svs/core/io/native.cpp
    ${TEST_DIR}/svs/core/io/memstream.cpp
    ${TEST_DIR}/svs/core/io.cpp
    ${TEST_DIR}/svs/core/loading.cpp
    ${TEST_DIR}/svs/core/logging.cpp
    ${TEST_DIR}/svs/core/kmeans.cpp
    ${TEST_DIR}/svs/core/medioid.cpp
    ${TEST_DIR}/svs/core/query_result.cpp
    ${TEST_DIR}/svs/core/recall.cpp
    ${TEST_DIR}/svs/core/translation.cpp
    # Index Specific Functionality
    ${TEST_DIR}/svs/index/index.cpp
    ${TEST_DIR}/svs/index/flat/inserters.cpp
    ${TEST_DIR}/svs/index/flat/flat.cpp
    ${TEST_DIR}/svs/index/flat/dynamic_flat.cpp
    ${TEST_DIR}/svs/index/vamana/build_parameters.cpp
    ${TEST_DIR}/svs/index/vamana/build_stats.cpp
    ${TEST_DIR}/svs/index/vamana/connectivity.cpp
    ${TEST_DIR}/svs/index/vamana/consolidate.cpp
    ${TEST_DIR}/svs/index/vamana/filter.cpp
    ${TEST_DIR}/svs/index/vamana/gem_build.cpp
    ${TEST_DIR}/svs/index/vamana/gem_routing.cpp
    ${TEST_DIR}/svs/index/vamana/gem_vector_set.cpp
    ${TEST_DIR}/svs/index/vamana/index.cpp
    ${TEST_DIR}/svs/index/vamana/maxsim_rerank.cpp
    ${TEST_DIR}/svs/index/vamana/prune.cpp
    ${TEST_DIR}/svs/index/vamana/search_buffer.cpp
    ${TEST_DIR}/svs/index/vamana/search_parameters.cpp
    ${TEST_DIR}/svs/index/vamana/vamana_build.cpp
    #${TEST_DIR}/svs/index/vamana/iterator_schedule.cpp
    ${TEST_DIR}/svs/index/vamana/iterator_example.cpp
    ${TEST_DIR}/svs/index/vamana/iterator.cpp
    ${TEST_DIR}/svs/index/vamana/multi.cpp
    # Inverted
    ${TEST_DIR}/svs/index/inverted/clustering.cpp
    ${TEST_DIR}/svs/index/inverted/memory_based.cpp

    # Global scalar quantization
    ${TEST_DIR}/svs/quantization/scalar/scalar.cpp

    ${TEST_DIR}/svs/index/vamana/dynamic_index.cpp

    # Concurrent (lock-free search / concurrent mutation) Vamana index.
    ${TEST_DIR}/svs/concurrent/translation.cpp
    ${TEST_DIR}/svs/concurrent/graph.cpp
    ${TEST_DIR}/svs/concurrent/prune.cpp
    ${TEST_DIR}/svs/concurrent/consolidate.cpp
    ${TEST_DIR}/svs/concurrent/iterator.cpp
    ${TEST_DIR}/svs/concurrent/multi.cpp
    ${TEST_DIR}/svs/concurrent/concurrency.cpp
    ${TEST_DIR}/svs/concurrent/dynamic_index.cpp
    # Guards against defects only visible from outside the tree: the include order a
    # downstream consumer uses, and quantized storage with the concurrent allocator tag.
    ${TEST_DIR}/svs/concurrent/downstream.cpp
)

#####
##### Integration Tests
#####

SET(INTEGRATION_TESTS
    ${TEST_DIR}/svs/index/vamana/dynamic_index_2.cpp
    ${TEST_DIR}/svs/concurrent/dynamic_index_2.cpp
    # Higher level constructs
    ${TEST_DIR}/svs/orchestrators/vamana.cpp
    ${TEST_DIR}/svs/orchestrators/dynamic_vamana.cpp
    ${TEST_DIR}/svs/orchestrators/concurrent_dynamic_vamana.cpp
    # Integration Tests
    ${TEST_DIR}/integration/exhaustive.cpp
    ${TEST_DIR}/integration/vamana/index_search.cpp
    ${TEST_DIR}/integration/vamana/index_build.cpp
    ${TEST_DIR}/integration/vamana/scalar_search.cpp
    ${TEST_DIR}/integration/vamana/scalar_build.cpp
    ${TEST_DIR}/integration/vamana/scalar_iterator.cpp
    ${TEST_DIR}/integration/inverted/build.cpp
    ${TEST_DIR}/integration/cancel.cpp
    # ${TEST_DIR}/integration/numa_search.cpp -- requires SVS_EXPERIMENTAL_ENABLE_NUMA
)

if (SVS_EXPERIMENTAL_ENABLE_IVF)
    message("Enabling IVF Integration tests!")
    list(APPEND INTEGRATION_TESTS
        ${TEST_DIR}/integration/ivf/index_build.cpp
        ${TEST_DIR}/integration/ivf/index_search.cpp
        ${TEST_DIR}/integration/ivf/scalar_search.cpp
        ${TEST_DIR}/integration/ivf/dynamic_scalar.cpp
        ${TEST_DIR}/integration/ivf/iterator.cpp
    )
endif()

if (SVS_EXPERIMENTAL_ENABLE_PQ)
    message("Enabling PQ Integration tests!")
    list(APPEND INTEGRATION_TESTS
        ${TEST_DIR}/integration/vamana/pq_build.cpp
        ${TEST_DIR}/integration/vamana/pq_search.cpp
        ${TEST_DIR}/integration/flat/pq_search.cpp
    )
endif()

if ((NOT CMAKE_BUILD_TYPE STREQUAL "Debug") OR SVS_FORCE_INTEGRATION_TESTS)
    message("Enabling Integration Tests!")
    list(APPEND TEST_SOURCES ${INTEGRATION_TESTS})
endif()

#####
##### Numa Tests
#####

set(NUMA_TESTS
    ${TEST_DIR}/svs/lib/numa.cpp
    ${TEST_DIR}/integration/numa_search.cpp
)

if (SVS_EXPERIMENTAL_ENABLE_NUMA)
    message("Enabling NUMA tests!")
    list(APPEND TEST_SOURCES ${NUMA_TESTS})
endif()

if (SVS_EXPERIMENTAL_ENABLE_IVF)
    message("Enabling IVF tests!")
    list(APPEND TEST_SOURCES
        ${TEST_DIR}/utils/ivf_reference.cpp
        ${TEST_DIR}/svs/index/ivf/kmeans.cpp
        ${TEST_DIR}/svs/index/ivf/hierarchical_kmeans.cpp
        ${TEST_DIR}/svs/index/ivf/common.cpp
        ${TEST_DIR}/svs/index/ivf/index.cpp
        ${TEST_DIR}/svs/index/ivf/dynamic_ivf.cpp
        ${TEST_DIR}/svs/index/ivf/iterator.cpp
    )
endif()

if (SVS_EXPERIMENTAL_ENABLE_IVF OR SVS_EXPERIMENTAL_ENABLE_MULTI_VECTOR OR SVS_EXPERIMENTAL_ENABLE_PQ)
    message("Enabling shared k-means tests!")
    list(APPEND TEST_SOURCES
        ${TEST_DIR}/svs/core/kmeans_training.cpp
    )
endif()

if (SVS_EXPERIMENTAL_ENABLE_PQ)
    message("Enabling PQ tests!")
    list(APPEND TEST_SOURCES
        ${TEST_DIR}/svs/quantization/pq/pq.cpp
        ${TEST_DIR}/svs/quantization/pq/pq_benchmark.cpp
    )
endif()

if (SVS_EXPERIMENTAL_ENABLE_MULTI_VECTOR)
    message("Enabling GEM codebook tests!")
    list(APPEND TEST_SOURCES
        ${TEST_DIR}/svs/quantization/gem/codebook.cpp
    )
endif()

add_executable(tests ${TEST_SOURCES})

# Path to the test dataset.
set(DATA_DIRECTORY "${PROJECT_SOURCE_DIR}/data")

# Communicate to the test application where it can find test data sets.
target_compile_definitions(tests PRIVATE SVS_TEST_DATA_DIR="${DATA_DIRECTORY}")

target_link_libraries(tests PRIVATE svs::svs)
target_link_libraries(
  tests PRIVATE svs_compile_options svs_x86_options_base svs_benchmark_library
)
target_link_libraries(tests PRIVATE Catch2::Catch2WithMain)

target_include_directories(tests PRIVATE ${PROJECT_SOURCE_DIR})

# Test enumeration
list(APPEND CMAKE_MODULE_PATH ${catch2_SOURCE_DIR}/extras)
include(CTest)
include(Catch)
catch_discover_tests(tests ADD_TAGS_AS_LABELS SKIP_IS_FAILURE)

option(SVS_TEST_CONCURRENT_FULL_SIZE
    "Run the concurrent MutableVamanaIndex tests at full (stress) problem size (slow)" OFF
)
if (SVS_TEST_CONCURRENT_FULL_SIZE)
    target_compile_definitions(tests PRIVATE SVS_TEST_CONCURRENT_FULL_SIZE)
endif()

#####
##### ThreadSanitizer targets for the concurrent index
#####

# The correctness of `svs::index::vamana::concurrent` rests almost entirely on memory
# ordering, which a non-instrumented test can only fail to disprove. These targets are
# opt-in because TSan costs roughly an order of magnitude in both time and memory:
#
#   cmake -DSVS_EXPERIMENTAL_ENABLE_CONCURRENT_TSAN=YES ...
#   ctest -L tsan
#
# `svs::svs` and Catch2 are not instrumented here, only the test translation units. That is
# enough: the concurrent index is header-only, so the accesses under test -- the adjacency
# lists, the sequence-lock counters, the slot metadata -- are all inlined into the
# instrumented TUs.
option(SVS_EXPERIMENTAL_ENABLE_CONCURRENT_TSAN
    "Build ThreadSanitizer targets for the concurrent Vamana index (slow)" OFF
)

if (SVS_EXPERIMENTAL_ENABLE_CONCURRENT_TSAN)
    message("Enabling ThreadSanitizer targets for the concurrent Vamana index!")

    set(CONCURRENT_TSAN_SOURCES
        ${TEST_DIR}/svs/concurrent/graph.cpp
        ${TEST_DIR}/svs/concurrent/concurrency.cpp
        ${TEST_DIR}/svs/concurrent/translation.cpp
    )

    add_executable(concurrent_tsan ${CONCURRENT_TSAN_SOURCES})
    target_compile_options(concurrent_tsan PRIVATE -fsanitize=thread -g -O1)
    target_link_options(concurrent_tsan PRIVATE -fsanitize=thread)
    target_compile_definitions(concurrent_tsan PRIVATE SVS_THREAD_SANITIZER)
    target_compile_definitions(concurrent_tsan PRIVATE SVS_TEST_DATA_DIR="${DATA_DIRECTORY}")
    target_link_libraries(concurrent_tsan PRIVATE svs::svs Catch2::Catch2WithMain)
    target_link_libraries(
      concurrent_tsan PRIVATE svs_compile_options svs_x86_options_base
    )
    target_include_directories(concurrent_tsan PRIVATE ${PROJECT_SOURCE_DIR})
    add_test(NAME concurrent_tsan COMMAND concurrent_tsan)
    set_tests_properties(concurrent_tsan PROPERTIES LABELS "tsan")

    # Negative control. Building the graph's adjacency-slot accessors as plain (non-atomic)
    # loads and stores must make TSan complain -- otherwise a clean run above proves nothing
    # about whether TSan was watching the right memory at all.
    add_executable(concurrent_tsan_negative ${CONCURRENT_TSAN_SOURCES})
    target_compile_options(concurrent_tsan_negative PRIVATE -fsanitize=thread -g -O1)
    target_link_options(concurrent_tsan_negative PRIVATE -fsanitize=thread)
    target_compile_definitions(concurrent_tsan_negative
        PRIVATE SVS_THREAD_SANITIZER SVS_CONCURRENT_UNSAFE_PLAIN_GRAPH_ACCESS
    )
    target_compile_definitions(concurrent_tsan_negative
        PRIVATE SVS_TEST_DATA_DIR="${DATA_DIRECTORY}"
    )
    target_link_libraries(
        concurrent_tsan_negative PRIVATE svs::svs Catch2::Catch2WithMain
    )
    target_link_libraries(
      concurrent_tsan_negative PRIVATE svs_compile_options svs_x86_options_base
    )
    target_include_directories(concurrent_tsan_negative PRIVATE ${PROJECT_SOURCE_DIR})
    add_test(NAME concurrent_tsan_negative COMMAND concurrent_tsan_negative)
    set_tests_properties(concurrent_tsan_negative PROPERTIES WILL_FAIL TRUE LABELS "tsan")
endif()
