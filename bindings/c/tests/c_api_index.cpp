/*
 * Copyright 2026 Intel Corporation
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

// C API
#include "svs/c/svs_c.h"

// catch2
#include "catch2/catch_test_macros.hpp"

// Test utilities
#include "c_api_test_utils.h"

// Standard library
#include <algorithm>
#include <atomic>
#include <cmath>
#include <functional>
#include <limits>
#include <numeric>
#include <random>
#include <set>
#include <utility>
#include <vector>

CATCH_TEST_CASE("C API Index Build and Search", "[c_api][index][build][search]") {
    const size_t NUM_VECTORS = 100;
    const size_t NUM_QUERIES = 5;
    const size_t DIMENSION = 32;
    const size_t K = 10;
    const size_t NUM_THREADS = 4;

    std::vector<float> data;
    std::vector<float> queries;
    generate_test_data(data, NUM_VECTORS, DIMENSION);
    generate_test_data(queries, NUM_QUERIES, DIMENSION);

    CATCH_SECTION("Basic Index Build and Search") {
        svs_error_h error = svs_error_create();

        // Create algorithm
        svs_algorithm_h algorithm = svs_algorithm_create_vamana(16, 32, 50, error);
        CATCH_REQUIRE(algorithm != nullptr);
        CATCH_REQUIRE(svs_error_ok(error));

        // Create builder
        svs_index_builder_h builder = svs_index_builder_create(
            SVS_DISTANCE_METRIC_EUCLIDEAN, DIMENSION, algorithm, error
        );
        CATCH_REQUIRE(builder != nullptr);
        CATCH_REQUIRE(svs_error_ok(error));

        bool success = svs_index_builder_set_threadpool(
            builder, SVS_THREADPOOL_KIND_NATIVE, NUM_THREADS, error
        );
        CATCH_REQUIRE(success);
        CATCH_REQUIRE(svs_error_ok(error));

        // Build index with default threadpool
        svs_index_h index = svs_index_build(builder, data.data(), NUM_VECTORS, error);
        CATCH_REQUIRE(index != nullptr);
        CATCH_REQUIRE(svs_error_ok(error));

        // Create search parameters
        svs_search_params_h search_params = svs_search_params_create_vamana(50, error);
        CATCH_REQUIRE(search_params != nullptr);
        CATCH_REQUIRE(svs_error_ok(error));

        // Perform search
        svs_search_results_t results = SVS_INIT_SEARCH_RESULTS();
        CATCH_REQUIRE(svs_index_search_topk(
            index, queries.data(), NUM_QUERIES, K, &results, search_params, nullptr, error
        ));
        CATCH_REQUIRE(svs_error_ok(error));

        // Validate results structure
        CATCH_REQUIRE(results.num_queries == NUM_QUERIES);
        CATCH_REQUIRE(results.offsets != nullptr);
        CATCH_REQUIRE(results.indices != nullptr);
        CATCH_REQUIRE(results.distances != nullptr);

        // Check that each query returned K results
        for (size_t i = 0; i < NUM_QUERIES; ++i) {
            CATCH_REQUIRE(results.offsets[i + 1] - results.offsets[i] == K);
        }

        // Check that indices are within valid range
        for (size_t i = 0; i < NUM_QUERIES * K; ++i) {
            CATCH_REQUIRE(results.indices[i] < NUM_VECTORS);
        }

        // Check that distances are non-negative
        for (size_t i = 0; i < NUM_QUERIES * K; ++i) {
            CATCH_REQUIRE(results.distances[i] >= 0.0f);
        }

        // Search with a buffer capacity above the search window size.
        CATCH_REQUIRE(
            svs_search_params_vamana_set_buffer_capacity(search_params, 100, error)
        );
        svs_search_results_t capacity_results = SVS_INIT_SEARCH_RESULTS();
        CATCH_REQUIRE(svs_index_search_topk(
            index,
            queries.data(),
            NUM_QUERIES,
            K,
            &capacity_results,
            search_params,
            nullptr,
            error
        ));
        CATCH_REQUIRE(svs_error_ok(error));
        CATCH_REQUIRE(capacity_results.num_queries == NUM_QUERIES);
        for (size_t i = 0; i < NUM_QUERIES; ++i) {
            CATCH_REQUIRE(
                capacity_results.offsets[i + 1] - capacity_results.offsets[i] == K
            );
        }
        svs_search_results_free(&capacity_results);

        // Cleanup
        svs_search_results_free(&results);
        svs_search_params_free(search_params);
        svs_index_free(index);
        svs_index_builder_free(builder);
        svs_algorithm_free(algorithm);
        svs_error_free(error);
    }

    CATCH_SECTION("Index Search without Search Parameters") {
        svs_error_h error = svs_error_create();

        svs_algorithm_h algorithm = svs_algorithm_create_vamana(16, 32, 50, error);
        CATCH_REQUIRE(algorithm != nullptr);

        svs_index_builder_h builder = svs_index_builder_create(
            SVS_DISTANCE_METRIC_EUCLIDEAN, DIMENSION, algorithm, error
        );
        CATCH_REQUIRE(builder != nullptr);

        bool success = svs_index_builder_set_threadpool(
            builder, SVS_THREADPOOL_KIND_NATIVE, NUM_THREADS, error
        );
        CATCH_REQUIRE(success);

        svs_index_h index = svs_index_build(builder, data.data(), NUM_VECTORS, error);
        CATCH_REQUIRE(index != nullptr);

        // Search without explicit search parameters (uses defaults)
        svs_search_results_t results = SVS_INIT_SEARCH_RESULTS();
        CATCH_REQUIRE(svs_index_search_topk(
            index, queries.data(), NUM_QUERIES, K, &results, nullptr, nullptr, error
        ));
        CATCH_REQUIRE(svs_error_ok(error));
        CATCH_REQUIRE(results.num_queries == NUM_QUERIES);

        svs_search_results_free(&results);
        svs_index_free(index);
        svs_index_builder_free(builder);
        svs_algorithm_free(algorithm);
        svs_error_free(error);
    }

    CATCH_SECTION("Index with Different Storage Types") {
        svs_error_h error = svs_error_create();

        svs_algorithm_h algorithm = svs_algorithm_create_vamana(16, 32, 50, error);
        CATCH_REQUIRE(algorithm != nullptr);

        // Test with Float16 storage
        svs_index_builder_h builder = svs_index_builder_create(
            SVS_DISTANCE_METRIC_EUCLIDEAN, DIMENSION, algorithm, error
        );
        CATCH_REQUIRE(builder != nullptr);

        bool success = svs_index_builder_set_threadpool(
            builder, SVS_THREADPOOL_KIND_NATIVE, NUM_THREADS, error
        );
        CATCH_REQUIRE(success);

        svs_storage_h storage = svs_storage_create_simple(SVS_DATA_TYPE_FLOAT16, error);
        CATCH_REQUIRE(storage != nullptr);

        success = svs_index_builder_set_storage(builder, storage, error);
        CATCH_REQUIRE(success);

        svs_index_h index = svs_index_build(builder, data.data(), NUM_VECTORS, error);
        CATCH_REQUIRE(index != nullptr);

        svs_search_results_t results = SVS_INIT_SEARCH_RESULTS();
        CATCH_REQUIRE(svs_index_search_topk(
            index, queries.data(), NUM_QUERIES, K, &results, nullptr, nullptr, error
        ));
        CATCH_REQUIRE(results.num_queries == NUM_QUERIES);

        svs_search_results_free(&results);
        svs_index_free(index);
        svs_storage_free(storage);
        svs_index_builder_free(builder);
        svs_algorithm_free(algorithm);
        svs_error_free(error);
    }

    CATCH_SECTION("Index Basic Build and Search with Quantized Storages") {
        svs_error_h error = svs_error_create();

        auto run_build_and_search = [&](svs_storage_h storage) {
            CATCH_REQUIRE(storage != nullptr);
            CATCH_REQUIRE(svs_error_ok(error));

            svs_algorithm_h algorithm = svs_algorithm_create_vamana(16, 32, 50, error);
            CATCH_REQUIRE(algorithm != nullptr);
            CATCH_REQUIRE(svs_error_ok(error));

            svs_index_builder_h builder = svs_index_builder_create(
                SVS_DISTANCE_METRIC_EUCLIDEAN, DIMENSION, algorithm, error
            );
            CATCH_REQUIRE(builder != nullptr);
            CATCH_REQUIRE(svs_error_ok(error));

            bool success = svs_index_builder_set_threadpool(
                builder, SVS_THREADPOOL_KIND_NATIVE, NUM_THREADS, error
            );
            CATCH_REQUIRE(success);
            CATCH_REQUIRE(svs_error_ok(error));

            success = svs_index_builder_set_storage(builder, storage, error);
            CATCH_REQUIRE(success);
            CATCH_REQUIRE(svs_error_ok(error));

            svs_index_h index = svs_index_build(builder, data.data(), NUM_VECTORS, error);
            CATCH_REQUIRE(index != nullptr);
            CATCH_REQUIRE(svs_error_ok(error));

            svs_search_results_t results = SVS_INIT_SEARCH_RESULTS();
            CATCH_REQUIRE(svs_index_search_topk(
                index, queries.data(), NUM_QUERIES, K, &results, nullptr, nullptr, error
            ));
            CATCH_REQUIRE(svs_error_ok(error));
            CATCH_REQUIRE(results.num_queries == NUM_QUERIES);

            for (size_t i = 0; i < NUM_QUERIES; ++i) {
                CATCH_REQUIRE(results.offsets[i + 1] - results.offsets[i] == K);
            }

            svs_search_results_free(&results);
            svs_index_free(index);
            svs_index_builder_free(builder);
            svs_algorithm_free(algorithm);
            svs_storage_free(storage);
        };

        // LeanVec: leanvec_dims = DIMENSION / 2, primary = int4, secondary = int8
        svs_storage_h storage = svs_storage_create_leanvec(
            DIMENSION / 2, SVS_DATA_TYPE_INT4, SVS_DATA_TYPE_INT8, error
        );
        CATCH_REQUIRE(check_storage_support(storage, error) == true);
        if (storage_usable(storage)) {
            run_build_and_search(storage);
        }

        // LVQ: primary = int4, residual = int8
        storage = svs_storage_create_lvq(SVS_DATA_TYPE_INT4, SVS_DATA_TYPE_INT8, error);
        CATCH_REQUIRE(check_storage_support(storage, error) == true);
        if (storage_usable(storage)) {
            run_build_and_search(storage);
        }

        // Scalar Quantization is available in every build - require it to work.
        storage = svs_storage_create_sq(SVS_DATA_TYPE_INT8, error);
        CATCH_REQUIRE(storage != nullptr);
        CATCH_REQUIRE(svs_error_ok(error));
        run_build_and_search(storage);

        svs_error_free(error);
    }

    CATCH_SECTION("Index Build and Search with pre-trained LeanVec") {
        svs_error_h error = svs_error_create();
        svs_algorithm_h algorithm = svs_algorithm_create_vamana(16, 32, 50, error);
        CATCH_REQUIRE(algorithm != nullptr);

        svs_index_builder_h builder = svs_index_builder_create(
            SVS_DISTANCE_METRIC_EUCLIDEAN, DIMENSION, algorithm, error
        );
        CATCH_REQUIRE(builder != nullptr);

        bool success = svs_index_builder_set_threadpool(
            builder, SVS_THREADPOOL_KIND_NATIVE, NUM_THREADS, error
        );
        CATCH_REQUIRE(success);

        auto run_build_and_search = [&](svs_storage_h storage) {
            CATCH_REQUIRE(storage != nullptr);
            CATCH_REQUIRE(svs_error_ok(error));

            success = svs_index_builder_set_storage(builder, storage, error);
            CATCH_REQUIRE(success);
            CATCH_REQUIRE(svs_error_ok(error));

            svs_index_h index = svs_index_build(builder, data.data(), NUM_VECTORS, error);
            CATCH_REQUIRE(index != nullptr);
            CATCH_REQUIRE(svs_error_ok(error));

            svs_search_results_t results = SVS_INIT_SEARCH_RESULTS();
            CATCH_REQUIRE(svs_index_search_topk(
                index, queries.data(), NUM_QUERIES, K, &results, nullptr, nullptr, error
            ));
            CATCH_REQUIRE(svs_error_ok(error));
            CATCH_REQUIRE(results.num_queries == NUM_QUERIES);

            for (size_t i = 0; i < NUM_QUERIES; ++i) {
                CATCH_REQUIRE(results.offsets[i + 1] - results.offsets[i] == K);
            }

            svs_search_results_free(&results);
            svs_index_free(index);
            svs_storage_free(storage);
        };

        // Builds a storage from matrices trained up front, then drops the training
        // data handle to confirm the storage keeps its own reference to the matrices.
        auto build_trained_storage = [&](size_t num_queries, const float* x_q) {
            svs_leanvec_training_data_h training_data = svs_leanvec_training_data_build(
                builder, DIMENSION / 2, NUM_VECTORS, data.data(), num_queries, x_q, error
            );
            CATCH_REQUIRE(check_training_data_support(training_data, error) == true);
            if (!training_data_usable(training_data)) {
                return static_cast<svs_storage_h>(nullptr);
            }

            // leanvec_dims is taken from the training data.
            svs_storage_h storage = svs_storage_create_leanvec_trained(
                training_data, SVS_DATA_TYPE_INT4, SVS_DATA_TYPE_INT8, error
            );
            svs_leanvec_training_data_free(training_data);
            return storage;
        };

        // Out-of-distribution: matrices learned from a sample of queries.
        svs_storage_h storage = build_trained_storage(NUM_QUERIES, queries.data());
        if (storage_usable(storage)) {
            run_build_and_search(storage);
        }

        // No training queries: in-distribution (PCA) matrices, trained up front.
        storage = build_trained_storage(0, nullptr);
        if (storage_usable(storage)) {
            run_build_and_search(storage);
        }

        svs_index_builder_free(builder);
        svs_algorithm_free(algorithm);
        svs_error_free(error);
    }

    CATCH_SECTION("Pre-trained LeanVec storage rejects NULL training data") {
        svs_error_h error = svs_error_create();

        svs_storage_h storage = svs_storage_create_leanvec_trained(
            nullptr, SVS_DATA_TYPE_INT4, SVS_DATA_TYPE_INT8, error
        );
        CATCH_REQUIRE(storage == nullptr);
        CATCH_REQUIRE(svs_error_get_code(error) == SVS_ERROR_INVALID_ARGUMENT);

        svs_error_free(error);
    }

    CATCH_SECTION("Index with Custom Threadpool") {
        svs_error_h error = svs_error_create();

        svs_algorithm_h algorithm = svs_algorithm_create_vamana(16, 32, 50, error);
        svs_index_builder_h builder = svs_index_builder_create(
            SVS_DISTANCE_METRIC_EUCLIDEAN, DIMENSION, algorithm, error
        );

        // Set custom threadpool
        struct svs_threadpool_interface_ops custom_ops =
            SVS_INIT_THREADPOOL_OPS(sequential_tp_size, sequential_tp_parallel_for);
        struct svs_threadpool_interface custom_pool =
            SVS_MAKE_INTERFACE(nullptr, custom_ops);
        bool success =
            svs_index_builder_set_threadpool_custom(builder, &custom_pool, error);
        CATCH_REQUIRE(success);
        CATCH_REQUIRE(svs_error_ok(error));

        svs_index_h index = svs_index_build(builder, data.data(), NUM_VECTORS, error);
        CATCH_REQUIRE(index != nullptr);
        CATCH_REQUIRE(svs_error_ok(error));

        // Verify index works with custom threadpool
        svs_search_results_t results = SVS_INIT_SEARCH_RESULTS();
        CATCH_REQUIRE(svs_index_search_topk(
            index, queries.data(), NUM_QUERIES, K, &results, nullptr, nullptr, error
        ));
        CATCH_REQUIRE(svs_error_ok(error));

        svs_search_results_free(&results);
        svs_index_free(index);
        svs_index_builder_free(builder);
        svs_algorithm_free(algorithm);
        svs_error_free(error);
    }

    CATCH_SECTION("Deprecated svs_index_search wrapper") {
        svs_error_h error = svs_error_create();

        svs_algorithm_h algorithm = svs_algorithm_create_vamana(16, 32, 50, error);
        svs_index_builder_h builder = svs_index_builder_create(
            SVS_DISTANCE_METRIC_EUCLIDEAN, DIMENSION, algorithm, error
        );

        bool success = svs_index_builder_set_threadpool(
            builder, SVS_THREADPOOL_KIND_NATIVE, NUM_THREADS, error
        );
        CATCH_REQUIRE(success);

        svs_index_h index = svs_index_build(builder, data.data(), NUM_VECTORS, error);
        CATCH_REQUIRE(index != nullptr);

        // Intentionally exercise the deprecated API to ensure the wrapper still delegates
        // correctly to svs_index_search_topk.
        svs_search_results_t results = SVS_INIT_SEARCH_RESULTS();
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
#endif
        CATCH_REQUIRE(svs_index_search(
            index, queries.data(), NUM_QUERIES, K, &results, nullptr, error
        ));
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC diagnostic pop
#endif
        CATCH_REQUIRE(svs_error_ok(error));
        CATCH_REQUIRE(results.num_queries == NUM_QUERIES);

        svs_search_results_free(&results);
        svs_index_free(index);
        svs_index_builder_free(builder);
        svs_algorithm_free(algorithm);
        svs_error_free(error);
    }

    CATCH_SECTION("Index Get Distance") {
        svs_error_h error = svs_error_create();

        svs_algorithm_h algorithm = svs_algorithm_create_vamana(16, 32, 50, error);
        svs_index_builder_h builder = svs_index_builder_create(
            SVS_DISTANCE_METRIC_EUCLIDEAN, DIMENSION, algorithm, error
        );

        bool success = svs_index_builder_set_threadpool(
            builder, SVS_THREADPOOL_KIND_NATIVE, NUM_THREADS, error
        );
        CATCH_REQUIRE(success);

        svs_index_h index = svs_index_build(builder, data.data(), NUM_VECTORS, error);
        CATCH_REQUIRE(index != nullptr);

        // Get distance from first vector to first query
        float distance = -1.0f;
        success = svs_index_get_distance(index, 0, queries.data(), &distance, error);
        CATCH_REQUIRE(success);
        CATCH_REQUIRE(svs_error_ok(error));
        CATCH_REQUIRE(distance >= 0.0f);

        // Verify distance is approximately correct
        float expected_distance =
            euclidean_distance(data.data(), queries.data(), DIMENSION);
        CATCH_REQUIRE(std::abs(distance - expected_distance) < 0.1f);

        svs_index_free(index);
        svs_index_builder_free(builder);
        svs_algorithm_free(algorithm);
        svs_error_free(error);
    }

    CATCH_SECTION("Index Reconstruct") {
        svs_error_h error = svs_error_create();

        svs_algorithm_h algorithm = svs_algorithm_create_vamana(16, 32, 50, error);
        svs_index_builder_h builder = svs_index_builder_create(
            SVS_DISTANCE_METRIC_EUCLIDEAN, DIMENSION, algorithm, error
        );

        bool success = svs_index_builder_set_threadpool(
            builder, SVS_THREADPOOL_KIND_NATIVE, NUM_THREADS, error
        );
        CATCH_REQUIRE(success);

        svs_index_h index = svs_index_build(builder, data.data(), NUM_VECTORS, error);
        CATCH_REQUIRE(index != nullptr);

        // Reconstruct first 3 vectors
        size_t ids[] = {0, 5, 10};
        size_t num_ids = 3;
        std::vector<float> reconstructed(num_ids * DIMENSION);

        success = svs_index_reconstruct(
            index, ids, num_ids, reconstructed.data(), DIMENSION, error
        );
        CATCH_REQUIRE(success);
        CATCH_REQUIRE(svs_error_ok(error));

        // Verify reconstructed data is close to original
        for (size_t i = 0; i < num_ids; ++i) {
            size_t id = ids[i];
            const float* original = &data[id * DIMENSION];
            const float* recon = &reconstructed[i * DIMENSION];

            float distance = euclidean_distance(original, recon, DIMENSION);
            CATCH_REQUIRE(distance < 1.0f); // Allow some reconstruction error
        }

        svs_index_free(index);
        svs_index_builder_free(builder);
        svs_algorithm_free(algorithm);
        svs_error_free(error);
    }

    CATCH_SECTION("Index Search with Different K Values") {
        svs_error_h error = svs_error_create();

        svs_algorithm_h algorithm = svs_algorithm_create_vamana(16, 32, 50, error);
        svs_index_builder_h builder = svs_index_builder_create(
            SVS_DISTANCE_METRIC_EUCLIDEAN, DIMENSION, algorithm, error
        );

        bool success = svs_index_builder_set_threadpool(
            builder, SVS_THREADPOOL_KIND_NATIVE, NUM_THREADS, error
        );
        CATCH_REQUIRE(success);

        svs_index_h index = svs_index_build(builder, data.data(), NUM_VECTORS, error);
        CATCH_REQUIRE(index != nullptr);

        // Test with different K values
        size_t k_values[] = {1, 5, 10, 20};
        for (size_t i = 0; i < sizeof(k_values) / sizeof(k_values[0]); ++i) {
            size_t k = k_values[i];
            svs_search_results_t results = SVS_INIT_SEARCH_RESULTS();
            CATCH_REQUIRE(svs_index_search_topk(
                index, queries.data(), NUM_QUERIES, k, &results, nullptr, nullptr, error
            ));
            CATCH_REQUIRE(results.num_queries == NUM_QUERIES);

            for (size_t q = 0; q < NUM_QUERIES; ++q) {
                CATCH_REQUIRE(results.offsets[q + 1] - results.offsets[q] == k);
            }

            svs_search_results_free(&results);
        }

        svs_index_free(index);
        svs_index_builder_free(builder);
        svs_algorithm_free(algorithm);
        svs_error_free(error);
    }

    CATCH_SECTION("Multiple Searches on Same Index") {
        svs_error_h error = svs_error_create();

        svs_algorithm_h algorithm = svs_algorithm_create_vamana(16, 32, 50, error);
        svs_index_builder_h builder = svs_index_builder_create(
            SVS_DISTANCE_METRIC_EUCLIDEAN, DIMENSION, algorithm, error
        );

        bool success = svs_index_builder_set_threadpool(
            builder, SVS_THREADPOOL_KIND_NATIVE, NUM_THREADS, error
        );
        CATCH_REQUIRE(success);

        svs_index_h index = svs_index_build(builder, data.data(), NUM_VECTORS, error);
        CATCH_REQUIRE(index != nullptr);

        // Perform multiple searches
        for (size_t i = 0; i < 3; ++i) {
            svs_search_results_t results = SVS_INIT_SEARCH_RESULTS();
            CATCH_REQUIRE(svs_index_search_topk(
                index, queries.data(), NUM_QUERIES, K, &results, nullptr, nullptr, error
            ));
            CATCH_REQUIRE(svs_error_ok(error));
            CATCH_REQUIRE(results.num_queries == NUM_QUERIES);
            svs_search_results_free(&results);
        }

        svs_index_free(index);
        svs_index_builder_free(builder);
        svs_algorithm_free(algorithm);
        svs_error_free(error);
    }

    CATCH_SECTION("Index Save and Load") {
        svs_error_h error = svs_error_create();

        // Create algorithm
        svs_algorithm_h algorithm = svs_algorithm_create_vamana(16, 32, 50, error);
        CATCH_REQUIRE(algorithm != nullptr);
        CATCH_REQUIRE(svs_error_ok(error));

        // Create builder
        svs_index_builder_h builder = svs_index_builder_create(
            SVS_DISTANCE_METRIC_EUCLIDEAN, DIMENSION, algorithm, error
        );
        CATCH_REQUIRE(builder != nullptr);
        CATCH_REQUIRE(svs_error_ok(error));

        bool success = svs_index_builder_set_threadpool(
            builder, SVS_THREADPOOL_KIND_NATIVE, NUM_THREADS, error
        );
        CATCH_REQUIRE(success);
        CATCH_REQUIRE(svs_error_ok(error));

        // Build index with default threadpool
        svs_index_h index = svs_index_build(builder, data.data(), NUM_VECTORS, error);
        CATCH_REQUIRE(index != nullptr);
        CATCH_REQUIRE(svs_error_ok(error));

        // Create temporary directory for saving index
        TempDir temp_dir;
        auto temp_path = temp_dir.path();

        // Save the index to disk
        const char* directory = temp_path.c_str();
        success = svs_index_save(index, directory, error);
        CATCH_REQUIRE(success);
        CATCH_REQUIRE(svs_error_ok(error));

        // Load the index back
        svs_index_h loaded_index = svs_index_load(builder, directory, error);
        CATCH_REQUIRE(loaded_index != nullptr);
        CATCH_REQUIRE(svs_error_ok(error));

        // Perform search on loaded index
        std::vector<float> queries;
        generate_test_data(queries, 2, DIMENSION);

        svs_search_results_t results = SVS_INIT_SEARCH_RESULTS();
        CATCH_REQUIRE(svs_index_search_topk(
            loaded_index, queries.data(), 2, K, &results, nullptr, nullptr, error
        ));
        CATCH_REQUIRE(svs_error_ok(error));
        CATCH_REQUIRE(results.num_queries == 2);

        // Cleanup
        svs_search_results_free(&results);
        svs_index_free(loaded_index);
        svs_index_free(index);
        svs_index_builder_free(builder);
        svs_algorithm_free(algorithm);
        svs_error_free(error);
    }
}

CATCH_TEST_CASE("C API Index Search Parameters", "[c_api][index][search_params]") {
    const size_t NUM_VECTORS = 100;
    const size_t DIMENSION = 32;
    const size_t BLOCK_SIZE = 1024 * 1024;
    const size_t SEARCH_WINDOW_SIZE = 50;

    std::vector<float> data;
    generate_test_data(data, NUM_VECTORS, DIMENSION);

    svs_error_h error = svs_error_create();
    svs_algorithm_h algorithm =
        svs_algorithm_create_vamana(16, 32, SEARCH_WINDOW_SIZE, error);
    CATCH_REQUIRE(algorithm != nullptr);
    svs_index_builder_h builder = svs_index_builder_create(
        SVS_DISTANCE_METRIC_EUCLIDEAN, DIMENSION, algorithm, error
    );
    CATCH_REQUIRE(builder != nullptr);

    auto check = [&](bool dynamic) {
        svs_index_h index =
            dynamic ? svs_index_build_dynamic(
                          builder, data.data(), nullptr, NUM_VECTORS, BLOCK_SIZE, error
                      )
                    : svs_index_build(builder, data.data(), NUM_VECTORS, error);
        CATCH_REQUIRE(index != nullptr);
        CATCH_REQUIRE(svs_error_ok(error));
        const auto built = get_prefetch(index, error);

        CATCH_REQUIRE(svs_index_get_search_params(nullptr, error) == nullptr);
        CATCH_REQUIRE(svs_error_get_code(error) == SVS_ERROR_INVALID_ARGUMENT);

        svs_search_params_h params = svs_index_get_search_params(index, error);
        CATCH_REQUIRE(params != nullptr);
        size_t value = 0;
        CATCH_REQUIRE(svs_search_params_vamana_get_window_size(params, &value, error));
        CATCH_REQUIRE(value == SEARCH_WINDOW_SIZE);
        CATCH_REQUIRE_FALSE(svs_search_params_get_prefetch_lookahead(params, nullptr, error)
        );
        CATCH_REQUIRE(svs_error_get_code(error) == SVS_ERROR_INVALID_ARGUMENT);
        CATCH_REQUIRE_FALSE(svs_search_params_get_prefetch_step(params, nullptr, error));
        CATCH_REQUIRE(svs_error_get_code(error) == SVS_ERROR_INVALID_ARGUMENT);
        svs_search_params_free(params);

        // Created parameters carry no prefetch settings.
        params = svs_search_params_create_vamana(SEARCH_WINDOW_SIZE, error);
        CATCH_REQUIRE(params != nullptr);
        CATCH_REQUIRE_FALSE(svs_search_params_get_prefetch_lookahead(params, &value, error)
        );
        CATCH_REQUIRE(svs_error_get_code(error) == SVS_ERROR_INVALID_ARGUMENT);
        CATCH_REQUIRE_FALSE(svs_search_params_get_prefetch_step(params, &value, error));
        CATCH_REQUIRE(svs_error_get_code(error) == SVS_ERROR_INVALID_ARGUMENT);

        // Set settings are read back, and searching with them leaves the index's own.
        const std::pair<size_t, size_t> custom{built.first + 1, built.second + 1};
        CATCH_REQUIRE(
            svs_search_params_set_prefetch(params, custom.first, custom.second, error)
        );
        CATCH_REQUIRE(svs_search_params_get_prefetch_lookahead(params, &value, error));
        CATCH_REQUIRE(value == custom.first);
        CATCH_REQUIRE(svs_search_params_get_prefetch_step(params, &value, error));
        CATCH_REQUIRE(value == custom.second);
        svs_search_results_t results = SVS_INIT_SEARCH_RESULTS();
        CATCH_REQUIRE(svs_index_search_topk(
            index, data.data(), 1, 1, &results, params, nullptr, error
        ));
        CATCH_REQUIRE(svs_error_ok(error));
        svs_search_results_free(&results);
        CATCH_REQUIRE(get_prefetch(index, error) == built);
        svs_search_params_free(params);

        CATCH_REQUIRE_FALSE(svs_search_params_set_prefetch(nullptr, 1, 1, error));
        CATCH_REQUIRE(svs_error_get_code(error) == SVS_ERROR_INVALID_ARGUMENT);

        CATCH_REQUIRE_FALSE(svs_search_params_get_prefetch_lookahead(nullptr, &value, error)
        );
        CATCH_REQUIRE(svs_error_get_code(error) == SVS_ERROR_INVALID_ARGUMENT);
        CATCH_REQUIRE_FALSE(svs_search_params_get_prefetch_step(nullptr, &value, error));
        CATCH_REQUIRE(svs_error_get_code(error) == SVS_ERROR_INVALID_ARGUMENT);

        // Saving and loading preserves the settings.
        TempDir dir;
        CATCH_REQUIRE(svs_index_save(index, dir.string().c_str(), error));
        svs_index_h loaded =
            dynamic
                ? svs_index_load_dynamic(builder, dir.string().c_str(), BLOCK_SIZE, error)
                : svs_index_load(builder, dir.string().c_str(), error);
        CATCH_REQUIRE(loaded != nullptr);
        CATCH_REQUIRE(svs_error_ok(error));
        CATCH_REQUIRE(get_prefetch(loaded, error) == built);

        svs_index_free(loaded);
        svs_index_free(index);
    };

    CATCH_SECTION("Static") { check(false); }
    CATCH_SECTION("Dynamic") { check(true); }

    svs_index_builder_free(builder);
    svs_algorithm_free(algorithm);
    svs_error_free(error);
}

CATCH_TEST_CASE("C API Threadpool Management", "[c_api][index][threadpool]") {
    const size_t NUM_VECTORS = 100;
    const size_t DIMENSION = 32;

    std::vector<float> data;
    generate_test_data(data, NUM_VECTORS, DIMENSION);

    CATCH_SECTION("Native Threadpool Get/Set Num Threads") {
        svs_error_h error = svs_error_create();

        svs_algorithm_h algorithm = svs_algorithm_create_vamana(16, 32, 50, error);
        svs_index_builder_h builder = svs_index_builder_create(
            SVS_DISTANCE_METRIC_EUCLIDEAN, DIMENSION, algorithm, error
        );

        // Set native threadpool
        bool success =
            svs_index_builder_set_threadpool(builder, SVS_THREADPOOL_KIND_NATIVE, 2, error);
        CATCH_REQUIRE(success);
        CATCH_REQUIRE(svs_error_ok(error));

        svs_index_h index = svs_index_build(builder, data.data(), NUM_VECTORS, error);
        CATCH_REQUIRE(index != nullptr);
        CATCH_REQUIRE(svs_error_ok(error));

        // Get current number of threads
        size_t num_threads = 0;
        success = svs_index_get_num_threads(index, &num_threads, error);
        CATCH_REQUIRE(success);
        CATCH_REQUIRE(svs_error_ok(error));
        CATCH_REQUIRE(num_threads == 2);

        // Set to different number of threads
        success = svs_index_set_num_threads(index, 4, error);
        CATCH_REQUIRE(success);
        CATCH_REQUIRE(svs_error_ok(error));

        // Verify the change
        success = svs_index_get_num_threads(index, &num_threads, error);
        CATCH_REQUIRE(success);
        CATCH_REQUIRE(num_threads == 4);

        svs_index_free(index);
        svs_index_builder_free(builder);
        svs_algorithm_free(algorithm);
        svs_error_free(error);
    }

    CATCH_SECTION("OMP Threadpool Get/Set Num Threads") {
        svs_error_h error = svs_error_create();

        svs_algorithm_h algorithm = svs_algorithm_create_vamana(16, 32, 50, error);
        svs_index_builder_h builder = svs_index_builder_create(
            SVS_DISTANCE_METRIC_EUCLIDEAN, DIMENSION, algorithm, error
        );

        // Set OMP threadpool
        bool success =
            svs_index_builder_set_threadpool(builder, SVS_THREADPOOL_KIND_OMP, 3, error);
        CATCH_REQUIRE(check_openmp_support(success, error));

        // if OMP is not supported the test will skip the following block.
        if (success) {
            svs_index_h index = svs_index_build(builder, data.data(), NUM_VECTORS, error);
            CATCH_REQUIRE(index != nullptr);
            CATCH_REQUIRE(svs_error_ok(error));

            // Get current number of threads
            size_t num_threads = 0;
            success = svs_index_get_num_threads(index, &num_threads, error);
            CATCH_REQUIRE(success);
            CATCH_REQUIRE(svs_error_ok(error));
            CATCH_REQUIRE(num_threads == 3);

            // Set to different number of threads
            success = svs_index_set_num_threads(index, 5, error);
            CATCH_REQUIRE(success);
            CATCH_REQUIRE(svs_error_ok(error));

            // Verify the change
            success = svs_index_get_num_threads(index, &num_threads, error);
            CATCH_REQUIRE(success);
            CATCH_REQUIRE(num_threads == 5);

            svs_index_free(index);
        }

        svs_index_builder_free(builder);
        svs_algorithm_free(algorithm);
        svs_error_free(error);
    }

    CATCH_SECTION("Custom Threadpool Get/Set Num Threads") {
        svs_error_h error = svs_error_create();

        svs_algorithm_h algorithm = svs_algorithm_create_vamana(16, 32, 50, error);
        svs_index_builder_h builder = svs_index_builder_create(
            SVS_DISTANCE_METRIC_EUCLIDEAN, DIMENSION, algorithm, error
        );

        // Set custom threadpool
        struct svs_threadpool_interface_ops custom_ops =
            SVS_INIT_THREADPOOL_OPS(sequential_tp_size, sequential_tp_parallel_for);
        struct svs_threadpool_interface custom_pool =
            SVS_MAKE_INTERFACE(nullptr, custom_ops);
        bool success =
            svs_index_builder_set_threadpool_custom(builder, &custom_pool, error);
        CATCH_REQUIRE(success);
        CATCH_REQUIRE(svs_error_ok(error));

        svs_index_h index = svs_index_build(builder, data.data(), NUM_VECTORS, error);
        CATCH_REQUIRE(index != nullptr);
        CATCH_REQUIRE(svs_error_ok(error));

        // Get number of threads from custom threadpool
        size_t num_threads = 0;
        success = svs_index_get_num_threads(index, &num_threads, error);
        CATCH_REQUIRE(success);
        CATCH_REQUIRE(svs_error_ok(error));
        CATCH_REQUIRE(num_threads == 1); // Sequential threadpool reports size 1

        // Setting num_threads on custom threadpool should fail with
        // SVS_ERROR_INVALID_OPERATION
        success = svs_index_set_num_threads(index, 2, error);
        CATCH_REQUIRE_FALSE(success);
        CATCH_REQUIRE_FALSE(svs_error_ok(error));
        CATCH_REQUIRE(svs_error_get_code(error) == SVS_ERROR_INVALID_OPERATION);

        svs_index_free(index);
        svs_index_builder_free(builder);
        svs_algorithm_free(algorithm);
        svs_error_free(error);
    }

    CATCH_SECTION("Single Thread Threadpool") {
        svs_error_h error = svs_error_create();

        svs_algorithm_h algorithm = svs_algorithm_create_vamana(16, 32, 50, error);
        svs_index_builder_h builder = svs_index_builder_create(
            SVS_DISTANCE_METRIC_EUCLIDEAN, DIMENSION, algorithm, error
        );

        // Set single thread threadpool
        bool success = svs_index_builder_set_threadpool(
            builder, SVS_THREADPOOL_KIND_SINGLE_THREAD, 1, error
        );
        CATCH_REQUIRE(success);
        CATCH_REQUIRE(svs_error_ok(error));

        svs_index_h index = svs_index_build(builder, data.data(), NUM_VECTORS, error);
        CATCH_REQUIRE(index != nullptr);
        CATCH_REQUIRE(svs_error_ok(error));

        // Get number of threads
        size_t num_threads = 0;
        success = svs_index_get_num_threads(index, &num_threads, error);
        CATCH_REQUIRE(success);
        CATCH_REQUIRE(svs_error_ok(error));
        CATCH_REQUIRE(num_threads == 1);

        // Try to set number of threads (should fail with SVS_ERROR_INVALID_OPERATION since
        // it's single thread)
        success = svs_index_set_num_threads(index, 2, error);
        CATCH_REQUIRE_FALSE(success);
        CATCH_REQUIRE_FALSE(svs_error_ok(error));
        CATCH_REQUIRE(svs_error_get_code(error) == SVS_ERROR_INVALID_OPERATION);

        svs_index_free(index);
        svs_index_builder_free(builder);
        svs_algorithm_free(algorithm);
        svs_error_free(error);
    }

    CATCH_SECTION("Default Threadpool") {
        svs_error_h error = svs_error_create();

        svs_algorithm_h algorithm = svs_algorithm_create_vamana(16, 32, 50, error);
        svs_index_builder_h builder = svs_index_builder_create(
            SVS_DISTANCE_METRIC_EUCLIDEAN, DIMENSION, algorithm, error
        );

        // Don't set any threadpool - use default
        svs_index_h index = svs_index_build(builder, data.data(), NUM_VECTORS, error);
        CATCH_REQUIRE(index != nullptr);
        CATCH_REQUIRE(svs_error_ok(error));

        // Get number of threads from default threadpool
        size_t num_threads = 0;
        bool success = svs_index_get_num_threads(index, &num_threads, error);
        CATCH_REQUIRE(success);
        CATCH_REQUIRE(svs_error_ok(error));
        CATCH_REQUIRE(num_threads > 0); // Should have at least 1 thread

        // Try to set number of threads
        success = svs_index_set_num_threads(index, 2, error);
        CATCH_REQUIRE(success);
        CATCH_REQUIRE(svs_error_ok(error));

        // Verify the change
        success = svs_index_get_num_threads(index, &num_threads, error);
        CATCH_REQUIRE(success);
        CATCH_REQUIRE(num_threads == 2);
        CATCH_REQUIRE(svs_error_ok(error));

        svs_index_free(index);
        svs_index_builder_free(builder);
        svs_algorithm_free(algorithm);
        svs_error_free(error);
    }

    CATCH_SECTION("Invalid Set Num Threads") {
        svs_error_h error = svs_error_create();

        svs_algorithm_h algorithm = svs_algorithm_create_vamana(16, 32, 50, error);
        svs_index_builder_h builder = svs_index_builder_create(
            SVS_DISTANCE_METRIC_EUCLIDEAN, DIMENSION, algorithm, error
        );

        svs_index_h index = svs_index_build(builder, data.data(), NUM_VECTORS, error);
        CATCH_REQUIRE(index != nullptr);

        // Try to set to 0 threads (invalid) - should fail with SVS_ERROR_INVALID_ARGUMENT
        bool success = svs_index_set_num_threads(index, 0, error);
        CATCH_REQUIRE(success == false);
        CATCH_REQUIRE(svs_error_ok(error) == false);
        CATCH_REQUIRE(svs_error_get_code(error) == SVS_ERROR_INVALID_ARGUMENT);

        svs_index_free(index);
        svs_index_builder_free(builder);
        svs_algorithm_free(algorithm);
        svs_error_free(error);
    }
}

CATCH_TEST_CASE("C API Index Memory Management", "[c_api][index][memory]") {
    const size_t NUM_VECTORS = 100;
    const size_t DIMENSION = 32;

    std::vector<float> data;
    generate_test_data(data, NUM_VECTORS, DIMENSION);

    CATCH_SECTION("Memory Accounting Functions") {
        svs_error_h error = svs_error_create();

        // Create algorithm
        svs_algorithm_h algorithm = svs_algorithm_create_vamana(16, 32, 50, error);
        CATCH_REQUIRE(algorithm != nullptr);
        CATCH_REQUIRE(svs_error_ok(error));

        // Create builder
        svs_index_builder_h builder = svs_index_builder_create(
            SVS_DISTANCE_METRIC_EUCLIDEAN, DIMENSION, algorithm, error
        );
        CATCH_REQUIRE(builder != nullptr);
        CATCH_REQUIRE(svs_error_ok(error));

        bool success =
            svs_index_builder_set_threadpool(builder, SVS_THREADPOOL_KIND_NATIVE, 4, error);
        CATCH_REQUIRE(success);
        CATCH_REQUIRE(svs_error_ok(error));

        // Build index
        svs_index_h index = svs_index_build(builder, data.data(), NUM_VECTORS, error);
        CATCH_REQUIRE(index != nullptr);
        CATCH_REQUIRE(svs_error_ok(error));

        // Test get_memory_usage
        size_t memory_usage = 0;
        success = svs_index_get_memory_usage(index, &memory_usage, error);
        CATCH_REQUIRE(success);
        CATCH_REQUIRE(svs_error_ok(error));
        CATCH_REQUIRE(memory_usage > 0);

        // Test get_memory_breakdown
        svs_memory_breakdown_t breakdown = SVS_INIT_MEMORY_BREAKDOWN();
        success = svs_index_get_memory_breakdown(index, &breakdown, error);
        CATCH_REQUIRE(success);
        CATCH_REQUIRE(svs_error_ok(error));
        CATCH_REQUIRE(breakdown.graph_bytes > 0);
        CATCH_REQUIRE(breakdown.data_bytes > 0);
        CATCH_REQUIRE(breakdown.metadata_bytes >= 0);

        // Verify that breakdown.total() == memory_usage
        size_t total =
            breakdown.graph_bytes + breakdown.data_bytes + breakdown.metadata_bytes;
        CATCH_REQUIRE(total == memory_usage);

        // Test null-arg handling for get_memory_usage
        svs_error_h error2 = svs_error_create();
        success = svs_index_get_memory_usage(nullptr, &memory_usage, error2);
        CATCH_REQUIRE(success == false);
        svs_error_free(error2);

        error2 = svs_error_create();
        success = svs_index_get_memory_usage(index, nullptr, error2);
        CATCH_REQUIRE(success == false);
        svs_error_free(error2);

        // Test null-arg handling for get_memory_breakdown
        error2 = svs_error_create();
        success = svs_index_get_memory_breakdown(nullptr, &breakdown, error2);
        CATCH_REQUIRE(success == false);
        svs_error_free(error2);

        error2 = svs_error_create();
        success = svs_index_get_memory_breakdown(index, nullptr, error2);
        CATCH_REQUIRE(success == false);
        svs_error_free(error2);

        svs_index_free(index);
        svs_index_builder_free(builder);
        svs_algorithm_free(algorithm);
        svs_error_free(error);
    }

    CATCH_SECTION("Estimate Memory vs Actual Breakdown") {
        svs_error_h error = svs_error_create();

        // Build an index and compare its actual memory breakdown against the
        // pre-build estimate produced by svs_index_builder_estimate_memory().
        // `storage` may be nullptr to exercise the default (simple float32) storage.
        auto estimate_and_verify = [&](svs_storage_h storage) {
            svs_algorithm_h algorithm = svs_algorithm_create_vamana(16, 32, 50, error);
            CATCH_REQUIRE(algorithm != nullptr);
            CATCH_REQUIRE(svs_error_ok(error));

            svs_index_builder_h builder = svs_index_builder_create(
                SVS_DISTANCE_METRIC_EUCLIDEAN, DIMENSION, algorithm, error
            );
            CATCH_REQUIRE(builder != nullptr);
            CATCH_REQUIRE(svs_error_ok(error));

            bool success = svs_index_builder_set_threadpool(
                builder, SVS_THREADPOOL_KIND_NATIVE, 4, error
            );
            CATCH_REQUIRE(success);
            CATCH_REQUIRE(svs_error_ok(error));

            if (storage != nullptr) {
                success = svs_index_builder_set_storage(builder, storage, error);
                CATCH_REQUIRE(success);
                CATCH_REQUIRE(svs_error_ok(error));
            }

            // Estimate before build.
            svs_memory_breakdown_t estimated = SVS_INIT_MEMORY_BREAKDOWN();
            success =
                svs_index_builder_estimate_memory(builder, NUM_VECTORS, &estimated, error);
            CATCH_REQUIRE(success);
            CATCH_REQUIRE(svs_error_ok(error));
            CATCH_REQUIRE(estimated.graph_bytes > 0);
            CATCH_REQUIRE(estimated.data_bytes > 0);
            CATCH_REQUIRE(estimated.metadata_bytes > 0);

            // Build the index and query the actual breakdown.
            svs_index_h index = svs_index_build(builder, data.data(), NUM_VECTORS, error);
            CATCH_REQUIRE(index != nullptr);
            CATCH_REQUIRE(svs_error_ok(error));

            svs_memory_breakdown_t actual = SVS_INIT_MEMORY_BREAKDOWN();
            success = svs_index_get_memory_breakdown(index, &actual, error);
            CATCH_REQUIRE(success);
            CATCH_REQUIRE(svs_error_ok(error));

            // Allow up to 1% deviation between the pre-build estimate and the
            // actual allocation (compressed storages may add small per-dataset
            // overhead not accounted for by the estimator, and vice versa).
            auto within_1pct = [](size_t estimate, size_t actual_val) {
                if (estimate == actual_val) {
                    return true;
                }
                const auto [smaller, larger] = std::minmax(estimate, actual_val);
                return (larger - smaller) * 100 <= larger;
            };
            CATCH_REQUIRE(within_1pct(estimated.graph_bytes, actual.graph_bytes));
            CATCH_REQUIRE(estimated.data_bytes == actual.data_bytes);
            CATCH_REQUIRE(within_1pct(estimated.data_bytes, actual.data_bytes));
            CATCH_REQUIRE(within_1pct(estimated.metadata_bytes, actual.metadata_bytes));

            svs_index_free(index);
            svs_index_builder_free(builder);
            svs_algorithm_free(algorithm);
        };

        // Default storage (simple float32).
        estimate_and_verify(nullptr);

        // Simple float16 storage.
        {
            svs_storage_h storage = svs_storage_create_simple(SVS_DATA_TYPE_FLOAT16, error);
            CATCH_REQUIRE(check_storage_support(storage, error) == true);
            if (storage != nullptr) {
                estimate_and_verify(storage);
                svs_storage_free(storage);
            }
        }

        // Scalar quantization storage
        {
            svs_storage_h storage = svs_storage_create_sq(SVS_DATA_TYPE_INT8, error);
            CATCH_REQUIRE(check_storage_support(storage, error) == true);
            if (storage != nullptr) {
                estimate_and_verify(storage);
                svs_storage_free(storage);
            }
        }

        // LVQ: primary = int4, residual = int8.
        {
            svs_storage_h storage =
                svs_storage_create_lvq(SVS_DATA_TYPE_INT4, SVS_DATA_TYPE_INT8, error);
            CATCH_REQUIRE(check_storage_support(storage, error) == true);
            if (storage != nullptr) {
                estimate_and_verify(storage);
                svs_storage_free(storage);
            }
        }

        // LeanVec: leanvec_dims = DIMENSION / 2, primary = int4, secondary = int8.
        {
            svs_storage_h storage = svs_storage_create_leanvec(
                DIMENSION / 2, SVS_DATA_TYPE_INT4, SVS_DATA_TYPE_INT8, error
            );
            CATCH_REQUIRE(check_storage_support(storage, error) == true);
            if (storage != nullptr) {
                estimate_and_verify(storage);
                svs_storage_free(storage);
            }
        }

        // LeanVec: leanvec_dims = DIMENSION / 2, primary = int4, secondary = int4.
        {
            svs_storage_h storage = svs_storage_create_leanvec(
                DIMENSION / 2, SVS_DATA_TYPE_INT4, SVS_DATA_TYPE_INT4, error
            );
            CATCH_REQUIRE(check_storage_support(storage, error) == true);
            if (storage != nullptr) {
                estimate_and_verify(storage);
                svs_storage_free(storage);
            }
        }

        svs_error_free(error);
    }

    CATCH_SECTION("Estimate Search Memory") {
        const size_t NUM_QUERIES = 5;
        const size_t K = 10;
        svs_error_h error = svs_error_create();

        svs_algorithm_h algorithm = svs_algorithm_create_vamana(16, 32, 50, error);
        CATCH_REQUIRE(algorithm != nullptr);
        CATCH_REQUIRE(svs_error_ok(error));

        svs_index_builder_h builder = svs_index_builder_create(
            SVS_DISTANCE_METRIC_EUCLIDEAN, DIMENSION, algorithm, error
        );
        CATCH_REQUIRE(builder != nullptr);
        CATCH_REQUIRE(svs_error_ok(error));

        // Basic estimate using the builder's default search parameters.
        size_t default_size = 0;
        bool success = svs_index_builder_estimate_search_memory(
            builder, NUM_QUERIES, K, nullptr, nullptr, &default_size, error
        );
        CATCH_REQUIRE(success);
        CATCH_REQUIRE(svs_error_ok(error));
        CATCH_REQUIRE(default_size > 0);

        // Explicit search parameters yield a valid estimate.
        svs_search_params_h search_params = svs_search_params_create_vamana(50, error);
        CATCH_REQUIRE(search_params != nullptr);
        CATCH_REQUIRE(svs_error_ok(error));
        size_t params_size = 0;
        success = svs_index_builder_estimate_search_memory(
            builder, NUM_QUERIES, K, search_params, nullptr, &params_size, error
        );
        CATCH_REQUIRE(success);
        CATCH_REQUIRE(svs_error_ok(error));
        CATCH_REQUIRE(params_size > 0);

        // A larger search window size requires at least as much memory.
        svs_search_params_h large_params = svs_search_params_create_vamana(100, error);
        CATCH_REQUIRE(large_params != nullptr);
        CATCH_REQUIRE(svs_error_ok(error));
        size_t large_params_size = 0;
        success = svs_index_builder_estimate_search_memory(
            builder, NUM_QUERIES, K, large_params, nullptr, &large_params_size, error
        );
        CATCH_REQUIRE(success);
        CATCH_REQUIRE(svs_error_ok(error));
        CATCH_REQUIRE(large_params_size >= params_size);

        // Requesting more neighbors than the search window size grows the estimate.
        size_t many_neighbors_size = 0;
        success = svs_index_builder_estimate_search_memory(
            builder, NUM_QUERIES, 200, search_params, nullptr, &many_neighbors_size, error
        );
        CATCH_REQUIRE(success);
        CATCH_REQUIRE(svs_error_ok(error));
        CATCH_REQUIRE(many_neighbors_size >= params_size);

        // A buffer capacity above the search window size grows the estimate.
        svs_search_params_h capacity_params = svs_search_params_create_vamana(50, error);
        CATCH_REQUIRE(capacity_params != nullptr);
        CATCH_REQUIRE(
            svs_search_params_vamana_set_buffer_capacity(capacity_params, 400, error)
        );
        size_t capacity_size = 0;
        success = svs_index_builder_estimate_search_memory(
            builder, NUM_QUERIES, K, capacity_params, nullptr, &capacity_size, error
        );
        CATCH_REQUIRE(success);
        CATCH_REQUIRE(svs_error_ok(error));
        CATCH_REQUIRE(capacity_size > params_size);
        svs_search_params_free(capacity_params);

        // The estimate grows if filtering is applied.
        bool (*is_member)(void*, size_t) = [](void*, size_t) { return true; };
        float (*filter_rate)(void*) = [](void*) { return 0.5f; };
        svs_id_filter_interface_ops trivial_ops =
            SVS_INIT_ID_FILTER_OPS((*is_member), (*filter_rate));
        svs_id_filter_interface trivial_filter = SVS_MAKE_INTERFACE(nullptr, trivial_ops);
        size_t filtered_size = 0;
        success = svs_index_builder_estimate_search_memory(
            builder, NUM_QUERIES, K, search_params, &trivial_filter, &filtered_size, error
        );
        CATCH_REQUIRE(success);
        CATCH_REQUIRE(svs_error_ok(error));
        CATCH_REQUIRE(filtered_size >= params_size);

        // Null-argument handling.
        size_t out_size = 0;
        CATCH_REQUIRE(
            svs_index_builder_estimate_search_memory(
                nullptr, NUM_QUERIES, K, nullptr, nullptr, &out_size, error
            ) == false
        );
        CATCH_REQUIRE(svs_error_get_code(error) == SVS_ERROR_INVALID_ARGUMENT);

        CATCH_REQUIRE(
            svs_index_builder_estimate_search_memory(
                builder, NUM_QUERIES, K, nullptr, nullptr, nullptr, error
            ) == false
        );
        CATCH_REQUIRE(svs_error_get_code(error) == SVS_ERROR_INVALID_ARGUMENT);

        CATCH_REQUIRE(
            svs_index_builder_estimate_search_memory(
                builder, 0, K, nullptr, nullptr, &out_size, error
            ) == false
        );
        CATCH_REQUIRE(svs_error_get_code(error) == SVS_ERROR_INVALID_ARGUMENT);

        CATCH_REQUIRE(
            svs_index_builder_estimate_search_memory(
                builder, NUM_QUERIES, 0, nullptr, nullptr, &out_size, error
            ) == false
        );
        CATCH_REQUIRE(svs_error_get_code(error) == SVS_ERROR_INVALID_ARGUMENT);

        svs_search_params_free(large_params);
        svs_search_params_free(search_params);
        svs_index_builder_free(builder);
        svs_algorithm_free(algorithm);
        svs_error_free(error);
    }

    CATCH_SECTION("Allocator Configuration") {
        svs_error_h error = svs_error_create();

        // Each built-in allocator kind must yield a usable index.
        auto build_with_allocator = [&](svs_allocator_kind_t kind) {
            svs_algorithm_h algorithm = svs_algorithm_create_vamana(16, 32, 50, error);
            CATCH_REQUIRE(algorithm != nullptr);
            CATCH_REQUIRE(svs_error_ok(error));

            svs_index_builder_h builder = svs_index_builder_create(
                SVS_DISTANCE_METRIC_EUCLIDEAN, DIMENSION, algorithm, error
            );
            CATCH_REQUIRE(builder != nullptr);
            CATCH_REQUIRE(svs_error_ok(error));

            bool success = svs_index_builder_set_threadpool(
                builder, SVS_THREADPOOL_KIND_NATIVE, 4, error
            );
            CATCH_REQUIRE(success);
            CATCH_REQUIRE(svs_error_ok(error));

            success = svs_index_builder_set_allocator(builder, kind, error);
            CATCH_REQUIRE(success);
            CATCH_REQUIRE(svs_error_ok(error));

            svs_index_h index = svs_index_build(builder, data.data(), NUM_VECTORS, error);
            CATCH_REQUIRE(index != nullptr);
            CATCH_REQUIRE(svs_error_ok(error));

            size_t memory_usage = 0;
            success = svs_index_get_memory_usage(index, &memory_usage, error);
            CATCH_REQUIRE(success);
            CATCH_REQUIRE(memory_usage > 0);

            svs_index_free(index);
            svs_index_builder_free(builder);
            svs_algorithm_free(algorithm);
        };

        build_with_allocator(SVS_ALLOCATOR_KIND_DEFAULT);
        build_with_allocator(SVS_ALLOCATOR_KIND_HUGE_PAGE);

        // Null builder is rejected.
        CATCH_REQUIRE(
            svs_index_builder_set_allocator(nullptr, SVS_ALLOCATOR_KIND_DEFAULT, error) ==
            false
        );
        CATCH_REQUIRE(svs_error_get_code(error) == SVS_ERROR_INVALID_ARGUMENT);

        // Unknown allocator kind is rejected.
        {
            svs_algorithm_h algorithm = svs_algorithm_create_vamana(16, 32, 50, error);
            svs_index_builder_h builder = svs_index_builder_create(
                SVS_DISTANCE_METRIC_EUCLIDEAN, DIMENSION, algorithm, error
            );
            CATCH_REQUIRE(builder != nullptr);
            CATCH_REQUIRE(
                svs_index_builder_set_allocator(
                    builder, static_cast<svs_allocator_kind_t>(999), error
                ) == false
            );
            CATCH_REQUIRE(svs_error_get_code(error) == SVS_ERROR_INVALID_ARGUMENT);
            svs_index_builder_free(builder);
            svs_algorithm_free(algorithm);
        }

        svs_error_free(error);
    }

    CATCH_SECTION("Custom Allocator") {
        svs_error_h error = svs_error_create();

        svs_algorithm_h algorithm = svs_algorithm_create_vamana(16, 32, 50, error);
        CATCH_REQUIRE(algorithm != nullptr);
        CATCH_REQUIRE(svs_error_ok(error));

        svs_index_builder_h builder = svs_index_builder_create(
            SVS_DISTANCE_METRIC_EUCLIDEAN, DIMENSION, algorithm, error
        );
        CATCH_REQUIRE(builder != nullptr);
        CATCH_REQUIRE(svs_error_ok(error));

        bool success =
            svs_index_builder_set_threadpool(builder, SVS_THREADPOOL_KIND_NATIVE, 4, error);
        CATCH_REQUIRE(success);
        CATCH_REQUIRE(svs_error_ok(error));

        // Wire up a memory-tracking custom allocator.
        TrackingAllocator tracker;
        struct svs_allocator_interface_ops alloc_ops = SVS_INIT_ALLOCATOR_OPS(
            tracking_allocator_allocate, tracking_allocator_deallocate
        );
        struct svs_allocator_interface allocator = SVS_MAKE_INTERFACE(&tracker, alloc_ops);

        // Null builder and null allocator are both rejected.
        CATCH_REQUIRE(
            svs_index_builder_set_allocator_custom(nullptr, &allocator, error) == false
        );
        CATCH_REQUIRE(svs_error_get_code(error) == SVS_ERROR_INVALID_ARGUMENT);
        CATCH_REQUIRE(
            svs_index_builder_set_allocator_custom(builder, nullptr, error) == false
        );
        CATCH_REQUIRE(svs_error_get_code(error) == SVS_ERROR_INVALID_ARGUMENT);

        success = svs_index_builder_set_allocator_custom(builder, &allocator, error);
        CATCH_REQUIRE(success);
        CATCH_REQUIRE(svs_error_ok(error));

        // Build the index; both data and graph allocations flow through `tracker`.
        svs_index_h index = svs_index_build(builder, data.data(), NUM_VECTORS, error);
        CATCH_REQUIRE(index != nullptr);
        CATCH_REQUIRE(svs_error_ok(error));

        // The custom allocator must actually have been used.
        CATCH_REQUIRE(tracker.alloc_count > 0);
        CATCH_REQUIRE(tracker.live_bytes > 0);
        CATCH_REQUIRE(tracker.total_bytes >= tracker.live_bytes);

        // Actual memory usage reported by the built index.
        size_t memory_usage = 0;
        success = svs_index_get_memory_usage(index, &memory_usage, error);
        CATCH_REQUIRE(success);
        CATCH_REQUIRE(svs_error_ok(error));

        // For the static Vamana index both the data and the graph are allocated through
        // the builder's allocator, so the bytes still held by the custom allocator must
        // match the graph + data portion of the breakdown (the tiny metadata entry point
        // is not routed through the allocator). The same must hold against the pre-build
        // estimate.
        auto within_1pct = [](size_t a, size_t b) {
            if (a == b) {
                return true;
            }
            const auto [smaller, larger] = std::minmax(a, b);
            return (larger - smaller) * 100 <= larger;
        };
        CATCH_REQUIRE(within_1pct(tracker.live_bytes, memory_usage));

        // Freeing the index returns every tracked byte to the allocator.
        svs_index_free(index);
        CATCH_REQUIRE(tracker.live_bytes == 0);
        CATCH_REQUIRE(tracker.dealloc_count == tracker.alloc_count);

        svs_index_builder_free(builder);
        svs_algorithm_free(algorithm);
        svs_error_free(error);
    }

    CATCH_SECTION("Custom Allocator Failure") {
        svs_error_h error = svs_error_create();

        svs_algorithm_h algorithm = svs_algorithm_create_vamana(16, 32, 50, error);
        CATCH_REQUIRE(algorithm != nullptr);
        CATCH_REQUIRE(svs_error_ok(error));

        svs_index_builder_h builder = svs_index_builder_create(
            SVS_DISTANCE_METRIC_EUCLIDEAN, DIMENSION, algorithm, error
        );
        CATCH_REQUIRE(builder != nullptr);
        CATCH_REQUIRE(svs_error_ok(error));

        bool success = svs_index_builder_set_threadpool(
            builder, SVS_THREADPOOL_KIND_SINGLE_THREAD, 1, error
        );
        CATCH_REQUIRE(success);
        CATCH_REQUIRE(svs_error_ok(error));

        // A custom allocator whose allocate() always fails.
        struct svs_allocator_interface_ops alloc_ops = SVS_INIT_ALLOCATOR_OPS(
            failing_allocator_allocate, failing_allocator_deallocate
        );
        struct svs_allocator_interface allocator = SVS_MAKE_INTERFACE(nullptr, alloc_ops);

        success = svs_index_builder_set_allocator_custom(builder, &allocator, error);
        CATCH_REQUIRE(success);
        CATCH_REQUIRE(svs_error_ok(error));

        // The allocator failure must abort the build and surface as out-of-memory.
        svs_index_h index = svs_index_build(builder, data.data(), NUM_VECTORS, error);
        CATCH_REQUIRE(index == nullptr);
        CATCH_REQUIRE(svs_error_get_code(error) == SVS_ERROR_OUT_OF_MEMORY);

        svs_index_builder_free(builder);
        svs_algorithm_free(algorithm);
        svs_error_free(error);
    }
}

namespace {

// ID filter callback: accepts odd IDs only (~50% selectivity).
bool filter_is_odd(void* /*self*/, size_t id) { return (id % 2) == 1; }

// ID filter callback: accepts IDs strictly below the threshold stored in `self`.
// Used to model a restrictive, low-selectivity filter.
bool filter_below_threshold(void* self, size_t id) {
    return id < *static_cast<const size_t*>(self);
}

// Estimated selectivity callbacks (conservative estimates below true rates).
float filter_rate_odd(void* /*self*/) { return 0.4f; }
float filter_rate_low(void* /*self*/) { return 0.05f; }

// ID filter callback: accepts its first checks, counted in `self`, and rejects the later
// ones, whatever the ID.
const size_t NUM_ACCEPTED_CHECKS = 250;
bool filter_first_checks(void* self, size_t /*id*/) {
    return static_cast<std::atomic<size_t>*>(self)->fetch_add(1) < NUM_ACCEPTED_CHECKS;
}
float filter_rate_half(void* /*self*/) { return 0.5f; }

} // namespace

CATCH_TEST_CASE("C API Filtered Search topK", "[c_api][index][search][filter]") {
    const size_t NUM_VECTORS = 1000;
    const size_t NUM_QUERIES = 5;
    const size_t DIMENSION = 32;
    const size_t K = 10;
    const size_t NUM_THREADS = 4;

    std::vector<float> data;
    std::vector<float> queries;
    generate_random_test_data(data, NUM_VECTORS, DIMENSION, 1);
    generate_random_test_data(queries, NUM_QUERIES, DIMENSION, 2);

    CATCH_SECTION("Normal filter for odd IDs") {
        svs_error_h error = svs_error_create();

        svs_algorithm_h algorithm = svs_algorithm_create_vamana(16, 32, 50, error);
        CATCH_REQUIRE(algorithm != nullptr);

        svs_index_builder_h builder = svs_index_builder_create(
            SVS_DISTANCE_METRIC_EUCLIDEAN, DIMENSION, algorithm, error
        );
        CATCH_REQUIRE(builder != nullptr);

        bool success = svs_index_builder_set_threadpool(
            builder, SVS_THREADPOOL_KIND_NATIVE, NUM_THREADS, error
        );
        CATCH_REQUIRE(success);

        svs_index_h index = svs_index_build(builder, data.data(), NUM_VECTORS, error);
        CATCH_REQUIRE(index != nullptr);
        CATCH_REQUIRE(svs_error_ok(error));

        svs_search_params_h search_params = svs_search_params_create_vamana(50, error);
        CATCH_REQUIRE(search_params != nullptr);

        // ~50% of the IDs pass the filter. Provide a conservative filter_rate estimate
        // (below the true selectivity) so the search is not short-circuited.
        svs_id_filter_interface_ops odd_ops =
            SVS_INIT_ID_FILTER_OPS(filter_is_odd, filter_rate_odd);
        svs_id_filter_interface id_filter = SVS_MAKE_INTERFACE(nullptr, odd_ops);

        svs_search_results_t results = SVS_INIT_SEARCH_RESULTS();
        CATCH_REQUIRE(svs_index_search_topk(
            index,
            queries.data(),
            NUM_QUERIES,
            K,
            &results,
            search_params,
            &id_filter,
            error
        ));
        CATCH_REQUIRE(svs_error_ok(error));
        CATCH_REQUIRE(results.num_queries == NUM_QUERIES);

        for (size_t q = 0; q < NUM_QUERIES; ++q) {
            CATCH_REQUIRE(results.offsets[q + 1] - results.offsets[q] == K);
            for (size_t j = 0; j < K; ++j) {
                size_t idx = results.indices[q * K + j];
                // Every neighbor must be a valid, in-range odd ID.
                CATCH_REQUIRE(idx != static_cast<size_t>(-1));
                CATCH_REQUIRE(idx < NUM_VECTORS);
                CATCH_REQUIRE((idx % 2) == 1);
                // Distances must be finite and non-decreasing.
                CATCH_REQUIRE(std::isfinite(results.distances[q * K + j]));
                if (j > 0) {
                    CATCH_REQUIRE(
                        results.distances[q * K + j] >= results.distances[q * K + j - 1]
                    );
                }
            }
        }

        svs_search_results_free(&results);
        svs_search_params_free(search_params);
        svs_index_free(index);
        svs_index_builder_free(builder);
        svs_algorithm_free(algorithm);
        svs_error_free(error);
    }

    CATCH_SECTION("Low-rate (restrictive) filter") {
        svs_error_h error = svs_error_create();

        svs_algorithm_h algorithm = svs_algorithm_create_vamana(16, 32, 50, error);
        CATCH_REQUIRE(algorithm != nullptr);

        svs_index_builder_h builder = svs_index_builder_create(
            SVS_DISTANCE_METRIC_EUCLIDEAN, DIMENSION, algorithm, error
        );
        CATCH_REQUIRE(builder != nullptr);

        bool success = svs_index_builder_set_threadpool(
            builder, SVS_THREADPOOL_KIND_NATIVE, NUM_THREADS, error
        );
        CATCH_REQUIRE(success);

        svs_index_h index = svs_index_build(builder, data.data(), NUM_VECTORS, error);
        CATCH_REQUIRE(index != nullptr);
        CATCH_REQUIRE(svs_error_ok(error));

        svs_search_params_h search_params = svs_search_params_create_vamana(100, error);
        CATCH_REQUIRE(search_params != nullptr);

        // Only the lowest 10% of the IDs pass the filter. Provide a conservative
        // filter_rate (below the true selectivity) so the search keeps iterating instead
        // of giving up early.
        size_t max_valid_id = NUM_VECTORS / 10;
        svs_id_filter_interface_ops low_ops =
            SVS_INIT_ID_FILTER_OPS(filter_below_threshold, filter_rate_low);
        svs_id_filter_interface id_filter = SVS_MAKE_INTERFACE(&max_valid_id, low_ops);

        svs_search_results_t results = SVS_INIT_SEARCH_RESULTS();
        CATCH_REQUIRE(svs_index_search_topk(
            index,
            queries.data(),
            NUM_QUERIES,
            K,
            &results,
            search_params,
            &id_filter,
            error
        ));
        CATCH_REQUIRE(svs_error_ok(error));
        CATCH_REQUIRE(results.num_queries == NUM_QUERIES);

        size_t total_found = 0;
        for (size_t q = 0; q < NUM_QUERIES; ++q) {
            const size_t* indices = nullptr;
            const float* distances = nullptr;
            size_t num_neighbors = 0;
            svs_search_results_row(&results, q, &indices, &distances, &num_neighbors);
            CATCH_REQUIRE(num_neighbors > 0);
            CATCH_REQUIRE(num_neighbors <= K);
            for (size_t j = 0; j < num_neighbors; ++j) {
                size_t idx = indices[j];
                // Padding (unspecified) entries are allowed for a restrictive filter, but
                // any specified neighbor must pass the filter predicate.
                if (idx != static_cast<size_t>(-1)) {
                    CATCH_REQUIRE(idx < max_valid_id);
                    CATCH_REQUIRE(std::isfinite(distances[j]));
                    ++total_found;
                }
            }
        }
        // The restrictive filter still has plenty of matching vectors, so the search must
        // return at least some valid neighbors.
        CATCH_REQUIRE(total_found > 0);

        svs_search_results_free(&results);
        svs_search_params_free(search_params);
        svs_index_free(index);
        svs_index_builder_free(builder);
        svs_algorithm_free(algorithm);
        svs_error_free(error);
    }

    CATCH_SECTION("Filter rate above the hit rate seen during the search") {
        svs_error_h error = svs_error_create();

        svs_algorithm_h algorithm = svs_algorithm_create_vamana(16, 32, 50, error);
        CATCH_REQUIRE(algorithm != nullptr);

        svs_index_builder_h builder = svs_index_builder_create(
            SVS_DISTANCE_METRIC_EUCLIDEAN, DIMENSION, algorithm, error
        );
        CATCH_REQUIRE(builder != nullptr);

        bool success = svs_index_builder_set_threadpool(
            builder, SVS_THREADPOOL_KIND_NATIVE, NUM_THREADS, error
        );
        CATCH_REQUIRE(success);

        svs_index_h index = svs_index_build(builder, data.data(), NUM_VECTORS, error);
        CATCH_REQUIRE(index != nullptr);
        CATCH_REQUIRE(svs_error_ok(error));

        svs_search_params_h search_params = svs_search_params_create_vamana(50, error);
        CATCH_REQUIRE(search_params != nullptr);

        // The filter accepts the first checks of the search, which then sees the hit rate
        // fall below the filter_rate estimate.
        std::atomic<size_t> filter_checks{0};
        svs_id_filter_interface_ops first_ops =
            SVS_INIT_ID_FILTER_OPS(filter_first_checks, filter_rate_half);
        svs_id_filter_interface id_filter = SVS_MAKE_INTERFACE(&filter_checks, first_ops);

        // The hit rate stops the search: the call fails and the rows keep the neighbors
        // found until then.
        svs_search_results_t results = SVS_INIT_SEARCH_RESULTS();
        CATCH_REQUIRE_FALSE(svs_index_search_topk(
            index,
            queries.data(),
            NUM_QUERIES,
            K,
            &results,
            search_params,
            &id_filter,
            error
        ));
        CATCH_REQUIRE(svs_error_get_code(error) == SVS_ERROR_FILTER_TOO_STRICT);
        CATCH_REQUIRE(
            std::string(svs_error_get_message(error)) ==
            "Search stopped: filter hit rate below filter_rate"
        );
        CATCH_REQUIRE(results.num_queries == NUM_QUERIES);

        // The search gave up long before it had checked every vector for every query.
        CATCH_REQUIRE(filter_checks > NUM_ACCEPTED_CHECKS);
        CATCH_REQUIRE(filter_checks < NUM_QUERIES * NUM_VECTORS / 2);
        for (size_t q = 0; q < NUM_QUERIES; ++q) {
            CATCH_REQUIRE(results.offsets[q + 1] - results.offsets[q] <= K);
        }

        svs_search_results_free(&results);
        svs_search_params_free(search_params);
        svs_index_free(index);
        svs_index_builder_free(builder);
        svs_algorithm_free(algorithm);
        svs_error_free(error);
    }
}

namespace {
// ID filter callback: accepts the IDs flagged in the `std::vector<bool>` stored in `self`.
bool filter_in_set(void* self, size_t id) {
    const auto& accepted = *static_cast<const std::vector<bool>*>(self);
    return id < accepted.size() && accepted[id];
}
float filter_rate_40(void* /*self*/) { return 0.4f; }
float filter_rate_none(void* /*self*/) { return 0.0f; }
} // namespace

CATCH_TEST_CASE(
    "C API Filtered Search stops early on a low hit rate", "[c_api][index][search][filter]"
) {
    const size_t NUM_VECTORS = 1000;
    const size_t DIMENSION = 32;
    const size_t K = 10;
    const size_t NUM_NEAR = 3;

    std::mt19937 rng(7);
    std::uniform_real_distribution<float> uniform(-1.0f, 1.0f);
    std::vector<float> data(NUM_VECTORS * DIMENSION);
    std::vector<float> query(DIMENSION);
    for (auto& x : data) {
        x = uniform(rng);
    }
    for (auto& x : query) {
        x = uniform(rng);
    }

    // Rank the vectors by exact distance to the query. The filter accepts the NUM_NEAR
    // nearest and the farthest 60%: random sampling sees a ~60% pass rate (above the
    // 40% filter_rate), but nearly all of the query's nearest neighbors are rejected, so
    // the hit rate seen while searching falls below the filter_rate.
    std::vector<size_t> order(NUM_VECTORS);
    std::iota(order.begin(), order.end(), size_t{0});
    auto dist2 = [&](size_t id) {
        float d = 0;
        for (size_t j = 0; j < DIMENSION; ++j) {
            const float diff = data[id * DIMENSION + j] - query[j];
            d += diff * diff;
        }
        return d;
    };
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        return dist2(a) < dist2(b);
    });
    std::vector<bool> accepted(NUM_VECTORS, false);
    for (size_t r = 0; r < NUM_NEAR; ++r) {
        accepted[order[r]] = true;
    }
    for (size_t r = NUM_VECTORS * 4 / 10; r < NUM_VECTORS; ++r) {
        accepted[order[r]] = true;
    }

    svs_error_h error = svs_error_create();
    svs_algorithm_h algorithm = svs_algorithm_create_vamana(16, 32, 100, error);
    svs_index_builder_h builder = svs_index_builder_create(
        SVS_DISTANCE_METRIC_EUCLIDEAN, DIMENSION, algorithm, error
    );
    CATCH_REQUIRE(
        svs_index_builder_set_threadpool(builder, SVS_THREADPOOL_KIND_NATIVE, 4, error)
    );
    svs_index_h index = svs_index_build(builder, data.data(), NUM_VECTORS, error);
    CATCH_REQUIRE(index != nullptr);
    svs_search_params_h params = svs_search_params_create_vamana(100, error);

    auto run = [&](bool with_rate, svs_search_results_t* results) -> bool {
        svs_id_filter_interface_ops ops =
            with_rate ? svs_id_filter_interface_ops(
                            SVS_INIT_ID_FILTER_OPS(filter_in_set, filter_rate_40)
                        )
                      : svs_id_filter_interface_ops(
                            SVS_INIT_ID_FILTER_OPS(filter_in_set, filter_rate_none)
                        );
        svs_id_filter_interface filter = SVS_MAKE_INTERFACE(&accepted, ops);
        return svs_index_search_topk(
            index, query.data(), 1, K, results, params, &filter, error
        );
    };

    // Without a filter_rate the search keeps going until it has K hits.
    svs_search_results_t full = SVS_INIT_SEARCH_RESULTS();
    CATCH_REQUIRE(run(false, &full));
    CATCH_REQUIRE(full.total_results == K);
    svs_search_results_free(&full);

    // With filter_rate 0.4 the hit-rate check stops the search early: the hits found so
    // far are returned, at most K and not necessarily the nearest, and the call reports
    // SVS_ERROR_FILTER_TOO_STRICT, not the SVS_ERROR_CANCELLED of a cancel interface.
    svs_search_results_t partial = SVS_INIT_SEARCH_RESULTS();
    CATCH_REQUIRE_FALSE(run(true, &partial));
    CATCH_REQUIRE(svs_error_get_code(error) == SVS_ERROR_FILTER_TOO_STRICT);
    CATCH_REQUIRE(
        std::string(svs_error_get_message(error)) ==
        "Search stopped: filter hit rate below filter_rate"
    );
    CATCH_REQUIRE(partial.offsets[1] == partial.total_results);
    CATCH_REQUIRE(partial.total_results > 0);
    CATCH_REQUIRE(partial.total_results <= K);
    for (size_t i = 0; i < partial.total_results; ++i) {
        CATCH_REQUIRE(partial.indices[i] < NUM_VECTORS);
        CATCH_REQUIRE(accepted[partial.indices[i]]);
    }
    svs_search_results_free(&partial);

    svs_search_params_free(params);
    svs_index_free(index);
    svs_index_builder_free(builder);
    svs_algorithm_free(algorithm);
    svs_error_free(error);
}

namespace {
// Cancel interface state: counts its polls and returns true from poll number
// `cancel_after` + 1.
struct CancelState {
    std::atomic<size_t> calls{0};
    size_t cancel_after = static_cast<size_t>(-1);
};

bool cancel_after_polls(void* self) {
    auto* state = static_cast<CancelState*>(self);
    return state->calls.fetch_add(1) >= state->cancel_after;
}
} // namespace

CATCH_TEST_CASE("C API Search Cancel Interface", "[c_api][index][search][cancel]") {
    const size_t NUM_VECTORS = 1000;
    const size_t NUM_QUERIES = 5;
    const size_t DIMENSION = 32;
    const size_t K = 10;
    const size_t INVALID_ID = static_cast<size_t>(-1);

    // Random data: the periodic generate_test_data() pattern has duplicate vectors, which
    // starves a filtered search.
    std::mt19937 rng(1);
    std::uniform_real_distribution<float> uniform(-1.0f, 1.0f);
    std::vector<float> data(NUM_VECTORS * DIMENSION);
    std::vector<float> queries(NUM_QUERIES * DIMENSION);
    for (auto& x : data) {
        x = uniform(rng);
    }
    for (auto& x : queries) {
        x = uniform(rng);
    }

    svs_error_h error = svs_error_create();
    svs_algorithm_h algorithm = svs_algorithm_create_vamana(16, 32, 100, error);
    svs_index_builder_h builder = svs_index_builder_create(
        SVS_DISTANCE_METRIC_EUCLIDEAN, DIMENSION, algorithm, error
    );
    CATCH_REQUIRE(
        svs_index_builder_set_threadpool(builder, SVS_THREADPOOL_KIND_NATIVE, 4, error)
    );
    svs_search_params_h params = svs_search_params_create_vamana(100, error);
    svs_id_filter_interface_ops odd_ops =
        SVS_INIT_ID_FILTER_OPS(filter_is_odd, filter_rate_odd);
    svs_id_filter_interface odd_filter = SVS_MAKE_INTERFACE(nullptr, odd_ops);
    svs_cancel_ops_t cancel_ops = SVS_INIT_CANCEL_OPS(cancel_after_polls);

    auto set_cancel = [&](CancelState* state) {
        svs_cancel_t cancel = SVS_MAKE_INTERFACE(state, cancel_ops);
        CATCH_REQUIRE(svs_search_params_set_cancel(params, state ? &cancel : nullptr, error)
        );
    };

    // Runs the cancel checks on one search: `search(results)` runs it, its rows hold at
    // most `max_row` neighbors closer than `radius`, and `live(id)` says whether `id` may
    // be returned.
    auto check_search = [&](auto search, size_t max_row, float radius, auto live) {
        svs_search_results_t expected = SVS_INIT_SEARCH_RESULTS();
        CATCH_REQUIRE(search(&expected));
        CATCH_REQUIRE(expected.total_results > 0);

        // An interface that never fires, or none, gives the same results.
        CancelState never;
        for (CancelState* state : {&never, static_cast<CancelState*>(nullptr)}) {
            set_cancel(state);
            svs_search_results_t results = SVS_INIT_SEARCH_RESULTS();
            CATCH_REQUIRE(search(&results));
            CATCH_REQUIRE(results.total_results == expected.total_results);
            for (size_t i = 0; i < expected.total_results; ++i) {
                CATCH_REQUIRE(results.indices[i] == expected.indices[i]);
                CATCH_REQUIRE(results.distances[i] == expected.distances[i]);
            }
            svs_search_results_free(&results);
        }
        CATCH_REQUIRE(never.calls.load() > 0);

        // Cancelled before the search starts: no results.
        CancelState always;
        always.cancel_after = 0;
        set_cancel(&always);
        svs_search_results_t results = SVS_INIT_SEARCH_RESULTS();
        CATCH_REQUIRE_FALSE(search(&results));
        CATCH_REQUIRE(svs_error_get_code(error) == SVS_ERROR_CANCELLED);
        CATCH_REQUIRE(
            std::string(svs_error_get_message(error)) == "Search cancelled by callback"
        );
        CATCH_REQUIRE(results.total_results == 0);
        svs_search_results_free(&results);

        // Cancelled in the middle: only live IDs, never the invalid-neighbor marker.
        CancelState mid;
        mid.cancel_after = never.calls.load() / 2;
        set_cancel(&mid);
        results = SVS_INIT_SEARCH_RESULTS();
        CATCH_REQUIRE_FALSE(search(&results));
        CATCH_REQUIRE(svs_error_get_code(error) == SVS_ERROR_CANCELLED);
        CATCH_REQUIRE(results.total_results > 0);
        CATCH_REQUIRE(results.offsets[NUM_QUERIES] == results.total_results);
        for (size_t q = 0; q < NUM_QUERIES; ++q) {
            CATCH_REQUIRE(results.offsets[q + 1] - results.offsets[q] <= max_row);
        }
        for (size_t i = 0; i < results.total_results; ++i) {
            CATCH_REQUIRE(results.indices[i] != INVALID_ID);
            CATCH_REQUIRE(live(results.indices[i]));
            CATCH_REQUIRE(results.distances[i] < radius);
        }
        svs_search_results_free(&results);
        svs_search_results_free(&expected);
        set_cancel(nullptr);
    };

    // Runs the cancel checks on `index` for TopK and range search.
    auto check = [&](svs_index_h index, svs_id_filter_i filter, auto live) {
        auto topk = [&](svs_search_results_t* results) {
            return svs_index_search_topk(
                index, queries.data(), NUM_QUERIES, K, results, params, filter, error
            );
        };
        check_search(topk, K, std::numeric_limits<float>::infinity(), live);

        // A radius that holds the TopK neighbors of every query, so no row is empty.
        svs_search_results_t nearest = SVS_INIT_SEARCH_RESULTS();
        CATCH_REQUIRE(topk(&nearest));
        const float farthest =
            *std::max_element(nearest.distances, nearest.distances + nearest.total_results);
        const float radius = farthest * 1.01f;
        svs_search_results_free(&nearest);
        auto range = [&](svs_search_results_t* results) {
            const bool ok = svs_index_search_range(
                index,
                queries.data(),
                NUM_QUERIES,
                radius,
                2 * K,
                results,
                params,
                filter,
                error
            );
            // A cancelled range search keeps its rows sorted.
            for (size_t q = 0; q < NUM_QUERIES; ++q) {
                CATCH_REQUIRE(std::is_sorted(
                    results->distances + results->offsets[q],
                    results->distances + results->offsets[q + 1]
                ));
            }
            return ok;
        };
        check_search(range, 2 * K, radius, live);
    };

    CATCH_SECTION("Static index") {
        svs_index_h index = svs_index_build(builder, data.data(), NUM_VECTORS, error);
        CATCH_REQUIRE(index != nullptr);
        check(index, nullptr, [&](size_t id) { return id < NUM_VECTORS; });
        svs_index_free(index);
    }

    CATCH_SECTION("Static index, filtered") {
        svs_index_h index = svs_index_build(builder, data.data(), NUM_VECTORS, error);
        CATCH_REQUIRE(index != nullptr);
        check(index, &odd_filter, [&](size_t id) { return id < NUM_VECTORS && id % 2; });
        svs_index_free(index);
    }

    CATCH_SECTION("Dynamic index with deletions") {
        // Row i has external ID 5000 + i; every 5th vector is deleted.
        std::vector<size_t> ids(NUM_VECTORS);
        std::iota(ids.begin(), ids.end(), size_t{5000});
        svs_index_h index = svs_index_build_dynamic(
            builder, data.data(), ids.data(), NUM_VECTORS, 1024 * 1024, error
        );
        CATCH_REQUIRE(index != nullptr);
        std::vector<size_t> deleted;
        for (size_t i = 0; i < NUM_VECTORS; i += 5) {
            deleted.push_back(ids[i]);
        }
        CATCH_REQUIRE(svs_index_dynamic_delete_points(
            index, deleted.data(), deleted.size(), nullptr, error
        ));
        check(index, nullptr, [&](size_t id) {
            return id >= 5000 && id < 5000 + NUM_VECTORS && (id - 5000) % 5 != 0;
        });
        svs_index_free(index);
    }

    CATCH_SECTION("Dynamic index with deletions, filtered") {
        // Row i has external ID 5000 + i; every 5th vector is deleted, odd IDs pass.
        std::vector<size_t> ids(NUM_VECTORS);
        std::iota(ids.begin(), ids.end(), size_t{5000});
        svs_index_h index = svs_index_build_dynamic(
            builder, data.data(), ids.data(), NUM_VECTORS, 1024 * 1024, error
        );
        CATCH_REQUIRE(index != nullptr);
        std::vector<size_t> deleted;
        for (size_t i = 0; i < NUM_VECTORS; i += 5) {
            deleted.push_back(ids[i]);
        }
        CATCH_REQUIRE(svs_index_dynamic_delete_points(
            index, deleted.data(), deleted.size(), nullptr, error
        ));
        check(index, &odd_filter, [&](size_t id) {
            return id >= 5000 && id < 5000 + NUM_VECTORS && (id - 5000) % 5 != 0 && id % 2;
        });
        svs_index_free(index);
    }

    CATCH_SECTION("FINE_GRAIN index: invalid call reports its own error, not CANCELLED") {
        std::vector<size_t> ids(NUM_VECTORS);
        std::iota(ids.begin(), ids.end(), size_t{5000});
        svs_dynamic_index_params_t dyn_params = SVS_INIT_DYNAMIC_INDEX_PARAMS();
        dyn_params.blocksize_bytes = 1024 * 1024;
        dyn_params.sync_kind = SVS_SYNC_KIND_FINE_GRAIN;
        svs_index_h index = svs_index_build_dynamic_ex(
            builder, data.data(), ids.data(), NUM_VECTORS, &dyn_params, error
        );
        CATCH_REQUIRE(index != nullptr);

        CancelState always;
        always.cancel_after = 0;
        svs_cancel_t cancel = SVS_MAKE_INTERFACE(&always, cancel_ops);
        CATCH_REQUIRE(svs_search_params_set_cancel(params, &cancel, error));

        const float radius = 1.0f;
        // More than one query is not supported: NOT_IMPLEMENTED even though the
        // interface already fires.
        svs_search_results_t results = SVS_INIT_SEARCH_RESULTS();
        CATCH_REQUIRE_FALSE(svs_index_search_topk(
            index, queries.data(), NUM_QUERIES, K, &results, params, nullptr, error
        ));
        CATCH_REQUIRE(svs_error_get_code(error) == SVS_ERROR_NOT_IMPLEMENTED);
        CATCH_REQUIRE_FALSE(svs_index_search_range(
            index, queries.data(), NUM_QUERIES, radius, 0, &results, params, nullptr, error
        ));
        CATCH_REQUIRE(svs_error_get_code(error) == SVS_ERROR_NOT_IMPLEMENTED);
        svs_search_results_free(&results);

        // A valid single-query call is cancelled.
        results = SVS_INIT_SEARCH_RESULTS();
        CATCH_REQUIRE_FALSE(svs_index_search_topk(
            index, queries.data(), 1, K, &results, params, nullptr, error
        ));
        CATCH_REQUIRE(svs_error_get_code(error) == SVS_ERROR_CANCELLED);
        CATCH_REQUIRE(results.total_results == 0);
        CATCH_REQUIRE_FALSE(svs_index_search_range(
            index, queries.data(), 1, radius, 0, &results, params, nullptr, error
        ));
        CATCH_REQUIRE(svs_error_get_code(error) == SVS_ERROR_CANCELLED);
        CATCH_REQUIRE(results.total_results == 0);
        svs_search_results_free(&results);

        CATCH_REQUIRE(svs_search_params_set_cancel(params, nullptr, error));
        svs_index_free(index);
    }

    CATCH_SECTION("Cancelled and a too strict filter: CANCELLED is reported") {
        svs_index_h index = svs_index_build(builder, data.data(), NUM_VECTORS, error);
        CATCH_REQUIRE(index != nullptr);
        // 1% of the IDs pass, against an estimate of 40%: the hit rate stops both
        // searches.
        size_t threshold = NUM_VECTORS / 100;
        svs_id_filter_interface_ops strict_ops =
            SVS_INIT_ID_FILTER_OPS(filter_below_threshold, filter_rate_odd);
        svs_id_filter_interface strict = SVS_MAKE_INTERFACE(&threshold, strict_ops);
        auto topk = [&](svs_search_results_t* results) {
            return svs_index_search_topk(
                index, queries.data(), NUM_QUERIES, K, results, params, &strict, error
            );
        };
        auto range = [&](svs_search_results_t* results) {
            return svs_index_search_range(
                index,
                queries.data(),
                NUM_QUERIES,
                100.0f,
                0,
                results,
                params,
                &strict,
                error
            );
        };
        for (auto search :
             {std::function<bool(svs_search_results_t*)>(topk),
              std::function<bool(svs_search_results_t*)>(range)}) {
            svs_search_results_t results = SVS_INIT_SEARCH_RESULTS();
            CATCH_REQUIRE_FALSE(search(&results));
            CATCH_REQUIRE(svs_error_get_code(error) == SVS_ERROR_FILTER_TOO_STRICT);

            CancelState always;
            always.cancel_after = 0;
            set_cancel(&always);
            CATCH_REQUIRE_FALSE(search(&results));
            CATCH_REQUIRE(svs_error_get_code(error) == SVS_ERROR_CANCELLED);
            CATCH_REQUIRE(results.total_results == 0);
            set_cancel(nullptr);
            svs_search_results_free(&results);
        }
        svs_index_free(index);
    }

    // No cancel: with fewer live points than k, each row holds exactly those points (no
    // invalid-neighbor marker).
    auto check_short = [&](svs_index_h index, size_t live, size_t first_id) {
        svs_search_results_t results = SVS_INIT_SEARCH_RESULTS();
        CATCH_REQUIRE(svs_index_search_topk(
            index, queries.data(), NUM_QUERIES, K, &results, params, nullptr, error
        ));
        CATCH_REQUIRE(results.total_results == NUM_QUERIES * live);
        for (size_t q = 0; q < NUM_QUERIES; ++q) {
            CATCH_REQUIRE(results.offsets[q + 1] - results.offsets[q] == live);
            std::set<size_t> seen;
            for (size_t i = results.offsets[q]; i < results.offsets[q + 1]; ++i) {
                CATCH_REQUIRE(results.indices[i] != INVALID_ID);
                CATCH_REQUIRE(results.indices[i] >= first_id);
                CATCH_REQUIRE(results.indices[i] < first_id + live);
                seen.insert(results.indices[i]);
            }
            CATCH_REQUIRE(seen.size() == live);
        }
        svs_search_results_free(&results);
    };

    CATCH_SECTION("Static index with fewer vectors than k") {
        svs_index_h index = svs_index_build(builder, data.data(), 5, error);
        CATCH_REQUIRE(index != nullptr);
        check_short(index, 5, 0);
        svs_index_free(index);
    }

    CATCH_SECTION("Dynamic index with fewer live points than k") {
        std::vector<size_t> ids(NUM_VECTORS);
        std::iota(ids.begin(), ids.end(), size_t{5000});
        svs_index_h index = svs_index_build_dynamic(
            builder, data.data(), ids.data(), NUM_VECTORS, 1024 * 1024, error
        );
        CATCH_REQUIRE(index != nullptr);
        CATCH_REQUIRE(svs_index_dynamic_delete_points(
            index, ids.data() + 5, NUM_VECTORS - 5, nullptr, error
        ));
        check_short(index, 5, 5000);
        svs_index_free(index);
    }

    svs_search_params_free(params);
    svs_index_builder_free(builder);
    svs_algorithm_free(algorithm);
    svs_error_free(error);
}

CATCH_TEST_CASE("C API Index IDs and Filter Hit Rate Check", "[c_api][index][filter]") {
    const size_t NUM_VECTORS = 200;
    const size_t DIMENSION = 16;
    // Marks buffer slots the call must not write.
    const size_t INVALID_TEST_ID = static_cast<size_t>(-1);
    std::vector<float> data;
    generate_random_test_data(data, NUM_VECTORS, DIMENSION, 3);

    svs_error_h error = svs_error_create();
    svs_algorithm_h algorithm = svs_algorithm_create_vamana(16, 32, 50, error);
    svs_index_builder_h builder = svs_index_builder_create(
        SVS_DISTANCE_METRIC_EUCLIDEAN, DIMENSION, algorithm, error
    );
    CATCH_REQUIRE(builder != nullptr);

    // Reads every ID of `index` and checks them against `want`, in any order.
    auto check_ids = [&](svs_index_h index, std::vector<size_t> want) {
        size_t size = 0;
        CATCH_REQUIRE(svs_index_get_size(index, &size, error));
        CATCH_REQUIRE(size == want.size());

        // Too small a buffer: nothing written, the size needed reported.
        std::vector<size_t> ids(size, INVALID_TEST_ID);
        size_t out_size = 0;
        CATCH_REQUIRE_FALSE(
            svs_index_get_all_ids(index, ids.data(), size - 1, &out_size, error)
        );
        CATCH_REQUIRE(svs_error_get_code(error) == SVS_ERROR_INVALID_ARGUMENT);
        CATCH_REQUIRE(out_size == size);
        CATCH_REQUIRE(std::count(ids.begin(), ids.end(), INVALID_TEST_ID) == size);

        // A larger buffer than needed is fine.
        ids.resize(size + 1, INVALID_TEST_ID);
        CATCH_REQUIRE(svs_index_get_all_ids(index, ids.data(), ids.size(), &out_size, error)
        );
        CATCH_REQUIRE(out_size == size);
        CATCH_REQUIRE(ids[size] == INVALID_TEST_ID);
        ids.resize(size);
        std::sort(ids.begin(), ids.end());
        std::sort(want.begin(), want.end());
        CATCH_REQUIRE(ids == want);
    };

    CATCH_SECTION("Static index") {
        svs_index_h index = svs_index_build(builder, data.data(), NUM_VECTORS, error);
        CATCH_REQUIRE(index != nullptr);
        std::vector<size_t> want(NUM_VECTORS);
        std::iota(want.begin(), want.end(), size_t{0});
        check_ids(index, want);

        // Invalid arguments.
        size_t out_size = 0;
        size_t id = 0;
        CATCH_REQUIRE_FALSE(svs_index_get_all_ids(nullptr, &id, 1, &out_size, error));
        CATCH_REQUIRE(svs_error_get_code(error) == SVS_ERROR_INVALID_ARGUMENT);
        CATCH_REQUIRE_FALSE(svs_index_get_all_ids(index, &id, 1, nullptr, error));
        CATCH_REQUIRE(svs_error_get_code(error) == SVS_ERROR_INVALID_ARGUMENT);
        CATCH_REQUIRE_FALSE(svs_index_get_all_ids(index, nullptr, 1, &out_size, error));
        CATCH_REQUIRE(svs_error_get_code(error) == SVS_ERROR_INVALID_ARGUMENT);
        // With no buffer at all, the call reports the size needed.
        CATCH_REQUIRE_FALSE(svs_index_get_all_ids(index, nullptr, 0, &out_size, error));
        CATCH_REQUIRE(svs_error_get_code(error) == SVS_ERROR_INVALID_ARGUMENT);
        CATCH_REQUIRE(out_size == NUM_VECTORS);
        svs_index_free(index);
    }

    for (auto sync_kind : {SVS_SYNC_KIND_NONE, SVS_SYNC_KIND_FINE_GRAIN}) {
        CATCH_DYNAMIC_SECTION("Dynamic index with deletions, sync kind " << sync_kind) {
            // Row i has external ID 3000 + 2 * i; every 3rd vector is deleted.
            std::vector<size_t> ids(NUM_VECTORS);
            for (size_t i = 0; i < NUM_VECTORS; ++i) {
                ids[i] = 3000 + 2 * i;
            }
            svs_dynamic_index_params_t dyn_params = SVS_INIT_DYNAMIC_INDEX_PARAMS();
            dyn_params.blocksize_bytes = 1024 * 1024;
            dyn_params.sync_kind = sync_kind;
            svs_index_h index = svs_index_build_dynamic_ex(
                builder, data.data(), ids.data(), NUM_VECTORS, &dyn_params, error
            );
            CATCH_REQUIRE(index != nullptr);
            std::vector<size_t> want;
            for (size_t i = 0; i < NUM_VECTORS; ++i) {
                if (i % 3 == 0) {
                    CATCH_REQUIRE(
                        svs_index_dynamic_delete_points(index, &ids[i], 1, nullptr, error)
                    );
                } else {
                    want.push_back(ids[i]);
                }
            }
            check_ids(index, want);
            svs_index_free(index);
        }
    }

    CATCH_SECTION("Filter hit rate check") {
        std::vector<size_t> odd_ids;
        std::vector<size_t> even_ids;
        for (size_t id = 0; id < 400; ++id) {
            (id % 2 ? odd_ids : even_ids).push_back(id);
        }
        std::vector<size_t> half_ids(400);
        std::iota(half_ids.begin(), half_ids.end(), size_t{0});

        // filter_rate_odd estimates 40% for a filter that passes the odd IDs.
        svs_id_filter_interface_ops odd_ops =
            SVS_INIT_ID_FILTER_OPS(filter_is_odd, filter_rate_odd);
        svs_id_filter_interface odd = SVS_MAKE_INTERFACE(nullptr, odd_ops);
        CATCH_REQUIRE(
            svs_id_filter_hit_rate_sufficient(&odd, odd_ids.data(), odd_ids.size())
        );
        CATCH_REQUIRE(
            svs_id_filter_hit_rate_sufficient(&odd, half_ids.data(), half_ids.size())
        );
        CATCH_REQUIRE_FALSE(
            svs_id_filter_hit_rate_sufficient(&odd, even_ids.data(), even_ids.size())
        );
        // No IDs: nothing to judge.
        CATCH_REQUIRE(svs_id_filter_hit_rate_sufficient(&odd, nullptr, 0));

        // A rate equal to the estimate is enough.
        svs_id_filter_interface_ops half_ops =
            SVS_INIT_ID_FILTER_OPS(filter_is_odd, filter_rate_half);
        svs_id_filter_interface half = SVS_MAKE_INTERFACE(nullptr, half_ops);
        CATCH_REQUIRE(
            svs_id_filter_hit_rate_sufficient(&half, half_ids.data(), half_ids.size())
        );

        // Without an estimate, any rate is enough.
        svs_id_filter_interface_ops no_rate_ops = SVS_INIT_ID_FILTER_OPS(filter_is_odd);
        svs_id_filter_interface no_rate = SVS_MAKE_INTERFACE(nullptr, no_rate_ops);
        CATCH_REQUIRE(
            svs_id_filter_hit_rate_sufficient(&no_rate, even_ids.data(), even_ids.size())
        );
    }

    svs_index_builder_free(builder);
    svs_algorithm_free(algorithm);
    svs_error_free(error);
}

CATCH_TEST_CASE("C API Index Dimension", "[c_api][index][dimension]") {
    const size_t NUM_VECTORS = 200;
    const size_t DIMENSION = 16;
    std::vector<float> data;
    generate_random_test_data(data, NUM_VECTORS, DIMENSION, 5);

    svs_error_h error = svs_error_create();
    svs_algorithm_h algorithm = svs_algorithm_create_vamana(16, 32, 50, error);
    svs_index_builder_h builder = svs_index_builder_create(
        SVS_DISTANCE_METRIC_EUCLIDEAN, DIMENSION, algorithm, error
    );
    CATCH_REQUIRE(builder != nullptr);

    auto check_dimension = [&](svs_index_h index) {
        CATCH_REQUIRE(index != nullptr);
        // A value the call must overwrite.
        size_t dimension = 0;
        CATCH_REQUIRE(svs_index_get_dimension(index, &dimension, error));
        CATCH_REQUIRE(svs_error_ok(error));
        CATCH_REQUIRE(dimension == DIMENSION);
    };

    CATCH_SECTION("Static index") {
        svs_index_h index = svs_index_build(builder, data.data(), NUM_VECTORS, error);
        check_dimension(index);

        // Without an error handle.
        size_t dimension = 0;
        CATCH_REQUIRE(svs_index_get_dimension(index, &dimension, nullptr));
        CATCH_REQUIRE(dimension == DIMENSION);

        // Invalid arguments.
        CATCH_REQUIRE_FALSE(svs_index_get_dimension(nullptr, &dimension, error));
        CATCH_REQUIRE(svs_error_get_code(error) == SVS_ERROR_INVALID_ARGUMENT);
        CATCH_REQUIRE_FALSE(svs_index_get_dimension(index, nullptr, error));
        CATCH_REQUIRE(svs_error_get_code(error) == SVS_ERROR_INVALID_ARGUMENT);
        svs_index_free(index);
    }

    for (auto sync_kind :
         {SVS_SYNC_KIND_NONE, SVS_SYNC_KIND_GLOBAL, SVS_SYNC_KIND_FINE_GRAIN}) {
        CATCH_DYNAMIC_SECTION("Dynamic index, sync kind " << sync_kind) {
            svs_dynamic_index_params_t dyn_params = SVS_INIT_DYNAMIC_INDEX_PARAMS();
            dyn_params.sync_kind = sync_kind;
            svs_index_h index = svs_index_build_dynamic_ex(
                builder, data.data(), nullptr, NUM_VECTORS, &dyn_params, error
            );
            check_dimension(index);
            svs_index_free(index);
        }
    }

    CATCH_SECTION("Compressed storage reports the dimension of the input vectors") {
        svs_storage_h sq = svs_storage_create_sq(SVS_DATA_TYPE_UINT8, error);
        CATCH_REQUIRE(sq != nullptr);
        svs_storage_h lvq =
            svs_storage_create_lvq(SVS_DATA_TYPE_UINT8, SVS_DATA_TYPE_NONE, error);
        CATCH_REQUIRE(check_storage_support(lvq, error));
        // LeanVec searches in DIMENSION / 2 dimensions but takes full vectors.
        svs_storage_h leanvec = svs_storage_create_leanvec(
            DIMENSION / 2, SVS_DATA_TYPE_INT4, SVS_DATA_TYPE_INT8, error
        );
        CATCH_REQUIRE(check_storage_support(leanvec, error));

        for (svs_storage_h storage : {sq, lvq, leanvec}) {
            if (!storage_usable(storage)) {
                continue;
            }
            CATCH_REQUIRE(svs_index_builder_set_storage(builder, storage, error));
            svs_index_h index = svs_index_build(builder, data.data(), NUM_VECTORS, error);
            check_dimension(index);
            svs_index_free(index);
            svs_storage_free(storage);
        }
    }

    CATCH_SECTION("Loaded and converted indexes") {
        svs_index_h index = svs_index_build(builder, data.data(), NUM_VECTORS, error);
        CATCH_REQUIRE(index != nullptr);
        TempDir dir;
        CATCH_REQUIRE(svs_index_save(index, dir.string().c_str(), error));

        svs_index_h loaded = svs_index_load(builder, dir.string().c_str(), error);
        check_dimension(loaded);
        svs_index_free(loaded);

        svs_index_h converted = svs_index_convert(builder, index, error);
        check_dimension(converted);
        svs_index_free(converted);
        svs_index_free(index);
    }

    svs_index_builder_free(builder);
    svs_algorithm_free(algorithm);
    svs_error_free(error);
}
