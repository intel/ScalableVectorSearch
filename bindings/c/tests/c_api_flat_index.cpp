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
#include <array>
#include <cmath>
#include <cstddef>
#include <numeric>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace {

constexpr size_t NUM_VECTORS = 500;
constexpr size_t NUM_QUERIES = 7;
constexpr size_t DIMENSION = 32;
constexpr size_t K = 10;
constexpr size_t NUM_THREADS = 4;

constexpr std::array<svs_distance_metric_t, 3> METRICS = {
    SVS_DISTANCE_METRIC_EUCLIDEAN,
    SVS_DISTANCE_METRIC_DOT_PRODUCT,
    SVS_DISTANCE_METRIC_COSINE,
};

// An algorithm and a builder that uses it, with NUM_THREADS native threads.
struct Builder {
    svs_error_h error = svs_error_create();
    svs_algorithm_h algorithm = nullptr;
    svs_index_builder_h builder = nullptr;

    Builder(svs_distance_metric_t metric, svs_algorithm_h algo)
        : algorithm{algo} {
        CATCH_REQUIRE(algorithm != nullptr);
        builder = svs_index_builder_create(metric, DIMENSION, algorithm, error);
        CATCH_REQUIRE(builder != nullptr);
        CATCH_REQUIRE(svs_index_builder_set_threadpool(
            builder, SVS_THREADPOOL_KIND_NATIVE, NUM_THREADS, error
        ));
    }
    Builder(const Builder&) = delete;
    Builder& operator=(const Builder&) = delete;
    ~Builder() {
        svs_index_builder_free(builder);
        svs_algorithm_free(algorithm);
        svs_error_free(error);
    }

    // Takes ownership of `storage`.
    void set_storage(svs_storage_h storage) {
        CATCH_REQUIRE(svs_index_builder_set_storage(builder, storage, error));
        svs_storage_free(storage);
    }
};

Builder flat_builder(
    svs_distance_metric_t metric, size_t data_batch_size = 0, size_t query_batch_size = 0
) {
    return Builder{
        metric, svs_algorithm_create_flat(data_batch_size, query_batch_size, nullptr)};
}

Builder vamana_builder(svs_distance_metric_t metric) {
    return Builder{metric, svs_algorithm_create_vamana(16, 32, 50, nullptr)};
}

// The value the index reports for a metric: a distance for Euclidean (smaller is closer),
// a similarity for the others (larger is closer).
float reference_distance(svs_distance_metric_t metric, const float* a, const float* b) {
    switch (metric) {
        case SVS_DISTANCE_METRIC_EUCLIDEAN:
            return euclidean_distance(a, b, DIMENSION);
        case SVS_DISTANCE_METRIC_DOT_PRODUCT:
            return inner_product_distance(a, b, DIMENSION);
        case SVS_DISTANCE_METRIC_COSINE:
            return cosine_distance(a, b, DIMENSION);
    }
    return 0.0f;
}

bool within_tolerance(float a, float b) {
    return std::fabs(a - b) <= 1e-4f * std::max({std::fabs(a), std::fabs(b), 1.0f});
}

// Requires `results` to hold, for each query, the min(k, num_vectors) closest vectors by
// exhaustive comparison, closest first. A different ID is accepted only where the
// reference has a tie.
void require_exact(
    const svs_search_results_t& results,
    svs_distance_metric_t metric,
    const std::vector<float>& data,
    const std::vector<float>& queries,
    size_t k
) {
    const size_t num_vectors = data.size() / DIMENSION;
    const size_t num_queries = queries.size() / DIMENSION;
    const size_t expected = std::min(k, num_vectors);
    CATCH_REQUIRE(results.num_queries == num_queries);
    CATCH_REQUIRE(results.total_results == num_queries * expected);

    std::vector<std::pair<float, size_t>> reference(num_vectors);
    for (size_t q = 0; q < num_queries; ++q) {
        const float* query = queries.data() + q * DIMENSION;
        for (size_t i = 0; i < num_vectors; ++i) {
            reference[i] = {
                reference_distance(metric, query, data.data() + i * DIMENSION), i};
        }
        std::sort(reference.begin(), reference.end(), [&](const auto& a, const auto& b) {
            return metric == SVS_DISTANCE_METRIC_EUCLIDEAN ? a.first < b.first
                                                           : a.first > b.first;
        });

        CATCH_REQUIRE(results.offsets[q + 1] - results.offsets[q] == expected);
        for (size_t j = 0; j < expected; ++j) {
            const size_t id = results.indices[results.offsets[q] + j];
            CATCH_REQUIRE(id < num_vectors);
            const float distance =
                reference_distance(metric, query, data.data() + id * DIMENSION);
            if (id != reference[j].second) {
                CATCH_REQUIRE(within_tolerance(distance, reference[j].first));
            }
            CATCH_REQUIRE(
                within_tolerance(results.distances[results.offsets[q] + j], distance)
            );
        }
    }
}

void require_same(const svs_search_results_t& a, const svs_search_results_t& b) {
    CATCH_REQUIRE(a.num_queries == b.num_queries);
    CATCH_REQUIRE(a.total_results == b.total_results);
    for (size_t q = 0; q <= a.num_queries; ++q) {
        CATCH_REQUIRE(a.offsets[q] == b.offsets[q]);
    }
    for (size_t i = 0; i < a.total_results; ++i) {
        CATCH_REQUIRE(a.indices[i] == b.indices[i]);
        CATCH_REQUIRE(a.distances[i] == b.distances[i]);
    }
}

bool search(
    svs_index_h index,
    const std::vector<float>& queries,
    size_t k,
    svs_search_results_t* results,
    svs_search_params_h params,
    svs_error_h error
) {
    return svs_index_search_topk(
        index,
        queries.data(),
        queries.size() / DIMENSION,
        k,
        results,
        params,
        nullptr,
        error
    );
}

void require_batch_sizes(
    svs_search_params_h params, size_t data_batch_size, size_t query_batch_size
) {
    CATCH_REQUIRE(params != nullptr);
    size_t value = static_cast<size_t>(-1);
    CATCH_REQUIRE(svs_search_params_flat_get_data_batch_size(params, &value, nullptr));
    CATCH_REQUIRE(value == data_batch_size);
    CATCH_REQUIRE(svs_search_params_flat_get_query_batch_size(params, &value, nullptr));
    CATCH_REQUIRE(value == query_batch_size);
}

struct StorageCase {
    const char* name;
    svs_storage_h (*create)(svs_error_h);
};

constexpr std::array<StorageCase, 4> STORAGE_CASES = {{
    {"float32",
     [](svs_error_h error) {
         return svs_storage_create_simple(SVS_DATA_TYPE_FLOAT32, error);
     }},
    {"float16",
     [](svs_error_h error) {
         return svs_storage_create_simple(SVS_DATA_TYPE_FLOAT16, error);
     }},
    {"scalar quantization (int8)",
     [](svs_error_h error) { return svs_storage_create_sq(SVS_DATA_TYPE_INT8, error); }},
    {"LVQ (int4 primary, int8 residual)",
     [](svs_error_h error) {
         return svs_storage_create_lvq(SVS_DATA_TYPE_INT4, SVS_DATA_TYPE_INT8, error);
     }},
}};

} // namespace

CATCH_TEST_CASE("C API Flat Index Search", "[c_api][flat][search]") {
    std::vector<float> data;
    std::vector<float> queries;
    generate_random_test_data(data, NUM_VECTORS, DIMENSION, 1);
    generate_random_test_data(queries, NUM_QUERIES, DIMENSION, 2);

    CATCH_SECTION("Exact neighbors for every metric") {
        for (auto metric : METRICS) {
            CATCH_INFO("metric: " << metric);
            auto b = flat_builder(metric);
            svs_index_h index =
                svs_index_build(b.builder, data.data(), NUM_VECTORS, b.error);
            CATCH_REQUIRE(index != nullptr);
            CATCH_REQUIRE(svs_error_ok(b.error));

            svs_search_results_t results = SVS_INIT_SEARCH_RESULTS();
            CATCH_REQUIRE(search(index, queries, K, &results, nullptr, b.error));
            require_exact(results, metric, data, queries, K);

            svs_search_results_free(&results);
            svs_index_free(index);
        }
    }

    CATCH_SECTION("Batch sizes do not change the results") {
        const auto metric = SVS_DISTANCE_METRIC_EUCLIDEAN;
        auto defaults = flat_builder(metric);
        svs_index_h index =
            svs_index_build(defaults.builder, data.data(), NUM_VECTORS, defaults.error);
        CATCH_REQUIRE(index != nullptr);
        svs_search_results_t expected = SVS_INIT_SEARCH_RESULTS();
        CATCH_REQUIRE(search(index, queries, K, &expected, nullptr, defaults.error));
        require_exact(expected, metric, data, queries, K);

        // NUM_VECTORS and NUM_QUERIES are not multiples of the sizes, so the search
        // crosses batch boundaries and ends on a partial batch.
        const size_t data_batch_size = 64;
        const size_t query_batch_size = 2;
        CATCH_REQUIRE(NUM_VECTORS % data_batch_size != 0);
        CATCH_REQUIRE(NUM_QUERIES % query_batch_size != 0);

        // Given with the search.
        svs_search_params_h params =
            svs_search_params_create_flat(data_batch_size, query_batch_size, nullptr);
        svs_search_results_t results = SVS_INIT_SEARCH_RESULTS();
        CATCH_REQUIRE(search(index, queries, K, &results, params, defaults.error));
        require_same(results, expected);
        svs_search_params_free(params);

        // Given with the algorithm, as the index defaults.
        auto batched = flat_builder(metric, data_batch_size, query_batch_size);
        svs_index_h batched_index =
            svs_index_build(batched.builder, data.data(), NUM_VECTORS, batched.error);
        CATCH_REQUIRE(batched_index != nullptr);
        CATCH_REQUIRE(search(batched_index, queries, K, &results, nullptr, batched.error));
        require_same(results, expected);

        // Batches larger than the data and the queries.
        params = svs_search_params_create_flat(10 * NUM_VECTORS, 10 * NUM_QUERIES, nullptr);
        CATCH_REQUIRE(search(index, queries, K, &results, params, defaults.error));
        require_same(results, expected);
        svs_search_params_free(params);

        svs_search_results_free(&results);
        svs_search_results_free(&expected);
        svs_index_free(batched_index);
        svs_index_free(index);
    }

    CATCH_SECTION("k larger than the number of vectors") {
        const size_t few = 5;
        std::vector<float> few_data(data.begin(), data.begin() + few * DIMENSION);
        for (auto metric : METRICS) {
            CATCH_INFO("metric: " << metric);
            auto b = flat_builder(metric);
            svs_index_h index = svs_index_build(b.builder, few_data.data(), few, b.error);
            CATCH_REQUIRE(index != nullptr);

            svs_search_results_t results = SVS_INIT_SEARCH_RESULTS();
            CATCH_REQUIRE(search(index, queries, K, &results, nullptr, b.error));
            CATCH_REQUIRE(svs_error_ok(b.error));
            // Every row holds each of the `few` vectors once and nothing else.
            require_exact(results, metric, few_data, queries, K);

            svs_search_results_free(&results);
            svs_index_free(index);
        }
    }

    CATCH_SECTION("Search parameters of another algorithm are rejected") {
        const auto metric = SVS_DISTANCE_METRIC_EUCLIDEAN;
        auto flat = flat_builder(metric);
        auto vamana = vamana_builder(metric);
        svs_index_h flat_index =
            svs_index_build(flat.builder, data.data(), NUM_VECTORS, flat.error);
        svs_index_h vamana_index =
            svs_index_build(vamana.builder, data.data(), NUM_VECTORS, vamana.error);
        CATCH_REQUIRE(flat_index != nullptr);
        CATCH_REQUIRE(vamana_index != nullptr);
        svs_search_params_h flat_params = svs_search_params_create_flat(0, 0, nullptr);
        svs_search_params_h vamana_params = svs_search_params_create_vamana(50, nullptr);
        svs_search_results_t results = SVS_INIT_SEARCH_RESULTS();
        svs_error_h error = flat.error;

        CATCH_REQUIRE_FALSE(search(flat_index, queries, K, &results, vamana_params, error));
        CATCH_REQUIRE(svs_error_get_code(error) == SVS_ERROR_INVALID_ARGUMENT);
        CATCH_REQUIRE_FALSE(search(vamana_index, queries, K, &results, flat_params, error));
        CATCH_REQUIRE(svs_error_get_code(error) == SVS_ERROR_INVALID_ARGUMENT);
        CATCH_REQUIRE_FALSE(svs_index_search_range(
            vamana_index,
            queries.data(),
            NUM_QUERIES,
            1.0f,
            0,
            &results,
            flat_params,
            nullptr,
            error
        ));
        CATCH_REQUIRE(svs_error_get_code(error) == SVS_ERROR_INVALID_ARGUMENT);

        // Each index accepts its own.
        CATCH_REQUIRE(search(flat_index, queries, K, &results, flat_params, error));
        CATCH_REQUIRE(search(vamana_index, queries, K, &results, vamana_params, error));

        svs_search_results_free(&results);
        svs_search_params_free(vamana_params);
        svs_search_params_free(flat_params);
        svs_index_free(vamana_index);
        svs_index_free(flat_index);
    }
}

CATCH_TEST_CASE("C API Flat Index Storage Kinds", "[c_api][flat][storage]") {
    const auto metric = SVS_DISTANCE_METRIC_EUCLIDEAN;
    std::vector<float> data;
    std::vector<float> queries;
    generate_random_test_data(data, NUM_VECTORS, DIMENSION, 1);
    generate_random_test_data(queries, NUM_QUERIES, DIMENSION, 2);

    for (const auto& storage_case : STORAGE_CASES) {
        CATCH_DYNAMIC_SECTION(storage_case.name) {
            auto b = flat_builder(metric);
            svs_storage_h storage = storage_case.create(b.error);
            CATCH_REQUIRE(check_storage_support(storage, b.error));
            if (!storage_usable(storage)) {
                continue;
            }
            b.set_storage(storage);

            svs_index_h index =
                svs_index_build(b.builder, data.data(), NUM_VECTORS, b.error);
            CATCH_REQUIRE(index != nullptr);
            CATCH_REQUIRE(svs_error_ok(b.error));

            svs_search_results_t results = SVS_INIT_SEARCH_RESULTS();
            CATCH_REQUIRE(search(index, queries, K, &results, nullptr, b.error));
            CATCH_REQUIRE(results.num_queries == NUM_QUERIES);
            // Compressed vectors change the distances, so only uncompressed storage is
            // held to the exhaustive reference; every kind returns full, sorted rows of
            // distinct IDs, finds a stored vector as its own nearest neighbor and can
            // report the distance of each neighbor.
            if (std::string(storage_case.name) == "float32") {
                require_exact(results, metric, data, queries, K);
            }
            const std::vector<float> stored(
                data.begin(), data.begin() + NUM_QUERIES * DIMENSION
            );
            svs_search_results_t stored_results = SVS_INIT_SEARCH_RESULTS();
            CATCH_REQUIRE(search(index, stored, 1, &stored_results, nullptr, b.error));
            for (size_t q = 0; q < NUM_QUERIES; ++q) {
                CATCH_REQUIRE(stored_results.offsets[q + 1] == q + 1);
                CATCH_REQUIRE(stored_results.indices[q] == q);
            }
            svs_search_results_free(&stored_results);
            for (size_t q = 0; q < NUM_QUERIES; ++q) {
                const size_t begin = results.offsets[q];
                const size_t end = results.offsets[q + 1];
                CATCH_REQUIRE(end - begin == K);
                CATCH_REQUIRE(
                    std::is_sorted(results.distances + begin, results.distances + end)
                );
                std::set<size_t> ids(results.indices + begin, results.indices + end);
                CATCH_REQUIRE(ids.size() == K);
                CATCH_REQUIRE(*ids.rbegin() < NUM_VECTORS);
            }
            float distance = -1.0f;
            CATCH_REQUIRE(svs_index_get_distance(
                index, results.indices[0], queries.data(), &distance, b.error
            ));
            CATCH_REQUIRE(distance >= 0.0f);

            // Save and load keep the results, by directory and by stream.
            TempDir directory;
            CATCH_REQUIRE(svs_index_save(index, directory.string().c_str(), b.error));
            svs_index_h loaded =
                svs_index_load(b.builder, directory.string().c_str(), b.error);
            CATCH_REQUIRE(loaded != nullptr);
            svs_search_results_t loaded_results = SVS_INIT_SEARCH_RESULTS();
            CATCH_REQUIRE(search(loaded, queries, K, &loaded_results, nullptr, b.error));
            require_same(loaded_results, results);
            svs_index_free(loaded);

            MemoryStream stream;
            svs_stream_interface_ops write_ops =
                SVS_INIT_STREAM_OPS(nullptr, memory_stream_write);
            svs_stream_interface out_stream = SVS_MAKE_INTERFACE(&stream, write_ops);
            CATCH_REQUIRE(svs_index_save_stream(index, &out_stream, b.error));
            CATCH_REQUIRE(!stream.bytes.empty());
            svs_stream_interface_ops read_ops =
                SVS_INIT_STREAM_OPS(memory_stream_read, nullptr);
            svs_stream_interface in_stream = SVS_MAKE_INTERFACE(&stream, read_ops);
            loaded = svs_index_load_stream(b.builder, &in_stream, b.error);
            CATCH_REQUIRE(loaded != nullptr);
            CATCH_REQUIRE(search(loaded, queries, K, &loaded_results, nullptr, b.error));
            require_same(loaded_results, results);
            svs_index_free(loaded);

            svs_search_results_free(&loaded_results);
            svs_search_results_free(&results);
            svs_index_free(index);
        }
    }
}

CATCH_TEST_CASE("C API Flat Index Save and Load", "[c_api][flat][save_load]") {
    const auto metric = SVS_DISTANCE_METRIC_EUCLIDEAN;
    std::vector<float> data;
    std::vector<float> queries;
    generate_random_test_data(data, NUM_VECTORS, DIMENSION, 1);
    generate_random_test_data(queries, NUM_QUERIES, DIMENSION, 2);

    CATCH_SECTION("Index defaults come from the algorithm of the loading builder") {
        auto b = flat_builder(metric, 64, 2);
        svs_index_h index = svs_index_build(b.builder, data.data(), NUM_VECTORS, b.error);
        CATCH_REQUIRE(index != nullptr);
        svs_search_params_h params = svs_index_get_search_params(index, b.error);
        require_batch_sizes(params, 64, 2);
        svs_search_params_free(params);

        TempDir directory;
        CATCH_REQUIRE(svs_index_save(index, directory.string().c_str(), b.error));
        svs_index_h loaded = svs_index_load(b.builder, directory.string().c_str(), b.error);
        CATCH_REQUIRE(loaded != nullptr);
        params = svs_index_get_search_params(loaded, b.error);
        require_batch_sizes(params, 64, 2);
        svs_search_params_free(params);
        svs_index_free(loaded);

        // The batch sizes are not saved: another builder brings its own.
        auto other = flat_builder(metric);
        loaded = svs_index_load(other.builder, directory.string().c_str(), other.error);
        CATCH_REQUIRE(loaded != nullptr);
        params = svs_index_get_search_params(loaded, other.error);
        require_batch_sizes(params, 0, 0);
        svs_search_params_free(params);
        svs_index_free(loaded);

        svs_index_free(index);
    }

    CATCH_SECTION("A directory saved by a Vamana index loads as Flat") {
        auto vamana = vamana_builder(metric);
        svs_index_h vamana_index =
            svs_index_build(vamana.builder, data.data(), NUM_VECTORS, vamana.error);
        CATCH_REQUIRE(vamana_index != nullptr);
        TempDir directory;
        CATCH_REQUIRE(svs_index_save(vamana_index, directory.string().c_str(), vamana.error)
        );
        svs_index_free(vamana_index);

        auto flat = flat_builder(metric);
        svs_index_h index =
            svs_index_load(flat.builder, directory.string().c_str(), flat.error);
        CATCH_REQUIRE(index != nullptr);
        CATCH_REQUIRE(svs_error_ok(flat.error));
        svs_search_results_t results = SVS_INIT_SEARCH_RESULTS();
        CATCH_REQUIRE(search(index, queries, K, &results, nullptr, flat.error));
        require_exact(results, metric, data, queries, K);
        svs_search_results_free(&results);
        svs_index_free(index);
    }

    CATCH_SECTION("Loading from a directory without an index fails") {
        auto b = flat_builder(metric);
        TempDir directory;
        svs_index_h index = svs_index_load(b.builder, directory.string().c_str(), b.error);
        CATCH_REQUIRE(index == nullptr);
        CATCH_REQUIRE_FALSE(svs_error_ok(b.error));
    }
}

CATCH_TEST_CASE("C API Flat Index Cancel", "[c_api][flat][search][cancel]") {
    std::vector<float> data;
    std::vector<float> queries;
    generate_random_test_data(data, NUM_VECTORS, DIMENSION, 1);
    generate_random_test_data(queries, NUM_QUERIES, DIMENSION, 2);

    auto b = flat_builder(SVS_DISTANCE_METRIC_EUCLIDEAN);
    svs_index_h index = svs_index_build(b.builder, data.data(), NUM_VECTORS, b.error);
    CATCH_REQUIRE(index != nullptr);
    svs_search_params_h params = svs_search_params_create_flat(0, 0, b.error);
    svs_cancel_ops_t cancel_ops = SVS_INIT_CANCEL_OPS(cancel_after_polls);

    auto set_cancel = [&](CancelState* state) {
        svs_cancel_t cancel = SVS_MAKE_INTERFACE(state, cancel_ops);
        CATCH_REQUIRE(
            svs_search_params_set_cancel(params, state ? &cancel : nullptr, b.error)
        );
    };
    auto require_cancelled = [&](size_t cancel_after) {
        CancelState state;
        state.cancel_after = cancel_after;
        set_cancel(&state);
        svs_search_results_t results = SVS_INIT_SEARCH_RESULTS();
        CATCH_REQUIRE_FALSE(search(index, queries, K, &results, params, b.error));
        CATCH_REQUIRE(svs_error_get_code(b.error) == SVS_ERROR_CANCELLED);
        // A cancelled Flat search holds no results: valid, empty rows.
        CATCH_REQUIRE(results.num_queries == NUM_QUERIES);
        CATCH_REQUIRE(results.total_results == 0);
        for (size_t q = 0; q <= NUM_QUERIES; ++q) {
            CATCH_REQUIRE(results.offsets[q] == 0);
        }
        svs_search_results_free(&results);
    };

    svs_search_results_t expected = SVS_INIT_SEARCH_RESULTS();
    CATCH_REQUIRE(search(index, queries, K, &expected, params, b.error));

    // An interface that never fires gives the same results.
    CancelState never;
    set_cancel(&never);
    svs_search_results_t results = SVS_INIT_SEARCH_RESULTS();
    CATCH_REQUIRE(search(index, queries, K, &results, params, b.error));
    require_same(results, expected);
    const size_t polls = never.calls.load();
    CATCH_REQUIRE(polls > 2);

    CATCH_SECTION("Before the search") { require_cancelled(0); }
    CATCH_SECTION("During the search") { require_cancelled(polls / 2); }
    // The search is over, but the rows could hold a partly scanned dataset if another
    // thread's poll had fired, so the final poll decides.
    CATCH_SECTION("On the last poll") { require_cancelled(polls - 1); }
    CATCH_SECTION("An invalid call reports its own error") {
        CancelState always;
        always.cancel_after = 0;
        set_cancel(&always);
        CATCH_REQUIRE_FALSE(search(index, queries, 0, &results, params, b.error));
        CATCH_REQUIRE(svs_error_get_code(b.error) == SVS_ERROR_INVALID_ARGUMENT);
    }

    // The interface is removed again: the search succeeds.
    set_cancel(nullptr);
    CATCH_REQUIRE(search(index, queries, K, &results, params, b.error));
    require_same(results, expected);

    svs_search_results_free(&results);
    svs_search_results_free(&expected);
    svs_search_params_free(params);
    svs_index_free(index);
}

CATCH_TEST_CASE("C API Flat Index Accessors", "[c_api][flat]") {
    std::vector<float> data;
    std::vector<float> queries;
    generate_random_test_data(data, NUM_VECTORS, DIMENSION, 1);
    generate_random_test_data(queries, NUM_QUERIES, DIMENSION, 2);

    for (auto metric : METRICS) {
        CATCH_INFO("metric: " << metric);
        auto b = flat_builder(metric);
        svs_index_h index = svs_index_build(b.builder, data.data(), NUM_VECTORS, b.error);
        CATCH_REQUIRE(index != nullptr);

        size_t size = 0;
        CATCH_REQUIRE(svs_index_get_size(index, &size, b.error));
        CATCH_REQUIRE(size == NUM_VECTORS);

        std::vector<size_t> ids(NUM_VECTORS, static_cast<size_t>(-1));
        size_t num_ids = 0;
        CATCH_REQUIRE(
            svs_index_get_all_ids(index, ids.data(), ids.size(), &num_ids, b.error)
        );
        CATCH_REQUIRE(num_ids == NUM_VECTORS);
        std::sort(ids.begin(), ids.end());
        for (size_t i = 0; i < NUM_VECTORS; ++i) {
            CATCH_REQUIRE(ids[i] == i);
        }

        for (size_t id : {size_t{0}, NUM_VECTORS / 2, NUM_VECTORS - 1}) {
            float distance = 0.0f;
            CATCH_REQUIRE(
                svs_index_get_distance(index, id, queries.data(), &distance, b.error)
            );
            CATCH_REQUIRE(within_tolerance(
                distance,
                reference_distance(metric, queries.data(), data.data() + id * DIMENSION)
            ));
        }
        float distance = 0.0f;
        CATCH_REQUIRE_FALSE(
            svs_index_get_distance(index, NUM_VECTORS, queries.data(), &distance, b.error)
        );

        size_t num_threads = 0;
        CATCH_REQUIRE(svs_index_get_num_threads(index, &num_threads, b.error));
        CATCH_REQUIRE(num_threads == NUM_THREADS);
        CATCH_REQUIRE(svs_index_set_num_threads(index, 2, b.error));
        CATCH_REQUIRE(svs_index_get_num_threads(index, &num_threads, b.error));
        CATCH_REQUIRE(num_threads == 2);
        svs_search_results_t results = SVS_INIT_SEARCH_RESULTS();
        CATCH_REQUIRE(search(index, queries, K, &results, nullptr, b.error));
        require_exact(results, metric, data, queries, K);

        // The parameters read from the index search it as its defaults do.
        svs_search_params_h params = svs_index_get_search_params(index, b.error);
        require_batch_sizes(params, 0, 0);
        svs_search_results_t same = SVS_INIT_SEARCH_RESULTS();
        CATCH_REQUIRE(search(index, queries, K, &same, params, b.error));
        require_same(same, results);
        svs_search_params_free(params);

        // A static index has no dynamic operations.
        size_t added = 0;
        CATCH_REQUIRE_FALSE(
            svs_index_dynamic_add_points(index, data.data(), ids.data(), 1, &added, b.error)
        );
        CATCH_REQUIRE(svs_error_get_code(b.error) == SVS_ERROR_INVALID_ARGUMENT);

        svs_search_results_free(&same);
        svs_search_results_free(&results);
        svs_index_free(index);
    }
}

namespace {
bool accept_all(void* /*self*/, size_t /*id*/) { return true; }
} // namespace

CATCH_TEST_CASE("C API Flat Index Not Implemented", "[c_api][flat][error]") {
    const auto metric = SVS_DISTANCE_METRIC_EUCLIDEAN;
    std::vector<float> data;
    std::vector<float> queries;
    generate_random_test_data(data, NUM_VECTORS, DIMENSION, 1);
    generate_random_test_data(queries, NUM_QUERIES, DIMENSION, 2);

    auto b = flat_builder(metric);
    svs_error_h error = b.error;
    svs_index_h index = svs_index_build(b.builder, data.data(), NUM_VECTORS, error);
    CATCH_REQUIRE(index != nullptr);

    auto require_not_implemented = [&](bool ok) {
        CATCH_REQUIRE_FALSE(ok);
        CATCH_REQUIRE(svs_error_get_code(error) == SVS_ERROR_NOT_IMPLEMENTED);
        CATCH_REQUIRE(
            std::string(svs_error_get_message(error)).find("Flat") != std::string::npos
        );
    };

    CATCH_SECTION("Search with an ID filter, range search and reconstruction") {
        svs_id_filter_interface_ops filter_ops = SVS_INIT_ID_FILTER_OPS(accept_all);
        svs_id_filter_interface filter = SVS_MAKE_INTERFACE(nullptr, filter_ops);
        svs_search_results_t results = SVS_INIT_SEARCH_RESULTS();
        require_not_implemented(svs_index_search_topk(
            index, queries.data(), NUM_QUERIES, K, &results, nullptr, &filter, error
        ));
        require_not_implemented(svs_index_search_range(
            index, queries.data(), NUM_QUERIES, 1.0f, 0, &results, nullptr, nullptr, error
        ));
        svs_search_results_free(&results);

        const size_t id = 0;
        std::vector<float> vector(DIMENSION);
        require_not_implemented(
            svs_index_reconstruct(index, &id, 1, vector.data(), DIMENSION, error)
        );
    }

    CATCH_SECTION("Memory accounting and estimates") {
        size_t bytes = 0;
        svs_memory_breakdown_t breakdown = SVS_INIT_MEMORY_BREAKDOWN();
        svs_dynamic_index_params_t dynamic_params = SVS_INIT_DYNAMIC_INDEX_PARAMS();
        require_not_implemented(svs_index_get_memory_usage(index, &bytes, error));
        require_not_implemented(svs_index_get_memory_breakdown(index, &breakdown, error));
        require_not_implemented(
            svs_index_builder_estimate_memory(b.builder, NUM_VECTORS, &breakdown, error)
        );
        require_not_implemented(svs_index_builder_estimate_memory_dynamic(
            b.builder, NUM_VECTORS, 0, &breakdown, error
        ));
        require_not_implemented(svs_index_builder_estimate_memory_dynamic_ex(
            b.builder, NUM_VECTORS, &dynamic_params, &breakdown, error
        ));
        require_not_implemented(svs_index_builder_estimate_search_memory(
            b.builder, NUM_QUERIES, K, nullptr, nullptr, &bytes, error
        ));
        require_not_implemented(svs_index_builder_estimate_search_memory_dynamic(
            b.builder, NUM_QUERIES, K, nullptr, nullptr, 0, &bytes, error
        ));
        require_not_implemented(svs_index_builder_estimate_search_memory_dynamic_ex(
            b.builder, NUM_QUERIES, K, nullptr, nullptr, &dynamic_params, &bytes, error
        ));
    }

    CATCH_SECTION("Dynamic index creation") {
        svs_dynamic_index_params_t dynamic_params = SVS_INIT_DYNAMIC_INDEX_PARAMS();
        TempDir directory;
        CATCH_REQUIRE(svs_index_save(index, directory.string().c_str(), error));
        const char* path = directory.path().c_str();
        MemoryStream stream;
        svs_stream_interface_ops read_ops =
            SVS_INIT_STREAM_OPS(memory_stream_read, nullptr);
        svs_stream_interface in_stream = SVS_MAKE_INTERFACE(&stream, read_ops);

        require_not_implemented(
            svs_index_build_dynamic(b.builder, data.data(), nullptr, NUM_VECTORS, 0, error)
        );
        require_not_implemented(svs_index_build_dynamic_ex(
            b.builder, data.data(), nullptr, NUM_VECTORS, &dynamic_params, error
        ));
        require_not_implemented(svs_index_load_dynamic(b.builder, path, 0, error));
        require_not_implemented(
            svs_index_load_dynamic_ex(b.builder, path, &dynamic_params, error)
        );
        require_not_implemented(
            svs_index_load_stream_dynamic(b.builder, &in_stream, 0, error)
        );
        require_not_implemented(
            svs_index_load_stream_dynamic_ex(b.builder, &in_stream, &dynamic_params, error)
        );
    }

    CATCH_SECTION("LeanVec storage") {
        auto leanvec = flat_builder(metric);
        svs_storage_h storage = svs_storage_create_leanvec(
            DIMENSION / 2, SVS_DATA_TYPE_INT4, SVS_DATA_TYPE_INT8, error
        );
        CATCH_REQUIRE(check_storage_support(storage, error));
        if (storage_usable(storage)) {
            leanvec.set_storage(storage);
            TempDir directory;
            CATCH_REQUIRE(svs_index_save(index, directory.string().c_str(), error));
            MemoryStream stream;
            svs_stream_interface_ops read_ops =
                SVS_INIT_STREAM_OPS(memory_stream_read, nullptr);
            svs_stream_interface in_stream = SVS_MAKE_INTERFACE(&stream, read_ops);

            require_not_implemented(
                svs_index_build(leanvec.builder, data.data(), NUM_VECTORS, error)
            );
            require_not_implemented(
                svs_index_load(leanvec.builder, directory.path().c_str(), error)
            );
            require_not_implemented(
                svs_index_load_stream(leanvec.builder, &in_stream, error)
            );
            CATCH_REQUIRE(
                std::string(svs_error_get_message(error)).find("LeanVec") !=
                std::string::npos
            );
        }
    }

    CATCH_SECTION("Conversion") {
        // Flat to Flat.
        require_not_implemented(svs_index_convert(b.builder, index, error));

        // Between Flat and Vamana, in both directions.
        auto vamana = vamana_builder(metric);
        svs_index_h vamana_index =
            svs_index_build(vamana.builder, data.data(), NUM_VECTORS, vamana.error);
        CATCH_REQUIRE(vamana_index != nullptr);
        CATCH_REQUIRE(svs_index_convert(b.builder, vamana_index, error) == nullptr);
        CATCH_REQUIRE(svs_error_get_code(error) == SVS_ERROR_NOT_IMPLEMENTED);
        CATCH_REQUIRE(svs_index_convert(vamana.builder, index, error) == nullptr);
        CATCH_REQUIRE(svs_error_get_code(error) == SVS_ERROR_NOT_IMPLEMENTED);
        svs_index_free(vamana_index);

        // A dynamic conversion needs a dynamic source, which only Vamana has.
        svs_index_h dynamic_index = svs_index_build_dynamic(
            vamana.builder, data.data(), nullptr, NUM_VECTORS, 0, vamana.error
        );
        CATCH_REQUIRE(dynamic_index != nullptr);
        svs_dynamic_index_params_t dynamic_params = SVS_INIT_DYNAMIC_INDEX_PARAMS();
        CATCH_REQUIRE(
            svs_index_convert_dynamic(b.builder, dynamic_index, 0, error) == nullptr
        );
        CATCH_REQUIRE(svs_error_get_code(error) == SVS_ERROR_NOT_IMPLEMENTED);
        CATCH_REQUIRE(
            svs_index_convert_dynamic_ex(
                b.builder, dynamic_index, &dynamic_params, error
            ) == nullptr
        );
        CATCH_REQUIRE(svs_error_get_code(error) == SVS_ERROR_NOT_IMPLEMENTED);
        svs_index_free(dynamic_index);
    }

    svs_index_free(index);
}
