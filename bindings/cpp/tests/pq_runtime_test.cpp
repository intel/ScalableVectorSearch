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

#include "svs/runtime/api_defs.h"
#include "svs/runtime/dynamic_vamana_index.h"
#include "svs/runtime/vamana_index.h"

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cstddef>
#include <memory>
#include <random>
#include <span>
#include <sstream>
#include <string>
#include <vector>

namespace {
namespace rt = svs::runtime::v0;

constexpr size_t pq_n = 2000;
constexpr size_t pq_d = 32;
constexpr size_t pq_k = 10;

// Clustered data, so a 256-centroid codebook has structure to learn.
std::vector<float> make_clustered_data(size_t n, size_t d, unsigned seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> unit(0.0f, 1.0f);
    constexpr size_t num_clusters = 16;
    std::vector<float> centers(num_clusters * d);
    std::generate(centers.begin(), centers.end(), [&] { return 4.0f * unit(rng); });
    std::vector<float> data(n * d);
    for (size_t i = 0; i < n; ++i) {
        const float* c = centers.data() + (i % num_clusters) * d;
        for (size_t j = 0; j < d; ++j) {
            data[i * d + j] = c[j] + unit(rng);
        }
    }
    return data;
}

struct IndexDeleter {
    void operator()(rt::VamanaIndex* index) const { rt::VamanaIndex::destroy(index); }
};
using IndexPtr = std::unique_ptr<rt::VamanaIndex, IndexDeleter>;

IndexPtr build_pq(
    const std::vector<float>& data, rt::PQTableType table_type, rt::MetricType metric
) {
    rt::PQParameters pq_params;
    pq_params.subspace_width = 4;
    pq_params.table_type = table_type;
    rt::VamanaIndex::BuildParams build_params;
    build_params.graph_max_degree = 32;
    rt::VamanaIndex* raw = nullptr;
    auto status = rt::VamanaIndexPQ::build(&raw, pq_d, metric, pq_params, build_params);
    CATCH_REQUIRE(status.ok());
    IndexPtr index{raw};
    CATCH_REQUIRE(index->add(pq_n, data.data()).ok());
    return index;
}

std::vector<size_t>
search(const rt::VamanaIndex& index, const std::vector<float>& queries, size_t window) {
    size_t nq = queries.size() / pq_d;
    std::vector<size_t> labels(nq * pq_k);
    std::vector<float> distances(nq * pq_k);
    rt::VamanaIndex::SearchParams sp;
    sp.search_window_size = window;
    sp.search_buffer_capacity = window;
    auto status =
        index.search(nq, queries.data(), pq_k, distances.data(), labels.data(), &sp);
    CATCH_REQUIRE(status.ok());
    return labels;
}

// Mean fraction of each query's `expected` top-k that `actual` also returned.
double overlap(const std::vector<size_t>& actual, const std::vector<size_t>& expected) {
    size_t hits = 0;
    for (size_t q = 0; q < actual.size() / pq_k; ++q) {
        auto begin = expected.begin() + q * pq_k;
        for (size_t j = 0; j < pq_k; ++j) {
            hits += std::find(begin, begin + pq_k, actual[q * pq_k + j]) != begin + pq_k;
        }
    }
    return static_cast<double>(hits) / static_cast<double>(actual.size());
}

std::vector<size_t> exact_topk(
    const std::vector<float>& data, const std::vector<float>& queries, rt::MetricType metric
) {
    size_t nq = queries.size() / pq_d;
    std::vector<size_t> result(nq * pq_k);
    std::vector<std::pair<float, size_t>> scored(pq_n);
    for (size_t q = 0; q < nq; ++q) {
        for (size_t i = 0; i < pq_n; ++i) {
            float l2 = 0;
            float ip = 0;
            for (size_t j = 0; j < pq_d; ++j) {
                float diff = data[i * pq_d + j] - queries[q * pq_d + j];
                l2 += diff * diff;
                ip += data[i * pq_d + j] * queries[q * pq_d + j];
            }
            scored[i] = {metric == rt::MetricType::L2 ? l2 : -ip, i};
        }
        std::partial_sort(scored.begin(), scored.begin() + pq_k, scored.end());
        for (size_t j = 0; j < pq_k; ++j) {
            result[q * pq_k + j] = scored[j].second;
        }
    }
    return result;
}

// Runs every `fn(i)` serially on the calling thread and counts the `parallel_for` calls,
// so a test can assert a build used the pool it was given instead of spawning its own.
struct CountingThreadPool : svs::runtime::ThreadPoolInterface {
    size_t pool_size = 1;
    size_t num_calls = 0;

    size_t size() const override { return pool_size; }

    void parallel_for(size_t n, const std::function<void(size_t)>& fn) override {
        ++num_calls;
        for (size_t i = 0; i < n; ++i) {
            fn(i);
        }
    }
};

} // namespace

CATCH_TEST_CASE("PQ storage kind is static-Vamana only", "[runtime][pq]") {
    CATCH_REQUIRE(rt::VamanaIndex::check_storage_kind(rt::StorageKind::PQ).ok());
    CATCH_REQUIRE(!rt::DynamicVamanaIndex::check_storage_kind(rt::StorageKind::PQ).ok());

    rt::VamanaIndex* raw = nullptr;
    auto status = rt::VamanaIndex::build(
        &raw, pq_d, rt::MetricType::L2, rt::StorageKind::PQ, rt::VamanaIndex::BuildParams{}
    );
    CATCH_REQUIRE(!status.ok());
    CATCH_REQUIRE(raw == nullptr);
}

CATCH_TEST_CASE("PQ parameters are validated", "[runtime][pq]") {
    auto expect_invalid = [](const rt::PQParameters& pq_params) {
        rt::VamanaIndex* raw = nullptr;
        auto status = rt::VamanaIndexPQ::build(&raw, pq_d, rt::MetricType::L2, pq_params);
        CATCH_REQUIRE(status.code == rt::ErrorCode::INVALID_ARGUMENT);
        CATCH_REQUIRE(raw == nullptr);
    };
    expect_invalid(rt::PQParameters{});
    expect_invalid(rt::PQParameters{.subspace_width = 5});
    expect_invalid(rt::PQParameters{.subspace_width = 4, .num_centroids = 257});
}

CATCH_TEST_CASE("PQ Vamana builds, searches, saves and loads", "[runtime][pq]") {
    auto data = make_clustered_data(pq_n, pq_d, 7);
    auto queries = make_clustered_data(100, pq_d, 8);
    auto exact = exact_topk(data, queries, rt::MetricType::L2);

    for (auto table_type :
         {rt::PQTableType::FP32,
          rt::PQTableType::FP16,
          rt::PQTableType::UInt8,
          rt::PQTableType::Auto}) {
        CATCH_DYNAMIC_SECTION("table type " << static_cast<int>(table_type)) {
            auto index = build_pq(data, table_type, rt::MetricType::L2);
            // A window over the whole dataset makes the graph search an exhaustive PQ scan.
            auto exhaustive = search(*index, queries, pq_n);
            auto graph = search(*index, queries, 50);
            CATCH_REQUIRE(overlap(graph, exhaustive) >= 0.9);
            CATCH_REQUIRE(overlap(exhaustive, exact) >= 0.5);

            std::stringstream stream;
            CATCH_REQUIRE(index->save(stream).ok());
            std::string bytes = stream.str();

            rt::VamanaIndex* raw = nullptr;
            CATCH_REQUIRE(
                rt::VamanaIndexPQ::load(&raw, stream, rt::MetricType::L2, table_type).ok()
            );
            IndexPtr loaded{raw};
            CATCH_REQUIRE(search(*loaded, queries, 50) == graph);
            // Byte-equal on resave: the built index carries the same config a loaded one
            // does.
            std::stringstream resaved;
            CATCH_REQUIRE(loaded->save(resaved).ok());
            CATCH_REQUIRE(resaved.str() == bytes);

            raw = nullptr;
            size_t read_bytes = 0;
            CATCH_REQUIRE(rt::VamanaIndexPQ::map_to_memory(
                              &raw,
                              bytes.data(),
                              bytes.size(),
                              rt::MetricType::L2,
                              table_type,
                              &read_bytes
            )
                              .ok());
            IndexPtr mapped{raw};
            CATCH_REQUIRE(read_bytes == bytes.size());
            CATCH_REQUIRE(search(*mapped, queries, 50) == graph);
        }
    }
}

CATCH_TEST_CASE("PQ Vamana graph is built on the float data", "[runtime][pq]") {
    auto data = make_clustered_data(pq_n, pq_d, 12);
    auto queries = make_clustered_data(100, pq_d, 13);
    auto index = build_pq(data, rt::PQTableType::FP32, rt::MetricType::L2);
    auto exhaustive = search(*index, queries, pq_n);
    auto exact = exact_topk(data, queries, rt::MetricType::L2);

    // Measured 0.94 and 0.97 on the float-built graph; the build is not deterministic.
    auto graph = search(*index, queries, 20);
    CATCH_REQUIRE(overlap(graph, exhaustive) >= 0.9);
    CATCH_REQUIRE(overlap(graph, exact) >= 0.9 * overlap(exhaustive, exact));

    // Only the codes stay: the float data would be pq_n * pq_d * 4 bytes.
    rt::MemoryBreakdown memory;
    CATCH_REQUIRE(index->get_memory_breakdown(&memory).ok());
    CATCH_REQUIRE(memory.data_bytes > 0);
    CATCH_REQUIRE(memory.data_bytes < pq_n * pq_d * sizeof(float) / 2);
}

CATCH_TEST_CASE("PQ Vamana supports inner product", "[runtime][pq]") {
    auto data = make_clustered_data(pq_n, pq_d, 9);
    auto queries = make_clustered_data(50, pq_d, 10);
    auto index = build_pq(data, rt::PQTableType::FP32, rt::MetricType::INNER_PRODUCT);
    auto exhaustive = search(*index, queries, pq_n);
    auto exact = exact_topk(data, queries, rt::MetricType::INNER_PRODUCT);
    // Judged against exact IP: a float-built graph does not follow the PQ scan's own
    // ranking as closely (about 0.88 overlap at window 50) but keeps its true recall.
    auto graph = search(*index, queries, 50);
    CATCH_REQUIRE(overlap(graph, exact) >= 0.9 * overlap(exhaustive, exact));
}

CATCH_TEST_CASE("PQ Vamana build runs on the injected pool", "[runtime][pq]") {
    auto data = make_clustered_data(pq_n, pq_d, 11);
    CountingThreadPool pool;
    pool.pool_size = 4;

    rt::PQParameters pq_params;
    pq_params.subspace_width = 4;
    rt::VamanaIndex* raw = nullptr;
    auto status = rt::VamanaIndexPQ::build(
        &raw, pq_d, rt::MetricType::L2, pq_params, pool, rt::VamanaIndex::BuildParams{}
    );
    CATCH_REQUIRE(status.ok());
    IndexPtr index{raw};

    // The PQ compress and the graph build happen inside add(), not build().
    CATCH_REQUIRE(pool.num_calls == 0);
    CATCH_REQUIRE(index->add(pq_n, data.data()).ok());
    CATCH_REQUIRE(pool.num_calls > 0);

    // Searches run on the runtime's own pool, never on the borrowed one.
    const size_t calls_after_add = pool.num_calls;
    std::vector<float> queries(data.begin(), data.begin() + 8 * pq_d);
    search(*index, queries, 50);
    CATCH_REQUIRE(pool.num_calls == calls_after_add);
}

CATCH_TEST_CASE("PQ Vamana searches after the injected pool is gone", "[runtime][pq]") {
    auto data = make_clustered_data(pq_n, pq_d, 11);
    auto pool = std::make_unique<CountingThreadPool>();
    pool->pool_size = 4;

    rt::PQParameters pq_params;
    pq_params.subspace_width = 4;
    rt::VamanaIndex* raw = nullptr;
    auto status = rt::VamanaIndexPQ::build(
        &raw, pq_d, rt::MetricType::L2, pq_params, *pool, rt::VamanaIndex::BuildParams{}
    );
    CATCH_REQUIRE(status.ok());
    IndexPtr index{raw};
    CATCH_REQUIRE(index->add(pq_n, data.data()).ok());
    pool.reset();

    std::vector<float> queries(data.begin(), data.begin() + 8 * pq_d);
    search(*index, queries, 50);
}
