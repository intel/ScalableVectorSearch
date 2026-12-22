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

// Headers under test: gem_build.h and the QEmd build_entry_points overload (gem.h).
#include "svs/index/vamana/gem_build.h"

// svs
#include "svs/core/data.h"
#include "svs/core/data/vector_set.h"
#include "svs/core/data/vector_set_view.h"
#include "svs/core/distance/gem.h"
#include "svs/core/distance/gem_pair_cache.h"
#include "svs/core/distance/gem_router.h"
#include "svs/core/graph.h"
#include "svs/extensions/vamana/gem.h"
#include "svs/index/vamana/connectivity.h"
#include "svs/lib/threads.h"

// tests
#include "tests/svs/index/vamana/gem_test_utils.h"

// catch2
#include "catch2/catch_test_macros.hpp"

// stl
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <memory>
#include <span>
#include <vector>

namespace {

using svs::distance::QEmd;
using svs_test::gem::make_centroid_table;
using svs_test::gem::make_centroids;
using svs_test::gem::make_doc_corpus;
using svs_test::gem::round_robin_coarse_of_fine;

} // namespace

// Covers the no-router / all-unrepresented fallback for GEM entry-point routing at the
// layer that owns it; gem_routing.cpp's GemRoutedInitializer mirrors it without repeating.
CATCH_TEST_CASE("gem_insert_order and build_entry_points", "[vamana][gem][gem_build]") {
    namespace v = svs::index::vamana;
    namespace ext = v::extensions;

    CATCH_SECTION("gem_insert_order dedups representatives ahead of the rest, ascending") {
        svs::distance::GemRouter router;
        router.coarse_of_fine = {0, 0, 1, 1, 2, 2};
        router.representative = {4, 2, svs::distance::GemRouter::no_representative, 2};
        router.nprobe = 2;

        auto order = v::gem_insert_order<uint32_t>(router, 6);
        auto sorted_order = order;
        std::sort(sorted_order.begin(), sorted_order.end());
        CATCH_REQUIRE(sorted_order == std::vector<uint32_t>{0, 1, 2, 3, 4, 5});
        CATCH_REQUIRE(order.size() >= 2);
        CATCH_REQUIRE(order[0] == 2);
        CATCH_REQUIRE(order[1] == 4);
        CATCH_REQUIRE(
            std::vector<uint32_t>(order.begin() + 2, order.end()) ==
            std::vector<uint32_t>{0, 1, 3, 5}
        );
    }

    auto centroids = make_centroids(0xB001);
    auto table = make_centroid_table(centroids);
    auto doc_corpus = make_doc_corpus(20, 0xB002);
    auto docs = doc_corpus.view();
    std::vector<uint32_t> entry_points{3};
    std::vector<uint32_t> scratch;

    CATCH_SECTION("No router returns entry_points unchanged") {
        QEmd distance{table};
        auto result = ext::build_entry_points(
            docs, distance, uint32_t{7}, std::span<const uint32_t>(entry_points), scratch
        );
        CATCH_REQUIRE(std::vector<uint32_t>(result.begin(), result.end()) == entry_points);
    }

    CATCH_SECTION("Every cluster unrepresented falls back to entry_points") {
        svs::distance::GemRouter all_norep;
        all_norep.coarse_of_fine = round_robin_coarse_of_fine(4);
        all_norep.representative.assign(4, svs::distance::GemRouter::no_representative);
        all_norep.nprobe = 2;
        auto router_ptr = std::make_shared<const svs::distance::GemRouter>(all_norep);

        QEmd distance{table, router_ptr};
        auto result = ext::build_entry_points(
            docs, distance, uint32_t{7}, std::span<const uint32_t>(entry_points), scratch
        );
        CATCH_REQUIRE(std::vector<uint32_t>(result.begin(), result.end()) == entry_points);
    }

    CATCH_SECTION("A real router returns entry_points union routed, minus node_id") {
        constexpr size_t num_coarse = 4;
        auto router = svs::distance::GemRouter::build(
            round_robin_coarse_of_fine(num_coarse), num_coarse, docs, size_t{1}, size_t{2}
        );
        auto router_ptr = std::make_shared<const svs::distance::GemRouter>(router);
        QEmd distance{table, router_ptr};

        uint32_t node_id = 7;
        auto doc = docs.get_datum(node_id);
        std::vector<uint32_t> doc_ids(doc.data(), doc.data() + doc.cardinality());

        std::vector<uint32_t> routed;
        svs::distance::GemRouter::IdScratch id_scratch;
        router.route_ids(doc_ids, router.nprobe, routed, id_scratch);

        std::vector<uint32_t> expected(entry_points.begin(), entry_points.end());
        expected.insert(expected.end(), routed.begin(), routed.end());
        std::sort(expected.begin(), expected.end());
        expected.erase(std::unique(expected.begin(), expected.end()), expected.end());
        expected.erase(
            std::remove(expected.begin(), expected.end(), node_id), expected.end()
        );

        auto result = ext::build_entry_points(
            docs, distance, node_id, std::span<const uint32_t>(entry_points), scratch
        );
        CATCH_REQUIRE(std::vector<uint32_t>(result.begin(), result.end()) == expected);
    }
}

CATCH_TEST_CASE("build_gem_graph", "[vamana][gem][gem_build]") {
    namespace v = svs::index::vamana;

    auto centroids = make_centroids(0xB003);
    auto table = make_centroid_table(centroids);

    const size_t n_docs = 300;
    auto doc_corpus = make_doc_corpus(n_docs, 0xB004);
    auto docs = doc_corpus.view();

    auto params = v::VamanaBuildParameters{1.2F, 16, 32, 64, 16, true};
    const uint32_t entry_point = 0;

    constexpr size_t num_coarse = 8;
    auto router = svs::distance::GemRouter::build(
        round_robin_coarse_of_fine(num_coarse), num_coarse, docs, size_t{1}, size_t{3}
    );
    auto router_ptr = std::make_shared<const svs::distance::GemRouter>(router);

    for (auto maybe_router :
         {std::shared_ptr<const svs::distance::GemRouter>(nullptr), router_ptr}) {
        QEmd distance{table, std::move(maybe_router)};
        auto pool = svs::threads::DefaultThreadPool(1);
        auto [graph, report] =
            v::build_gem_graph(docs, distance, params, pool, entry_point);

        CATCH_REQUIRE(report.documents == n_docs);
        CATCH_REQUIRE(report.unreachable_after_repair == 0);
        svs_test::require_degree_bound(graph, params.graph_max_degree);
    }
}

CATCH_TEST_CASE("build_gem_graph with the qEMD pair cache", "[vamana][gem][gem_build]") {
    namespace v = svs::index::vamana;
    using svs::distance::PairCachedQEmd;
    using svs::distance::PairDistanceCache;

    auto table = make_centroid_table(make_centroids(0xB005));
    const size_t n_docs = 300;
    auto doc_corpus = make_doc_corpus(n_docs, 0xB006);
    auto docs = doc_corpus.view();
    auto params = v::VamanaBuildParameters{1.2F, 16, 32, 64, 16, true};
    const uint32_t entry_point = 0;
    QEmd distance{table};
    auto pool = svs::threads::DefaultThreadPool(4);

    CATCH_SECTION("GemPairCache::On builds a connected, degree-bounded graph") {
        auto [graph, report] = v::build_gem_graph(
            docs, distance, params, pool, entry_point, v::GemPairCache::On
        );
        CATCH_REQUIRE(report.documents == n_docs);
        CATCH_REQUIRE(report.unreachable_after_repair == 0);
        svs_test::require_degree_bound(graph, params.graph_max_degree);
        CATCH_REQUIRE(report.pair_cache_hits > 0);
        CATCH_REQUIRE(report.pair_cache_hits < report.pair_cache_lookups);
        CATCH_REQUIRE(
            report.pair_cache_hit_rate() ==
            static_cast<double>(report.pair_cache_hits) /
                static_cast<double>(report.pair_cache_lookups)
        );
    }

    CATCH_SECTION("GemPairCache::Off reports no pair-cache lookups") {
        auto [graph, report] = v::build_gem_graph(
            docs, distance, params, pool, entry_point, v::GemPairCache::Off
        );
        CATCH_REQUIRE(report.pair_cache_lookups == 0);
        CATCH_REQUIRE(report.pair_cache_hits == 0);
        CATCH_REQUIRE(report.pair_cache_hit_rate() == 0.0);
    }

    CATCH_SECTION("Sizing and the first-pass readings reach the report and the callback") {
        size_t budget = size_t{1} << 16;
        std::vector<v::GemBuildReport> seen;
        v::GemBuildOptions options{
            v::GemPairCache{true, budget},
            [&](const v::GemBuildReport& progress) { seen.push_back(progress); }};
        auto [graph, report] =
            v::build_gem_graph(docs, distance, params, pool, entry_point, options);

        CATCH_REQUIRE(report.pair_cache_budget_bytes == budget);
        CATCH_REQUIRE(
            report.pair_cache_slots ==
            PairDistanceCache::slots_for_documents(n_docs, budget)
        );
        CATCH_REQUIRE(
            report.pair_cache_slots_per_doc ==
            PairDistanceCache::slots_per_document(n_docs, budget)
        );
        CATCH_REQUIRE(
            report.pair_cache_predicted_hit_rate ==
            PairDistanceCache::predicted_hit_rate(report.pair_cache_slots_per_doc, n_docs)
        );

        const auto& readings = report.pair_cache_readings;
        CATCH_REQUIRE(readings.size() == v::kPairCacheReadingFractions.size());
        for (size_t i = 0; i < readings.size(); ++i) {
            CATCH_REQUIRE(readings[i].target_fraction == v::kPairCacheReadingFractions[i]);
            CATCH_REQUIRE(readings[i].inserted_fraction >= readings[i].target_fraction);
            CATCH_REQUIRE(readings[i].hits <= readings[i].lookups);
            CATCH_REQUIRE(readings[i].lookups <= report.pair_cache_lookups);
            if (i > 0) {
                CATCH_REQUIRE(readings[i].lookups >= readings[i - 1].lookups);
            }
        }
        CATCH_REQUIRE(readings.back().lookups > 0);

        // One call once sized, then one per reading, each with the readings so far.
        CATCH_REQUIRE(seen.size() == readings.size() + 1);
        CATCH_REQUIRE(seen.front().pair_cache_readings.empty());
        CATCH_REQUIRE(seen.front().pair_cache_slots == report.pair_cache_slots);
        for (size_t i = 1; i < seen.size(); ++i) {
            CATCH_REQUIRE(seen[i].pair_cache_readings.size() == i);
            CATCH_REQUIRE(
                seen[i].pair_cache_readings.back().lookups == readings[i - 1].lookups
            );
        }
    }

    CATCH_SECTION("With the cache off, the callback never runs and sizing stays zero") {
        bool called = false;
        v::GemBuildOptions options{
            v::GemPairCache::Off, [&](const v::GemBuildReport&) { called = true; }};
        auto [graph, report] =
            v::build_gem_graph(docs, distance, params, pool, entry_point, options);
        CATCH_REQUIRE(!called);
        CATCH_REQUIRE(report.pair_cache_slots == 0);
        CATCH_REQUIRE(report.pair_cache_predicted_hit_rate == 0.0);
        CATCH_REQUIRE(report.pair_cache_readings.empty());
    }

    CATCH_SECTION("A budget-bounded cache builds a connected, degree-bounded graph") {
        auto [graph, report] = v::build_gem_graph(
            docs, distance, params, pool, entry_point, v::GemPairCache{true, 1 << 16}
        );
        CATCH_REQUIRE(report.unreachable_after_repair == 0);
        svs_test::require_degree_bound(graph, params.graph_max_degree);
    }

    // The small budget holds far fewer slots than the build solves pairs, so the build
    // replaces entries while other threads read them.
    for (size_t budget : {PairDistanceCache::kDefaultBudgetBytes, size_t{1} << 16}) {
        CATCH_DYNAMIC_SECTION(
            "After a build with a " << budget
                                    << "-byte budget, every cached distance is its solve"
        ) {
            auto cache = PairDistanceCache::for_documents(n_docs, budget);
            CATCH_REQUIRE(cache->memory_bytes() <= budget);
            PairCachedQEmd cached{distance, cache};
            v::gem_build_detail::build_gem_graph_with(
                docs,
                cached,
                params,
                pool,
                entry_point,
                svs::HugepageAllocator<uint32_t>{},
                svs::logging::get()
            );

            auto bits = [](float x) {
                uint32_t out;
                std::memcpy(&out, &x, sizeof(out));
                return out;
            };
            size_t cached_pairs = 0;
            for (size_t i = 0; i < n_docs; ++i) {
                for (size_t j = 0; j < n_docs; ++j) {
                    auto a = docs.get_datum(i);
                    auto b = docs.get_datum(j);
                    if (i < j && cache->find(a.data(), b.data())) {
                        ++cached_pairs;
                    }
                    float expected = std::less<const void*>{}(b.data(), a.data())
                                         ? distance.compute(b, a)
                                         : distance.compute(a, b);
                    CATCH_REQUIRE(bits(cached.compute(a, b)) == bits(expected));
                }
            }
            CATCH_REQUIRE(cached_pairs > 0);
            CATCH_REQUIRE(cached_pairs <= cache->size());
        }
    }
}
