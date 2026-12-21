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

// Headers under test: qemd_account.h and the account build_gem_graph reports.
#include "svs/core/distance/qemd_account.h"
#include "svs/index/vamana/gem_build.h"

// svs
#include "svs/core/distance/gem.h"
#include "svs/lib/threads.h"

// tests
#include "tests/svs/index/vamana/gem_test_utils.h"

// catch2
#include "catch2/catch_test_macros.hpp"

// stl
#include <cstdint>
#include <optional>
#include <thread>

namespace {

using svs::distance::QemdAccount;
using svs::distance::QemdPhase;

uint64_t
total(const QemdAccount& account, uint64_t svs::distance::QemdPhaseAccount::*field) {
    uint64_t sum = 0;
    for (const auto& phase : account.phases) {
        sum += phase.*field;
    }
    return sum;
}

} // namespace

CATCH_TEST_CASE("qEMD request account", "[vamana][gem][gem_build][qemd_account]") {
    namespace v = svs::index::vamana;
    using svs::distance::QemdPhaseAccount;

    auto table = svs_test::gem::make_centroid_table(svs_test::gem::make_centroids(0xB007));
    const size_t n_docs = 300;
    auto doc_corpus = svs_test::gem::make_doc_corpus(n_docs, 0xB008);
    auto docs = doc_corpus.view();
    auto params = v::VamanaBuildParameters{1.2F, 16, 32, 64, 16, true};
    const uint32_t entry_point = 0;
    auto pool = svs::threads::DefaultThreadPool(4);

    auto require_balanced = [](const QemdAccount& account) {
        for (const auto& phase : account.phases) {
            CATCH_REQUIRE(phase.identity_holds());
        }
        CATCH_REQUIRE(account[QemdPhase::search].requests > 0);
        CATCH_REQUIRE(account[QemdPhase::prune].requests > 0);
    };

    CATCH_SECTION("With the pair cache, hits match the cache's own count") {
        svs::distance::QEmd distance{
            table, nullptr, svs::distance::TransportStart::NorthWest, 0.1F};
        auto [graph, report] = v::build_gem_graph(
            docs, distance, params, pool, entry_point, v::GemPairCache::On
        );
        require_balanced(report.qemd_account);
        CATCH_REQUIRE(total(report.qemd_account, &QemdPhaseAccount::skipped_bound) > 0);
        uint64_t hits = total(report.qemd_account, &QemdPhaseAccount::cache_hits);
        CATCH_REQUIRE(hits > 0);
        CATCH_REQUIRE(hits == report.pair_cache_hits);
        // Every document is non-empty, so every hit or solve went through a lookup.
        CATCH_REQUIRE(
            hits + total(report.qemd_account, &QemdPhaseAccount::solved) ==
            report.pair_cache_lookups
        );
    }

    CATCH_SECTION("Without the pair cache, nothing is a cache hit") {
        svs::distance::QEmd distance{
            table, nullptr, svs::distance::TransportStart::NorthWest, 0.1F};
        auto [graph, report] = v::build_gem_graph(
            docs, distance, params, pool, entry_point, v::GemPairCache::Off
        );
        require_balanced(report.qemd_account);
        CATCH_REQUIRE(total(report.qemd_account, &QemdPhaseAccount::cache_hits) == 0);
        CATCH_REQUIRE(total(report.qemd_account, &QemdPhaseAccount::skipped_bound) > 0);
    }

    // The runtime maps qemd_skip_s 0 to an unset skip.
    CATCH_SECTION("With the skip off, nothing is skipped") {
        svs::distance::QEmd distance{
            table, nullptr, svs::distance::TransportStart::NorthWest, std::nullopt};
        for (auto cache : {v::GemPairCache::Off, v::GemPairCache::On}) {
            auto [graph, report] =
                v::build_gem_graph(docs, distance, params, pool, entry_point, cache);
            require_balanced(report.qemd_account);
            CATCH_REQUIRE(
                total(report.qemd_account, &QemdPhaseAccount::skipped_bound) == 0
            );
        }
    }

    CATCH_SECTION("Counts of a thread that has exited stay in the total") {
        auto before = svs::distance::qemd_account_total();
        std::thread worker{[] {
            svs::distance::QemdPhaseScope<true> phase{QemdPhase::prune};
            svs::distance::qemd_count_request();
            svs::distance::qemd_count_skipped_bound();
        }};
        worker.join();
        auto delta = svs::distance::qemd_account_total() - before;
        CATCH_REQUIRE(delta[QemdPhase::prune].requests == 1);
        CATCH_REQUIRE(delta[QemdPhase::prune].skipped_bound == 1);
        CATCH_REQUIRE(delta[QemdPhase::other].requests == 0);
        CATCH_REQUIRE(delta.identity_holds());
    }
}
