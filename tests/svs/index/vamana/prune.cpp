/*
 * Copyright 2023 Intel Corporation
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

// header under test
#include "svs/index/vamana/prune.h"

// svs
#include "svs/core/data/simple.h"
#include "svs/core/distance.h"
#include "svs/lib/neighbor.h"

// catch2
#include "catch2/catch_test_macros.hpp"

// stl
#include <cstdint>
#include <span>
#include <vector>

namespace {

// Shared compute: a 1-D squared L2 distance, counted so the test can observe how many
// real solves the lower-bound skip avoided.
struct CountingCompute {
    using compare = std::less<>;
    uint64_t* counter;

    template <typename A, typename B> float compute(A a, B b) const {
        ++(*counter);
        return svs::distance::compute(svs::distance::DistanceL2{}, a, b);
    }
};

// No `lower_bound`: forces `has_lower_bound` false, so prune.h takes the pre-existing
// path with no skip. The "without the skip" baseline for the test below.
struct UnboundedTestDistance : CountingCompute {};

// Exact (not merely valid) lower bound: equal to the true distance, so the skip fires
// whenever a later candidate's ratio could not have raised the running max anyway.
struct BoundedTestDistance : CountingCompute {
    template <typename A, typename B> float lower_bound(A a, B b) const {
        return svs::distance::compute(svs::distance::DistanceL2{}, a, b);
    }
};

} // namespace

CATCH_TEST_CASE("Pruning", "[index][vamana]") {
    namespace v = svs::index::vamana;
    // Protect against changes to the default strategies getting merged.
    static_assert(std::is_same_v<
                  v::prune_strategy_t<svs::distance::DistanceL2>,
                  v::ProgressivePruneStrategy>);
    static_assert(std::is_same_v<
                  v::prune_strategy_t<svs::distance::DistanceIP>,
                  v::IterativePruneStrategy>);
    static_assert(std::is_same_v<
                  v::prune_strategy_t<svs::distance::DistanceCosineSimilarity>,
                  v::IterativePruneStrategy>);

    CATCH_SECTION("Iterative Strategy") {
        CATCH_SECTION("Prune State") {
            CATCH_REQUIRE(
                v::reenable(v::PruneState::Available) == v::PruneState::Available
            );
            CATCH_REQUIRE(v::reenable(v::PruneState::Added) == v::PruneState::Added);
            CATCH_REQUIRE(v::reenable(v::PruneState::Pruned) == v::PruneState::Available);

            CATCH_REQUIRE(v::excluded(v::PruneState::Available) == false);
            CATCH_REQUIRE(v::excluded(v::PruneState::Added) == true);
            CATCH_REQUIRE(v::excluded(v::PruneState::Pruned) == true);
        }
    }
}

CATCH_TEST_CASE(
    "Progressive prune lower_bound skip matches the unskipped result", "[index][vamana]"
) {
    namespace v = svs::index::vamana;

    // dims=1; id 2's value is close to id 0 (added first) and far from id 1 (added
    // second), so id 1's turn reconsiders id 2 with a ratio that cannot raise its
    // running max -- the case the skip exists for.
    auto data = svs::data::SimpleData<float>(3, 1);
    data.set_datum(0, std::vector<float>{0.0F});
    data.set_datum(1, std::vector<float>{100.0F});
    data.set_datum(2, std::vector<float>{4.0F});
    auto accessor = svs::data::GetDatumAccessor{};

    auto pool_vec = std::vector<svs::Neighbor<uint32_t>>{
        svs::Neighbor<uint32_t>(0, 1.0F),
        svs::Neighbor<uint32_t>(1, 5.0F),
        svs::Neighbor<uint32_t>(2, 10.0F)};
    auto pool = std::span<const svs::Neighbor<uint32_t>>(pool_vec);

    uint64_t bounded_calls = 0;
    uint64_t unbounded_calls = 0;
    auto bounded_dist = BoundedTestDistance{&bounded_calls};
    auto unbounded_dist = UnboundedTestDistance{&unbounded_calls};

    std::vector<uint32_t> bounded_result;
    std::vector<uint32_t> unbounded_result;

    v::heuristic_prune_neighbors(
        v::ProgressivePruneStrategy{},
        3,
        1.0F,
        data,
        accessor,
        bounded_dist,
        uint32_t(999),
        pool,
        bounded_result
    );
    v::heuristic_prune_neighbors(
        v::ProgressivePruneStrategy{},
        3,
        1.0F,
        data,
        accessor,
        unbounded_dist,
        uint32_t(999),
        pool,
        unbounded_result
    );

    CATCH_REQUIRE(bounded_result == unbounded_result);
    CATCH_REQUIRE(bounded_calls < unbounded_calls);
}
