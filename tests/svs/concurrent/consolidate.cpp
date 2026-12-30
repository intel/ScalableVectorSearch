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
#include "svs/concurrent/consolidate.h"

// svs
#include "svs/core/distance.h"
#include "svs/lib/timing.h"

// test utilities
#include "tests/utils/test_dataset.h"

// stl
#include <array>
#include <iostream>
#include <utility>

// catch2
#include "catch2/catch_test_macros.hpp"

namespace graphs = svs::index::vamana::concurrent::graphs;

namespace {

template <typename Graph, typename Predicate>
void check_post_conditions(const Graph& graph, Predicate&& predicate) {
    bool contains_deleted = false;
    svs::threads::UnitRange<size_t> node_range{0, graph.n_nodes()};
    for (size_t i : node_range) {
        if (predicate(i)) {
            contains_deleted = true;
            continue;
        }

        const auto& neighbors = graph.get_node(i);
        CATCH_REQUIRE(std::none_of(neighbors.begin(), neighbors.end(), predicate));

        // Don't invent nodes out of thin air.
        CATCH_REQUIRE(std::all_of(neighbors.begin(), neighbors.end(), [&](const auto& i) {
            return node_range.contains(i);
        }));
    }
    CATCH_REQUIRE(contains_deleted);
}

} // namespace

CATCH_TEST_CASE(
    "Consolidation retries a deleted replacement neighbor", "[concurrent][graph_index]"
) {
    using Idx = uint32_t;
    svs::data::SimpleData<float> data(4, 1);
    for (Idx i = 0; i < data.size(); ++i) {
        data.get_datum(i)[0] = static_cast<float>(i);
    }
    svs::threads::SequentialThreadPool threadpool;
    svs::distance::DistanceL2 distance;
    const std::array<Idx, 1> targets{1};

    for (bool reclaimed_before_filter : {false, true}) {
        CATCH_CAPTURE(reclaimed_before_filter);
        auto graph = graphs::SimpleGraph<Idx>(4, 2);
        graph.enable_reverse_edges();
        graph.add_edge(0, 1);
        graph.add_edge(1, 0);
        graph.add_edge(1, 2);
        graph.add_edge(2, 3);

        // Slot 2 is live when the walk from 0 discovers it. A different deletion
        // then either marks it Deleted or finishes reclaiming it before filtering.
        bool discovered = false;
        auto eligible = [&](Idx id) {
            return id == 2 ? !std::exchange(discovered, true) : id != 1;
        };
        auto should_remove = [&](Idx id) {
            return id == 1 || (id == 2 && reclaimed_before_filter && discovered);
        };
        svs::index::vamana::concurrent::consolidate(
            graph,
            data,
            threadpool,
            graph.max_degree(),
            data.size(),
            1.2f,
            distance,
            targets,
            should_remove,
            eligible
        );
        CATCH_REQUIRE(discovered);
        CATCH_REQUIRE(graph.get_node_degree(0) == 1);
        CATCH_REQUIRE(graph.has_edge(0, 3));
    }
}

CATCH_TEST_CASE(
    "Consolidation collects exits beyond the first eligible neighbor",
    "[concurrent][graph_index]"
) {
    using Idx = uint32_t;
    // The two exits are on opposite sides of the source so normal pruning keeps both.
    constexpr std::array<float, 5> positions{0, 0, -1, 0, 1};
    svs::data::SimpleData<float> data(positions.size(), 1);
    for (Idx i = 0; i < data.size(); ++i) {
        data.get_datum(i)[0] = positions[i];
    }
    svs::threads::SequentialThreadPool pool;
    svs::distance::DistanceL2 distance;
    auto graph = graphs::SimpleGraph<Idx>(5, 2);
    graph.enable_reverse_edges();
    graph.add_edge(0, 1);
    graph.add_edge(1, 2);
    graph.add_edge(1, 3);
    graph.add_edge(3, 1);
    graph.add_edge(3, 4);
    const std::array<Idx, 2> targets{1, 3};
    const auto removed = [](Idx i) { return i == 1 || i == 3; };
    const auto eligible = [&](Idx i) { return !removed(i); };

    svs::index::vamana::concurrent::consolidate(
        graph,
        data,
        pool,
        graph.max_degree(),
        data.size(),
        1.2f,
        distance,
        targets,
        removed,
        eligible
    );
    CATCH_CHECK(graph.has_edge(0, 2));
    CATCH_CHECK(graph.has_edge(0, 4));
}

CATCH_TEST_CASE(
    "Consolidation keeps a valid neighbor despite a deleted neighbor's backlink",
    "[concurrent][graph_index]"
) {
    using Idx = uint32_t;
    constexpr Idx src = 0, removed = 1, pending = 2, valid = 3;
    constexpr std::array<float, 4> positions{0, 1, 2, 3};
    svs::data::ConstSimpleDataView<float> data{positions.data(), positions.size(), 1};
    svs::threads::SequentialThreadPool pool;
    auto graph = graphs::SimpleGraph<Idx>(data.size(), 2);
    graph.enable_reverse_edges();
    graph.add_edge(src, removed);
    graph.add_edge(src, pending);
    graph.add_edge(removed, src);
    graph.add_edge(removed, valid);

    // If src takes the first settled position, pruning skips it and the closer
    // Pending neighbor prunes the only Valid alternative.
    svs::index::vamana::concurrent::consolidate(
        graph,
        data,
        pool,
        graph.max_degree(),
        data.size(),
        1.2f,
        svs::distance::DistanceL2{},
        std::array{removed},
        [](Idx id) { return id == removed; },
        [](Idx id) { return id != removed; },
        nullptr,
        [](Idx id) { return id == src || id == valid; }
    );
    CATCH_REQUIRE(graph.has_edge(src, valid));
}

CATCH_TEST_CASE("Concurrent Graph Consolidation", "[concurrent][graph_index]") {
    // The concurrent consolidate requires the concurrent graph type: its
    // `add_edge` returns `AddEdgeResult` rather than a degree, and it carries the
    // per-node sequence locks the lock-free readers validate against.
    auto graph = graphs::SimpleGraph<uint32_t>::load(test_dataset::graph_file());
    auto data = test_dataset::data_f32();
    auto threadpool = svs::threads::DefaultThreadPool(2);

    CATCH_SECTION("Remove Even Nodes") {
        auto tic = svs::lib::now();
        auto predicate = [](const auto& i) { return (i % 10) == 0; };

        svs::distance::DistanceL2 distance{};
        svs::index::vamana::concurrent::consolidate(
            graph, data, threadpool, graph.max_degree(), 750, 1.2, distance, predicate
        );
        std::cout << "Pruning took " << svs::lib::time_difference(svs::lib::now(), tic)
                  << std::endl;

        // Ensure that all non-deleted nodes only have non-deleted neighbors.
        check_post_conditions(graph, predicate);
    }
}
