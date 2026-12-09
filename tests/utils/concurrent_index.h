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

#pragma once

// Checks shared by the tests of ``svs::index::vamana::concurrent::MutableVamanaIndex``.

// svs
#include "svs/lib/narrow.h"

// catch2
#include "catch2/catch_test_macros.hpp"

// third-party
#include "tsl/robin_set.h"

// stl
#include <algorithm>
#include <cstddef>
#include <vector>

namespace svs_test {

// With no writer running, R(n) must hold exactly the in-neighbors of n, repeats included.
template <typename Index> void check_exact_reverse_edges(const Index& index) {
    using Idx = typename Index::internal_id_type;
    const auto& graph = index.view_graph();
    const auto* reverse_edges = graph.reverse_edges();
    CATCH_REQUIRE(reverse_edges != nullptr);

    const size_t num_nodes = graph.n_nodes();
    std::vector<std::vector<size_t>> expected(num_nodes);
    size_t out_of_range = 0;
    for (size_t src = 0; src < num_nodes; ++src) {
        for (auto dst : graph.get_node(svs::lib::narrow_cast<Idx>(src))) {
            if (dst < num_nodes) {
                expected[dst].push_back(src);
            } else {
                ++out_of_range;
            }
        }
    }

    size_t mismatches = 0;
    size_t first_mismatch = num_nodes;
    auto unused = tsl::robin_set<size_t>{};
    std::vector<size_t> actual;
    for (size_t dst = 0; dst < num_nodes; ++dst) {
        actual.clear();
        // collect() calls the filter once per entry, so rejecting each one lists R(dst).
        reverse_edges->collect(svs::lib::narrow_cast<Idx>(dst), unused, [&](size_t m) {
            actual.push_back(m);
            return true;
        });
        std::sort(actual.begin(), actual.end());
        std::sort(expected[dst].begin(), expected[dst].end());
        if (actual != expected[dst]) {
            ++mismatches;
            first_mismatch = std::min(first_mismatch, dst);
        }
    }
    CATCH_INFO("first mismatching node: " << first_mismatch);
    CATCH_REQUIRE(out_of_range == 0);
    CATCH_REQUIRE(mismatches == 0);
}

} // namespace svs_test
