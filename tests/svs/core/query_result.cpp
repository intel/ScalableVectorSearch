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

// Header under test.
#include "svs/core/query_result.h"

// Catch2
#include "catch2/catch_test_macros.hpp"

// stdlib
#include <cstddef>
#include <vector>

namespace {

using Rows = svs::RangeQueryRows<size_t>;

// Collect a row holding `count` neighbors: IDs from `first_id` on, distance = ID / 2.
void add_row(Rows& rows, size_t first_id, size_t count) {
    for (size_t i = 0; i < count; ++i) {
        rows.emplace_back(first_id + i, static_cast<float>(first_id + i) / 2);
    }
    rows.end_row();
}

void check_row(
    const svs::RangeQueryResult<size_t>& results,
    size_t query,
    size_t first_id,
    size_t count
) {
    CATCH_REQUIRE(results.n_neighbors(query) == count);
    CATCH_REQUIRE(results.indices(query).size() == count);
    CATCH_REQUIRE(results.distances(query).size() == count);
    for (size_t i = 0; i < count; ++i) {
        CATCH_REQUIRE(results.index(query, i) == first_id + i);
        CATCH_REQUIRE(results.distance(query, i) == static_cast<float>(first_id + i) / 2);
        CATCH_REQUIRE(results.indices(query)[i] == first_id + i);
    }
}

} // namespace

CATCH_TEST_CASE("Range Query Result", "[core][query_result][range]") {
    auto results = svs::RangeQueryResult<size_t>{};
    CATCH_REQUIRE(results.n_queries() == 0);
    CATCH_REQUIRE(results.n_results() == 0);
    CATCH_REQUIRE(results.offsets().size() == 1);
    CATCH_REQUIRE(results.offsets()[0] == 0);

    CATCH_SECTION("Rows of several threads") {
        // Blocks come in the order of the threads, not of the queries.
        auto blocks = std::vector<Rows>(3);
        blocks[0].restart(3);
        add_row(blocks[0], 30, 4);
        add_row(blocks[0], 40, 0);
        blocks[1].restart(0);
        add_row(blocks[1], 0, 2);
        add_row(blocks[1], 10, 0);
        add_row(blocks[1], 20, 3);
        // The last thread had nothing to do, and one query is left without a row.
        results.assign(6, blocks);

        CATCH_REQUIRE(results.n_queries() == 6);
        CATCH_REQUIRE(results.n_results() == 9);
        CATCH_REQUIRE(results.indices().size() == 9);
        CATCH_REQUIRE(results.distances().size() == 9);
        const auto offsets = std::vector<size_t>{0, 2, 2, 5, 9, 9, 9};
        CATCH_REQUIRE(
            std::vector<size_t>(results.offsets().begin(), results.offsets().end()) ==
            offsets
        );
        check_row(results, 0, 0, 2);
        check_row(results, 1, 10, 0);
        check_row(results, 2, 20, 3);
        check_row(results, 3, 30, 4);
        check_row(results, 4, 40, 0);
        check_row(results, 5, 0, 0);

        // Assigning again discards the previous rows.
        blocks.resize(1);
        blocks[0].restart(0);
        add_row(blocks[0], 5, 1);
        results.assign(1, blocks);
        CATCH_REQUIRE(results.n_queries() == 1);
        CATCH_REQUIRE(results.n_results() == 1);
        check_row(results, 0, 5, 1);
    }

    CATCH_SECTION("Rows of one thread") {
        auto blocks = std::vector<Rows>(1);
        blocks[0].restart(0);
        add_row(blocks[0], 0, 3);
        add_row(blocks[0], 10, 0);
        add_row(blocks[0], 20, 2);
        CATCH_REQUIRE(blocks[0].first_query() == 0);
        CATCH_REQUIRE(blocks[0].n_queries() == 3);
        results.assign(3, blocks);
        CATCH_REQUIRE(results.n_results() == 5);
        check_row(results, 0, 0, 3);
        check_row(results, 1, 10, 0);
        check_row(results, 2, 20, 2);
    }

    CATCH_SECTION("A neighbor of an unfinished row is not a result") {
        auto blocks = std::vector<Rows>(1);
        blocks[0].restart(0);
        add_row(blocks[0], 0, 2);
        blocks[0].emplace_back(7, 3.5f);
        results.assign(1, blocks);
        CATCH_REQUIRE(results.n_results() == 2);
        check_row(results, 0, 0, 2);
    }

    CATCH_SECTION("Erasing from the row being collected") {
        auto blocks = std::vector<Rows>(1);
        auto& rows = blocks[0];
        rows.restart(0);
        add_row(rows, 0, 3);
        for (size_t id = 10; id < 16; ++id) {
            rows.emplace_back(id, static_cast<float>(id) / 2);
        }
        // Only the row being collected is touched: the first row holds even IDs too.
        rows.erase_if([](size_t id) { return id % 2 == 0; });
        rows.end_row();
        rows.erase_if([](size_t) { return true; });
        rows.end_row();
        results.assign(3, blocks);

        check_row(results, 0, 0, 3);
        CATCH_REQUIRE(results.n_neighbors(1) == 3);
        CATCH_REQUIRE(results.index(1, 0) == 11);
        CATCH_REQUIRE(results.index(1, 1) == 13);
        CATCH_REQUIRE(results.index(1, 2) == 15);
        CATCH_REQUIRE(results.distance(1, 2) == 7.5f);
        CATCH_REQUIRE(results.n_neighbors(2) == 0);
    }

    CATCH_SECTION("No queries") {
        results.assign(0, {});
        CATCH_REQUIRE(results.n_queries() == 0);
        CATCH_REQUIRE(results.n_results() == 0);
    }

    CATCH_SECTION("Queries without neighbors") {
        results = svs::RangeQueryResult<size_t>(4);
        CATCH_REQUIRE(results.n_queries() == 4);
        CATCH_REQUIRE(results.n_results() == 0);
        CATCH_REQUIRE(results.offsets().size() == 5);
        for (size_t q = 0; q < 4; ++q) {
            check_row(results, q, 0, 0);
        }
    }
}
