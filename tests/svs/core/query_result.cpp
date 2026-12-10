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

using Row = svs::RangeQueryRow<size_t>;

// Return a row holding `count` neighbors: IDs from `first_id` on, distance = ID / 2.
Row make_row(size_t first_id, size_t count) {
    auto row = Row{};
    for (size_t i = 0; i < count; ++i) {
        row.emplace_back(first_id + i, static_cast<float>(first_id + i) / 2);
    }
    return row;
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

    CATCH_SECTION("Rows of several queries") {
        auto rows = std::vector<Row>{};
        rows.push_back(make_row(0, 2));
        rows.push_back(make_row(10, 0));
        rows.push_back(make_row(20, 3));
        rows.push_back(make_row(30, 4));
        rows.push_back(make_row(40, 0));
        CATCH_REQUIRE(rows[3].size() == 4);
        results.assign(rows);

        CATCH_REQUIRE(results.n_queries() == 5);
        CATCH_REQUIRE(results.n_results() == 9);
        CATCH_REQUIRE(results.indices().size() == 9);
        CATCH_REQUIRE(results.distances().size() == 9);
        const auto offsets = std::vector<size_t>{0, 2, 2, 5, 9, 9};
        CATCH_REQUIRE(
            std::vector<size_t>(results.offsets().begin(), results.offsets().end()) ==
            offsets
        );
        check_row(results, 0, 0, 2);
        check_row(results, 1, 10, 0);
        check_row(results, 2, 20, 3);
        check_row(results, 3, 30, 4);
        check_row(results, 4, 40, 0);

        // Assigning again discards the previous rows.
        rows.clear();
        rows.push_back(make_row(5, 1));
        rows.push_back(make_row(6, 1));
        results.assign(rows);
        CATCH_REQUIRE(results.n_queries() == 2);
        CATCH_REQUIRE(results.n_results() == 2);
        check_row(results, 0, 5, 1);
        check_row(results, 1, 6, 1);
    }

    CATCH_SECTION("Row of one query") {
        // Takes the path where the result takes the row over instead of copying it.
        auto rows = std::vector<Row>{};
        rows.push_back(make_row(0, 3));
        results.assign(rows);
        CATCH_REQUIRE(results.n_queries() == 1);
        CATCH_REQUIRE(results.n_results() == 3);
        check_row(results, 0, 0, 3);
    }

    CATCH_SECTION("Modifying the IDs") {
        auto rows = std::vector<Row>{};
        rows.push_back(make_row(0, 2));
        rows.push_back(make_row(10, 1));
        results.assign(rows);
        for (auto& id : results.indices()) {
            id += 100;
        }
        CATCH_REQUIRE(results.index(0, 0) == 100);
        CATCH_REQUIRE(results.index(0, 1) == 101);
        CATCH_REQUIRE(results.distance(0, 1) == 0.5f);
        CATCH_REQUIRE(results.index(1, 0) == 110);
        CATCH_REQUIRE(results.distance(1, 0) == 5.0f);
    }

    CATCH_SECTION("Erasing neighbors") {
        auto rows = std::vector<Row>{};
        rows.push_back(make_row(0, 3));
        rows.push_back(make_row(10, 6));
        rows.push_back(make_row(20, 1));
        rows.push_back(make_row(31, 1));
        results.assign(rows);
        results.erase_if([](size_t id) { return id % 2 == 0; });

        CATCH_REQUIRE(results.n_queries() == 4);
        CATCH_REQUIRE(results.n_results() == 5);
        check_row(results, 0, 1, 1);
        CATCH_REQUIRE(results.n_neighbors(1) == 3);
        CATCH_REQUIRE(results.index(1, 0) == 11);
        CATCH_REQUIRE(results.index(1, 1) == 13);
        CATCH_REQUIRE(results.index(1, 2) == 15);
        CATCH_REQUIRE(results.distance(1, 2) == 7.5f);
        CATCH_REQUIRE(results.n_neighbors(2) == 0);
        check_row(results, 3, 31, 1);
        const auto offsets = std::vector<size_t>{0, 1, 4, 4, 5};
        CATCH_REQUIRE(
            std::vector<size_t>(results.offsets().begin(), results.offsets().end()) ==
            offsets
        );

        // Nothing to erase leaves the rows as they are.
        results.erase_if([](size_t) { return false; });
        CATCH_REQUIRE(results.n_results() == 5);
        check_row(results, 3, 31, 1);
    }

    CATCH_SECTION("No queries") {
        results.assign({});
        CATCH_REQUIRE(results.n_queries() == 0);
        CATCH_REQUIRE(results.n_results() == 0);
        CATCH_REQUIRE(results.offsets().size() == 1);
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
