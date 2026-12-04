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
#include "svs/core/filter.h"

// Catch2
#include "catch2/catch_test_macros.hpp"

// stdlib
#include <cstddef>
#include <functional>
#include <thread>
#include <vector>

CATCH_TEST_CASE("Hit Rate Filter", "[core][filter]") {
    const auto every_fourth = [](size_t id) { return id % 4 == 0; };

    CATCH_SECTION("Forwards the wrapped filter") {
        const auto hit_rate = svs::HitRateFilter{every_fourth, 0.5f, 8};
        const auto filter = hit_rate.filter();
        for (size_t id = 0; id < 8; ++id) {
            CATCH_REQUIRE(filter(id) == every_fourth(id));
        }
    }

    CATCH_SECTION("Judges the rate after the minimum number of checks") {
        const auto hit_rate = svs::HitRateFilter{every_fourth, 0.5f, 8};
        const auto filter = hit_rate.filter();
        const auto cancel = hit_rate.cancel();
        // No check passes, yet there are too few of them to judge.
        for (size_t i = 0; i < 7; ++i) {
            filter(1);
            CATCH_REQUIRE(!cancel());
        }
        filter(1);
        CATCH_REQUIRE(cancel());
        // A rate that recovers lifts the cancellation: 9 of 17 checks pass.
        for (size_t i = 0; i < 9; ++i) {
            filter(0);
        }
        CATCH_REQUIRE(!cancel());
    }

    CATCH_SECTION("Accepts a rate equal to the minimum") {
        const auto hit_rate = svs::HitRateFilter{every_fourth, 0.25f, 8};
        const auto filter = hit_rate.filter();
        for (size_t id = 0; id < 8; ++id) {
            filter(id);
        }
        CATCH_REQUIRE(!hit_rate.cancel()());
        filter(9);
        CATCH_REQUIRE(hit_rate.cancel()());
    }

    CATCH_SECTION("Never cancels without a minimum rate") {
        const auto hit_rate = svs::HitRateFilter{every_fourth, 0.0f, 0};
        const auto filter = hit_rate.filter();
        CATCH_REQUIRE(!hit_rate.cancel()());
        for (size_t id = 1; id < 100; id += 4) {
            filter(id);
        }
        CATCH_REQUIRE(!hit_rate.cancel()());
    }

    CATCH_SECTION("Copies share the counts") {
        const auto hit_rate = svs::HitRateFilter{every_fourth, 0.5f, 4};
        const std::function<bool(size_t)> first = hit_rate.filter();
        const std::function<bool(size_t)> second = hit_rate.filter();
        const std::function<bool()> cancel = hit_rate.cancel();
        first(1);
        first(2);
        second(3);
        CATCH_REQUIRE(!cancel());
        second(5);
        CATCH_REQUIRE(cancel());
    }

    CATCH_SECTION("Counts the checks of all threads") {
        const size_t num_threads = 4;
        const size_t checks_per_thread = 10'000;
        // Reached only if no check of any thread is lost.
        const auto hit_rate =
            svs::HitRateFilter{every_fourth, 0.5f, num_threads * checks_per_thread};
        auto threads = std::vector<std::thread>{};
        for (size_t t = 0; t < num_threads; ++t) {
            threads.emplace_back([&, filter = hit_rate.filter()]() {
                for (size_t i = 0; i < checks_per_thread; ++i) {
                    filter(1);
                }
            });
        }
        for (auto& thread : threads) {
            thread.join();
        }
        CATCH_REQUIRE(hit_rate.cancel()());
    }
}
