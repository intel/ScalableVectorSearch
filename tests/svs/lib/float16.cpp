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

#include <cmath>
#include <cstdint>
#include <limits>
#include <type_traits>

#include "svs/lib/float16.h"
#include "svs/lib/narrow.h"

#include "catch2/catch_test_macros.hpp"

CATCH_TEST_CASE("Testing Float16", "[core][float16]") {
    CATCH_SECTION("Implicit Conversion") {
        svs::Float16 x{1.0f};
        float y = x;
        CATCH_REQUIRE(y == 1.0f);

        x = svs::Float16{-1};
        CATCH_REQUIRE(float{x} == -1.0f);

        // Construct from `size_t`
        x = svs::Float16{size_t{100}};
        CATCH_REQUIRE(float{x} == 100.0f);

        // Default Construction.
        CATCH_REQUIRE(svs::Float16{} == svs::Float16(float{0}));
    }

    CATCH_SECTION("Arithmetic") {
        CATCH_REQUIRE(svs::is_arithmetic_v<svs::Float16>);
        CATCH_REQUIRE(svs::is_signed_v<svs::Float16>);

        auto x = svs::Float16{1};
        auto y = svs::Float16{2};
        CATCH_REQUIRE(x + y == 3);
        CATCH_REQUIRE(x != y);
        CATCH_REQUIRE(x < y);
        CATCH_REQUIRE(!(y < x));
        CATCH_REQUIRE(y - x == svs::Float16(1));
    }

    CATCH_SECTION("Narrow") {
        float x_good{1.0f};
        auto y_good = svs::lib::narrow<svs::Float16>(x_good);
        CATCH_REQUIRE(float{y_good} == x_good);

        // Use low precision outside the bounds of `Float16`.
        float x_bad{0.000012f};
        CATCH_REQUIRE_THROWS_AS(
            svs::lib::narrow<svs::Float16>(x_bad), svs::lib::narrowing_error
        );

        // Fail when constructing from typemax integers
        CATCH_REQUIRE_THROWS_AS(
            svs::Float16(std::numeric_limits<size_t>::max() - 1), svs::lib::narrowing_error
        );

        CATCH_REQUIRE_THROWS_AS(
            svs::Float16(std::numeric_limits<int>::max() - int{1}),
            svs::lib::narrowing_error
        );
        CATCH_REQUIRE_THROWS_AS(
            svs::Float16(std::numeric_limits<int>::min() + int{1}),
            svs::lib::narrowing_error
        );
    }
}

CATCH_TEST_CASE("Float16 widens every bit pattern exactly", "[core][float16]") {
    // IEEE binary16 decoded from its fields with ldexp, sharing no code with Float16.
    auto reference = [](uint16_t raw) -> float {
        uint32_t exponent = (raw >> 10) & 0x1FU;
        uint32_t mantissa = raw & 0x3FFU;
        float sign = (raw & 0x8000U) != 0 ? -1.0F : 1.0F;
        if (exponent == 0x1FU) {
            return mantissa == 0 ? sign * std::numeric_limits<float>::infinity()
                                 : std::numeric_limits<float>::quiet_NaN();
        }
        if (exponent == 0) {
            return sign * std::ldexp(static_cast<float>(mantissa), -24);
        }
        return sign * std::ldexp(
                          1.0F + static_cast<float>(mantissa) / 1024.0F,
                          static_cast<int>(exponent) - 15
                      );
    };
    for (uint32_t raw = 0; raw <= 0xFFFFU; ++raw) {
        float expected = reference(static_cast<uint16_t>(raw));
        float actual = svs::Float16::from_raw(static_cast<uint16_t>(raw));
        if (std::isnan(expected)) {
            CATCH_REQUIRE(std::isnan(actual));
        } else {
            CATCH_REQUIRE(actual == expected);
            CATCH_REQUIRE(std::signbit(actual) == std::signbit(expected));
        }
    }
}
