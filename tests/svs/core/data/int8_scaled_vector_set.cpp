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

// header under test
#include "svs/core/data/int8_scaled_vector_set.h"

// svs
#include "svs/concepts/vector_set.h"
#include "svs/core/data/vector_set.h"
#include "svs/lib/saveload.h"

// tests
#include "tests/utils/utils.h"

// catch2
#include "catch2/catch_approx.hpp"
#include "catch2/catch_test_macros.hpp"

// stl
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

namespace {

// fp64 oracle for one token's quantization, independent of
// `quantization::quantize_token_int8`'s implementation: recomputes scale and the clipped
// round from first principles.
std::pair<std::vector<int8_t>, double> quantize_reference(const std::vector<float>& src) {
    double max_abs = 0.0;
    for (float v : src) {
        max_abs = std::max(max_abs, std::abs(static_cast<double>(v)));
    }
    double scale = std::max(max_abs / 127.0, 1e-12);
    std::vector<int8_t> q(src.size());
    for (size_t i = 0; i < src.size(); ++i) {
        double rounded = std::round(static_cast<double>(src[i]) / scale);
        rounded = std::clamp(rounded, -127.0, 127.0);
        q[i] = static_cast<int8_t>(rounded);
    }
    return {q, scale};
}

svs::data::VectorSetData<float> make_fp32_tokens() {
    // 2 documents: cardinalities 2 and 1, dimension 3.
    auto tokens = svs::data::SimpleData<float>(3, 3);
    tokens.set_datum(0, std::vector<float>{1.0F, -2.0F, 0.5F});
    tokens.set_datum(1, std::vector<float>{0.0F, 0.0F, 0.0F});
    tokens.set_datum(2, std::vector<float>{3.0F, 3.0F, -3.0F});
    return svs::data::VectorSetData<float>(
        std::move(tokens), std::vector<uint64_t>{0, 2, 3}
    );
}

} // namespace

CATCH_TEST_CASE("quantize_token_int8", "[core][data][int8_scaled]") {
    std::mt19937 rng(0x5CA1AB1E);
    std::uniform_real_distribution<float> dist(-5.0F, 5.0F);

    CATCH_SECTION("Matches an independent fp64 oracle on random tokens") {
        for (int trial = 0; trial < 200; ++trial) {
            size_t dim = 1 + (trial % 129);
            std::vector<float> src(dim);
            for (float& v : src) {
                v = dist(rng);
            }
            std::vector<int8_t> q(dim);
            float scale = svs::quantization::quantize_token_int8(src, q);
            auto [expected_q, expected_scale] = quantize_reference(src);
            CATCH_REQUIRE(
                static_cast<double>(scale) == Catch::Approx(expected_scale).epsilon(1e-6)
            );
            CATCH_REQUIRE(std::equal(q.begin(), q.end(), expected_q.begin()));
        }
    }

    CATCH_SECTION("All-zero token does not divide by zero") {
        std::vector<float> src{0.0F, 0.0F, 0.0F};
        std::vector<int8_t> q(3);
        float scale = svs::quantization::quantize_token_int8(src, q);
        CATCH_REQUIRE(scale > 0.0F);
        CATCH_REQUIRE(std::all_of(q.begin(), q.end(), [](int8_t v) { return v == 0; }));
    }

    CATCH_SECTION("Quantized values never exceed the int8 range") {
        std::vector<float> src{100.0F, -100.0F, 0.001F};
        std::vector<int8_t> q(3);
        svs::quantization::quantize_token_int8(src, q);
        for (int8_t v : q) {
            CATCH_REQUIRE(v >= -127);
            CATCH_REQUIRE(v <= 127);
        }
        // The max-magnitude element quantizes to +-127 exactly, by construction of scale.
        CATCH_REQUIRE((q[0] == 127 || q[1] == -127));
    }
}

CATCH_TEST_CASE("ScaledInt8VectorSetData", "[core][data][int8_scaled]") {
    CATCH_SECTION("from_fp32 quantizes every token independently") {
        auto src = make_fp32_tokens();
        auto quantized = svs::data::ScaledInt8VectorSetData<>::from_fp32(src);

        CATCH_REQUIRE(quantized.size() == 2);
        CATCH_REQUIRE(quantized.dimensions() == 3);
        CATCH_REQUIRE(quantized.total_tokens() == 3);

        for (size_t doc = 0; doc < src.size(); ++doc) {
            auto src_doc = src.get_datum(doc);
            auto q_doc = quantized.get_datum(doc);
            CATCH_REQUIRE(q_doc.cardinality() == src_doc.cardinality());
            for (size_t j = 0; j < src_doc.cardinality(); ++j) {
                std::vector<float> token(src_doc.token(j).begin(), src_doc.token(j).end());
                auto [expected_q, expected_scale] = quantize_reference(token);
                CATCH_REQUIRE(
                    static_cast<double>(q_doc.scale(j)) ==
                    Catch::Approx(expected_scale).epsilon(1e-6)
                );
                auto q_token = q_doc.token(j);
                CATCH_REQUIRE(std::equal(q_token.begin(), q_token.end(), expected_q.begin())
                );
            }
        }
    }

    CATCH_SECTION("Mismatched scale count throws") {
        auto tokens = svs::data::VectorSetData<int8_t>(
            svs::data::SimpleData<int8_t>(2, 2), std::vector<uint64_t>{0, 1, 2}
        );
        CATCH_REQUIRE_THROWS_AS(
            svs::data::ScaledInt8VectorSetData<>(
                std::move(tokens), std::vector<float>{1.0F}
            ),
            svs::ANNException
        );
    }

    CATCH_SECTION("Save/load round trip") {
        auto src = make_fp32_tokens();
        auto quantized = svs::data::ScaledInt8VectorSetData<>::from_fp32(src);

        auto temp_directory = svs_test::prepare_temp_directory_v2();
        svs::lib::save_to_disk(quantized, temp_directory);
        auto reloaded =
            svs::lib::load_from_disk<svs::data::ScaledInt8VectorSetData<>>(temp_directory);

        CATCH_REQUIRE(reloaded.size() == quantized.size());
        CATCH_REQUIRE(reloaded.total_tokens() == quantized.total_tokens());
        auto a = quantized.scales();
        auto b = reloaded.scales();
        CATCH_REQUIRE(std::equal(a.begin(), a.end(), b.begin()));
        for (size_t doc = 0; doc < quantized.size(); ++doc) {
            auto da = quantized.get_datum(doc);
            auto db = reloaded.get_datum(doc);
            CATCH_REQUIRE(da.cardinality() == db.cardinality());
            for (size_t j = 0; j < da.cardinality(); ++j) {
                auto ta = da.token(j);
                auto tb = db.token(j);
                CATCH_REQUIRE(std::equal(ta.begin(), ta.end(), tb.begin()));
                CATCH_REQUIRE(da.scale(j) == db.scale(j));
            }
        }
    }
}
