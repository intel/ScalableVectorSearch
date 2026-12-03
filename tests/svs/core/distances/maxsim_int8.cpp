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

// Header under test
#include "svs/core/distance/maxsim_int8.h"

// svs
#include "svs/concepts/distance.h"
#include "svs/core/data/int8_scaled_vector_set.h"
#include "svs/core/data/vector_set.h"

// catch2
#include "catch2/catch_approx.hpp"
#include "catch2/catch_test_macros.hpp"

// stdlib
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <span>
#include <vector>

namespace {

// Minimal svs::data::ContiguousVectorSet model for fp32 queries, matching maxsim.cpp's
// TestVectorSet so the query fixture reads the same here as there.
struct TestQuerySet {
    using element_type = float;
    std::vector<float> flat;
    size_t dim = 0;

    size_t cardinality() const { return dim == 0 ? 0 : flat.size() / dim; }
    size_t dimensions() const { return dim; }
    std::span<const float> token(size_t i) const {
        return std::span<const float>(flat.data() + i * dim, dim);
    }
    const float* data() const { return flat.data(); }
};

TestQuerySet make_random_query(size_t cardinality, size_t dim, std::mt19937& rng) {
    std::uniform_real_distribution<float> dist(-1.0F, 1.0F);
    TestQuerySet set;
    set.dim = dim;
    set.flat.resize(cardinality * dim);
    for (auto& v : set.flat) {
        v = dist(rng);
    }
    return set;
}

svs::data::VectorSetData<float>
make_random_fp32_doc(size_t cardinality, size_t dim, std::mt19937& rng) {
    std::uniform_real_distribution<float> dist(-1.0F, 1.0F);
    auto tokens = svs::data::SimpleData<float>(cardinality, dim);
    std::vector<float> row(dim);
    for (size_t i = 0; i < cardinality; ++i) {
        for (float& v : row) {
            v = dist(rng);
        }
        tokens.set_datum(i, row);
    }
    std::vector<uint64_t> offsets{0, cardinality};
    return svs::data::VectorSetData<float>(std::move(tokens), std::move(offsets));
}

// fp64 oracle, quantizing query and document independently of any shared code path:
// recomputes `scale = max|x| / 127`, `round(x / scale)` clipped to [-127, 127] from
// first principles, then sums over query tokens the max dequantized dot product.
double maxsim_int8_oracle(
    const TestQuerySet& query, const svs::data::VectorSetData<float>& document
) {
    size_t n_doc = document.size() == 0 ? 0 : document.get_datum(0).cardinality();
    if (n_doc == 0) {
        return -std::numeric_limits<double>::infinity();
    }
    size_t dim = query.dimensions();

    auto quantize = [&](std::span<const float> row) {
        double max_abs = 0.0;
        for (float v : row) {
            max_abs = std::max(max_abs, std::abs(static_cast<double>(v)));
        }
        double scale = std::max(max_abs / 127.0, 1e-12);
        std::vector<double> q(row.size());
        for (size_t i = 0; i < row.size(); ++i) {
            double rounded = std::round(static_cast<double>(row[i]) / scale);
            q[i] = std::clamp(rounded, -127.0, 127.0);
        }
        return std::pair{q, scale};
    };

    auto doc = document.get_datum(0);
    std::vector<std::pair<std::vector<double>, double>> doc_q(n_doc);
    for (size_t j = 0; j < n_doc; ++j) {
        doc_q[j] = quantize(doc.token(j));
    }

    double total = 0.0;
    for (size_t i = 0; i < query.cardinality(); ++i) {
        auto [q_vals, q_scale] = quantize(query.token(i));
        double best = -std::numeric_limits<double>::infinity();
        for (size_t j = 0; j < n_doc; ++j) {
            const auto& [d_vals, d_scale] = doc_q[j];
            double dot = 0.0;
            for (size_t k = 0; k < dim; ++k) {
                dot += q_vals[k] * d_vals[k];
            }
            best = std::max(best, dot * q_scale * d_scale);
        }
        total += best;
    }
    return total;
}

float maxsim_int8_score(
    const TestQuerySet& query, const svs::data::ScaledInt8VectorSetData<>& document
) {
    svs::distance::MaxSimInt8Reference dist{};
    svs::distance::maybe_fix_argument(dist, query);
    return svs::distance::compute(dist, query, document.get_datum(0));
}

constexpr double MAXSIM_INT8_EPSILON = 1e-4;

} // namespace

CATCH_TEST_CASE("MaxSimInt8Reference distance", "[distance][maxsim][int8]") {
    CATCH_SECTION("Traits") {
        CATCH_REQUIRE(std::is_same_v<
                      svs::distance::MaxSimInt8Reference::compare,
                      std::greater<>>);
        CATCH_REQUIRE_FALSE(svs::distance::MaxSimInt8Reference::implicit_broadcast);
        CATCH_REQUIRE(svs::distance::MaxSimInt8Reference::must_fix_argument);
    }

    CATCH_SECTION("Empty document set gives -inf") {
        TestQuerySet query;
        query.dim = 2;
        query.flat = {1.0F, 0.0F};
        auto empty_tokens = svs::data::VectorSetData<float>(
            svs::data::SimpleData<float>(0, 2), std::vector<uint64_t>{0, 0}
        );
        auto document = svs::data::ScaledInt8VectorSetData<>::from_fp32(empty_tokens);
        CATCH_REQUIRE(
            maxsim_int8_score(query, document) == -std::numeric_limits<float>::infinity()
        );
    }

    CATCH_SECTION("Exact oracle on random query/document pairs") {
        std::mt19937 rng(0xDEADBEEF);
        std::vector<size_t> cardinalities{1, 2, 3, 7, 9, 17};
        std::vector<size_t> dims{128, 37};
        for (size_t dim : dims) {
            for (size_t nq : cardinalities) {
                for (size_t nd : cardinalities) {
                    auto query = make_random_query(nq, dim, rng);
                    auto fp32_doc = make_random_fp32_doc(nd, dim, rng);
                    double expected = maxsim_int8_oracle(query, fp32_doc);
                    auto quantized_doc =
                        svs::data::ScaledInt8VectorSetData<>::from_fp32(fp32_doc);
                    float actual = maxsim_int8_score(query, quantized_doc);
                    CATCH_REQUIRE(
                        static_cast<double>(actual) == Catch::Approx(expected)
                                                           .epsilon(MAXSIM_INT8_EPSILON)
                                                           .margin(MAXSIM_INT8_EPSILON)
                    );
                }
            }
        }
    }

    CATCH_SECTION("Dimension mismatch throws") {
        TestQuerySet query;
        query.dim = 3;
        query.flat = {1.0F, 0.0F, 0.0F};
        auto fp32_doc = svs::data::VectorSetData<float>(
            svs::data::SimpleData<float>(1, 2), std::vector<uint64_t>{0, 1}
        );
        auto document = svs::data::ScaledInt8VectorSetData<>::from_fp32(fp32_doc);
        svs::distance::MaxSimInt8Reference dist{};
        svs::distance::maybe_fix_argument(dist, query);
        CATCH_REQUIRE_THROWS_AS(
            svs::distance::compute(dist, query, document.get_datum(0)),
            svs::lib::ANNException
        );
    }

    CATCH_SECTION("Repeated compute calls reuse one fix_argument") {
        std::mt19937 rng(11);
        auto query = make_random_query(5, 32, rng);
        svs::distance::MaxSimInt8Reference dist{};
        svs::distance::maybe_fix_argument(dist, query);
        for (size_t i = 0; i < 4; ++i) {
            auto fp32_doc = make_random_fp32_doc(i + 1, 32, rng);
            double expected = maxsim_int8_oracle(query, fp32_doc);
            auto document = svs::data::ScaledInt8VectorSetData<>::from_fp32(fp32_doc);
            float actual = svs::distance::compute(dist, query, document.get_datum(0));
            CATCH_REQUIRE(
                static_cast<double>(actual) == Catch::Approx(expected)
                                                   .epsilon(MAXSIM_INT8_EPSILON)
                                                   .margin(MAXSIM_INT8_EPSILON)
            );
        }
    }
}
