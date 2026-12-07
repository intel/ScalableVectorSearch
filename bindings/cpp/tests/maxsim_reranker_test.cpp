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

#include "svs/runtime/api_defs.h"
#include "svs/runtime/maxsim_reranker.h"

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <functional>
#include <limits>
#include <memory>
#include <random>
#include <sstream>
#include <vector>

namespace {

using svs::runtime::MaxSimReranker;

struct RerankerDeleter {
    void operator()(MaxSimReranker* r) const { MaxSimReranker::destroy(r); }
};
using RerankerPtr = std::unique_ptr<MaxSimReranker, RerankerDeleter>;

struct TokenSets {
    size_t dim;
    std::vector<float> tokens;
    std::vector<size_t> offsets;
};

TokenSets random_sets(size_t n_sets, size_t dim, size_t max_tokens, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> value(0.0f, 1.0f);
    std::uniform_int_distribution<size_t> count(1, max_tokens);
    TokenSets sets{dim, {}, {0}};
    for (size_t s = 0; s < n_sets; ++s) {
        size_t n = count(rng);
        for (size_t t = 0; t < n; ++t) {
            std::vector<float> v(dim);
            float norm = 0.0f;
            for (auto& x : v) {
                x = value(rng);
                norm += x * x;
            }
            for (auto x : v) {
                sets.tokens.push_back(x / std::sqrt(norm));
            }
        }
        sets.offsets.push_back(sets.offsets.back() + n);
    }
    return sets;
}

float reference_maxsim(
    const TokenSets& queries, size_t q, const TokenSets& docs, size_t d
) {
    double total = 0.0;
    for (size_t i = queries.offsets[q]; i < queries.offsets[q + 1]; ++i) {
        float best = -std::numeric_limits<float>::infinity();
        for (size_t j = docs.offsets[d]; j < docs.offsets[d + 1]; ++j) {
            float dot = 0.0f;
            for (size_t x = 0; x < docs.dim; ++x) {
                dot += queries.tokens[i * docs.dim + x] * docs.tokens[j * docs.dim + x];
            }
            best = std::max(best, dot);
        }
        total += best;
    }
    return static_cast<float>(total);
}

RerankerPtr build(const TokenSets& docs) {
    MaxSimReranker* raw = nullptr;
    auto status = MaxSimReranker::build(
        &raw, docs.dim, docs.offsets.size() - 1, docs.tokens.data(), docs.offsets.data()
    );
    CATCH_REQUIRE(status.ok());
    return RerankerPtr{raw};
}

} // namespace

CATCH_TEST_CASE("MaxSimReranker scores match fp32 MaxSim", "[runtime][maxsim_reranker]") {
    constexpr size_t dim = 128;
    constexpr size_t n_docs = 200;
    constexpr size_t n_queries = 4;
    constexpr size_t n_candidates = 50;
    constexpr size_t k = 10;
    auto docs = random_sets(n_docs, dim, 40, 7);
    auto queries = random_sets(n_queries, dim, 32, 11);
    auto reranker = build(docs);
    CATCH_REQUIRE(reranker->size() == n_docs);
    CATCH_REQUIRE(reranker->dimensions() == dim);

    std::vector<size_t> candidates(n_queries * n_candidates);
    for (size_t q = 0; q < n_queries; ++q) {
        for (size_t c = 0; c < n_candidates; ++c) {
            candidates[q * n_candidates + c] = (q * 37 + c * 3) % n_docs;
        }
    }
    candidates[5] = size_t(-1);

    std::vector<float> scores(n_queries * k);
    std::vector<size_t> labels(n_queries * k);
    auto status = reranker->rerank(
        n_queries,
        queries.tokens.data(),
        queries.offsets.data(),
        n_candidates,
        candidates.data(),
        k,
        scores.data(),
        labels.data()
    );
    CATCH_REQUIRE(status.ok());

    for (size_t q = 0; q < n_queries; ++q) {
        std::vector<std::pair<float, size_t>> expected;
        for (size_t c = 0; c < n_candidates; ++c) {
            size_t d = candidates[q * n_candidates + c];
            if (d != size_t(-1)) {
                expected.emplace_back(reference_maxsim(queries, q, docs, d), d);
            }
        }
        std::sort(expected.begin(), expected.end(), std::greater<>());
        size_t n_query_tokens = queries.offsets[q + 1] - queries.offsets[q];
        // bf16 rounding of unit-norm tokens moves each per-token max by well under 0.01.
        float tol = 0.01f * static_cast<float>(n_query_tokens);
        for (size_t i = 0; i < k; ++i) {
            CATCH_REQUIRE(labels[q * k + i] < n_docs);
            float exact = reference_maxsim(queries, q, docs, labels[q * k + i]);
            CATCH_REQUIRE(std::abs(scores[q * k + i] - exact) <= tol);
            CATCH_REQUIRE(std::abs(scores[q * k + i] - expected[i].first) <= tol);
            if (i > 0) {
                CATCH_REQUIRE(scores[q * k + i - 1] >= scores[q * k + i]);
            }
        }
    }

    CATCH_SECTION("save and load keep the scores") {
        std::stringstream stream;
        CATCH_REQUIRE(reranker->save(stream).ok());
        MaxSimReranker* raw = nullptr;
        CATCH_REQUIRE(MaxSimReranker::load(&raw, stream).ok());
        RerankerPtr loaded{raw};
        std::vector<float> scores2(n_queries * k);
        std::vector<size_t> labels2(n_queries * k);
        CATCH_REQUIRE(loaded
                          ->rerank(
                              n_queries,
                              queries.tokens.data(),
                              queries.offsets.data(),
                              n_candidates,
                              candidates.data(),
                              k,
                              scores2.data(),
                              labels2.data()
                          )
                          .ok());
        CATCH_REQUIRE(scores2 == scores);
        CATCH_REQUIRE(labels2 == labels);
    }

    CATCH_SECTION("fewer candidates than k pad the tail") {
        std::vector<size_t> few = {3, size_t(-1), 9};
        std::vector<float> s(k);
        std::vector<size_t> l(k);
        CATCH_REQUIRE(reranker
                          ->rerank(
                              1,
                              queries.tokens.data(),
                              queries.offsets.data(),
                              few.size(),
                              few.data(),
                              k,
                              s.data(),
                              l.data()
                          )
                          .ok());
        CATCH_REQUIRE(l[2] == size_t(-1));
        CATCH_REQUIRE(s[2] == -std::numeric_limits<float>::infinity());
    }

    CATCH_SECTION("int8 precision gives near-identical top results to bf16") {
        MaxSimReranker* raw = nullptr;
        auto status = MaxSimReranker::build(
            &raw,
            docs.dim,
            docs.offsets.size() - 1,
            docs.tokens.data(),
            docs.offsets.data(),
            svs::runtime::TokenPrecision::Int8
        );
        CATCH_REQUIRE(status.ok());
        RerankerPtr int8_reranker{raw};
        CATCH_REQUIRE(int8_reranker->size() == n_docs);

        std::vector<float> int8_scores(n_queries * k);
        std::vector<size_t> int8_labels(n_queries * k);
        CATCH_REQUIRE(int8_reranker
                          ->rerank(
                              n_queries,
                              queries.tokens.data(),
                              queries.offsets.data(),
                              n_candidates,
                              candidates.data(),
                              k,
                              int8_scores.data(),
                              int8_labels.data()
                          )
                          .ok());

        for (size_t q = 0; q < n_queries; ++q) {
            // Both precisions pick (almost) the same top candidate out of 50 random ones;
            // int8's coarser quantization can occasionally swap two close-scoring docs.
            CATCH_REQUIRE(labels[q * k] == int8_labels[q * k]);
        }
    }

    CATCH_SECTION("an out-of-range candidate is rejected") {
        std::vector<size_t> bad = {n_docs};
        std::vector<float> s(k);
        std::vector<size_t> l(k);
        auto st = reranker->rerank(
            1,
            queries.tokens.data(),
            queries.offsets.data(),
            bad.size(),
            bad.data(),
            k,
            s.data(),
            l.data()
        );
        CATCH_REQUIRE(st.code == svs::runtime::ErrorCode::INVALID_ARGUMENT);
    }
}
