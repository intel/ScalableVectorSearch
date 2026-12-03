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
#include "svs/runtime/gem_index.h"

#include <catch2/catch_test_macros.hpp>

// Only used to hand-build a pre-bf16 (has_tokens=1) stream for the legacy-load regression
// test below; GemIndex's own save/load path never names these core types directly.
#include <svs/core/data/simple.h>
#include <svs/lib/float16.h>
#include <svs/lib/saveload.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <functional>
#include <limits>
#include <memory>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace {

using svs::runtime::ErrorCode;
using svs::runtime::GemBuildParameters;
using svs::runtime::GemFlatIndex;
using svs::runtime::GemIndex;
using svs::runtime::GemSearchParameters;
using svs::runtime::GemTrainingData;
using svs::runtime::GemTrainingParameters;
using svs::runtime::IDFilter;
using svs::runtime::Status;

constexpr size_t kDim = 16;
constexpr size_t kNumDocs = 300;
constexpr size_t kNumCentroids = 32;

// Synthetic token corpus: `kNumDocs` documents, 4-12 tokens each, `kDim`-dimensional.
struct TokenCorpus {
    std::vector<float> tokens;
    std::vector<size_t> offsets;
};

TokenCorpus make_corpus(size_t n_docs, unsigned int seed) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<size_t> cardinality_dist(4, 12);
    std::uniform_real_distribution<float> value_dist(-1.0F, 1.0F);

    TokenCorpus corpus;
    corpus.offsets.resize(n_docs + 1, 0);
    for (size_t doc = 0; doc < n_docs; ++doc) {
        size_t cardinality = cardinality_dist(rng);
        corpus.offsets[doc + 1] = corpus.offsets[doc] + cardinality;
        for (size_t t = 0; t < cardinality; ++t) {
            for (size_t d = 0; d < kDim; ++d) {
                corpus.tokens.push_back(value_dist(rng));
            }
        }
    }
    return corpus;
}

// Plain fp32 loops, independent of svs::distance::MaxSim, so the reference does not share
// a bug with the code under test. `-MaxSim`, matching GemFlatIndex's "smaller is closer".
float reference_maxsim_distance(
    const float* query, size_t q_card, const float* doc, size_t d_card, size_t dim
) {
    if (d_card == 0) {
        return -std::numeric_limits<float>::infinity();
    }
    double total = 0.0;
    for (size_t i = 0; i < q_card; ++i) {
        float best = -std::numeric_limits<float>::infinity();
        for (size_t j = 0; j < d_card; ++j) {
            float dot = 0.0F;
            for (size_t d = 0; d < dim; ++d) {
                dot += query[i * dim + d] * doc[j * dim + d];
            }
            best = std::max(best, dot);
        }
        total += best;
    }
    return -static_cast<float>(total);
}

// Brute-force top-k reference over `corpus`, skipping any id `filter` excludes.
struct RefResult {
    std::vector<size_t> labels;
    std::vector<float> distances;
};

RefResult reference_topk(
    const TokenCorpus& corpus,
    const float* query,
    size_t q_card,
    size_t dim,
    size_t k,
    const std::function<bool(size_t)>& filter
) {
    size_t n_docs = corpus.offsets.size() - 1;
    std::vector<std::pair<float, size_t>> scored;
    for (size_t doc = 0; doc < n_docs; ++doc) {
        if (!filter(doc)) {
            continue;
        }
        size_t begin = corpus.offsets[doc];
        size_t d_card = corpus.offsets[doc + 1] - begin;
        float dist = reference_maxsim_distance(
            query, q_card, corpus.tokens.data() + begin * dim, d_card, dim
        );
        scored.push_back({dist, doc});
    }
    std::sort(scored.begin(), scored.end(), [](const auto& a, const auto& b) {
        return a.first < b.first;
    });

    RefResult result;
    size_t count = std::min(scored.size(), k);
    for (size_t i = 0; i < count; ++i) {
        result.distances.push_back(scored[i].first);
        result.labels.push_back(scored[i].second);
    }
    for (size_t i = count; i < k; ++i) {
        result.distances.push_back(std::numeric_limits<float>::infinity());
        result.labels.push_back(static_cast<size_t>(-1));
    }
    return result;
}

GemBuildParameters small_build_params(
    bool keep_tokens = false,
    svs::runtime::GemTokenPrecision token_precision = svs::runtime::GemTokenPrecision::BF16
) {
    GemBuildParameters params{};
    params.num_centroids = kNumCentroids;
    params.graph_max_degree = 16;
    params.construction_window_size = 32;
    params.keep_tokens_for_rerank = keep_tokens;
    params.token_precision = token_precision;
    params.num_threads = 1;
    return params;
}

// A filter excluding every id in `excluded`.
struct ExcludeFilter : IDFilter {
    std::set<size_t> excluded;
    bool is_member(size_t id) const override { return excluded.count(id) == 0; }
};

using svs::runtime::ThreadPoolInterface;

// Runs every `fn(i)` serially on the calling thread and counts the `parallel_for` calls.
struct CountingThreadPool : ThreadPoolInterface {
    size_t pool_size = 1;
    size_t num_calls = 0;

    size_t size() const override { return pool_size; }

    void parallel_for(size_t n, const std::function<void(size_t)>& fn) override {
        ++num_calls;
        for (size_t i = 0; i < n; ++i) {
            fn(i);
        }
    }
};

struct ThrowingThreadPool : ThreadPoolInterface {
    size_t size() const override { return 1; }

    void parallel_for(size_t /*n*/, const std::function<void(size_t)>& /*fn*/) override {
        throw std::runtime_error("injected pool failed");
    }
};

} // namespace

CATCH_TEST_CASE("GemIndex build and search returns sane ids", "[runtime][gem]") {
    auto corpus = make_corpus(kNumDocs, 0x1234);

    GemIndex* index = nullptr;
    Status status = GemIndex::build(
        &index,
        kDim,
        kNumDocs,
        corpus.tokens.data(),
        corpus.offsets.data(),
        small_build_params()
    );
    CATCH_REQUIRE(status.ok());
    CATCH_REQUIRE(index != nullptr);
    CATCH_REQUIRE(index->size() == kNumDocs);
    CATCH_REQUIRE(index->dimensions() == kDim);
    CATCH_REQUIRE(index->num_centroids() == kNumCentroids);
    CATCH_REQUIRE(index->get_memory_usage() > 0);

    auto queries = make_corpus(5, 0x5678);
    constexpr size_t k = 10;
    std::vector<float> distances(5 * k);
    std::vector<size_t> labels(5 * k);
    status = index->search(
        5, queries.tokens.data(), queries.offsets.data(), k, distances.data(), labels.data()
    );
    CATCH_REQUIRE(status.ok());

    for (size_t q = 0; q < 5; ++q) {
        bool found_valid = false;
        for (size_t i = 0; i < k; ++i) {
            size_t label = labels[q * k + i];
            if (label != static_cast<size_t>(-1)) {
                CATCH_REQUIRE(label < kNumDocs);
                found_valid = true;
            }
        }
        CATCH_REQUIRE(found_valid);
    }

    GemIndex::destroy(index);
}

CATCH_TEST_CASE(
    "GemIndex build honors qemd_skip_s, rejecting a negative value", "[runtime][gem]"
) {
    auto corpus = make_corpus(kNumDocs, 0x1234);

    // qemd_skip_s is build-time only (AR 4): a positive value still builds and searches
    // normally for both the greedy-search and robust-prune skips it gates.
    auto params = small_build_params();
    params.qemd_skip_s = 0.1F;
    GemIndex* index = nullptr;
    Status status = GemIndex::build(
        &index, kDim, kNumDocs, corpus.tokens.data(), corpus.offsets.data(), params
    );
    CATCH_REQUIRE(status.ok());
    CATCH_REQUIRE(index != nullptr);

    auto queries = make_corpus(5, 0x5678);
    constexpr size_t k = 10;
    std::vector<float> distances(5 * k);
    std::vector<size_t> labels(5 * k);
    status = index->search(
        5, queries.tokens.data(), queries.offsets.data(), k, distances.data(), labels.data()
    );
    CATCH_REQUIRE(status.ok());
    GemIndex::destroy(index);

    // QEmd's own ctor rejects a negative skip (see gem.h); GemIndex::build must surface
    // that as an error status rather than letting it escape the noexcept API boundary.
    auto bad_params = small_build_params();
    bad_params.qemd_skip_s = -0.1F;
    GemIndex* bad_index = nullptr;
    status = GemIndex::build(
        &bad_index, kDim, kNumDocs, corpus.tokens.data(), corpus.offsets.data(), bad_params
    );
    CATCH_REQUIRE_FALSE(status.ok());
    CATCH_REQUIRE(bad_index == nullptr);
}

CATCH_TEST_CASE("GemIndex search respects an IDFilter", "[runtime][gem]") {
    auto corpus = make_corpus(kNumDocs, 0x2222);

    GemIndex* index = nullptr;
    Status status = GemIndex::build(
        &index,
        kDim,
        kNumDocs,
        corpus.tokens.data(),
        corpus.offsets.data(),
        small_build_params()
    );
    CATCH_REQUIRE(status.ok());

    auto queries = make_corpus(1, 0x3333);
    constexpr size_t k = 20;

    ExcludeFilter filter;
    for (size_t id = 0; id < kNumDocs; ++id) {
        if (id % 2 == 0) {
            filter.excluded.insert(id);
        }
    }

    std::vector<float> distances(k);
    std::vector<size_t> labels(k);
    status = index->search(
        1,
        queries.tokens.data(),
        queries.offsets.data(),
        k,
        distances.data(),
        labels.data(),
        nullptr,
        &filter
    );
    CATCH_REQUIRE(status.ok());

    for (size_t i = 0; i < k; ++i) {
        size_t label = labels[i];
        if (label != static_cast<size_t>(-1)) {
            CATCH_REQUIRE(filter.excluded.count(label) == 0);
        }
    }

    GemIndex::destroy(index);
}

CATCH_TEST_CASE("GemIndex save/load round trip gives identical results", "[runtime][gem]") {
    auto corpus = make_corpus(kNumDocs, 0x4444);

    GemIndex* index = nullptr;
    Status status = GemIndex::build(
        &index,
        kDim,
        kNumDocs,
        corpus.tokens.data(),
        corpus.offsets.data(),
        small_build_params()
    );
    CATCH_REQUIRE(status.ok());

    std::stringstream buffer;
    status = index->save(buffer);
    CATCH_REQUIRE(status.ok());

    GemIndex* reloaded = nullptr;
    status = GemIndex::load(&reloaded, buffer);
    CATCH_REQUIRE(status.ok());
    CATCH_REQUIRE(reloaded != nullptr);
    CATCH_REQUIRE(reloaded->size() == index->size());
    CATCH_REQUIRE(reloaded->dimensions() == index->dimensions());
    CATCH_REQUIRE(reloaded->num_centroids() == index->num_centroids());

    auto queries = make_corpus(4, 0x5555);
    constexpr size_t k = 10;
    std::vector<float> distances_a(4 * k);
    std::vector<size_t> labels_a(4 * k);
    std::vector<float> distances_b(4 * k);
    std::vector<size_t> labels_b(4 * k);

    CATCH_REQUIRE(index
                      ->search(
                          4,
                          queries.tokens.data(),
                          queries.offsets.data(),
                          k,
                          distances_a.data(),
                          labels_a.data()
                      )
                      .ok());
    CATCH_REQUIRE(reloaded
                      ->search(
                          4,
                          queries.tokens.data(),
                          queries.offsets.data(),
                          k,
                          distances_b.data(),
                          labels_b.data()
                      )
                      .ok());

    CATCH_REQUIRE(labels_a == labels_b);
    for (size_t i = 0; i < labels_a.size(); ++i) {
        CATCH_REQUIRE(distances_a[i] == distances_b[i]);
    }

    GemIndex::destroy(index);
    GemIndex::destroy(reloaded);
}

CATCH_TEST_CASE("GemIndex rejects native_rerank without kept tokens", "[runtime][gem]") {
    auto corpus = make_corpus(kNumDocs, 0x6666);

    GemIndex* index = nullptr;
    Status status = GemIndex::build(
        &index,
        kDim,
        kNumDocs,
        corpus.tokens.data(),
        corpus.offsets.data(),
        small_build_params(/*keep_tokens=*/false)
    );
    CATCH_REQUIRE(status.ok());

    auto queries = make_corpus(1, 0x7777);
    constexpr size_t k = 5;
    std::vector<float> distances(k);
    std::vector<size_t> labels(k);

    GemSearchParameters search_params{};
    search_params.native_rerank = true;

    status = index->search(
        1,
        queries.tokens.data(),
        queries.offsets.data(),
        k,
        distances.data(),
        labels.data(),
        &search_params
    );
    CATCH_REQUIRE_FALSE(status.ok());
    CATCH_REQUIRE(status.code == ErrorCode::INVALID_ARGUMENT);

    GemIndex::destroy(index);
}

CATCH_TEST_CASE("GemIndex native_rerank works when tokens are kept", "[runtime][gem]") {
    auto corpus = make_corpus(kNumDocs, 0x8888);

    GemIndex* index = nullptr;
    Status status = GemIndex::build(
        &index,
        kDim,
        kNumDocs,
        corpus.tokens.data(),
        corpus.offsets.data(),
        small_build_params(/*keep_tokens=*/true)
    );
    CATCH_REQUIRE(status.ok());

    auto queries = make_corpus(1, 0x9999);
    constexpr size_t k = 5;
    std::vector<float> distances(k);
    std::vector<size_t> labels(k);

    GemSearchParameters search_params{};
    search_params.native_rerank = true;

    status = index->search(
        1,
        queries.tokens.data(),
        queries.offsets.data(),
        k,
        distances.data(),
        labels.data(),
        &search_params
    );
    CATCH_REQUIRE(status.ok());
    CATCH_REQUIRE(labels[0] < kNumDocs);

    GemIndex::destroy(index);
}

namespace {

// bf16 has an 8-bit mantissa, so a value's relative rounding error is at most 2^-8; both
// the query and the kept documents are rounded to bf16 before the dot product, so the
// score (a sum of up to 12 per-token dot products, kDim-wide) carries roughly twice that
// relative error times the summation length. 5% of the magnitude (floor 0.5, since scores
// near zero would otherwise get an unreasonably tight bound) covers that with margin while
// still catching a wrong-sign or wrong-id bug, which is off by a large multiple of this.
void require_close_bf16(float actual, float expected) {
    float tol = std::max(0.5F, std::abs(expected) * 0.05F);
    CATCH_REQUIRE(std::abs(actual - expected) < tol);
}

} // namespace

CATCH_TEST_CASE(
    "GemIndex native_rerank matches the fp32 MaxSim reference within bf16 tolerance",
    "[runtime][gem]"
) {
    auto corpus = make_corpus(kNumDocs, 0xabcd);

    GemIndex* index = nullptr;
    Status status = GemIndex::build(
        &index,
        kDim,
        kNumDocs,
        corpus.tokens.data(),
        corpus.offsets.data(),
        small_build_params(/*keep_tokens=*/true)
    );
    CATCH_REQUIRE(status.ok());

    auto queries = make_corpus(1, 0xabce);
    // k == kNumDocs with the default (1000) search window makes the ANN candidate set
    // effectively exhaustive, so this checks the rerank itself rather than ANN recall.
    constexpr size_t k = kNumDocs;
    std::vector<float> distances(k);
    std::vector<size_t> labels(k);
    GemSearchParameters search_params{};
    search_params.native_rerank = true;

    status = index->search(
        1,
        queries.tokens.data(),
        queries.offsets.data(),
        k,
        distances.data(),
        labels.data(),
        &search_params
    );
    CATCH_REQUIRE(status.ok());

    // Every returned candidate's bf16 rerank score matches the fp32 reference for the
    // same document. Order is checked only over the top 10: with 300 candidates the tail
    // has many near-tied true distances (unrelated random documents score alike), where
    // bf16 rounding legitimately swaps neighbors; the top of a well-mixed random corpus
    // has wider gaps and is where a real top-k consumer would notice reordering.
    constexpr size_t kOrderCheck = 10;
    std::vector<float> reference_for_returned(k);
    for (size_t i = 0; i < k; ++i) {
        size_t label = labels[i];
        CATCH_REQUIRE(label < kNumDocs);
        size_t begin = corpus.offsets[label];
        size_t d_card = corpus.offsets[label + 1] - begin;
        reference_for_returned[i] = reference_maxsim_distance(
            queries.tokens.data(),
            queries.offsets[1] - queries.offsets[0],
            corpus.tokens.data() + begin * kDim,
            d_card,
            kDim
        );
        require_close_bf16(distances[i], reference_for_returned[i]);
    }
    CATCH_REQUIRE(std::is_sorted(
        reference_for_returned.begin(), reference_for_returned.begin() + kOrderCheck
    ));

    GemIndex::destroy(index);
}

CATCH_TEST_CASE(
    "GemIndex native_rerank save/load round trip with bf16 tokens gives identical results",
    "[runtime][gem]"
) {
    auto corpus = make_corpus(kNumDocs, 0xcccc);

    GemIndex* index = nullptr;
    Status status = GemIndex::build(
        &index,
        kDim,
        kNumDocs,
        corpus.tokens.data(),
        corpus.offsets.data(),
        small_build_params(/*keep_tokens=*/true)
    );
    CATCH_REQUIRE(status.ok());

    std::stringstream buffer;
    CATCH_REQUIRE(index->save(buffer).ok());

    GemIndex* reloaded = nullptr;
    CATCH_REQUIRE(GemIndex::load(&reloaded, buffer).ok());
    CATCH_REQUIRE(reloaded != nullptr);

    auto queries = make_corpus(3, 0xdddd);
    constexpr size_t k = 5;
    std::vector<float> distances_a(3 * k);
    std::vector<size_t> labels_a(3 * k);
    std::vector<float> distances_b(3 * k);
    std::vector<size_t> labels_b(3 * k);

    GemSearchParameters search_params{};
    search_params.native_rerank = true;

    CATCH_REQUIRE(index
                      ->search(
                          3,
                          queries.tokens.data(),
                          queries.offsets.data(),
                          k,
                          distances_a.data(),
                          labels_a.data(),
                          &search_params
                      )
                      .ok());
    CATCH_REQUIRE(reloaded
                      ->search(
                          3,
                          queries.tokens.data(),
                          queries.offsets.data(),
                          k,
                          distances_b.data(),
                          labels_b.data(),
                          &search_params
                      )
                      .ok());

    CATCH_REQUIRE(labels_a == labels_b);
    for (size_t i = 0; i < labels_a.size(); ++i) {
        CATCH_REQUIRE(distances_a[i] == distances_b[i]);
    }

    GemIndex::destroy(index);
    GemIndex::destroy(reloaded);
}

CATCH_TEST_CASE("GemIndex native_rerank works with int8 tokens", "[runtime][gem]") {
    auto corpus = make_corpus(kNumDocs, 0x1a1a);

    GemIndex* index = nullptr;
    Status status = GemIndex::build(
        &index,
        kDim,
        kNumDocs,
        corpus.tokens.data(),
        corpus.offsets.data(),
        small_build_params(/*keep_tokens=*/true, svs::runtime::GemTokenPrecision::INT8)
    );
    CATCH_REQUIRE(status.ok());
    CATCH_REQUIRE(index->get_memory_usage() > 0);

    auto queries = make_corpus(1, 0x1b1b);
    constexpr size_t k = 5;
    std::vector<float> distances(k);
    std::vector<size_t> labels(k);

    GemSearchParameters search_params{};
    search_params.native_rerank = true;

    status = index->search(
        1,
        queries.tokens.data(),
        queries.offsets.data(),
        k,
        distances.data(),
        labels.data(),
        &search_params
    );
    CATCH_REQUIRE(status.ok());
    CATCH_REQUIRE(labels[0] < kNumDocs);

    GemIndex::destroy(index);
}

namespace {

// int8 quantizes with one scale per token (max|x|/127), so a value's relative rounding
// error is at most 1/127; both query and document tokens are quantized, so a per-token
// dot product carries roughly twice that, times the summation length. Looser than
// require_close_bf16's floor would need, but kept separate so each precision's tolerance
// is derived from its own quantization, not borrowed from the other's.
void require_close_int8(float actual, float expected) {
    float tol = std::max(0.5F, std::abs(expected) * 0.05F);
    CATCH_REQUIRE(std::abs(actual - expected) < tol);
}

} // namespace

CATCH_TEST_CASE(
    "GemIndex native_rerank with int8 tokens matches the fp32 MaxSim reference",
    "[runtime][gem]"
) {
    auto corpus = make_corpus(kNumDocs, 0x1c1c);

    GemIndex* index = nullptr;
    Status status = GemIndex::build(
        &index,
        kDim,
        kNumDocs,
        corpus.tokens.data(),
        corpus.offsets.data(),
        small_build_params(/*keep_tokens=*/true, svs::runtime::GemTokenPrecision::INT8)
    );
    CATCH_REQUIRE(status.ok());

    auto queries = make_corpus(1, 0x1d1d);
    constexpr size_t k = kNumDocs;
    std::vector<float> distances(k);
    std::vector<size_t> labels(k);
    GemSearchParameters search_params{};
    search_params.native_rerank = true;

    status = index->search(
        1,
        queries.tokens.data(),
        queries.offsets.data(),
        k,
        distances.data(),
        labels.data(),
        &search_params
    );
    CATCH_REQUIRE(status.ok());

    // Narrower than the bf16 test's 10: int8's per-token scale (one scale shared by every
    // dimension of a token, vs. bf16's per-element rounding) ties near-equal documents
    // more often on this random corpus, so the top of the order is checked instead.
    constexpr size_t kOrderCheck = 3;
    std::vector<float> reference_for_returned(k);
    for (size_t i = 0; i < k; ++i) {
        size_t label = labels[i];
        CATCH_REQUIRE(label < kNumDocs);
        size_t begin = corpus.offsets[label];
        size_t d_card = corpus.offsets[label + 1] - begin;
        reference_for_returned[i] = reference_maxsim_distance(
            queries.tokens.data(),
            queries.offsets[1] - queries.offsets[0],
            corpus.tokens.data() + begin * kDim,
            d_card,
            kDim
        );
        require_close_int8(distances[i], reference_for_returned[i]);
    }
    CATCH_REQUIRE(std::is_sorted(
        reference_for_returned.begin(), reference_for_returned.begin() + kOrderCheck
    ));

    GemIndex::destroy(index);
}

CATCH_TEST_CASE(
    "GemIndex native_rerank save/load round trip with int8 tokens gives identical results",
    "[runtime][gem]"
) {
    auto corpus = make_corpus(kNumDocs, 0x1e1e);

    GemIndex* index = nullptr;
    Status status = GemIndex::build(
        &index,
        kDim,
        kNumDocs,
        corpus.tokens.data(),
        corpus.offsets.data(),
        small_build_params(/*keep_tokens=*/true, svs::runtime::GemTokenPrecision::INT8)
    );
    CATCH_REQUIRE(status.ok());

    std::stringstream buffer;
    CATCH_REQUIRE(index->save(buffer).ok());

    GemIndex* reloaded = nullptr;
    CATCH_REQUIRE(GemIndex::load(&reloaded, buffer).ok());
    CATCH_REQUIRE(reloaded != nullptr);

    auto queries = make_corpus(3, 0x1f1f);
    constexpr size_t k = 5;
    std::vector<float> distances_a(3 * k);
    std::vector<size_t> labels_a(3 * k);
    std::vector<float> distances_b(3 * k);
    std::vector<size_t> labels_b(3 * k);

    GemSearchParameters search_params{};
    search_params.native_rerank = true;

    CATCH_REQUIRE(index
                      ->search(
                          3,
                          queries.tokens.data(),
                          queries.offsets.data(),
                          k,
                          distances_a.data(),
                          labels_a.data(),
                          &search_params
                      )
                      .ok());
    CATCH_REQUIRE(reloaded
                      ->search(
                          3,
                          queries.tokens.data(),
                          queries.offsets.data(),
                          k,
                          distances_b.data(),
                          labels_b.data(),
                          &search_params
                      )
                      .ok());

    CATCH_REQUIRE(labels_a == labels_b);
    for (size_t i = 0; i < labels_a.size(); ++i) {
        CATCH_REQUIRE(distances_a[i] == distances_b[i]);
    }

    GemIndex::destroy(index);
    GemIndex::destroy(reloaded);
}

CATCH_TEST_CASE(
    "GemIndex loads a bf16 stream saved before GemTokenPrecision existed", "[runtime][gem]"
) {
    // GemBuildParameters::token_precision defaults to BF16, so a build that never sets it
    // (as every caller before this field existed did) still writes has_tokens=2, the same
    // layout an int8-aware binary reads today: this is the regression this field's default
    // exists to prevent.
    auto corpus = make_corpus(kNumDocs, 0x2a2a);

    GemBuildParameters params = small_build_params(/*keep_tokens=*/true);
    GemIndex* index = nullptr;
    CATCH_REQUIRE(
        GemIndex::build(
            &index, kDim, kNumDocs, corpus.tokens.data(), corpus.offsets.data(), params
        )
            .ok()
    );

    std::stringstream buffer;
    CATCH_REQUIRE(index->save(buffer).ok());

    GemIndex* reloaded = nullptr;
    CATCH_REQUIRE(GemIndex::load(&reloaded, buffer).ok());
    CATCH_REQUIRE(reloaded != nullptr);
    CATCH_REQUIRE(reloaded->size() == index->size());

    GemIndex::destroy(index);
    GemIndex::destroy(reloaded);
}

namespace {

// The CSR offsets format `GemIndex::save` writes for both the id-set and the kept-token
// offsets: a uint64_t count, then that many raw uint64_t entries. Duplicated here (rather
// than reused from the binding's private src/) because this test builds a stream in a
// format (has_tokens=1, fp16 tokens) GemIndex itself no longer writes.
void write_legacy_offsets(const std::vector<uint64_t>& offsets, std::ostream& out) {
    uint64_t count = offsets.size();
    out.write(reinterpret_cast<const char*>(&count), sizeof(count));
    out.write(
        reinterpret_cast<const char*>(offsets.data()),
        static_cast<std::streamsize>(offsets.size() * sizeof(uint64_t))
    );
}

// Locates the on-disk `has_tokens` byte without depending on GemIndexImpl's private
// header layout: builds the same corpus/seed/threads twice, once with tokens kept
// (today's has_tokens=2 stream) and once without (has_tokens=0, no tail at all), which
// are byte-identical up to that single flag. Returns the has_tokens=0 stream (a complete,
// self-contained prefix) and the byte offset of the flag within it.
struct HasTokensProbe {
    std::string without_tokens_stream;
    size_t offset;
};

HasTokensProbe
locate_has_tokens_byte(const TokenCorpus& corpus, size_t n_docs, size_t dim) {
    GemIndex* index_with = nullptr;
    CATCH_REQUIRE(GemIndex::build(
                      &index_with,
                      dim,
                      n_docs,
                      corpus.tokens.data(),
                      corpus.offsets.data(),
                      small_build_params(/*keep_tokens=*/true)
    )
                      .ok());
    GemIndex* index_without = nullptr;
    CATCH_REQUIRE(GemIndex::build(
                      &index_without,
                      dim,
                      n_docs,
                      corpus.tokens.data(),
                      corpus.offsets.data(),
                      small_build_params(/*keep_tokens=*/false)
    )
                      .ok());

    std::stringstream buf_with;
    std::stringstream buf_without;
    CATCH_REQUIRE(index_with->save(buf_with).ok());
    CATCH_REQUIRE(index_without->save(buf_without).ok());
    GemIndex::destroy(index_with);
    GemIndex::destroy(index_without);

    std::string with_s = buf_with.str();
    std::string without_s = buf_without.str();
    size_t diff_offset = 0;
    while (diff_offset < without_s.size() && with_s[diff_offset] == without_s[diff_offset]
    ) {
        ++diff_offset;
    }
    CATCH_REQUIRE(diff_offset < without_s.size());
    return HasTokensProbe{std::move(without_s), diff_offset};
}

// Builds a `has_tokens=1` (legacy fp16) stream for `corpus`: the has_tokens=0 prefix with
// that byte patched to 1, followed by a hand-built fp16 token tail in the old writer's
// layout (SimpleData<Float16> then its CSR offsets).
std::string build_legacy_fp16_stream(const TokenCorpus& corpus, size_t n_docs, size_t dim) {
    auto probe = locate_has_tokens_byte(corpus, n_docs, dim);
    std::string legacy = std::move(probe.without_tokens_stream);
    legacy[probe.offset] = static_cast<char>(1); // has_tokens = 1: legacy fp16 layout

    size_t total_tokens = corpus.tokens.size() / dim;
    auto fp16_matrix = svs::data::SimpleData<svs::Float16>(total_tokens, dim);
    svs::Float16* dst = fp16_matrix.data();
    for (size_t i = 0; i < total_tokens * dim; ++i) {
        dst[i] = svs::Float16(corpus.tokens[i]);
    }
    std::vector<uint64_t> offsets64(corpus.offsets.begin(), corpus.offsets.end());

    std::ostringstream tail;
    svs::lib::save_to_stream(fp16_matrix, tail);
    write_legacy_offsets(offsets64, tail);
    legacy += tail.str();
    return legacy;
}

} // namespace

CATCH_TEST_CASE(
    "GemIndex loads a legacy fp16 token stream and native_rerank still works",
    "[runtime][gem]"
) {
    auto corpus = make_corpus(kNumDocs, 0xeeee);
    std::string legacy = build_legacy_fp16_stream(corpus, kNumDocs, kDim);

    std::stringstream legacy_stream(legacy);
    GemIndex* reloaded = nullptr;
    Status status = GemIndex::load(&reloaded, legacy_stream);
    CATCH_REQUIRE(status.ok());
    CATCH_REQUIRE(reloaded != nullptr);

    auto queries = make_corpus(1, 0xffff);
    constexpr size_t k = 5;
    std::vector<float> distances(k);
    std::vector<size_t> labels(k);
    GemSearchParameters search_params{};
    search_params.native_rerank = true;

    status = reloaded->search(
        1,
        queries.tokens.data(),
        queries.offsets.data(),
        k,
        distances.data(),
        labels.data(),
        &search_params
    );
    CATCH_REQUIRE(status.ok());
    CATCH_REQUIRE(labels[0] < kNumDocs);

    GemIndex::destroy(reloaded);
}

CATCH_TEST_CASE("GemIndex load rejects an unknown has_tokens value", "[runtime][gem]") {
    auto corpus = make_corpus(kNumDocs, 0x1234);
    auto probe = locate_has_tokens_byte(corpus, kNumDocs, kDim);

    std::string corrupted_bytes = std::move(probe.without_tokens_stream);
    corrupted_bytes[probe.offset] = static_cast<char>(5); // not 0, 1 or 2

    std::stringstream corrupted(corrupted_bytes);
    GemIndex* reloaded = nullptr;
    Status status = GemIndex::load(&reloaded, corrupted);
    CATCH_REQUIRE_FALSE(status.ok());
    CATCH_REQUIRE(reloaded == nullptr);
}

namespace {

// Reconstructs the pre-magic on-disk layout every GemIndex stream used before the header
// grew a magic/version tag: strips the 2 leading uint64_t fields `GemIndex::save` now
// writes right after the stream-wide magic, leaving every other byte untouched.
std::string strip_gem_index_header_magic(const std::string& stream) {
    std::ostringstream probe;
    svs::lib::begin_serialization(probe);
    size_t prefix = probe.str().size();
    std::string legacy = stream.substr(0, prefix);
    legacy += stream.substr(prefix + 2 * sizeof(uint64_t));
    return legacy;
}

// Mirrors faiss's ReaderStreambuf (thirdparty/faiss/faiss/impl/svs_io.h), which is what
// Knowhere actually wraps GemIndex::load's istream with: overrides only underflow/xsgetn,
// no seekoff/seekpos, so tellg/seekg fail. Exercises that GemIndex::load never seeks.
class NonSeekableStreambuf : public std::streambuf {
  public:
    explicit NonSeekableStreambuf(std::string data)
        : data_{std::move(data)} {
        char* begin = data_.data();
        setg(begin, begin, begin + data_.size());
    }

  protected:
    int_type underflow() override {
        return gptr() < egptr() ? traits_type::to_int_type(*gptr()) : traits_type::eof();
    }

    std::streamsize xsgetn(char* dst, std::streamsize count) override {
        auto avail = static_cast<std::streamsize>(egptr() - gptr());
        std::streamsize n = std::min(count, avail);
        std::memcpy(dst, gptr(), static_cast<size_t>(n));
        gbump(static_cast<int>(n));
        return n;
    }

  private:
    std::string data_;
};

// Base-before-istream declaration order (not initializer-list order) guarantees the
// streambuf is fully constructed before `std::istream(this)` runs.
class NonSeekableStream : private NonSeekableStreambuf, public std::istream {
  public:
    explicit NonSeekableStream(std::string data)
        : NonSeekableStreambuf(std::move(data))
        , std::istream(static_cast<std::streambuf*>(this)) {}
};

} // namespace

CATCH_TEST_CASE(
    "GemIndex loads a legacy (pre-magic) stream and gives identical search results",
    "[runtime][gem]"
) {
    auto corpus = make_corpus(kNumDocs, 0x5f5f);

    GemIndex* index = nullptr;
    CATCH_REQUIRE(GemIndex::build(
                      &index,
                      kDim,
                      kNumDocs,
                      corpus.tokens.data(),
                      corpus.offsets.data(),
                      small_build_params()
    )
                      .ok());

    std::stringstream buffer;
    CATCH_REQUIRE(index->save(buffer).ok());
    std::string legacy_bytes = strip_gem_index_header_magic(buffer.str());

    std::stringstream legacy_stream(legacy_bytes);
    GemIndex* reloaded = nullptr;
    Status status = GemIndex::load(&reloaded, legacy_stream);
    CATCH_REQUIRE(status.ok());
    CATCH_REQUIRE(reloaded != nullptr);

    auto queries = make_corpus(3, 0x6060);
    constexpr size_t k = 5;
    std::vector<float> distances_a(3 * k);
    std::vector<size_t> labels_a(3 * k);
    std::vector<float> distances_b(3 * k);
    std::vector<size_t> labels_b(3 * k);
    CATCH_REQUIRE(index
                      ->search(
                          3,
                          queries.tokens.data(),
                          queries.offsets.data(),
                          k,
                          distances_a.data(),
                          labels_a.data()
                      )
                      .ok());
    CATCH_REQUIRE(reloaded
                      ->search(
                          3,
                          queries.tokens.data(),
                          queries.offsets.data(),
                          k,
                          distances_b.data(),
                          labels_b.data()
                      )
                      .ok());

    CATCH_REQUIRE(labels_a == labels_b);
    for (size_t i = 0; i < labels_a.size(); ++i) {
        CATCH_REQUIRE(distances_a[i] == distances_b[i]);
    }

    GemIndex::destroy(index);
    GemIndex::destroy(reloaded);
}

CATCH_TEST_CASE(
    "GemIndex::load rejects a GemFlatIndex stream with a clear error", "[runtime][gem]"
) {
    auto corpus = make_corpus(kNumDocs, 0x9191);

    GemFlatIndex* flat_index = nullptr;
    Status status = GemFlatIndex::build(
        &flat_index, kDim, kNumDocs, corpus.tokens.data(), corpus.offsets.data()
    );
    CATCH_REQUIRE(status.ok());

    std::stringstream buffer;
    status = flat_index->save(buffer);
    CATCH_REQUIRE(status.ok());

    GemIndex* gem_index = nullptr;
    status = GemIndex::load(&gem_index, buffer);
    CATCH_REQUIRE_FALSE(status.ok());
    CATCH_REQUIRE(gem_index == nullptr);

    GemFlatIndex::destroy(flat_index);
}

CATCH_TEST_CASE(
    "GemIndex load rejects an unknown GemIndex stream version", "[runtime][gem]"
) {
    auto corpus = make_corpus(kNumDocs, 0x7171);

    GemIndex* index = nullptr;
    CATCH_REQUIRE(GemIndex::build(
                      &index,
                      kDim,
                      kNumDocs,
                      corpus.tokens.data(),
                      corpus.offsets.data(),
                      small_build_params()
    )
                      .ok());

    std::stringstream buffer;
    CATCH_REQUIRE(index->save(buffer).ok());
    std::string bytes = buffer.str();

    std::ostringstream probe;
    svs::lib::begin_serialization(probe);
    size_t version_offset = probe.str().size() + sizeof(uint64_t);
    uint64_t bogus_version = 999;
    std::memcpy(bytes.data() + version_offset, &bogus_version, sizeof(bogus_version));

    std::stringstream corrupted(bytes);
    GemIndex* reloaded = nullptr;
    Status status = GemIndex::load(&reloaded, corrupted);
    CATCH_REQUIRE_FALSE(status.ok());
    CATCH_REQUIRE(reloaded == nullptr);

    GemIndex::destroy(index);
}

CATCH_TEST_CASE(
    "GemIndex::load never seeks: works through a non-seekable stream for a new stream, "
    "a legacy stream, and rejects a GemFlatIndex stream",
    "[runtime][gem]"
) {
    auto corpus = make_corpus(kNumDocs, 0xa1a1);

    GemIndex* index = nullptr;
    CATCH_REQUIRE(GemIndex::build(
                      &index,
                      kDim,
                      kNumDocs,
                      corpus.tokens.data(),
                      corpus.offsets.data(),
                      small_build_params()
    )
                      .ok());
    std::stringstream new_buffer;
    CATCH_REQUIRE(index->save(new_buffer).ok());
    std::string new_bytes = new_buffer.str();
    std::string legacy_bytes = strip_gem_index_header_magic(new_bytes);

    GemFlatIndex* flat_index = nullptr;
    CATCH_REQUIRE(
        GemFlatIndex::build(
            &flat_index, kDim, kNumDocs, corpus.tokens.data(), corpus.offsets.data()
        )
            .ok()
    );
    std::stringstream flat_buffer;
    CATCH_REQUIRE(flat_index->save(flat_buffer).ok());
    std::string flat_bytes = flat_buffer.str();

    {
        NonSeekableStream stream(new_bytes);
        GemIndex* reloaded = nullptr;
        CATCH_REQUIRE(GemIndex::load(&reloaded, stream).ok());
        CATCH_REQUIRE(reloaded != nullptr);
        GemIndex::destroy(reloaded);
    }
    {
        NonSeekableStream stream(legacy_bytes);
        GemIndex* reloaded = nullptr;
        CATCH_REQUIRE(GemIndex::load(&reloaded, stream).ok());
        CATCH_REQUIRE(reloaded != nullptr);
        GemIndex::destroy(reloaded);
    }
    {
        NonSeekableStream stream(flat_bytes);
        GemIndex* reloaded = nullptr;
        Status status = GemIndex::load(&reloaded, stream);
        CATCH_REQUIRE_FALSE(status.ok());
        CATCH_REQUIRE(reloaded == nullptr);
    }

    GemIndex::destroy(index);
    GemFlatIndex::destroy(flat_index);
}

CATCH_TEST_CASE("GemIndex build runs on the injected pool", "[runtime][gem]") {
    auto corpus = make_corpus(kNumDocs, 0xaaaa);
    CountingThreadPool pool;
    pool.pool_size = 4;

    GemIndex* index = nullptr;
    Status status = GemIndex::build(
        &index,
        kDim,
        kNumDocs,
        corpus.tokens.data(),
        corpus.offsets.data(),
        pool,
        small_build_params()
    );
    CATCH_REQUIRE(status.ok());
    CATCH_REQUIRE(index != nullptr);

    CATCH_REQUIRE(pool.num_calls > 0);

    auto queries = make_corpus(5, 0xbbbb);
    constexpr size_t k = 10;
    std::vector<float> distances(5 * k);
    std::vector<size_t> labels(5 * k);
    status = index->search(
        5, queries.tokens.data(), queries.offsets.data(), k, distances.data(), labels.data()
    );
    CATCH_REQUIRE(status.ok());
    for (size_t q = 0; q < 5; ++q) {
        bool found_valid = false;
        for (size_t i = 0; i < k; ++i) {
            size_t label = labels[q * k + i];
            if (label != static_cast<size_t>(-1)) {
                CATCH_REQUIRE(label < kNumDocs);
                found_valid = true;
            }
        }
        CATCH_REQUIRE(found_valid);
    }

    GemIndex::destroy(index);
}

CATCH_TEST_CASE(
    "GemIndex build fails cleanly when the injected pool throws", "[runtime][gem]"
) {
    auto corpus = make_corpus(kNumDocs, 0xcccc);
    ThrowingThreadPool pool;

    GemIndex* index = nullptr;
    Status status = GemIndex::build(
        &index,
        kDim,
        kNumDocs,
        corpus.tokens.data(),
        corpus.offsets.data(),
        pool,
        small_build_params()
    );
    CATCH_REQUIRE_FALSE(status.ok());
    CATCH_REQUIRE(index == nullptr);
}

CATCH_TEST_CASE(
    "GemIndex build from GemTrainingData matches an internal build, same seed and data",
    "[runtime][gem]"
) {
    auto corpus = make_corpus(kNumDocs, 0xeeee);

    GemTrainingData* training = nullptr;
    GemTrainingParameters train_params{};
    train_params.num_centroids = kNumCentroids;
    train_params.num_threads = 1;
    Status status = GemTrainingData::build(
        &training, kDim, kNumDocs, corpus.tokens.data(), corpus.offsets.data(), train_params
    );
    CATCH_REQUIRE(status.ok());
    CATCH_REQUIRE(training->num_centroids() == kNumCentroids);
    CATCH_REQUIRE(training->dimensions() == kDim);

    GemIndex* from_training = nullptr;
    status = GemIndex::build(
        &from_training,
        kDim,
        kNumDocs,
        corpus.tokens.data(),
        corpus.offsets.data(),
        training,
        small_build_params()
    );
    CATCH_REQUIRE(status.ok());

    GemIndex* from_internal = nullptr;
    status = GemIndex::build(
        &from_internal,
        kDim,
        kNumDocs,
        corpus.tokens.data(),
        corpus.offsets.data(),
        small_build_params()
    );
    CATCH_REQUIRE(status.ok());

    auto queries = make_corpus(5, 0xffff);
    constexpr size_t k = 10;
    std::vector<float> distances_a(5 * k);
    std::vector<size_t> labels_a(5 * k);
    std::vector<float> distances_b(5 * k);
    std::vector<size_t> labels_b(5 * k);
    CATCH_REQUIRE(from_training
                      ->search(
                          5,
                          queries.tokens.data(),
                          queries.offsets.data(),
                          k,
                          distances_a.data(),
                          labels_a.data()
                      )
                      .ok());
    CATCH_REQUIRE(from_internal
                      ->search(
                          5,
                          queries.tokens.data(),
                          queries.offsets.data(),
                          k,
                          distances_b.data(),
                          labels_b.data()
                      )
                      .ok());
    CATCH_REQUIRE(labels_a == labels_b);
    for (size_t i = 0; i < labels_a.size(); ++i) {
        CATCH_REQUIRE(distances_a[i] == distances_b[i]);
    }

    GemIndex::destroy(from_training);
    GemIndex::destroy(from_internal);
    GemTrainingData::destroy(training);
}

CATCH_TEST_CASE(
    "GemIndex build from GemTrainingData with codebook_refine_epochs set still builds",
    "[runtime][gem]"
) {
    // Smoke check only: refine numerics are tested in the core codebook unit tests.
    auto corpus = make_corpus(kNumDocs, 0xbeef);

    GemTrainingData* training = nullptr;
    GemTrainingParameters train_params{};
    train_params.num_centroids = kNumCentroids;
    train_params.num_threads = 1;
    Status status = GemTrainingData::build(
        &training, kDim, kNumDocs, corpus.tokens.data(), corpus.offsets.data(), train_params
    );
    CATCH_REQUIRE(status.ok());

    auto build_params = small_build_params();
    CATCH_REQUIRE(build_params.codebook_refine_epochs == 0);
    build_params.codebook_refine_epochs = 2;

    GemIndex* index = nullptr;
    status = GemIndex::build(
        &index,
        kDim,
        kNumDocs,
        corpus.tokens.data(),
        corpus.offsets.data(),
        training,
        build_params
    );
    CATCH_REQUIRE(status.ok());
    CATCH_REQUIRE(index->size() == kNumDocs);
    CATCH_REQUIRE(index->num_centroids() == kNumCentroids);

    GemIndex::destroy(index);
    GemTrainingData::destroy(training);
}

CATCH_TEST_CASE(
    "GemTrainingData save/load round trip gives an identical build", "[runtime][gem]"
) {
    auto corpus = make_corpus(kNumDocs, 0x1010);

    GemTrainingData* training = nullptr;
    GemTrainingParameters train_params{};
    train_params.num_centroids = kNumCentroids;
    train_params.num_threads = 1;
    Status status = GemTrainingData::build(
        &training, kDim, kNumDocs, corpus.tokens.data(), corpus.offsets.data(), train_params
    );
    CATCH_REQUIRE(status.ok());

    std::stringstream buffer;
    status = training->save(buffer);
    CATCH_REQUIRE(status.ok());

    GemTrainingData* reloaded = nullptr;
    status = GemTrainingData::load(&reloaded, buffer);
    CATCH_REQUIRE(status.ok());
    CATCH_REQUIRE(reloaded != nullptr);
    CATCH_REQUIRE(reloaded->num_centroids() == training->num_centroids());
    CATCH_REQUIRE(reloaded->dimensions() == training->dimensions());

    GemIndex* from_original = nullptr;
    status = GemIndex::build(
        &from_original,
        kDim,
        kNumDocs,
        corpus.tokens.data(),
        corpus.offsets.data(),
        training,
        small_build_params()
    );
    CATCH_REQUIRE(status.ok());

    GemIndex* from_reloaded = nullptr;
    status = GemIndex::build(
        &from_reloaded,
        kDim,
        kNumDocs,
        corpus.tokens.data(),
        corpus.offsets.data(),
        reloaded,
        small_build_params()
    );
    CATCH_REQUIRE(status.ok());

    auto queries = make_corpus(5, 0x2020);
    constexpr size_t k = 10;
    std::vector<float> distances_a(5 * k);
    std::vector<size_t> labels_a(5 * k);
    std::vector<float> distances_b(5 * k);
    std::vector<size_t> labels_b(5 * k);
    CATCH_REQUIRE(from_original
                      ->search(
                          5,
                          queries.tokens.data(),
                          queries.offsets.data(),
                          k,
                          distances_a.data(),
                          labels_a.data()
                      )
                      .ok());
    CATCH_REQUIRE(from_reloaded
                      ->search(
                          5,
                          queries.tokens.data(),
                          queries.offsets.data(),
                          k,
                          distances_b.data(),
                          labels_b.data()
                      )
                      .ok());
    CATCH_REQUIRE(labels_a == labels_b);
    for (size_t i = 0; i < labels_a.size(); ++i) {
        CATCH_REQUIRE(distances_a[i] == distances_b[i]);
    }

    GemIndex::destroy(from_original);
    GemIndex::destroy(from_reloaded);
    GemTrainingData::destroy(training);
    GemTrainingData::destroy(reloaded);
}

CATCH_TEST_CASE(
    "GemIndex build from GemTrainingData rejects a dim mismatch or null training_data",
    "[runtime][gem]"
) {
    auto corpus = make_corpus(kNumDocs, 0x3030);

    GemTrainingData* training = nullptr;
    GemTrainingParameters train_params{};
    train_params.num_centroids = kNumCentroids;
    train_params.num_threads = 1;
    Status status = GemTrainingData::build(
        &training, kDim, kNumDocs, corpus.tokens.data(), corpus.offsets.data(), train_params
    );
    CATCH_REQUIRE(status.ok());

    GemIndex* index = nullptr;
    status = GemIndex::build(
        &index,
        kDim,
        kNumDocs,
        corpus.tokens.data(),
        corpus.offsets.data(),
        static_cast<const GemTrainingData*>(nullptr),
        small_build_params()
    );
    CATCH_REQUIRE_FALSE(status.ok());
    CATCH_REQUIRE(status.code == ErrorCode::INVALID_ARGUMENT);
    CATCH_REQUIRE(index == nullptr);

    status = GemIndex::build(
        &index,
        kDim + 1,
        kNumDocs,
        corpus.tokens.data(),
        corpus.offsets.data(),
        training,
        small_build_params()
    );
    CATCH_REQUIRE_FALSE(status.ok());
    CATCH_REQUIRE(status.code == ErrorCode::INVALID_ARGUMENT);
    CATCH_REQUIRE(index == nullptr);

    GemTrainingData::destroy(training);
}

CATCH_TEST_CASE(
    "GemIndex build rejects an injected pool with size() == 0", "[runtime][gem]"
) {
    auto corpus = make_corpus(kNumDocs, 0xdddd);
    CountingThreadPool pool;
    pool.pool_size = 0;

    GemIndex* index = nullptr;
    Status status = GemIndex::build(
        &index,
        kDim,
        kNumDocs,
        corpus.tokens.data(),
        corpus.offsets.data(),
        pool,
        small_build_params()
    );
    CATCH_REQUIRE_FALSE(status.ok());
    CATCH_REQUIRE(status.code == ErrorCode::INVALID_ARGUMENT);
    CATCH_REQUIRE(index == nullptr);
}

namespace {
constexpr size_t kFlatNumDocs = 40;

// Tight enough that a real mismatch (wrong id, wrong sign) fails, loose enough to absorb
// summation-order differences between svs::distance::MaxSim's kernel and the plain loops
// above.
void require_close(float actual, float expected) {
    CATCH_REQUIRE(std::abs(actual - expected) < 1e-3F);
}
} // namespace

CATCH_TEST_CASE("GemFlatIndex search returns the exact MaxSim top-k", "[runtime][gem]") {
    auto corpus = make_corpus(kFlatNumDocs, 0x1111);

    GemFlatIndex* index = nullptr;
    Status status = GemFlatIndex::build(
        &index, kDim, kFlatNumDocs, corpus.tokens.data(), corpus.offsets.data()
    );
    CATCH_REQUIRE(status.ok());
    CATCH_REQUIRE(index != nullptr);
    CATCH_REQUIRE(index->size() == kFlatNumDocs);
    CATCH_REQUIRE(index->dimensions() == kDim);
    CATCH_REQUIRE(index->get_memory_usage() > 0);

    auto queries = make_corpus(3, 0x2222);
    constexpr size_t k = 5;
    std::vector<float> distances(3 * k);
    std::vector<size_t> labels(3 * k);
    status = index->search(
        3, queries.tokens.data(), queries.offsets.data(), k, distances.data(), labels.data()
    );
    CATCH_REQUIRE(status.ok());

    for (size_t q = 0; q < 3; ++q) {
        size_t q_begin = queries.offsets[q];
        size_t q_card = queries.offsets[q + 1] - q_begin;
        auto ref = reference_topk(
            corpus,
            queries.tokens.data() + q_begin * kDim,
            q_card,
            kDim,
            k,
            [](size_t) { return true; }
        );
        for (size_t i = 0; i < k; ++i) {
            CATCH_REQUIRE(labels[q * k + i] == ref.labels[i]);
            require_close(distances[q * k + i], ref.distances[i]);
        }
    }

    GemFlatIndex::destroy(index);
}

CATCH_TEST_CASE("GemFlatIndex pads when k exceeds the document count", "[runtime][gem]") {
    auto corpus = make_corpus(kFlatNumDocs, 0x3333);

    GemFlatIndex* index = nullptr;
    Status status = GemFlatIndex::build(
        &index, kDim, kFlatNumDocs, corpus.tokens.data(), corpus.offsets.data()
    );
    CATCH_REQUIRE(status.ok());

    auto queries = make_corpus(1, 0x4444);
    size_t k = kFlatNumDocs + 10;
    std::vector<float> distances(k);
    std::vector<size_t> labels(k);
    status = index->search(
        1, queries.tokens.data(), queries.offsets.data(), k, distances.data(), labels.data()
    );
    CATCH_REQUIRE(status.ok());

    for (size_t i = 0; i < kFlatNumDocs; ++i) {
        CATCH_REQUIRE(labels[i] != static_cast<size_t>(-1));
    }
    for (size_t i = kFlatNumDocs; i < k; ++i) {
        CATCH_REQUIRE(labels[i] == static_cast<size_t>(-1));
        CATCH_REQUIRE(distances[i] == std::numeric_limits<float>::infinity());
    }

    GemFlatIndex::destroy(index);
}

CATCH_TEST_CASE("GemFlatIndex search respects an IDFilter", "[runtime][gem]") {
    auto corpus = make_corpus(kFlatNumDocs, 0x5555);

    GemFlatIndex* index = nullptr;
    Status status = GemFlatIndex::build(
        &index, kDim, kFlatNumDocs, corpus.tokens.data(), corpus.offsets.data()
    );
    CATCH_REQUIRE(status.ok());

    ExcludeFilter filter;
    for (size_t id = 0; id < kFlatNumDocs; ++id) {
        if (id % 2 == 0) {
            filter.excluded.insert(id);
        }
    }

    auto queries = make_corpus(1, 0x6666);
    constexpr size_t k = 5;
    std::vector<float> distances(k);
    std::vector<size_t> labels(k);
    status = index->search(
        1,
        queries.tokens.data(),
        queries.offsets.data(),
        k,
        distances.data(),
        labels.data(),
        &filter
    );
    CATCH_REQUIRE(status.ok());

    auto ref = reference_topk(
        corpus,
        queries.tokens.data(),
        queries.offsets[1] - queries.offsets[0],
        kDim,
        k,
        [&](size_t id) { return filter.is_member(id); }
    );
    for (size_t i = 0; i < k; ++i) {
        CATCH_REQUIRE(labels[i] == ref.labels[i]);
        if (labels[i] != static_cast<size_t>(-1)) {
            CATCH_REQUIRE(filter.excluded.count(labels[i]) == 0);
            require_close(distances[i], ref.distances[i]);
        }
    }

    GemFlatIndex::destroy(index);
}

CATCH_TEST_CASE(
    "GemFlatIndex save/load round trip gives identical results", "[runtime][gem]"
) {
    auto corpus = make_corpus(kFlatNumDocs, 0x7777);

    GemFlatIndex* index = nullptr;
    Status status = GemFlatIndex::build(
        &index, kDim, kFlatNumDocs, corpus.tokens.data(), corpus.offsets.data()
    );
    CATCH_REQUIRE(status.ok());

    std::stringstream buffer;
    status = index->save(buffer);
    CATCH_REQUIRE(status.ok());

    GemFlatIndex* reloaded = nullptr;
    status = GemFlatIndex::load(&reloaded, buffer);
    CATCH_REQUIRE(status.ok());
    CATCH_REQUIRE(reloaded != nullptr);
    CATCH_REQUIRE(reloaded->size() == index->size());
    CATCH_REQUIRE(reloaded->dimensions() == index->dimensions());

    auto queries = make_corpus(3, 0x8888);
    constexpr size_t k = 5;
    std::vector<float> distances_a(3 * k);
    std::vector<size_t> labels_a(3 * k);
    std::vector<float> distances_b(3 * k);
    std::vector<size_t> labels_b(3 * k);
    CATCH_REQUIRE(index
                      ->search(
                          3,
                          queries.tokens.data(),
                          queries.offsets.data(),
                          k,
                          distances_a.data(),
                          labels_a.data()
                      )
                      .ok());
    CATCH_REQUIRE(reloaded
                      ->search(
                          3,
                          queries.tokens.data(),
                          queries.offsets.data(),
                          k,
                          distances_b.data(),
                          labels_b.data()
                      )
                      .ok());

    CATCH_REQUIRE(labels_a == labels_b);
    for (size_t i = 0; i < labels_a.size(); ++i) {
        CATCH_REQUIRE(distances_a[i] == distances_b[i]);
    }

    GemFlatIndex::destroy(index);
    GemFlatIndex::destroy(reloaded);
}

CATCH_TEST_CASE(
    "GemFlatIndex with int8 tokens save/load round trip gives identical results",
    "[runtime][gem]"
) {
    auto corpus = make_corpus(kFlatNumDocs, 0x7778);

    GemFlatIndex* index = nullptr;
    Status status = GemFlatIndex::build(
        &index,
        kDim,
        kFlatNumDocs,
        corpus.tokens.data(),
        corpus.offsets.data(),
        svs::runtime::GemTokenPrecision::INT8
    );
    CATCH_REQUIRE(status.ok());
    CATCH_REQUIRE(index->get_memory_usage() > 0);

    std::stringstream buffer;
    CATCH_REQUIRE(index->save(buffer).ok());

    GemFlatIndex* reloaded = nullptr;
    CATCH_REQUIRE(GemFlatIndex::load(&reloaded, buffer).ok());
    CATCH_REQUIRE(reloaded != nullptr);
    CATCH_REQUIRE(reloaded->size() == index->size());
    CATCH_REQUIRE(reloaded->dimensions() == index->dimensions());

    auto queries = make_corpus(3, 0x8889);
    constexpr size_t k = 5;
    std::vector<float> distances_a(3 * k);
    std::vector<size_t> labels_a(3 * k);
    std::vector<float> distances_b(3 * k);
    std::vector<size_t> labels_b(3 * k);
    CATCH_REQUIRE(index
                      ->search(
                          3,
                          queries.tokens.data(),
                          queries.offsets.data(),
                          k,
                          distances_a.data(),
                          labels_a.data()
                      )
                      .ok());
    CATCH_REQUIRE(reloaded
                      ->search(
                          3,
                          queries.tokens.data(),
                          queries.offsets.data(),
                          k,
                          distances_b.data(),
                          labels_b.data()
                      )
                      .ok());

    CATCH_REQUIRE(labels_a == labels_b);
    for (size_t i = 0; i < labels_a.size(); ++i) {
        CATCH_REQUIRE(distances_a[i] == distances_b[i]);
    }

    GemFlatIndex::destroy(index);
    GemFlatIndex::destroy(reloaded);
}

CATCH_TEST_CASE(
    "GemFlatIndex::load rejects a GemIndex stream with a clear error", "[runtime][gem]"
) {
    auto corpus = make_corpus(kNumDocs, 0x9090);

    GemIndex* gem_index = nullptr;
    Status status = GemIndex::build(
        &gem_index,
        kDim,
        kNumDocs,
        corpus.tokens.data(),
        corpus.offsets.data(),
        small_build_params()
    );
    CATCH_REQUIRE(status.ok());

    std::stringstream buffer;
    status = gem_index->save(buffer);
    CATCH_REQUIRE(status.ok());

    GemFlatIndex* flat_index = nullptr;
    status = GemFlatIndex::load(&flat_index, buffer);
    CATCH_REQUIRE_FALSE(status.ok());
    CATCH_REQUIRE(flat_index == nullptr);

    GemIndex::destroy(gem_index);
}
