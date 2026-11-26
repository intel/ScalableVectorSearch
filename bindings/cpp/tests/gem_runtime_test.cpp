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

#include <algorithm>
#include <cstddef>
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

GemBuildParameters small_build_params(bool keep_tokens = false) {
    GemBuildParameters params{};
    params.num_centroids = kNumCentroids;
    params.graph_max_degree = 16;
    params.construction_window_size = 32;
    params.keep_tokens_for_rerank = keep_tokens;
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
