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

#include "svs/runtime/maxsim_reranker.h"

#include "svs_runtime_utils.h"

#include <svs/core/data/simple.h>
#include <svs/core/data/vector_set.h>
#include <svs/core/data/vector_set_view.h>
#include <svs/core/distance/maxsim.h>
#include <svs/lib/bfloat16.h>
#include <svs/lib/saveload.h>
#include <svs/third-party/fmt.h>

#include <algorithm>
#include <cstdint>
#include <istream>
#include <limits>
#include <memory>
#include <ostream>
#include <span>
#include <vector>

namespace svs {
namespace runtime {

namespace {

using TokenStore = svs::data::VectorSetData<svs::BFloat16>;

// Distinct from the GEM stream tags in gem_stream_magic.h, so a GEM stream handed to
// load() fails on the tag instead of being misread as a token store.
inline constexpr uint64_t kMaxSimRerankerStreamMagic = 0x4d5853524e4b0001ULL;

struct StreamHeader {
    uint64_t magic = kMaxSimRerankerStreamMagic;
    uint64_t dim = 0;
};

TokenStore
make_store(size_t dim, size_t n_docs, const float* tokens, const size_t* offsets) {
    if (dim == 0) {
        throw StatusException{ErrorCode::INVALID_ARGUMENT, "dim must be non-zero"};
    }
    if (n_docs == 0) {
        throw StatusException{ErrorCode::INVALID_ARGUMENT, "n_docs must be non-zero"};
    }
    std::vector<uint64_t> offsets64(offsets, offsets + n_docs + 1);
    size_t total = static_cast<size_t>(offsets64.back());
    auto matrix = svs::data::SimpleData<svs::BFloat16>(total, dim);
    std::transform(tokens, tokens + total * dim, matrix.data(), [](float v) {
        return svs::BFloat16(v);
    });
    return TokenStore(std::move(matrix), std::move(offsets64));
}

class MaxSimRerankerImpl final : public MaxSimReranker {
  public:
    MaxSimRerankerImpl(size_t dim, TokenStore store)
        : dim_{dim}
        , store_{std::move(store)} {}

    Status rerank(
        size_t n_queries,
        const float* query_tokens,
        const size_t* query_offsets,
        size_t n_candidates,
        const size_t* candidates,
        size_t k,
        float* scores,
        size_t* labels
    ) const noexcept override {
        return runtime_error_wrapper([&] {
            if (k == 0) {
                throw StatusException{
                    ErrorCode::INVALID_ARGUMENT, "k must be greater than 0"};
            }
            if (n_queries == 0) {
                return;
            }
            std::vector<uint64_t> offsets64(query_offsets, query_offsets + n_queries + 1);
            size_t total = static_cast<size_t>(offsets64.back());
            auto queries = svs::data::ConstVectorSetView<float>(
                std::span<const float>(query_tokens, total * dim_),
                std::span<const uint64_t>(offsets64),
                dim_
            );
            for (size_t q = 0; q < n_queries; ++q) {
                rerank_one(
                    queries.get_datum(q),
                    std::span<const size_t>(candidates + q * n_candidates, n_candidates),
                    k,
                    scores + q * k,
                    labels + q * k
                );
            }
        });
    }

    Status save(std::ostream& out) const noexcept override {
        return runtime_error_wrapper([&] {
            svs::lib::begin_serialization(out);
            StreamHeader header{};
            header.dim = dim_;
            out.write(reinterpret_cast<const char*>(&header), sizeof(header));
            svs::lib::save_to_stream(store_.tokens(), out);
            save_offsets(store_.offsets(), out);
            if (!out) {
                throw StatusException{
                    ErrorCode::RUNTIME_ERROR, "MaxSimReranker::save: short write"};
            }
        });
    }

    static std::unique_ptr<MaxSimRerankerImpl> load(std::istream& in) {
        svs::lib::detail::Deserializer::build(in);
        StreamHeader header{};
        in.read(reinterpret_cast<char*>(&header), sizeof(header));
        if (!in) {
            throw StatusException{
                ErrorCode::RUNTIME_ERROR,
                "MaxSimReranker::load: stream too short for a header"};
        }
        if (header.magic != kMaxSimRerankerStreamMagic) {
            throw StatusException{
                ErrorCode::INVALID_ARGUMENT,
                fmt::format(
                    "MaxSimReranker::load: not a MaxSimReranker stream (header magic "
                    "0x{:016x})",
                    header.magic
                )};
        }
        auto matrix = svs::lib::load_from_stream<svs::data::SimpleData<svs::BFloat16>>(in);
        auto offsets = load_offsets(in);
        return std::make_unique<MaxSimRerankerImpl>(
            header.dim, TokenStore(std::move(matrix), std::move(offsets))
        );
    }

    size_t size() const noexcept override { return store_.size(); }
    size_t dimensions() const noexcept override { return dim_; }
    size_t get_memory_usage() const noexcept override {
        return store_.tokens().size() * dim_ * sizeof(svs::BFloat16) +
               store_.offsets().size() * sizeof(uint64_t);
    }

  private:
    void rerank_one(
        const svs::data::ConstVectorSet<float>& query,
        std::span<const size_t> candidates,
        size_t k,
        float* out_scores,
        size_t* out_labels
    ) const {
        struct Scored {
            size_t id;
            float score;
        };
        std::vector<Scored> scored;
        scored.reserve(candidates.size());
        if (query.cardinality() > 0) {
            svs::distance::MaxSim<svs::BFloat16> maxsim{};
            maxsim.fix_argument(query);
            for (size_t doc : candidates) {
                if (doc == Unspecify<size_t>()) {
                    continue;
                }
                if (doc >= store_.size()) {
                    throw StatusException{
                        ErrorCode::INVALID_ARGUMENT,
                        fmt::format(
                            "candidate {} is out of range for {} documents",
                            doc,
                            store_.size()
                        )};
                }
                auto document = store_.get_datum(doc);
                if (document.cardinality() == 0) {
                    continue;
                }
                scored.push_back({doc, maxsim.compute(query, document)});
            }
        }

        size_t count = std::min(scored.size(), k);
        std::partial_sort(
            scored.begin(),
            scored.begin() + static_cast<std::ptrdiff_t>(count),
            scored.end(),
            [](const Scored& a, const Scored& b) { return a.score > b.score; }
        );
        for (size_t i = 0; i < count; ++i) {
            out_scores[i] = scored[i].score;
            out_labels[i] = scored[i].id;
        }
        std::fill(
            out_scores + count, out_scores + k, -std::numeric_limits<float>::infinity()
        );
        std::fill(out_labels + count, out_labels + k, Unspecify<size_t>());
    }

    size_t dim_;
    TokenStore store_;
};

} // namespace

MaxSimReranker::~MaxSimReranker() = default;

Status MaxSimReranker::build(
    MaxSimReranker** reranker,
    size_t dim,
    size_t n_docs,
    const float* tokens,
    const size_t* offsets
) noexcept {
    *reranker = nullptr;
    return runtime_error_wrapper([&] {
        auto impl = std::make_unique<MaxSimRerankerImpl>(
            dim, make_store(dim, n_docs, tokens, offsets)
        );
        *reranker = impl.release();
    });
}

Status MaxSimReranker::destroy(MaxSimReranker* reranker) noexcept {
    return runtime_error_wrapper([&] { delete reranker; });
}

Status MaxSimReranker::load(MaxSimReranker** reranker, std::istream& in) noexcept {
    *reranker = nullptr;
    return runtime_error_wrapper([&] { *reranker = MaxSimRerankerImpl::load(in).release(); }
    );
}

} // namespace runtime
} // namespace svs
