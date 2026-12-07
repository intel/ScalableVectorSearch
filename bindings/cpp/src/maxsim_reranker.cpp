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

#include <svs/core/data/int8_scaled_vector_set.h>
#include <svs/core/data/simple.h>
#include <svs/core/data/vector_set.h>
#include <svs/core/data/vector_set_view.h>
#include <svs/core/distance/maxsim.h>
#include <svs/core/distance/maxsim_int8.h>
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
#include <type_traits>
#include <variant>
#include <vector>

namespace svs {
namespace runtime {

namespace {

using Bf16Store = svs::data::VectorSetData<svs::BFloat16>;
using Int8Store = svs::data::ScaledInt8VectorSetData<>;
using Store = std::variant<Bf16Store, Int8Store>;

// Distinct from the GEM stream tags in gem_stream_magic.h, so a GEM stream handed to
// load() fails on the tag instead of being misread as a token store.
inline constexpr uint64_t kMaxSimRerankerStreamMagicV1 = 0x4d5853524e4b0001ULL;
// A header layout change needs a new magic: an old reader would otherwise take the new
// fields for token data, and a new reader would misread every old stream.
inline constexpr uint64_t kMaxSimRerankerStreamMagicV2 = 0x4d5853524e4b0002ULL;

// v1 streams (bf16 only) end their header here; v2 streams follow it with a precision.
struct StreamHeaderV1 {
    uint64_t magic = kMaxSimRerankerStreamMagicV1;
    uint64_t dim = 0;
};

struct StreamHeader {
    uint64_t magic = kMaxSimRerankerStreamMagicV2;
    uint64_t dim = 0;
    uint64_t precision = 0; // TokenPrecision, widened so the layout is fixed-size on disk
};

TokenPrecision read_precision(std::istream& in, uint64_t magic) {
    if (magic == kMaxSimRerankerStreamMagicV1) {
        return TokenPrecision::BF16;
    }
    if (magic != kMaxSimRerankerStreamMagicV2) {
        throw StatusException{
            ErrorCode::INVALID_ARGUMENT,
            fmt::format(
                "MaxSimReranker::load: not a MaxSimReranker stream (header magic "
                "0x{:016x})",
                magic
            )};
    }
    uint64_t precision = 0;
    in.read(reinterpret_cast<char*>(&precision), sizeof(precision));
    if (!in) {
        throw StatusException{
            ErrorCode::RUNTIME_ERROR,
            "MaxSimReranker::load: stream too short for a header"};
    }
    switch (precision) {
        case static_cast<uint64_t>(TokenPrecision::BF16):
            return TokenPrecision::BF16;
        case static_cast<uint64_t>(TokenPrecision::Int8):
            return TokenPrecision::Int8;
        default:
            throw StatusException{
                ErrorCode::INVALID_ARGUMENT,
                fmt::format("MaxSimReranker::load: unknown token precision {}", precision)};
    }
}

Bf16Store
make_bf16_store(size_t dim, size_t n_docs, const float* tokens, const size_t* offsets) {
    std::vector<uint64_t> offsets64(offsets, offsets + n_docs + 1);
    size_t total = static_cast<size_t>(offsets64.back());
    auto matrix = svs::data::SimpleData<svs::BFloat16>(total, dim);
    std::transform(tokens, tokens + total * dim, matrix.data(), [](float v) {
        return svs::BFloat16(v);
    });
    return Bf16Store(std::move(matrix), std::move(offsets64));
}

Int8Store
make_int8_store(size_t dim, size_t n_docs, const float* tokens, const size_t* offsets) {
    std::vector<uint64_t> offsets64(offsets, offsets + n_docs + 1);
    size_t total = static_cast<size_t>(offsets64.back());
    auto view = svs::data::ConstVectorSetView<float>(
        std::span<const float>(tokens, total * dim),
        std::span<const uint64_t>(offsets64),
        dim
    );
    auto pool = default_threadpool();
    return Int8Store::from_fp32(view, pool);
}

Store make_store(
    size_t dim,
    size_t n_docs,
    const float* tokens,
    const size_t* offsets,
    TokenPrecision precision
) {
    if (dim == 0) {
        throw StatusException{ErrorCode::INVALID_ARGUMENT, "dim must be non-zero"};
    }
    if (n_docs == 0) {
        throw StatusException{ErrorCode::INVALID_ARGUMENT, "n_docs must be non-zero"};
    }
    switch (precision) {
        case TokenPrecision::BF16:
            return make_bf16_store(dim, n_docs, tokens, offsets);
        case TokenPrecision::Int8:
            return make_int8_store(dim, n_docs, tokens, offsets);
    }
    throw StatusException{ErrorCode::INVALID_ARGUMENT, "Unknown token precision"};
}

size_t store_size(const Store& store) {
    return std::visit([](const auto& s) { return s.size(); }, store);
}

size_t store_memory_usage(const Store& store, size_t dim) {
    return std::visit(
        [&](const auto& s) -> size_t {
            using S = std::decay_t<decltype(s)>;
            if constexpr (std::is_same_v<S, Bf16Store>) {
                return s.total_tokens() * dim * sizeof(svs::BFloat16) +
                       s.offsets().size() * sizeof(uint64_t);
            } else {
                return s.total_tokens() * dim * sizeof(int8_t) +
                       s.tokens().offsets().size() * sizeof(uint64_t) +
                       s.total_tokens() * sizeof(float);
            }
        },
        store
    );
}

class MaxSimRerankerImpl final : public MaxSimReranker {
  public:
    MaxSimRerankerImpl(size_t dim, Store store)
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
            header.precision = static_cast<uint64_t>(
                std::holds_alternative<Int8Store>(store_) ? TokenPrecision::Int8
                                                          : TokenPrecision::BF16
            );
            out.write(reinterpret_cast<const char*>(&header), sizeof(header));
            std::visit(
                [&](const auto& s) {
                    using S = std::decay_t<decltype(s)>;
                    if constexpr (std::is_same_v<S, Bf16Store>) {
                        svs::lib::save_to_stream(s.tokens(), out);
                        save_offsets(s.offsets(), out);
                    } else {
                        svs::lib::save_to_stream(s.tokens().tokens(), out);
                        save_offsets(s.tokens().offsets(), out);
                        std::vector<float> scales(s.scales().begin(), s.scales().end());
                        uint64_t n_scales = scales.size();
                        out.write(
                            reinterpret_cast<const char*>(&n_scales), sizeof(n_scales)
                        );
                        out.write(
                            reinterpret_cast<const char*>(scales.data()),
                            static_cast<std::streamsize>(scales.size() * sizeof(float))
                        );
                    }
                },
                store_
            );
            if (!out) {
                throw StatusException{
                    ErrorCode::RUNTIME_ERROR, "MaxSimReranker::save: short write"};
            }
        });
    }

    static std::unique_ptr<MaxSimRerankerImpl> load(std::istream& in) {
        svs::lib::detail::Deserializer::build(in);
        StreamHeaderV1 header{};
        in.read(reinterpret_cast<char*>(&header), sizeof(header));
        if (!in) {
            throw StatusException{
                ErrorCode::RUNTIME_ERROR,
                "MaxSimReranker::load: stream too short for a header"};
        }
        auto precision = read_precision(in, header.magic);
        if (precision == TokenPrecision::BF16) {
            auto matrix =
                svs::lib::load_from_stream<svs::data::SimpleData<svs::BFloat16>>(in);
            auto offsets = load_offsets(in);
            return std::make_unique<MaxSimRerankerImpl>(
                header.dim, Store{Bf16Store(std::move(matrix), std::move(offsets))}
            );
        }
        auto matrix = svs::lib::load_from_stream<svs::data::SimpleData<int8_t>>(in);
        auto offsets = load_offsets(in);
        uint64_t n_scales = 0;
        in.read(reinterpret_cast<char*>(&n_scales), sizeof(n_scales));
        if (!in) {
            throw StatusException{
                ErrorCode::RUNTIME_ERROR, "MaxSimReranker::load: truncated int8 scales"};
        }
        if (n_scales != matrix.size()) {
            throw StatusException{
                ErrorCode::RUNTIME_ERROR,
                fmt::format(
                    "MaxSimReranker::load: {} int8 scales for {} tokens",
                    n_scales,
                    matrix.size()
                )};
        }
        std::vector<float> scales(n_scales);
        in.read(
            reinterpret_cast<char*>(scales.data()),
            static_cast<std::streamsize>(n_scales * sizeof(float))
        );
        if (!in) {
            throw StatusException{
                ErrorCode::RUNTIME_ERROR, "MaxSimReranker::load: truncated int8 scales"};
        }
        return std::make_unique<MaxSimRerankerImpl>(
            header.dim,
            Store{Int8Store(
                svs::data::VectorSetData<int8_t>(std::move(matrix), std::move(offsets)),
                std::move(scales)
            )}
        );
    }

    size_t size() const noexcept override { return store_size(store_); }
    size_t dimensions() const noexcept override { return dim_; }
    size_t get_memory_usage() const noexcept override {
        return store_memory_usage(store_, dim_);
    }

  private:
    // `S` and `Distance` are tied: `std::get<S>` below would throw
    // `std::bad_variant_access` if `store_` held the other alternative, so every call site
    // picks the matching pair.
    template <typename S, typename Distance>
    void rerank_with(
        Distance&& maxsim,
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
        maxsim.fix_argument(query);
        const S& s = std::get<S>(store_);
        for (size_t doc : candidates) {
            if (doc == Unspecify<size_t>()) {
                continue;
            }
            if (doc >= s.size()) {
                throw StatusException{
                    ErrorCode::INVALID_ARGUMENT,
                    fmt::format(
                        "candidate {} is out of range for {} documents", doc, s.size()
                    )};
            }
            auto document = s.get_datum(doc);
            if (document.cardinality() == 0) {
                continue;
            }
            scored.push_back({doc, maxsim.compute(query, document)});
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

    void rerank_one(
        const svs::data::ConstVectorSet<float>& query,
        std::span<const size_t> candidates,
        size_t k,
        float* out_scores,
        size_t* out_labels
    ) const {
        if (query.cardinality() == 0) {
            std::fill(out_scores, out_scores + k, -std::numeric_limits<float>::infinity());
            std::fill(out_labels, out_labels + k, Unspecify<size_t>());
            return;
        }
        if (std::holds_alternative<Int8Store>(store_)) {
            rerank_with<Int8Store>(
                svs::distance::MaxSimInt8{}, query, candidates, k, out_scores, out_labels
            );
        } else {
            rerank_with<Bf16Store>(
                svs::distance::MaxSim<svs::BFloat16>{},
                query,
                candidates,
                k,
                out_scores,
                out_labels
            );
        }
    }

    size_t dim_;
    Store store_;
};

} // namespace

MaxSimReranker::~MaxSimReranker() = default;

Status MaxSimReranker::build(
    MaxSimReranker** reranker,
    size_t dim,
    size_t n_docs,
    const float* tokens,
    const size_t* offsets,
    TokenPrecision precision
) noexcept {
    *reranker = nullptr;
    return runtime_error_wrapper([&] {
        auto impl = std::make_unique<MaxSimRerankerImpl>(
            dim, make_store(dim, n_docs, tokens, offsets, precision)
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
