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

#pragma once

#include "svs/runtime/gem_index.h"

#include "gem_stream_magic.h"
#include "gem_token_precision.h"
#include "svs_runtime_utils.h"

#include <svs/core/data/simple.h>
#include <svs/core/data/vector_set.h>
#include <svs/core/data/vector_set_view.h>
#include <svs/lib/saveload.h>

#include <fmt/format.h>

#include <algorithm>
#include <cstdint>
#include <istream>
#include <memory>
#include <optional>
#include <ostream>
#include <span>
#include <vector>

namespace svs {
namespace runtime {

// fp32 writes v1 `{magic v1, dim}` so binaries older than the precision byte still read
// it; only bf16 and int8 write v2, which those binaries would misread.
namespace gem_flat_index_detail {

struct ConfigHeader {
    uint64_t magic = detail::kGemFlatIndexStreamMagicV2;
    uint64_t dim = 0;
    uint8_t precision = static_cast<uint8_t>(GemFlatPrecisionTag::FP32);
};

inline ConfigHeader read_header(std::istream& in) {
    // Consumes the stream-wide magic shared by every stream-serialized runtime type; the
    // per-type magic below is what actually tells GemFlatIndex's layout apart from
    // GemIndex's, and v1 from v2.
    svs::lib::detail::Deserializer::build(in);

    uint64_t magic = 0;
    in.read(reinterpret_cast<char*>(&magic), sizeof(magic));
    if (!in) {
        throw StatusException{
            ErrorCode::RUNTIME_ERROR, "GemFlatIndex::load: stream too short for a header"};
    }

    ConfigHeader header{};
    if (magic == detail::kGemFlatIndexStreamMagicV1) {
        header.magic = magic;
        in.read(reinterpret_cast<char*>(&header.dim), sizeof(header.dim));
        header.precision = static_cast<uint8_t>(GemFlatPrecisionTag::FP32);
    } else if (magic == detail::kGemFlatIndexStreamMagicV2) {
        header.magic = magic;
        in.read(reinterpret_cast<char*>(&header.dim), sizeof(header.dim));
        in.read(reinterpret_cast<char*>(&header.precision), sizeof(header.precision));
    } else if (magic == detail::kGemIndexStreamMagic) {
        // Named specifically because it is the one real stream type this can collide
        // with; anything else is reported by its raw magic value below.
        throw StatusException{
            ErrorCode::INVALID_ARGUMENT,
            "GemFlatIndex::load: stream is a GemIndex stream, not a GemFlatIndex stream"};
    } else {
        throw StatusException{
            ErrorCode::INVALID_ARGUMENT,
            fmt::format(
                "GemFlatIndex::load: stream is not a GemFlatIndex stream (header magic "
                "0x{:016x})",
                magic
            )};
    }
    if (!in) {
        throw StatusException{
            ErrorCode::RUNTIME_ERROR, "GemFlatIndex::load: stream too short for a header"};
    }
    return header;
}

} // namespace gem_flat_index_detail

// GemFlatIndex's implementation: an owned copy of every document's tokens at `Precision`
// (Fp32TokenPrecision, Bf16TokenPrecision or Int8TokenPrecision; see
// gem_token_precision.h), scored by brute-force `Precision::Distance`. Kept separate from
// GemIndexImpl (rather than folded into that file) because the two share no state:
// GemFlatIndex has no graph, no codebook and no router, so merging them would mix two
// unrelated lifecycles behind one file's private section.
template <typename Precision> class GemFlatIndexImpl {
  public:
    using Store = typename Precision::TokenStore;

    GemFlatIndexImpl(size_t dim, size_t n_docs, const float* tokens, const size_t* offsets)
        : dim_{dim}
        , store_{build_store(dim, n_docs, tokens, offsets)} {}

    size_t size() const { return store_->size(); }
    size_t dimensions() const { return dim_; }

    size_t get_memory_usage() const {
        // offsets has one entry per document plus a trailing end: store_->offsets() isn't
        // available uniformly (ScaledInt8VectorSetData nests it under tokens()), but every
        // precision's CSR layout has the same count.
        return Precision::token_bytes(*store_) + (store_->size() + 1) * sizeof(uint64_t);
    }

    void search(
        size_t n_queries,
        const float* query_tokens,
        const size_t* query_offsets,
        size_t k,
        float* distances,
        size_t* labels,
        IDFilter* filter
    ) const {
        if (k == 0) {
            throw StatusException{ErrorCode::INVALID_ARGUMENT, "k must be greater than 0"};
        }
        if (n_queries == 0) {
            return;
        }

        std::vector<uint64_t> offsets64(query_offsets, query_offsets + n_queries + 1);
        size_t total_tokens = static_cast<size_t>(offsets64.back());
        auto query_view = svs::data::ConstVectorSetView<float>(
            std::span<const float>(query_tokens, total_tokens * dim_),
            std::span<const uint64_t>(offsets64),
            dim_
        );

        for (size_t q = 0; q < n_queries; ++q) {
            auto query = query_view.get_datum(q);
            run_one_query(query, k, filter, distances + q * k, labels + q * k);
        }
    }

    void save(std::ostream& out) const {
        svs::lib::begin_serialization(out);

        gem_flat_index_detail::ConfigHeader header{};
        header.dim = dim_;
        header.precision = static_cast<uint8_t>(Precision::tag);
        constexpr bool write_v1 = Precision::tag == GemFlatPrecisionTag::FP32;
        if constexpr (write_v1) {
            header.magic = detail::kGemFlatIndexStreamMagicV1;
        }
        out.write(reinterpret_cast<const char*>(&header.magic), sizeof(header.magic));
        out.write(reinterpret_cast<const char*>(&header.dim), sizeof(header.dim));
        if constexpr (!write_v1) {
            out.write(
                reinterpret_cast<const char*>(&header.precision), sizeof(header.precision)
            );
        }

        Precision::save(*store_, out);

        if (!out) {
            throw StatusException{
                ErrorCode::RUNTIME_ERROR, "GemFlatIndex::save: short write"};
        }
    }

    // Loads everything after the header that `gem_flat_index_detail::read_header` already
    // consumed. A caller picks `Precision` from `header.precision` before calling this
    // (see `GemFlatIndex::load` in gem_index.cpp).
    static std::unique_ptr<GemFlatIndexImpl>
    continue_load(const gem_flat_index_detail::ConfigHeader& header, std::istream& in) {
        auto result = std::make_unique<GemFlatIndexImpl>(PrivateLoadTag{});
        result->dim_ = header.dim;
        result->store_.emplace(Precision::load(in));
        return result;
    }

  private:
    static void validate_build_inputs(size_t dim, size_t n_docs) {
        if (dim == 0) {
            throw StatusException{ErrorCode::INVALID_ARGUMENT, "dim must be non-zero"};
        }
        if (n_docs == 0) {
            throw StatusException{ErrorCode::INVALID_ARGUMENT, "n_docs must be non-zero"};
        }
    }

    static Store
    build_store(size_t dim, size_t n_docs, const float* tokens, const size_t* offsets) {
        validate_build_inputs(dim, n_docs);
        std::vector<uint64_t> offsets64(offsets, offsets + n_docs + 1);
        // GemFlatIndex::build takes no pool, so this matches GemIndex's num_threads == 0.
        // Fp32TokenPrecision::quantize ignores the pool; starting DefaultThreadPool's
        // threads for it is pure overhead, so only non-fp32 precisions get a real pool.
        if constexpr (Precision::needs_pool) {
            auto pool = svs::threads::ThreadPoolHandle(
                svs::threads::DefaultThreadPool(static_cast<size_t>(omp_get_max_threads()))
            );
            return Precision::quantize(tokens, offsets64, dim, pool);
        } else {
            auto pool =
                svs::threads::ThreadPoolHandle(svs::threads::SequentialThreadPool{});
            return Precision::quantize(tokens, offsets64, dim, pool);
        }
    }

    // Exact brute-force MaxSim over every (non-filtered) document, matching
    // GemIndex::search's padding contract (label = size_t(-1), distance = +inf).
    void run_one_query(
        const svs::data::ConstVectorSet<float>& query,
        size_t k,
        IDFilter* filter,
        float* out_distances,
        size_t* out_labels
    ) const {
        typename Precision::Distance maxsim{};
        maxsim.fix_argument(query);

        struct Candidate {
            size_t id;
            float distance;
        };
        std::vector<Candidate> picked;
        picked.reserve(store_->size());
        for (size_t doc = 0; doc < store_->size(); ++doc) {
            if (filter != nullptr && !filter->is_member(doc)) {
                continue;
            }
            float score = -maxsim.compute(query, store_->get_datum(doc));
            picked.push_back({doc, score});
        }

        size_t count = std::min(picked.size(), k);
        std::partial_sort(
            picked.begin(),
            picked.begin() + static_cast<std::ptrdiff_t>(count),
            picked.end(),
            [](const Candidate& a, const Candidate& b) { return a.distance < b.distance; }
        );
        for (size_t i = 0; i < count; ++i) {
            out_distances[i] = picked[i].distance;
            out_labels[i] = picked[i].id;
        }
        for (size_t i = count; i < k; ++i) {
            out_distances[i] = Unspecify<float>();
            out_labels[i] = Unspecify<size_t>();
        }
    }

    // Tag-dispatched constructor `continue_load()` uses to build an otherwise-empty
    // instance before filling in every member from the stream.
    struct PrivateLoadTag {};

  public:
    // Public so make_unique can call it; PrivateLoadTag stays private, so only this
    // class can name the tag and thus construct an empty instance.
    explicit GemFlatIndexImpl(PrivateLoadTag)
        : dim_{0} {}

  private:
    size_t dim_ = 0;
    std::optional<Store> store_;
};

} // namespace runtime
} // namespace svs
