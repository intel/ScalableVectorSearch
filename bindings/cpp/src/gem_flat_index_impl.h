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
#include "svs_runtime_utils.h"

#include <svs/core/data/simple.h>
#include <svs/core/data/vector_set.h>
#include <svs/core/data/vector_set_view.h>
#include <svs/core/distance/maxsim.h>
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

// GemFlatIndex's implementation: an owned copy of every document's tokens, scored by
// brute-force svs::distance::MaxSim<float>. Kept separate from GemIndexImpl (rather than
// folded into that file) because the two share no state: GemFlatIndex has no graph, no
// codebook and no router, so merging them would mix two unrelated lifecycles behind one
// file's private section.
class GemFlatIndexImpl {
  public:
    using Store = svs::data::VectorSetData<float>;

    GemFlatIndexImpl(size_t dim, size_t n_docs, const float* tokens, const size_t* offsets)
        : dim_{dim}
        , store_{build_store(dim, n_docs, tokens, offsets)} {}

    size_t size() const { return store_->size(); }
    size_t dimensions() const { return dim_; }

    size_t get_memory_usage() const {
        return store_->tokens().size() * store_->dimensions() * sizeof(float) +
               store_->offsets().size() * sizeof(uint64_t);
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

        ConfigHeader header{};
        header.dim = dim_;
        out.write(reinterpret_cast<const char*>(&header), sizeof(header));

        svs::lib::save_to_stream(store_->tokens(), out);
        save_offsets(store_->offsets(), out);

        if (!out) {
            throw StatusException{
                ErrorCode::RUNTIME_ERROR, "GemFlatIndex::save: short write"};
        }
    }

    static std::unique_ptr<GemFlatIndexImpl> load(std::istream& in) {
        // Consumes the stream-wide magic shared by every stream-serialized runtime type;
        // the per-type `ConfigHeader::magic` below is what actually tells GemFlatIndex's
        // layout apart from GemIndex's.
        svs::lib::detail::Deserializer::build(in);

        ConfigHeader header{};
        in.read(reinterpret_cast<char*>(&header), sizeof(header));
        if (!in) {
            throw StatusException{
                ErrorCode::RUNTIME_ERROR,
                "GemFlatIndex::load: stream too short for a header"};
        }
        if (header.magic != kMagic) {
            // Names the GemIndex case specifically because it is the one real stream type
            // this can collide with; anything else is reported by its raw magic value.
            if (header.magic == detail::kGemIndexStreamMagic) {
                throw StatusException{
                    ErrorCode::INVALID_ARGUMENT,
                    "GemFlatIndex::load: stream is a GemIndex stream, not a GemFlatIndex "
                    "stream"};
            }
            throw StatusException{
                ErrorCode::INVALID_ARGUMENT,
                fmt::format(
                    "GemFlatIndex::load: stream is not a GemFlatIndex stream (header "
                    "magic 0x{:016x})",
                    header.magic
                )};
        }

        auto token_matrix = svs::lib::load_from_stream<svs::data::SimpleData<float>>(in);
        auto offsets = load_offsets(in);

        auto result = std::make_unique<GemFlatIndexImpl>(PrivateLoadTag{});
        result->dim_ = header.dim;
        result->store_.emplace(std::move(token_matrix), std::move(offsets));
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
        size_t total_tokens = static_cast<size_t>(offsets64.back());
        auto token_view = svs::data::ConstVectorSetView<float>(
            std::span<const float>(tokens, total_tokens * dim),
            std::span<const uint64_t>(offsets64),
            dim
        );
        return Store::copy_from(token_view);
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
        svs::distance::MaxSim<float> maxsim{};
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

    // Tag-dispatched constructor `load()` uses to build an otherwise-empty instance
    // before filling in every member from the stream.
    struct PrivateLoadTag {};

  public:
    // Public so make_unique can call it; PrivateLoadTag stays private, so only this
    // class can name the tag and thus construct an empty instance.
    explicit GemFlatIndexImpl(PrivateLoadTag)
        : dim_{0} {}

  private:
    // On-disk layout: a fixed POD header (not the TOML SaveTable the rest of the library
    // uses), matching GemIndex's own header convention. `magic` is this type's own tag,
    // not the library-wide stream magic `begin_serialization` already wrote: without it,
    // loading a GemIndex stream here would silently misread its ConfigHeader as this
    // one's instead of failing.
    struct ConfigHeader {
        uint64_t magic = kMagic;
        uint64_t dim = 0;
    };

    static constexpr uint64_t kMagic = detail::kGemFlatIndexStreamMagic;

    size_t dim_ = 0;
    std::optional<Store> store_;
};

} // namespace runtime
} // namespace svs
