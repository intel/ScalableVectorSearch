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

// svs
#include "svs/concepts/data.h"
#include "svs/concepts/vector_set.h"
#include "svs/core/data/vector_set.h"
#include "svs/core/data/vector_set_view.h"
#include "svs/lib/exception.h"
#include "svs/lib/file.h"
#include "svs/lib/memory.h"
#include "svs/lib/narrow.h"
#include "svs/lib/saveload.h"

// stl
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

namespace svs {
namespace quantization {

/// Floor on a token's per-row scale (matches `maxsim-rerank`
/// `scripts/04_rerank_precision.py:85-111`): without it an all-zero token divides by
/// zero; every non-zero token's scale is unaffected since `max|x| / 127` already exceeds
/// it for any representable float.
inline constexpr float scaled_int8_min_scale = 1e-12F;

///
/// @brief Quantize one token from fp32 to symmetric int8 with a single scale:
/// `scale = max|x| / 127`, `q = round(x / scale)` clipped to `[-127, 127]`.
///
/// @param src The fp32 source token.
/// @param dst Receives the quantized values; must have the same length as `src`.
/// @returns The scale used, so a caller can store it alongside `dst`.
///
inline float quantize_token_int8(std::span<const float> src, std::span<int8_t> dst) {
    assert(src.size() == dst.size());
    float max_abs = 0.0F;
    for (float v : src) {
        max_abs = std::max(max_abs, std::abs(v));
    }
    float scale = std::max(max_abs / 127.0F, scaled_int8_min_scale);
    float inv_scale = 1.0F / scale;
    for (size_t i = 0, n = src.size(); i < n; ++i) {
        float q = std::round(src[i] * inv_scale);
        dst[i] = static_cast<int8_t>(std::clamp(q, -127.0F, 127.0F));
    }
    return scale;
}

} // namespace quantization

namespace data {

///
/// @brief Non-owning view of one int8-quantized, per-token-scaled vector set: the same
/// layout as `ConstVectorSet<int8_t, Extent>` plus one fp32 scale per token.
///
template <size_t Extent = Dynamic> class ConstScaledInt8VectorSet {
  public:
    using element_type = int8_t;

    ConstScaledInt8VectorSet(
        ConstVectorSet<int8_t, Extent> tokens, std::span<const float> scales
    )
        : tokens_{tokens}
        , scales_{scales} {
        assert(scales.size() == tokens.cardinality());
    }

    const int8_t* data() const { return tokens_.data(); }
    size_t cardinality() const { return tokens_.cardinality(); }
    size_t dimensions() const { return tokens_.dimensions(); }
    std::span<const int8_t, Extent> token(size_t i) const { return tokens_.token(i); }
    /// The scale that quantized token `i`; dequantize with `value * scale(i)`.
    float scale(size_t i) const {
        assert(i < scales_.size());
        return scales_[i];
    }
    /// One scale per token, indexed like `token`.
    std::span<const float> scales() const { return scales_; }

  private:
    ConstVectorSet<int8_t, Extent> tokens_;
    std::span<const float> scales_;
};

static_assert(VectorSet<ConstScaledInt8VectorSet<>>);
static_assert(ContiguousVectorSet<ConstScaledInt8VectorSet<>>);

///
/// @brief Owning dataset of int8-quantized, per-token-scaled vector sets: documents made
/// of token vectors, quantized from fp32 with one scale per token (see
/// `quantization::quantize_token_int8`).
///
/// Storage is a `VectorSetData<int8_t, Extent, Alloc>` token matrix plus a flat
/// `std::vector<float>` of one scale per token, indexed the same as the token matrix's
/// rows (CSR offsets count tokens, not documents, so a document's scales are the slice
/// `scales()[tokens().offsets()[i] .. tokens().offsets()[i + 1])`).
///
template <size_t Extent = Dynamic, typename Alloc = lib::Allocator<int8_t>>
class ScaledInt8VectorSetData {
  public:
    using element_type = int8_t;
    using value_type = ConstScaledInt8VectorSet<Extent>;
    using const_value_type = ConstScaledInt8VectorSet<Extent>;
    using tokens_type = VectorSetData<int8_t, Extent, Alloc>;
    // VamanaIndex reads Data::extent in its class body (index/vamana/index.h); without
    // it this type cannot be used as an index's dataset.
    static constexpr size_t extent = Extent;

    static constexpr lib::Version save_version = lib::Version(0, 0, 0);
    static constexpr std::string_view serialization_schema = "scaled_int8_vector_set_data";

    ///
    /// @brief Take ownership of an already-built int8 token matrix and its per-token
    /// scales.
    ///
    /// @param tokens The quantized token matrix, with CSR offsets as in `VectorSetData`.
    /// @param scales One fp32 scale per token row, `scales.size() ==
    /// tokens.total_tokens()`.
    ///
    ScaledInt8VectorSetData(tokens_type tokens, std::vector<float> scales)
        : tokens_{std::move(tokens)}
        , scales_{std::move(scales)} {
        if (scales_.size() != tokens_.total_tokens()) {
            throw ANNEXCEPTION(
                "ScaledInt8VectorSetData got {} scales for {} tokens",
                scales_.size(),
                tokens_.total_tokens()
            );
        }
    }

    ///
    /// @brief Quantize a fp32 `VectorSetData`, document by document and token by token,
    /// through `quantization::quantize_token_int8`. The query follows the same path
    /// (see `distance::MaxSimInt8` below): both query and document tokens are quantized
    /// from their fp32 source, never from an intermediate lower-precision copy.
    ///
    template <typename SrcAlloc>
    static ScaledInt8VectorSetData from_fp32(
        const VectorSetData<float, Extent, SrcAlloc>& src, const Alloc& allocator = {}
    ) {
        size_t dims = src.dimensions();
        size_t total = src.total_tokens();
        auto token_matrix = typename tokens_type::tokens_type(total, dims, allocator);
        auto scales = std::vector<float>(total);
        size_t running = 0;
        for (size_t i = 0, n = src.size(); i < n; ++i) {
            auto doc = src.get_datum(i);
            for (size_t j = 0, m = doc.cardinality(); j < m; ++j) {
                scales[running] = quantization::quantize_token_int8(
                    doc.token(j), token_matrix.get_datum(running)
                );
                ++running;
            }
        }
        auto offsets = std::vector<uint64_t>(src.offsets().begin(), src.offsets().end());
        return ScaledInt8VectorSetData(
            tokens_type(std::move(token_matrix), std::move(offsets)), std::move(scales)
        );
    }

    /// Return the number of documents (vector sets) in the dataset.
    size_t size() const { return tokens_.size(); }
    /// Return the dimensionality shared by every token vector.
    size_t dimensions() const { return tokens_.dimensions(); }
    /// Return the number of token vectors in document `i`.
    size_t cardinality(size_t i) const { return tokens_.cardinality(i); }
    /// Return the total number of token vectors across every document.
    size_t total_tokens() const { return tokens_.total_tokens(); }

    ///
    /// @brief Return a constant handle to document `i`'s int8 tokens and their scales.
    ///
    const_value_type get_datum(size_t i) const {
        size_t begin = lib::narrow<size_t>(tokens_.offsets()[i]);
        size_t count = cardinality(i);
        return ConstScaledInt8VectorSet<Extent>(
            tokens_.get_datum(i), std::span<const float>(scales_).subspan(begin, count)
        );
    }

    void prefetch(size_t i) const { tokens_.prefetch(i); }

    /// Return the int8 token matrix backing this dataset.
    const tokens_type& tokens() const { return tokens_; }
    /// Return the per-token scales, indexed the same as `tokens().offsets()`.
    std::span<const float> scales() const { return scales_; }

    ///// IO

    static bool check_load_compatibility(std::string_view schema, lib::Version version) {
        return schema == serialization_schema && version == save_version;
    }

    ///
    /// @brief Save this dataset: the int8 token matrix through its own `save` (nested
    /// under `"tokens"`, which also carries the CSR offsets), plus the per-token scales
    /// as a standalone binary file (raw `float`, no header).
    ///
    lib::SaveTable save(const lib::SaveContext& ctx) const {
        auto scales_path = ctx.generate_name("scaled_int8_scales", "bin");
        {
            auto io = lib::open_write(scales_path);
            io.write(
                reinterpret_cast<const char*>(scales_.data()),
                lib::narrow<std::streamsize>(scales_.size() * sizeof(float))
            );
        }
        return lib::SaveTable(
            serialization_schema,
            save_version,
            {{"tokens", lib::save(tokens_, ctx)},
             {"scales_file", lib::save(scales_path.filename())},
             {"num_scales", lib::save(scales_.size())}}
        );
    }

    ///
    /// @brief Reload a previously saved dataset.
    ///
    static ScaledInt8VectorSetData
    load(const lib::LoadTable& table, const Alloc& allocator = {}) {
        auto tokens = lib::load_at<tokens_type>(table, "tokens", allocator);
        size_t num_scales = lib::load_at<size_t>(table, "num_scales");
        auto scales_path = table.resolve_at("scales_file");

        size_t expected_bytes = num_scales * sizeof(float);
        size_t actual_bytes = std::filesystem::file_size(scales_path);
        if (actual_bytes != expected_bytes) {
            throw ANNEXCEPTION(
                "Scaled int8 scales file {} has {} bytes but {} scales ({} bytes) were "
                "expected",
                scales_path,
                actual_bytes,
                num_scales,
                expected_bytes
            );
        }

        auto scales = std::vector<float>(num_scales);
        {
            auto io = lib::open_read(scales_path);
            io.read(
                reinterpret_cast<char*>(scales.data()),
                lib::narrow<std::streamsize>(expected_bytes)
            );
        }
        return ScaledInt8VectorSetData(std::move(tokens), std::move(scales));
    }

    static ScaledInt8VectorSetData
    load(const std::filesystem::path& path, const Alloc& allocator = {}) {
        return lib::load_from_disk<ScaledInt8VectorSetData>(path, allocator);
    }

  private:
    tokens_type tokens_;
    std::vector<float> scales_;
};

static_assert(ImmutableVectorSetDataset<ScaledInt8VectorSetData<>>);

} // namespace data
} // namespace svs
