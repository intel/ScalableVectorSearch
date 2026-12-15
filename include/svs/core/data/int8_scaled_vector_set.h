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
#include "svs/lib/float16.h"
#include "svs/lib/memory.h"
#include "svs/lib/narrow.h"
#include "svs/lib/saveload.h"
#include "svs/lib/threads.h"

// stl
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace svs {
namespace quantization {

/// Floor on a token's scale so an all-zero token does not divide by zero; it also replaces
/// the scale of any token with max|x| below 127 x 1e-12 (about 1.27e-10).
inline constexpr float scaled_int8_min_scale = 1e-12F;

///
/// @brief `quantize_token_int8` without the finiteness check, for callers that check the
/// returned scale themselves (such as a parallel loop, whose workers must not throw).
///
/// @returns The scale used, or a non-finite value (and `dst` untouched) if `src` holds a
/// NaN or an infinity.
///
inline float
quantize_token_int8_unchecked(std::span<const float> src, std::span<int8_t> dst) {
    assert(src.size() == dst.size());
    float max_abs = 0.0F;
    for (float v : src) {
        float a = std::abs(v);
        // NaN must propagate: std::max would drop it and leave the cast below undefined.
        max_abs = (a > max_abs || std::isnan(a)) ? a : max_abs;
    }
    if (!std::isfinite(max_abs)) {
        return max_abs;
    }
    float scale = std::max(max_abs / 127.0F, scaled_int8_min_scale);
    float inv_scale = 1.0F / scale;
    for (size_t i = 0, n = src.size(); i < n; ++i) {
        float q = std::round(src[i] * inv_scale);
        dst[i] = static_cast<int8_t>(std::clamp(q, -127.0F, 127.0F));
    }
    return scale;
}

///
/// @brief Quantize one token from fp32 to symmetric int8 with a single scale:
/// `scale = max|x| / 127`, `q = round(x / scale)` clipped to `[-127, 127]`.
///
/// @param src The fp32 source token; every component must be finite.
/// @param dst Receives the quantized values; must have the same length as `src`.
/// @returns The scale used, so a caller can store it alongside `dst`.
///
/// @throws ANNException if `src` holds a NaN or an infinity.
///
inline float quantize_token_int8(std::span<const float> src, std::span<int8_t> dst) {
    float scale = quantize_token_int8_unchecked(src, dst);
    if (!std::isfinite(scale)) {
        throw ANNEXCEPTION(
            "quantize_token_int8: token has a non-finite component (max |x| = {})", scale
        );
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
    /// @brief Quantize borrowed fp32 vector sets token by token through
    /// `quantization::quantize_token_int8`, in parallel over documents on `pool`. The
    /// query follows the same path (see `distance::MaxSimInt8`): both query and document
    /// tokens are quantized from their fp32 source, never from a lower-precision copy.
    ///
    /// No intermediate fp32 copy is made. The result does not depend on the pool's size,
    /// since every token is quantized on its own.
    ///
    /// @throws ANNException naming the first token (by global index) with a NaN or an
    ///     infinity.
    ///
    template <threads::ThreadPool Pool>
    static ScaledInt8VectorSetData from_fp32(
        ConstVectorSetView<float, Extent> src, Pool& pool, const Alloc& allocator = {}
    ) {
        return quantize_from(src, pool, allocator, "from_fp32");
    }

    ///
    /// @brief As the fp32 view overload, from borrowed fp16 vector sets. Each token is
    /// widened to fp32 in a per-thread row buffer, then quantized exactly as `from_fp32`
    /// quantizes it, so an fp16 input and its fp32 widening give identical bytes.
    ///
    /// @throws ANNException naming the first token (by global index) with a NaN or an
    ///     infinity.
    ///
    template <threads::ThreadPool Pool>
    static ScaledInt8VectorSetData from_fp16(
        ConstVectorSetView<Float16, Extent> src, Pool& pool, const Alloc& allocator = {}
    ) {
        return quantize_from(src, pool, allocator, "from_fp16");
    }

    ///
    /// @brief Quantize an owned fp32 `VectorSetData` on the calling thread; see the view
    /// overload.
    ///
    template <typename SrcAlloc>
    static ScaledInt8VectorSetData from_fp32(
        const VectorSetData<float, Extent, SrcAlloc>& src, const Alloc& allocator = {}
    ) {
        auto pool = threads::SequentialThreadPool();
        return from_fp32(src.view(), pool, allocator);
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

        // Check against the already-loaded token count, and before computing
        // `expected_bytes`, so a corrupt `num_scales` can't overflow that multiply or
        // drive an oversized allocation below.
        if (num_scales != tokens.total_tokens()) {
            throw ANNEXCEPTION(
                "Scaled int8 dataset has {} scales but {} tokens",
                num_scales,
                tokens.total_tokens()
            );
        }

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
    template <typename T, threads::ThreadPool Pool>
    static ScaledInt8VectorSetData quantize_from(
        ConstVectorSetView<T, Extent> src,
        Pool& pool,
        const Alloc& allocator,
        std::string_view caller
    ) {
        size_t dims = src.dimensions();
        size_t total = src.total_tokens();
        size_t n_docs = src.size();
        auto token_matrix = typename tokens_type::tokens_type(total, dims, allocator);
        auto scales = std::vector<float>(total);
        auto offsets = std::vector<uint64_t>(n_docs + 1);
        offsets[0] = 0;
        for (size_t i = 0; i < n_docs; ++i) {
            offsets[i + 1] = offsets[i] + src.cardinality(i);
        }
        threads::parallel_for(
            pool,
            threads::StaticPartition{n_docs},
            [&](const auto& docs, uint64_t /*tid*/) {
                [[maybe_unused]] std::vector<float> row;
                if constexpr (!std::is_same_v<T, float>) {
                    row.resize(dims);
                }
                for (size_t i : docs) {
                    auto doc = src.get_datum(i);
                    size_t first = lib::narrow<size_t>(offsets[i]);
                    for (size_t j = 0, m = doc.cardinality(); j < m; ++j) {
                        auto dst = token_matrix.get_datum(first + j);
                        if constexpr (std::is_same_v<T, float>) {
                            scales[first + j] = quantization::quantize_token_int8_unchecked(
                                doc.token(j), dst
                            );
                        } else {
                            auto token = doc.token(j);
                            for (size_t d = 0; d < dims; ++d) {
                                row[d] = static_cast<float>(token[d]);
                            }
                            scales[first + j] = quantization::quantize_token_int8_unchecked(
                                std::span<const float>(row), dst
                            );
                        }
                    }
                }
            }
        );
        for (size_t t = 0; t < total; ++t) {
            if (!std::isfinite(scales[t])) {
                throw ANNEXCEPTION(
                    "ScaledInt8VectorSetData::{}: token {} has a non-finite component "
                    "(max |x| = {})",
                    caller,
                    t,
                    scales[t]
                );
            }
        }
        return ScaledInt8VectorSetData(
            tokens_type(std::move(token_matrix), std::move(offsets)), std::move(scales)
        );
    }

    tokens_type tokens_;
    std::vector<float> scales_;
};

static_assert(ImmutableVectorSetDataset<ScaledInt8VectorSetData<>>);

} // namespace data
} // namespace svs
