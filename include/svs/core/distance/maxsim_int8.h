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
#include "svs/concepts/vector_set.h"
#include "svs/core/data/int8_scaled_vector_set.h"
#include "svs/lib/exception.h"

// stl
#include <cassert>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string_view>
#include <type_traits>
#include <vector>

namespace svs::distance {

///
/// @brief Models a document a `MaxSimInt8Reference` can score: an int8
/// `ContiguousVectorSet` with one fp32 dequantization scale per token (as produced by
/// `data::ScaledInt8VectorSetData`).
///
template <typename D>
concept ScaledInt8VectorSet =
    data::ContiguousVectorSet<D> && std::same_as<typename D::element_type, int8_t> &&
    requires(const D& d, size_t i) {
        { d.scale(i) } -> std::convertible_to<float>;
    };

///
/// @brief Exact int32 dot product of two int8 rows of dimension `d`.
///
/// `128 * 127^2 < 2^24`: a 128-dimensional ColBERT token's dot product never overflows
/// int32 and round-trips exactly through fp32, so the scale multiply below introduces no
/// rounding beyond what the final float holds (`maxsim-rerank`
/// `scripts/04_rerank_precision.py:85-111`).
///
inline int32_t dot_int8(const int8_t* a, const int8_t* b, size_t d) {
    int32_t acc = 0;
    for (size_t i = 0; i < d; ++i) {
        acc += static_cast<int32_t>(a[i]) * static_cast<int32_t>(b[i]);
    }
    return acc;
}

///
/// @brief Pure scalar (no SIMD, no `InnerProductMatrix`) MaxSim over int8-quantized,
/// per-token-scaled tokens: sum over query tokens of the max dequantized inner product
/// to any document token. Asymmetric; larger is better.
///
/// This is the correctness reference a vectorized int8 MaxSim kernel (AMX/VNNI) is
/// checked bit-exact against, not a fast path itself: every dot product is `dot_int8`
/// run one pair at a time.
///
/// The query is quantized from its fp32 source the same way a document already was (see
/// `data::quantization::quantize_token_int8`), never from an intermediate lower-precision
/// copy, matching the offline precision study this type backs.
///
class MaxSimInt8Reference {
  public:
    using compare = std::greater<>;

    static constexpr bool implicit_broadcast = false;
    static constexpr bool must_fix_argument = true;
    static constexpr std::string_view name = "maxsim_int8_reference";

    ///
    /// @brief Quantize `query`'s tokens (float32, contiguous) into this object's int8
    /// buffer, reusing storage across calls.
    ///
    template <svs::data::ContiguousVectorSet S>
        requires std::same_as<typename S::element_type, float>
    void fix_argument(const S& query) {
        assert(query.cardinality() > 0);
        size_t nq = query.cardinality();
        size_t d = query.dimensions();
        dim_ = d;
        data_.resize(nq * d);
        scales_.resize(nq);
        for (size_t i = 0; i < nq; ++i) {
            scales_[i] = svs::quantization::quantize_token_int8(
                query.token(i), std::span<int8_t>(data_.data() + i * d, d)
            );
        }
    }

    ///
    /// @brief Score `document` against the query packed by `fix_argument`.
    ///
    template <typename Query, ScaledInt8VectorSet D>
    float compute(const Query& /*query*/, const D& document) {
        if (document.dimensions() != dim_) {
            throw ANNEXCEPTION(
                "MaxSimInt8Reference::compute: document dimension {} does not match the "
                "fixed query's dimension {}",
                document.dimensions(),
                dim_
            );
        }
        size_t n_doc = document.cardinality();
        if (n_doc == 0) {
            return -std::numeric_limits<float>::infinity();
        }
        size_t nq = scales_.size();
        double total = 0.0;
        for (size_t i = 0; i < nq; ++i) {
            const int8_t* q_row = data_.data() + i * dim_;
            float q_scale = scales_[i];
            float best = -std::numeric_limits<float>::infinity();
            for (size_t j = 0; j < n_doc; ++j) {
                auto d_row = document.token(j);
                int32_t raw = dot_int8(q_row, d_row.data(), dim_);
                float score = static_cast<float>(raw) * q_scale * document.scale(j);
                best = std::max(best, score);
            }
            total += static_cast<double>(best);
        }
        return static_cast<float>(total);
    }

  private:
    std::vector<int8_t> data_;
    std::vector<float> scales_;
    size_t dim_ = 0;
};

inline constexpr bool operator==(const MaxSimInt8Reference&, const MaxSimInt8Reference&) {
    return true;
}

} // namespace svs::distance
