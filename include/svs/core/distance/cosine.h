/*
 * Copyright 2023 Intel Corporation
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
#include "svs/core/distance/cosine_kernels.h"
#include "svs/core/distance/distance_core.h"
#include "svs/core/distance/distance_serialization.h"
#include "svs/lib/avx_detection.h"
#include "svs/lib/saveload.h"
#include "svs/lib/static.h"

// stl
#include <cassert>
#include <cmath>
#include <functional>
#include <iostream>
#include <memory>
#include <type_traits>

namespace svs::distance {

// Generic Entry Point
// Call as one of either:
// ```
// (1) CosineSimilarity::compute(a, b, length)
// (2) CosineSimilarity::compute<length>(a, b)
// ```
// Where (2) is when length is known at compile time and (1) is when length is not.
class CosineSimilarity {
  public:
    template <typename Ea, typename Eb>
    static constexpr float compute(const Ea* a, const Eb* b, float a_norm, size_t N) {
        const auto* avx = svs::detail::detected_avx_runtime_flags();
        if (__builtin_expect(avx == nullptr, 0)) {
            return svs::detail::call_after_avx_detection(
                [](const Ea* a_, const Eb* b_, float a_norm_, size_t N_) {
                    return compute(a_, b_, a_norm_, N_);
                },
                a,
                b,
                a_norm,
                N
            );
        }
        if (__builtin_expect(avx->is_avx512f_supported(), 1)) {
            return CosineSimilarityImpl<Dynamic, Ea, Eb, AVX_AVAILABILITY::AVX512>::compute(
                a, b, a_norm, lib::MaybeStatic(N)
            );
        }
        if (__builtin_expect(avx->is_avx2_supported(), 1)) {
            // We do not support AVX2 on CS yet, but it will fallback to generic anyway
            return CosineSimilarityImpl<Dynamic, Ea, Eb, AVX_AVAILABILITY::AVX2>::compute(
                a, b, a_norm, lib::MaybeStatic(N)
            );
        }
        return CosineSimilarityImpl<Dynamic, Ea, Eb, AVX_AVAILABILITY::NONE>::compute(
            a, b, a_norm, lib::MaybeStatic(N)
        );
    }

    template <size_t N, typename Ea, typename Eb>
    static constexpr float compute(const Ea* a, const Eb* b, float a_norm) {
        const auto* avx = svs::detail::detected_avx_runtime_flags();
        if (__builtin_expect(avx == nullptr, 0)) {
            return svs::detail::call_after_avx_detection(
                [](const Ea* a_, const Eb* b_, float a_norm_) {
                    return compute<N, Ea, Eb>(a_, b_, a_norm_);
                },
                a,
                b,
                a_norm
            );
        }
        if (__builtin_expect(avx->is_avx512f_supported(), 1)) {
            if constexpr (is_dim_supported<N>()) {
                return CosineSimilarityImpl<N, Ea, Eb, AVX_AVAILABILITY::AVX512>::compute(
                    a, b, a_norm, lib::MaybeStatic<N>()
                );
            } else {
                return CosineSimilarityImpl<Dynamic, Ea, Eb, AVX_AVAILABILITY::AVX512>::
                    compute(a, b, a_norm, lib::MaybeStatic(N));
            }
        }
        if (__builtin_expect(avx->is_avx2_supported(), 1)) {
            if constexpr (is_dim_supported<N>()) {
                return CosineSimilarityImpl<N, Ea, Eb, AVX_AVAILABILITY::AVX2>::compute(
                    a, b, a_norm, lib::MaybeStatic<N>()
                );
            } else {
                return CosineSimilarityImpl<Dynamic, Ea, Eb, AVX_AVAILABILITY::AVX2>::
                    compute(a, b, a_norm, lib::MaybeStatic(N));
            }
        }
        return CosineSimilarityImpl<N, Ea, Eb, AVX_AVAILABILITY::NONE>::compute(
            a, b, a_norm, lib::MaybeStatic<N>()
        );
    }
};

///
/// @brief Functor for computing Cosine Similarity.
///
/// This is the primary functor for implementing the Cosine similarity between
/// two vectors in R^n. This functor uses the externally defined
/// \ref compute_distancecosine "compute" method and is thus capable of being extended
/// externally.
///
struct DistanceCosineSimilarity {
  public:
    /// Vectors are more similar if their similarity is greater.
    using compare = std::greater<>;

    /// Fix-argument is required.
    static constexpr bool must_fix_argument = true;

    ///
    /// This functor uses ``fix_argument`` to compute the norm of the left-hand argument.
    /// As such, it is stateful and not implicitly broadcastable.
    ///
    static const bool implicit_broadcast = false;

    /// @brief Compute and store the norm of ``x``
    template <typename T, size_t Extent> void fix_argument(const std::span<T, Extent>& x) {
        norm_ = norm(x);
    }

    ///// Members
    // Norm of the current query.
    float norm_;

    // IO
    static constexpr std::string_view name = "cosine_similarity";

    lib::SaveTable save() const { return DistanceSerialization::save(name); }

    static bool
    check_load_compatibility(std::string_view schema, svs::lib::Version version) {
        return DistanceSerialization::check_load_compatibility(schema, version);
    }

    DistanceCosineSimilarity static load(const lib::ContextFreeLoadTable& table) {
        // Throws if check fails.
        DistanceSerialization::check_load(table, name);
        return DistanceCosineSimilarity();
    }
};

inline constexpr bool operator==(DistanceCosineSimilarity, DistanceCosineSimilarity) {
    return true;
}

///
/// @ingroup distance_overload
/// @anchor compute_distancecosine
/// @brief Compute the Cosine similarity between two vectors in R^n.
///
/// @tparam Ea The element type for each component of the left-hand argument.
/// @tparam Eb The element type for each component of the right-hand argument.
/// @tparam Da The compile-time length of left-hand argument. May be ``svs::Dynamic`` if
///     this is to be discovered during runtime.
/// @tparam Db The compile-time length of right-hand argument. May be ``svs::Dynamic`` if
///     this is to be discovered during runtime.
///
/// @param distance The cosine similarity distance functor. Must have had ``fix_argument``
///     called previously with left-hand argument ``a``.
/// @param a The left-hand vector. Typically, this position is used for the query.
/// @param b The right-hand vector. Typically, this position is used for a dataset vector.
///
/// The base pointers for ``a`` and ``b`` need not be aligned. Mixed types for ``Ea`` and
/// ``Eb`` are supported.
///
/// *Performance Tips*
/// - Specifying the size parameters ``Da`` and ``Db`` can greatly improve performance.
/// - Compiling and executing on an Intel(R) AVX-512 system will improve performance.
///
template <Arithmetic Ea, Arithmetic Eb, size_t Da, size_t Db>
float compute(DistanceCosineSimilarity distance, std::span<Ea, Da> a, std::span<Eb, Db> b) {
    assert(a.size() == b.size());
    constexpr size_t extent = lib::extract_extent(Da, Db);
    if constexpr (extent == Dynamic) {
        return CosineSimilarity::compute(a.data(), b.data(), distance.norm_, a.size());
    } else {
        return CosineSimilarity::compute<extent>(a.data(), b.data(), distance.norm_);
    }
}

} // namespace svs::distance
