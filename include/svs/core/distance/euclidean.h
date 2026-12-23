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
#include "svs/core/distance/distance_core.h"
#include "svs/core/distance/distance_serialization.h"
#include "svs/core/distance/euclidean_kernels.h"
#include "svs/lib/avx_detection.h"
#include "svs/lib/saveload.h"
#include "svs/lib/static.h"

// stl
#include <cassert>
#include <functional>
#include <iostream>
#include <memory>
#include <span>
#include <type_traits>

namespace svs::distance {

// Generic Entry Point
// Call as one of either:
// ```
// (1) L2::compute(a, b, length)
// (2) L2::compute<length>(a, b)
// ```
// Where (2) is when length is known at compile time and (1) is when length is not.
class L2 {
  public:
    template <typename Ea, typename Eb>
    static constexpr float compute(const Ea* a, const Eb* b, size_t N) {
        const auto* avx = svs::detail::detected_avx_runtime_flags();
        if (__builtin_expect(avx == nullptr, 0)) {
            return svs::detail::call_after_avx_detection(
                [](const Ea* a_, const Eb* b_, size_t N_) { return compute(a_, b_, N_); },
                a,
                b,
                N
            );
        }
        if (__builtin_expect(avx->is_avx512f_supported(), 1)) {
            return L2Impl<Dynamic, Ea, Eb, AVX_AVAILABILITY::AVX512>::compute(
                a, b, lib::MaybeStatic(N)
            );
        }
        if (__builtin_expect(avx->is_avx2_supported(), 1)) {
            return L2Impl<Dynamic, Ea, Eb, AVX_AVAILABILITY::AVX2>::compute(
                a, b, lib::MaybeStatic(N)
            );
        }
        return L2Impl<Dynamic, Ea, Eb, AVX_AVAILABILITY::NONE>::compute(
            a, b, lib::MaybeStatic(N)
        );
    }

    template <size_t N, typename Ea, typename Eb>
    static constexpr float compute(const Ea* a, const Eb* b) {
        const auto* avx = svs::detail::detected_avx_runtime_flags();
        if (__builtin_expect(avx == nullptr, 0)) {
            return svs::detail::call_after_avx_detection(
                [](const Ea* a_, const Eb* b_) { return compute<N, Ea, Eb>(a_, b_); }, a, b
            );
        }
        if (__builtin_expect(avx->is_avx512f_supported(), 1)) {
            if constexpr (is_dim_supported<N>()) {
                return L2Impl<N, Ea, Eb, AVX_AVAILABILITY::AVX512>::compute(
                    a, b, lib::MaybeStatic<N>()
                );
            } else {
                return L2Impl<Dynamic, Ea, Eb, AVX_AVAILABILITY::AVX512>::compute(
                    a, b, lib::MaybeStatic(N)
                );
            }
        }
        if (__builtin_expect(avx->is_avx2_supported(), 1)) {
            if constexpr (is_dim_supported<N>()) {
                return L2Impl<N, Ea, Eb, AVX_AVAILABILITY::AVX2>::compute(
                    a, b, lib::MaybeStatic<N>()
                );
            } else {
                return L2Impl<Dynamic, Ea, Eb, AVX_AVAILABILITY::AVX2>::compute(
                    a, b, lib::MaybeStatic(N)
                );
            }
        }
        return L2Impl<N, Ea, Eb, AVX_AVAILABILITY::NONE>::compute(
            a, b, lib::MaybeStatic<N>()
        );
    }
};

///
/// @brief Functor for computing the square Euclidean distance.
///
/// This is the primary functor for implementing the square Euclidean distance between
/// two vectors in R^n. This functor uses the externally defined
/// \ref compute_distancel2 "compute" method and is thus capable of being extended
/// externally.
///
struct DistanceL2 {
    /// Vectors are more similar if their distance is smaller.
    using compare = std::less<>;

    ///
    /// This functor does not use any local scratch space to assist in computation and
    /// thus may be shared across threads and queries safely.
    ///
    static constexpr bool implicit_broadcast = true;

    // IO
    static constexpr std::string_view name = "squared_l2";
    static bool
    check_load_compatibility(std::string_view schema, svs::lib::Version version) {
        return DistanceSerialization::check_load_compatibility(schema, version);
    }

    lib::SaveTable save() const { return DistanceSerialization::save(name); }
    DistanceL2 static load(const lib::ContextFreeLoadTable& table) {
        // Throws if check fails.
        DistanceSerialization::check_load(table, name);
        return DistanceL2{};
    }
};

inline constexpr bool operator==(DistanceL2, DistanceL2) { return true; }

///
/// @ingroup distance_overload
/// @anchor compute_distancel2
/// @brief Compute the squared Euclidean distance between two vectors in R^n.
///
/// @tparam Ea The element type for each component of the left-hand argument.
/// @tparam Eb The element type for each component of the right-hand argument.
/// @tparam Da The compile-time length of left-hand argument. May be ``svs::Dynamic`` if
///     this is to be discovered during runtime.
/// @tparam Db The compile-time length of right-hand argument. May be ``svs::Dynamic`` if
///     this is to be discovered during runtime.
///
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
float compute(DistanceL2 /*unused*/, std::span<Ea, Da> a, std::span<Eb, Db> b) {
    assert(a.size() == b.size());
    constexpr size_t extent = lib::extract_extent(Da, Db);
    if constexpr (extent == Dynamic) {
        return L2::compute(a.data(), b.data(), a.size());
    } else {
        return L2::compute<extent>(a.data(), b.data());
    }
}

} // namespace svs::distance
