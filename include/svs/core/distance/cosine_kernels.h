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

// Kernels only, no save/load: the per-ISA translation units compile this at their -march.
// Other code includes svs/core/distance/cosine.h, which adds the functor.

// svs
#include "svs/core/distance/distance_core.h"
#include "svs/core/distance/simd_utils.h"
#include "svs/lib/avx_detection.h"
#include "svs/lib/preprocessor.h"
#include "svs/lib/static.h"

// stl
#include <cmath>
#include <concepts>
#include <cstddef>
#include <cstdint>

namespace svs::distance {

/////
///// Generic Implementation
/////

template <size_t N, typename Ea, typename Eb>
float generic_cosine_similarity(
    const Ea* a,
    const Eb* b,
    float a_norm,
    lib::MaybeStatic<N> length = lib::MaybeStatic<N>()
) {
    float result = 0;
    float accum = 0;
    for (size_t i = 0; i < length.size(); ++i) {
        float bi_float = static_cast<float>(b[i]);
        accum += bi_float * bi_float;
        result += static_cast<float>(a[i]) * bi_float;
    }
    return result / (a_norm * std::sqrt(accum));
};

template <size_t N, typename Ea, typename Eb, AVX_AVAILABILITY Avx>
struct CosineSimilarityImpl {
    SVS_NOINLINE static float compute(
        const Ea* a,
        const Eb* b,
        float a_norm,
        lib::MaybeStatic<N> length = lib::MaybeStatic<N>()
    ) {
        return generic_cosine_similarity(a, b, a_norm, length);
    }
};

/////
///// Intel(R) AVX-512 Implementations
/////

// Shared implementation among those that use floating-point arithmetic.
template <size_t SIMDWidth> struct CosineFloatOp;

SVS_VALIDATE_BOOL_ENV(SVS_AVX512_F)
#if SVS_AVX512_F

template <> struct CosineFloatOp<16> : public svs::simd::ConvertToFloat<16> {
    using parent = svs::simd::ConvertToFloat<16>;
    using mask_t = typename parent::mask_t;

    // A lightweight struct to contain both the partial results for the inner product
    // of the left-hand and right-hand as well as partial results for computing the norm
    // of the right-hand.
    struct Pair {
        __m512 op;
        __m512 norm;
    };

    static Pair init() { return {_mm512_setzero_ps(), _mm512_setzero_ps()}; };

    static Pair accumulate(Pair accumulator, __m512 a, __m512 b) {
        return {
            _mm512_fmadd_ps(a, b, accumulator.op), _mm512_fmadd_ps(b, b, accumulator.norm)};
    }

    static Pair accumulate(mask_t m, Pair accumulator, __m512 a, __m512 b) {
        return {
            _mm512_mask3_fmadd_ps(a, b, accumulator.op, m),
            _mm512_mask3_fmadd_ps(b, b, accumulator.norm, m)};
    }

    static Pair combine(Pair x, Pair y) {
        return {_mm512_add_ps(x.op, y.op), _mm512_add_ps(x.norm, y.norm)};
    }

    static std::pair<float, float> reduce(Pair x) {
        return std::make_pair(_mm512_reduce_add_ps(x.op), _mm512_reduce_add_ps(x.norm));
    }
};

// Small Integers
SVS_VALIDATE_BOOL_ENV(SVS_AVX512_VNNI)
#if SVS_AVX512_VNNI
// The VNNI check reads its own AVXRuntimeFlags, not avx_runtime_flags(): per-ISA objects
// must not emit that shared accessor. Patching avx_runtime_flags() does not reach it.
template <size_t N>
struct CosineSimilarityImpl<N, int8_t, int8_t, AVX_AVAILABILITY::AVX512> {
    SVS_NOINLINE static float
    compute(const int8_t* a, const int8_t* b, float a_norm, lib::MaybeStatic<N> length) {
        static const bool vnni = svs::detail::AVXRuntimeFlags{}.avx512vnni;
        if (__builtin_expect(vnni, 1)) {
            auto sum = _mm512_setzero_epi32();
            auto bnorm_accum = _mm512_setzero_epi32();
            auto mask = create_mask<32>(length);
            auto all = no_mask<32>();

            for (size_t j = 0; j < length.size(); j += 32) {
                auto temp_a =
                    _mm256_maskz_loadu_epi8(islast<32>(length, j) ? mask : all, a + j);
                auto va = _mm512_cvtepi8_epi16(temp_a);

                auto temp_b =
                    _mm256_maskz_loadu_epi8(islast<32>(length, j) ? mask : all, b + j);
                auto vb = _mm512_cvtepi8_epi16(temp_b);

                bnorm_accum = _mm512_dpwssd_epi32(bnorm_accum, vb, vb);
                sum = _mm512_dpwssd_epi32(sum, va, vb);
            }

            float b_norm =
                std::sqrt(static_cast<float>(_mm512_reduce_add_epi32(bnorm_accum)));
            return lib::narrow_cast<float>(_mm512_reduce_add_epi32(sum)) /
                   (a_norm * b_norm);
        }
        // Fallback to AVX512
        auto [sum, norm] = simd::generic_simd_op(CosineFloatOp<16>(), a, b, length);
        return sum / (std::sqrt(norm) * a_norm);
    }
};

template <size_t N>
struct CosineSimilarityImpl<N, uint8_t, uint8_t, AVX_AVAILABILITY::AVX512> {
    SVS_NOINLINE static float
    compute(const uint8_t* a, const uint8_t* b, float a_norm, lib::MaybeStatic<N> length) {
        static const bool vnni = svs::detail::AVXRuntimeFlags{}.avx512vnni;
        if (__builtin_expect(vnni, 1)) {
            auto sum = _mm512_setzero_epi32();
            auto bnorm_accum = _mm512_setzero_epi32();
            auto mask = create_mask<32>(length);
            auto all = no_mask<32>();

            for (size_t j = 0; j < length.size(); j += 32) {
                auto temp_a =
                    _mm256_maskz_loadu_epi8(islast<32>(length, j) ? mask : all, a + j);
                auto va = _mm512_cvtepu8_epi16(temp_a);

                auto temp_b =
                    _mm256_maskz_loadu_epi8(islast<32>(length, j) ? mask : all, b + j);
                auto vb = _mm512_cvtepu8_epi16(temp_b);

                bnorm_accum = _mm512_dpwssd_epi32(bnorm_accum, vb, vb);
                sum = _mm512_dpwssd_epi32(sum, va, vb);
            }
            float b_norm =
                std::sqrt(static_cast<float>(_mm512_reduce_add_epi32(bnorm_accum)));
            return lib::narrow_cast<float>(_mm512_reduce_add_epi32(sum)) /
                   (a_norm * b_norm);
        }
        // Fallback to AVX512
        auto [sum, norm] = simd::generic_simd_op(CosineFloatOp<16>(), a, b, length);
        return sum / (std::sqrt(norm) * a_norm);
    }
};

#endif

// Floating and Mixed Types
template <size_t N> struct CosineSimilarityImpl<N, float, float, AVX_AVAILABILITY::AVX512> {
    SVS_NOINLINE static float
    compute(const float* a, const float* b, float a_norm, lib::MaybeStatic<N> length) {
        auto [sum, norm] = simd::generic_simd_op(CosineFloatOp<16>(), a, b, length);
        return sum / (std::sqrt(norm) * a_norm);
    }
};

template <size_t N>
struct CosineSimilarityImpl<N, float, uint8_t, AVX_AVAILABILITY::AVX512> {
    SVS_NOINLINE static float
    compute(const float* a, const uint8_t* b, float a_norm, lib::MaybeStatic<N> length) {
        auto [sum, norm] = simd::generic_simd_op(CosineFloatOp<16>(), a, b, length);
        return sum / (std::sqrt(norm) * a_norm);
    };
};

template <size_t N>
struct CosineSimilarityImpl<N, float, int8_t, AVX_AVAILABILITY::AVX512> {
    SVS_NOINLINE static float
    compute(const float* a, const int8_t* b, float a_norm, lib::MaybeStatic<N> length) {
        auto [sum, norm] = simd::generic_simd_op(CosineFloatOp<16>(), a, b, length);
        return sum / (std::sqrt(norm) * a_norm);
    };
};

template <size_t N>
struct CosineSimilarityImpl<N, float, Float16, AVX_AVAILABILITY::AVX512> {
    SVS_NOINLINE static float
    compute(const float* a, const Float16* b, float a_norm, lib::MaybeStatic<N> length) {
        auto [sum, norm] = simd::generic_simd_op(CosineFloatOp<16>{}, a, b, length);
        return sum / (std::sqrt(norm) * a_norm);
    }
};

template <size_t N>
struct CosineSimilarityImpl<N, Float16, float, AVX_AVAILABILITY::AVX512> {
    SVS_NOINLINE static float
    compute(const Float16* a, const float* b, float a_norm, lib::MaybeStatic<N> length) {
        auto [sum, norm] = simd::generic_simd_op(CosineFloatOp<16>{}, a, b, length);
        return sum / (std::sqrt(norm) * a_norm);
    }
};

template <size_t N>
struct CosineSimilarityImpl<N, Float16, Float16, AVX_AVAILABILITY::AVX512> {
    SVS_NOINLINE static float
    compute(const Float16* a, const Float16* b, float a_norm, lib::MaybeStatic<N> length) {
        auto [sum, norm] = simd::generic_simd_op(CosineFloatOp<16>{}, a, b, length);
        return sum / (std::sqrt(norm) * a_norm);
    }
};

#endif

/////
///// Intel(R) AVX2 Implementations
/////

SVS_VALIDATE_BOOL_ENV(SVS_AVX512_F)
SVS_VALIDATE_BOOL_ENV(SVS_AVX2)
#if !SVS_AVX512_F && SVS_AVX2

template <> struct CosineFloatOp<8> : public svs::simd::ConvertToFloat<8> {
    using parent = svs::simd::ConvertToFloat<8>;
    using mask_t = typename parent::mask_t;
    static constexpr size_t simd_width = 8;

    // A lightweight struct to contain both the partial results for the inner product
    // of the left-hand and right-hand as well as partial results for computing the norm
    // of the right-hand.
    struct Pair {
        __m256 op;
        __m256 norm;
    };

    static Pair init() { return {_mm256_setzero_ps(), _mm256_setzero_ps()}; };

    static Pair accumulate(Pair accumulator, __m256 a, __m256 b) {
        return {
            _mm256_fmadd_ps(a, b, accumulator.op), _mm256_fmadd_ps(b, b, accumulator.norm)};
    }

    static Pair accumulate(mask_t /*m*/, Pair accumulator, __m256 a, __m256 b) {
        // For AVX2, masking is handled in the load operations
        return {
            _mm256_fmadd_ps(a, b, accumulator.op), _mm256_fmadd_ps(b, b, accumulator.norm)};
    }

    static Pair combine(Pair x, Pair y) {
        return {_mm256_add_ps(x.op, y.op), _mm256_add_ps(x.norm, y.norm)};
    }

    static std::pair<float, float> reduce(Pair x) {
        return std::make_pair(
            simd::_mm256_reduce_add_ps(x.op), simd::_mm256_reduce_add_ps(x.norm)
        );
    }
};

// Floating and Mixed Types
template <size_t N> struct CosineSimilarityImpl<N, float, float, AVX_AVAILABILITY::AVX2> {
    SVS_NOINLINE static float
    compute(const float* a, const float* b, float a_norm, lib::MaybeStatic<N> length) {
        auto [sum, norm] = simd::generic_simd_op(CosineFloatOp<8>(), a, b, length);
        return sum / (std::sqrt(norm) * a_norm);
    }
};

template <size_t N> struct CosineSimilarityImpl<N, float, uint8_t, AVX_AVAILABILITY::AVX2> {
    SVS_NOINLINE static float
    compute(const float* a, const uint8_t* b, float a_norm, lib::MaybeStatic<N> length) {
        auto [sum, norm] = simd::generic_simd_op(CosineFloatOp<8>(), a, b, length);
        return sum / (std::sqrt(norm) * a_norm);
    };
};

template <size_t N> struct CosineSimilarityImpl<N, float, int8_t, AVX_AVAILABILITY::AVX2> {
    SVS_NOINLINE static float
    compute(const float* a, const int8_t* b, float a_norm, lib::MaybeStatic<N> length) {
        auto [sum, norm] = simd::generic_simd_op(CosineFloatOp<8>(), a, b, length);
        return sum / (std::sqrt(norm) * a_norm);
    };
};

template <size_t N> struct CosineSimilarityImpl<N, float, Float16, AVX_AVAILABILITY::AVX2> {
    SVS_NOINLINE static float
    compute(const float* a, const Float16* b, float a_norm, lib::MaybeStatic<N> length) {
        auto [sum, norm] = simd::generic_simd_op(CosineFloatOp<8>{}, a, b, length);
        return sum / (std::sqrt(norm) * a_norm);
    }
};

template <size_t N> struct CosineSimilarityImpl<N, Float16, float, AVX_AVAILABILITY::AVX2> {
    SVS_NOINLINE static float
    compute(const Float16* a, const float* b, float a_norm, lib::MaybeStatic<N> length) {
        auto [sum, norm] = simd::generic_simd_op(CosineFloatOp<8>{}, a, b, length);
        return sum / (std::sqrt(norm) * a_norm);
    }
};

template <size_t N>
struct CosineSimilarityImpl<N, Float16, Float16, AVX_AVAILABILITY::AVX2> {
    SVS_NOINLINE static float
    compute(const Float16* a, const Float16* b, float a_norm, lib::MaybeStatic<N> length) {
        auto [sum, norm] = simd::generic_simd_op(CosineFloatOp<8>{}, a, b, length);
        return sum / (std::sqrt(norm) * a_norm);
    }
};

template <size_t N> struct CosineSimilarityImpl<N, int8_t, int8_t, AVX_AVAILABILITY::AVX2> {
    SVS_NOINLINE static float
    compute(const int8_t* a, const int8_t* b, float a_norm, lib::MaybeStatic<N> length) {
        auto [sum, norm] = simd::generic_simd_op(CosineFloatOp<8>{}, a, b, length);
        return sum / (std::sqrt(norm) * a_norm);
    }
};

template <size_t N>
struct CosineSimilarityImpl<N, uint8_t, uint8_t, AVX_AVAILABILITY::AVX2> {
    SVS_NOINLINE static float
    compute(const uint8_t* a, const uint8_t* b, float a_norm, lib::MaybeStatic<N> length) {
        auto [sum, norm] = simd::generic_simd_op(CosineFloatOp<8>{}, a, b, length);
        return sum / (std::sqrt(norm) * a_norm);
    }
};

#endif

#if defined(__x86_64__)

#include "svs/core/distance/dispatch_surface.h" // generated by cmake configure
#include "svs/multi-arch/x86/preprocessor.h"

// Declare cosine similarity kernels for all supported <dim, avx_level> combinations
#define SVS_CS_EXTERN(DIM, LEVEL) SVS_INSTANTIATE_CS(extern template, DIM, LEVEL)
SVS_FOR_EACH_DISPATCH_TARGET(SVS_CS_EXTERN)
#undef SVS_CS_EXTERN

#endif
} // namespace svs::distance
