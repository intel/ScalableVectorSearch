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
// Other code includes svs/core/distance/inner_product.h, which adds the functor.

// svs
#include "svs/core/distance/distance_core.h"
#include "svs/core/distance/simd_utils.h"
#include "svs/lib/avx_detection.h"
#include "svs/lib/float16.h"
#include "svs/lib/preprocessor.h"
#include "svs/lib/static.h"

// stl
#include <concepts>
#include <cstddef>
#include <cstdint>

namespace svs::distance {

/////
///// Generic Implementation
/////

template <size_t N, typename Ea, typename Eb>
float generic_ip(
    const Ea* a, const Eb* b, lib::MaybeStatic<N> length = lib::MaybeStatic<N>()
) {
    float result = 0;
    for (size_t i = 0; i < length.size(); ++i) {
        result += static_cast<float>(a[i]) * static_cast<float>(b[i]);
    }
    return result;
}

template <size_t N, typename Ea, typename Eb, AVX_AVAILABILITY Avx> struct IPImpl {
    SVS_NOINLINE static float
    compute(const Ea* a, const Eb* b, lib::MaybeStatic<N> length = lib::MaybeStatic<N>()) {
        return generic_ip(a, b, length);
    }
};

/////
///// Intel(R) AVX-512 Implementations
/////

// Shared implementation among those that use floating-point arithmetic.
template <size_t SIMDWidth> struct IPFloatOp;

// SIMD accelerated operations that convert both left and right hand arguments to
// ``To`` and perform arithmetic on those integer operands.
template <std::integral To, size_t SIMDWidth> struct IPVNNIOp;

SVS_VALIDATE_BOOL_ENV(SVS_AVX512_F)
#if SVS_AVX512_F

template <> struct IPFloatOp<16> : public svs::simd::ConvertToFloat<16> {
    using parent = svs::simd::ConvertToFloat<16>;
    using mask_t = typename parent::mask_t;

    // Here, we can fill-in the shared init, accumulate, combine, and reduce methods.
    static __m512 init() { return _mm512_setzero_ps(); }

    static __m512 accumulate(__m512 accumulator, __m512 a, __m512 b) {
        return _mm512_fmadd_ps(a, b, accumulator);
    }

    static __m512 accumulate(mask_t m, __m512 accumulator, __m512 a, __m512 b) {
        return _mm512_mask3_fmadd_ps(a, b, accumulator, m);
    }

    static __m512 combine(__m512 x, __m512 y) { return _mm512_add_ps(x, y); }
    static float reduce(__m512 x) { return _mm512_reduce_add_ps(x); }
};

// Small Integers
SVS_VALIDATE_BOOL_ENV(SVS_AVX512_VNNI)
#if SVS_AVX512_VNNI

template <> struct IPVNNIOp<int16_t, 32> : public svs::simd::ConvertForVNNI<int16_t, 32> {
    using parent = svs::simd::ConvertForVNNI<int16_t, 32>;
    using reg_t = typename parent::reg_t;
    using mask_t = typename parent::mask_t;

    SVS_FORCE_INLINE static reg_t init() { return _mm512_setzero_si512(); }
    SVS_FORCE_INLINE static reg_t accumulate(__m512i accumulator, __m512i a, __m512i b) {
        return _mm512_dpwssd_epi32(accumulator, a, b);
    }

    SVS_FORCE_INLINE static reg_t
    accumulate(mask_t m, reg_t accumulator, reg_t a, reg_t b) {
        return _mm512_mask_dpwssd_epi32(accumulator, m, a, b);
    }

    SVS_FORCE_INLINE static reg_t combine(reg_t x, reg_t y) {
        return _mm512_add_epi32(x, y);
    }

    SVS_FORCE_INLINE static float reduce(reg_t x) {
        return lib::narrow_cast<float>(_mm512_reduce_add_epi32(x));
    }
};

// VNNI Dispatching
// The VNNI check reads its own AVXRuntimeFlags, not avx_runtime_flags(): per-ISA objects
// must not emit that shared accessor. Patching avx_runtime_flags() does not reach it.
template <size_t N> struct IPImpl<N, int8_t, int8_t, AVX_AVAILABILITY::AVX512> {
    SVS_NOINLINE static float
    compute(const int8_t* a, const int8_t* b, lib::MaybeStatic<N> length) {
        static const bool vnni = svs::detail::AVXRuntimeFlags{}.avx512vnni;
        if (__builtin_expect(vnni, 1)) {
            return simd::generic_simd_op(IPVNNIOp<int16_t, 32>(), a, b, length);
        }
        // fallback to AVX512
        return svs::simd::generic_simd_op(IPFloatOp<16>{}, a, b, length);
    }
};

template <size_t N> struct IPImpl<N, uint8_t, uint8_t, AVX_AVAILABILITY::AVX512> {
    SVS_NOINLINE static float
    compute(const uint8_t* a, const uint8_t* b, lib::MaybeStatic<N> length) {
        static const bool vnni = svs::detail::AVXRuntimeFlags{}.avx512vnni;
        if (__builtin_expect(vnni, 1)) {
            return simd::generic_simd_op(IPVNNIOp<int16_t, 32>(), a, b, length);
        }
        // fallback to AVX512
        return svs::simd::generic_simd_op(IPFloatOp<16>{}, a, b, length);
    }
};

#endif

// Floating and Mixed Types
template <size_t N> struct IPImpl<N, float, float, AVX_AVAILABILITY::AVX512> {
    SVS_NOINLINE static float
    compute(const float* a, const float* b, lib::MaybeStatic<N> length) {
        return svs::simd::generic_simd_op(IPFloatOp<16>{}, a, b, length);
    }
};

template <size_t N> struct IPImpl<N, float, uint8_t, AVX_AVAILABILITY::AVX512> {
    SVS_NOINLINE static float
    compute(const float* a, const uint8_t* b, lib::MaybeStatic<N> length) {
        return svs::simd::generic_simd_op(IPFloatOp<16>{}, a, b, length);
    };
};

template <size_t N> struct IPImpl<N, float, int8_t, AVX_AVAILABILITY::AVX512> {
    SVS_NOINLINE static float
    compute(const float* a, const int8_t* b, lib::MaybeStatic<N> length) {
        return svs::simd::generic_simd_op(IPFloatOp<16>{}, a, b, length);
    };
};

template <size_t N> struct IPImpl<N, float, Float16, AVX_AVAILABILITY::AVX512> {
    SVS_NOINLINE static float
    compute(const float* a, const Float16* b, lib::MaybeStatic<N> length) {
        return svs::simd::generic_simd_op(IPFloatOp<16>{}, a, b, length);
    }
};

template <size_t N> struct IPImpl<N, Float16, float, AVX_AVAILABILITY::AVX512> {
    SVS_NOINLINE static float
    compute(const Float16* a, const float* b, lib::MaybeStatic<N> length) {
        return svs::simd::generic_simd_op(IPFloatOp<16>{}, a, b, length);
    }
};

template <size_t N> struct IPImpl<N, Float16, Float16, AVX_AVAILABILITY::AVX512> {
    SVS_NOINLINE static float
    compute(const Float16* a, const Float16* b, lib::MaybeStatic<N> length) {
        return svs::simd::generic_simd_op(IPFloatOp<16>{}, a, b, length);
    }
};
#endif

/////
///// Intel(R) AVX2 Implementations
/////

SVS_VALIDATE_BOOL_ENV(SVS_AVX512_F)
SVS_VALIDATE_BOOL_ENV(SVS_AVX2)
#if !SVS_AVX512_F && SVS_AVX2

template <> struct IPFloatOp<8> : public svs::simd::ConvertToFloat<8> {
    using parent = svs::simd::ConvertToFloat<8>;
    using mask_t = typename parent::mask_t;
    static constexpr size_t simd_width = 8;

    // Here, we can fill-in the shared init, accumulate, combine, and reduce methods.
    static __m256 init() { return _mm256_setzero_ps(); }

    static __m256 accumulate(__m256 accumulator, __m256 a, __m256 b) {
        return _mm256_fmadd_ps(a, b, accumulator);
    }

    static __m256 accumulate(mask_t /*m*/, __m256 accumulator, __m256 a, __m256 b) {
        // For AVX2, masking is handled in the load operations
        return _mm256_fmadd_ps(a, b, accumulator);
    }

    static __m256 combine(__m256 x, __m256 y) { return _mm256_add_ps(x, y); }
    static float reduce(__m256 x) { return simd::_mm256_reduce_add_ps(x); }
};

template <size_t N> struct IPImpl<N, float, float, AVX_AVAILABILITY::AVX2> {
    SVS_NOINLINE static float
    compute(const float* a, const float* b, lib::MaybeStatic<N> length) {
        return svs::simd::generic_simd_op(IPFloatOp<8>{}, a, b, length);
    }
};

template <size_t N> struct IPImpl<N, Float16, Float16, AVX_AVAILABILITY::AVX2> {
    SVS_NOINLINE static float
    compute(const Float16* a, const Float16* b, lib::MaybeStatic<N> length) {
        return svs::simd::generic_simd_op(IPFloatOp<8>{}, a, b, length);
    }
};

template <size_t N> struct IPImpl<N, float, Float16, AVX_AVAILABILITY::AVX2> {
    SVS_NOINLINE static float
    compute(const float* a, const Float16* b, lib::MaybeStatic<N> length) {
        return svs::simd::generic_simd_op(IPFloatOp<8>{}, a, b, length);
    }
};

template <size_t N> struct IPImpl<N, float, int8_t, AVX_AVAILABILITY::AVX2> {
    SVS_NOINLINE static float
    compute(const float* a, const int8_t* b, lib::MaybeStatic<N> length) {
        return svs::simd::generic_simd_op(IPFloatOp<8>{}, a, b, length);
    }
};

template <size_t N> struct IPImpl<N, int8_t, int8_t, AVX_AVAILABILITY::AVX2> {
    SVS_NOINLINE static float
    compute(const int8_t* a, const int8_t* b, lib::MaybeStatic<N> length) {
        return svs::simd::generic_simd_op(IPFloatOp<8>{}, a, b, length);
    }
};

template <size_t N> struct IPImpl<N, uint8_t, uint8_t, AVX_AVAILABILITY::AVX2> {
    SVS_NOINLINE static float
    compute(const uint8_t* a, const uint8_t* b, lib::MaybeStatic<N> length) {
        return svs::simd::generic_simd_op(IPFloatOp<8>{}, a, b, length);
    }
};

#endif

#if defined(__x86_64__)

#include "svs/core/distance/dispatch_surface.h" // generated by cmake configure
#include "svs/multi-arch/x86/preprocessor.h"

// Declare MIP kernels for all supported <dim, avx_level> combinations
#define SVS_IP_EXTERN(DIM, LEVEL) SVS_INSTANTIATE_IP(extern template, DIM, LEVEL)
SVS_FOR_EACH_DISPATCH_TARGET(SVS_IP_EXTERN)
#undef SVS_IP_EXTERN

#endif

} // namespace svs::distance
