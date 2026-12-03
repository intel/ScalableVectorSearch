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

// The AMX tile helpers (TileGuard, configure_tiles, tile load/store wrappers) are shared
// with the bf16 kernel; this header adds no second copy of them.
#include "svs/core/distance/inner_product_matrix.h"
#include "svs/lib/avx_detection.h"
#include "svs/lib/preprocessor.h"

#include <immintrin.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>
#include <vector>

namespace svs::distance {

/// @brief The query side of the scaled int8 column-max kernel: `n` int8 tokens of `d`
/// values, one fp32 scale each, packed once per query into every layout a kernel reads.
class PackedInt8Operand {
  public:
    static constexpr size_t lanes = 16;
    static constexpr size_t tile_k = 64;

    /// @brief Copy `n` row-major int8 tokens of `d` values and their `n` scales.
    /// Storage is reused across calls with the same or a smaller shape.
    void pack(const int8_t* b, const float* scales, size_t n, size_t d) {
        n_ = n;
        d_ = d;
        n_tiles_ = (n + lanes - 1) / lanes;
        k_quads_ = (d + 3) / 4;
        k_tiles_ = (d + tile_k - 1) / tile_k;
        size_t n_padded = n_tiles_ * lanes;

        rows_.assign(b, b + n * d);
        scales_.assign(n_padded, 0.0F);
        std::copy(scales, scales + n, scales_.begin());

        vnni_.assign(k_quads_ * n_padded, uint32_t{0});
        tiles_.assign(n_tiles_ * k_tiles_ * kTileElements, uint32_t{0});
        for (size_t j = 0; j < n; ++j) {
            const int8_t* bj = b + j * d;
            size_t nt = j / lanes;
            size_t lane = j % lanes;
            for (size_t k = 0; k < d; ++k) {
                size_t shift = 8 * (k % 4);
                auto s8 = static_cast<uint32_t>(static_cast<uint8_t>(bj[k]));
                // vpdpbusd reads this operand as u8: q + 128 maps [-127, 127] onto [1,
                // 255].
                auto u8 = static_cast<uint32_t>(static_cast<int32_t>(bj[k]) + 128);
                vnni_[(k / 4) * n_padded + j] |= u8 << shift;
                size_t kt = k / tile_k;
                size_t row = (k % tile_k) / 4;
                tiles_[(nt * k_tiles_ + kt) * kTileElements + row * lanes + lane] |=
                    s8 << shift;
            }
        }
    }

    size_t n() const { return n_; }
    size_t d() const { return d_; }
    /// Row-major int8 tokens, `n() * d()` values.
    const int8_t* data() const { return rows_.data(); }
    /// One scale per token, zero-padded to `n_tiles() * lanes` entries.
    const float* scales() const { return scales_.data(); }

    /// `ceil(d / 4)` rows of `n_tiles() * lanes` dwords; dword `[q][j]` holds bytes
    /// `4q .. 4q + 3` of token `j` offset by 128, zero past `d` and past `n`.
    const uint32_t* vnni_data() const { return vnni_.data(); }
    size_t vnni_stride() const { return n_tiles_ * lanes; }
    size_t k_quads() const { return k_quads_; }

    /// The `tdpbssd` B operand for lane tile `nt` and 64-value k-chunk `kt`: row `r`,
    /// lane `c` holds bytes `kt * 64 + 4r .. + 3` of token `nt * 16 + c`, zero-padded.
    const uint32_t* tile_block(size_t nt, size_t kt) const {
        return tiles_.data() + (nt * k_tiles_ + kt) * kTileElements;
    }
    size_t n_tiles() const { return n_tiles_; }
    size_t k_tiles() const { return k_tiles_; }

  private:
    static constexpr size_t kTileElements = lanes * lanes;

    std::vector<int8_t> rows_;
    std::vector<float> scales_;
    std::vector<uint32_t> vnni_;
    std::vector<uint32_t> tiles_;
    size_t n_ = 0;
    size_t d_ = 0;
    size_t n_tiles_ = 0;
    size_t k_quads_ = 0;
    size_t k_tiles_ = 0;
};

/// @brief Per-ISA kernel family for the scaled int8 column maximum
/// `out[j] = max_i (float(<a_i, b_j>) * b_scale[j]) * a_scale[i]`.
///
/// The int32 dot product is exact and the two fp32 multiplies run in this order at every
/// level, so every level returns bit-identical results (`MaxSimInt8Reference` uses the
/// same order). This primary template is the scalar fallback; the AVX-512 VNNI and AMX
/// specializations are defined below and instantiated in avx512.cpp and amx.cpp.
template <AVX_AVAILABILITY Avx, typename = void> struct InnerProductMatrixInt8Impl {
    SVS_NOINLINE static void column_max(
        const int8_t* a,
        const float* a_scales,
        size_t m,
        const PackedInt8Operand& b,
        float* out
    ) {
        size_t n = b.n();
        size_t d = b.d();
        for (size_t j = 0; j < n; ++j) {
            const int8_t* bj = b.data() + j * d;
            float b_scale = b.scales()[j];
            float best = -std::numeric_limits<float>::infinity();
            for (size_t i = 0; i < m; ++i) {
                const int8_t* ai = a + i * d;
                int32_t raw = 0;
                for (size_t k = 0; k < d; ++k) {
                    raw += static_cast<int32_t>(ai[k]) * static_cast<int32_t>(bj[k]);
                }
                best = std::max(best, static_cast<float>(raw) * b_scale * a_scales[i]);
            }
            out[j] = best;
        }
    }
};

#if defined(__x86_64__)

// VNNI is checked here, not only AVX-512F: without it this block would silently fall back
// to the scalar primary template under the AVX512 name (see avx512.cpp's #error).
SVS_VALIDATE_BOOL_ENV(SVS_AVX512_F)
SVS_VALIDATE_BOOL_ENV(SVS_AVX512_VNNI)
#if SVS_AVX512_F && SVS_AVX512_VNNI

namespace inner_product_matrix_int8_avx512_detail {

constexpr size_t kRowBlock = inner_product_matrix_row_block;

// memcpy keeps the read inside the row: a 4-byte load at the tail quad would run past
// the last token of the document's allocation.
SVS_FORCE_INLINE int32_t load_quad(const int8_t* p, size_t count) {
    int32_t v = 0;
    std::memcpy(&v, p, count);
    return v;
}

SVS_FORCE_INLINE int32_t row_sum(const int8_t* p, size_t d) {
    int32_t sum = 0;
    for (size_t k = 0; k < d; ++k) {
        sum += p[k];
    }
    return sum;
}

} // namespace inner_product_matrix_int8_avx512_detail

template <typename Unused>
struct InnerProductMatrixInt8Impl<AVX_AVAILABILITY::AVX512, Unused> {
    // vpdpbusd multiplies u8 by s8, so the query is stored as q + 128 and each lane
    // subtracts 128 * sum(a_i); both are exact in int32 for d < 2^16.
    SVS_NOINLINE static void column_max(
        const int8_t* a,
        const float* a_scales,
        size_t m,
        const PackedInt8Operand& b,
        float* out
    ) {
        using namespace inner_product_matrix_int8_avx512_detail;
        constexpr size_t vl = PackedInt8Operand::lanes;
        size_t n = b.n();
        size_t d = b.d();
        if (n == 0) {
            return;
        }
        std::fill(out, out + n, -std::numeric_limits<float>::infinity());
        if (m == 0) {
            return;
        }
        size_t full_quads = d / 4;
        size_t tail = d % 4;
        size_t stride = b.vnni_stride();
        const uint32_t* bq = b.vnni_data();
        __mmask16 tail_mask = svs::create_mask<vl>(svs::lib::MaybeStatic(n));

        for (size_t i = 0; i < m; i += kRowBlock) {
            size_t rows = std::min(kRowBlock, m - i);
            const int8_t* arow[kRowBlock];
            __m512i correction[kRowBlock];
            __m512 ascale[kRowBlock];
            // Rows past the document repeat its last row, which leaves every maximum
            // unchanged.
            for (size_t r = 0; r < kRowBlock; ++r) {
                size_t row = i + std::min(r, rows - 1);
                arow[r] = a + row * d;
                correction[r] = _mm512_set1_epi32(128 * row_sum(arow[r], d));
                ascale[r] = _mm512_set1_ps(a_scales[row]);
            }

            for (size_t j = 0; j < n; j += vl) {
                __m512i acc[kRowBlock];
                for (size_t r = 0; r < kRowBlock; ++r) {
                    acc[r] = _mm512_setzero_si512();
                }
                for (size_t q = 0; q < full_quads; ++q) {
                    __m512i bv = _mm512_loadu_si512(bq + q * stride + j);
                    for (size_t r = 0; r < kRowBlock; ++r) {
                        __m512i av = _mm512_set1_epi32(load_quad(arow[r] + 4 * q, 4));
                        acc[r] = _mm512_dpbusd_epi32(acc[r], bv, av);
                    }
                }
                if (tail != 0) {
                    __m512i bv = _mm512_loadu_si512(bq + full_quads * stride + j);
                    for (size_t r = 0; r < kRowBlock; ++r) {
                        __m512i av =
                            _mm512_set1_epi32(load_quad(arow[r] + 4 * full_quads, tail));
                        acc[r] = _mm512_dpbusd_epi32(acc[r], bv, av);
                    }
                }

                __m512 bscale = _mm512_loadu_ps(b.scales() + j);
                __m512 best = _mm512_set1_ps(-std::numeric_limits<float>::infinity());
                for (size_t r = 0; r < kRowBlock; ++r) {
                    __m512 raw =
                        _mm512_cvtepi32_ps(_mm512_sub_epi32(acc[r], correction[r]));
                    __m512 score = _mm512_mul_ps(_mm512_mul_ps(raw, bscale), ascale[r]);
                    best = _mm512_max_ps(best, score);
                }
                __mmask16 mask = j + vl <= n ? svs::no_mask<vl>() : tail_mask;
                __m512 current = _mm512_maskz_loadu_ps(mask, out + j);
                _mm512_mask_storeu_ps(out + j, mask, _mm512_max_ps(best, current));
            }
        }
    }
};

#endif

// Only amx.cpp (-march=sapphirerapids) sees this block; it reuses the bf16 kernel's tile
// configuration, which has the same 16 x 64-byte shape for every tile.
SVS_VALIDATE_BOOL_ENV(SVS_AMX_TILE_BF16)
#if SVS_AMX_TILE_BF16
#if !defined(__AMX_INT8__)
#error "The AMX level's -march must enable AMX-INT8 for the int8 MaxSim kernel"
#endif

namespace inner_product_matrix_int8_amx_detail {

using namespace inner_product_matrix_amx_detail;

// Leaves <a_i, b_j> in tmm3 (lane tile nt0) and tmm4 (nt1). A's last partial k-chunk goes
// through a zero-padded copy: a direct tile load would read past the document's last row.
inline void accumulate_group(
    const int8_t* a_row0,
    size_t rows,
    size_t d,
    const PackedInt8Operand& b,
    size_t nt0,
    bool has_nt1,
    size_t nt1
) {
    constexpr size_t chunk = PackedInt8Operand::tile_k;
    size_t full_k_chunks = d / chunk;
    size_t k_tail = d % chunk;
    const auto* base = reinterpret_cast<const char*>(a_row0);
    _tile_zero(3);
    if (has_nt1) {
        _tile_zero(4);
    }
    for (size_t kt = 0; kt < full_k_chunks; ++kt) {
        tile_loadd_tmm0_strided(base + kt * chunk, static_cast<long>(d));
        tile_loadd_tmm1_fixed(b.tile_block(nt0, kt));
        _tile_dpbssd(3, 0, 1);
        if (has_nt1) {
            tile_loadd_tmm2_fixed(b.tile_block(nt1, kt));
            _tile_dpbssd(4, 0, 2);
        }
    }
    if (k_tail > 0) {
        alignas(64) int8_t tail[16][chunk] = {};
        for (size_t r = 0; r < rows; ++r) {
            std::memcpy(tail[r], base + r * d + full_k_chunks * chunk, k_tail);
        }
        tile_loadd_tmm0_fixed(tail);
        tile_loadd_tmm1_fixed(b.tile_block(nt0, full_k_chunks));
        _tile_dpbssd(3, 0, 1);
        if (has_nt1) {
            tile_loadd_tmm2_fixed(b.tile_block(nt1, full_k_chunks));
            _tile_dpbssd(4, 0, 2);
        }
    }
}

inline void fold_tile(
    const int32_t (&c)[16][16],
    const float* a_scales,
    size_t rows,
    const PackedInt8Operand& b,
    size_t nt,
    float* out
) {
    constexpr size_t vl = PackedInt8Operand::lanes;
    __m512 bscale = _mm512_loadu_ps(b.scales() + nt * vl);
    __m512 best = _mm512_set1_ps(-std::numeric_limits<float>::infinity());
    for (size_t r = 0; r < rows; ++r) {
        __m512 raw = _mm512_cvtepi32_ps(_mm512_load_si512(c[r]));
        __m512 score =
            _mm512_mul_ps(_mm512_mul_ps(raw, bscale), _mm512_set1_ps(a_scales[r]));
        best = _mm512_max_ps(best, score);
    }
    size_t lanes = std::min(vl, b.n() - nt * vl);
    __mmask16 mask = svs::create_mask<vl>(svs::lib::MaybeStatic(lanes));
    float* dst = out + nt * vl;
    __m512 current = _mm512_maskz_loadu_ps(mask, dst);
    _mm512_mask_storeu_ps(dst, mask, _mm512_max_ps(best, current));
}

} // namespace inner_product_matrix_int8_amx_detail

template <typename Unused>
struct InnerProductMatrixInt8Impl<AVX_AVAILABILITY::AMX, Unused> {
    SVS_NOINLINE static void column_max(
        const int8_t* a,
        const float* a_scales,
        size_t m,
        const PackedInt8Operand& b,
        float* out
    ) {
        using namespace inner_product_matrix_int8_amx_detail;
        size_t n = b.n();
        size_t d = b.d();
        if (n == 0) {
            return;
        }
        std::fill(out, out + n, -std::numeric_limits<float>::infinity());
        if (m == 0) {
            return;
        }
        size_t n_tiles = b.n_tiles();

        TileGuard guard;
        configure_tiles(16);
        bool configured_full = true;
        for (size_t i = 0; i < m; i += 16) {
            size_t rows = std::min<size_t>(16, m - i);
            if (rows < 16 && configured_full) {
                configure_tiles(static_cast<uint8_t>(rows));
                configured_full = false;
            }
            const int8_t* row0 = a + i * d;
            for (size_t nt0 = 0; nt0 < n_tiles; nt0 += 2) {
                bool has_nt1 = nt0 + 1 < n_tiles;
                size_t nt1 = has_nt1 ? nt0 + 1 : nt0;
                alignas(64) int32_t c0[16][16];
                alignas(64) int32_t c1[16][16];
                accumulate_group(row0, rows, d, b, nt0, has_nt1, nt1);
                tile_stored_tmm3_fixed(c0);
                fold_tile(c0, a_scales + i, rows, b, nt0, out);
                if (has_nt1) {
                    tile_stored_tmm4_fixed(c1);
                    fold_tile(c1, a_scales + i, rows, b, nt1, out);
                }
            }
        }
    }
};

#endif

extern template struct InnerProductMatrixInt8Impl<AVX_AVAILABILITY::AVX512>;
#endif // defined(__x86_64__)

#if defined(SVS_ISA_LEVEL_AMX)
extern template struct InnerProductMatrixInt8Impl<AVX_AVAILABILITY::AMX>;
#endif

/// @brief Public entry point for the scaled int8 column maximum: the only place that picks
/// an ISA for it. AMX first, then AVX-512 VNNI, else the scalar kernel.
class InnerProductMatrixInt8 {
  public:
    /// @brief `out[j] = max_i (float(<a_i, b_j>) * b.scales()[j]) * a_scales[i]`.
    ///
    /// @param a Row-major int8 operand, `m` rows of `b.d()` values (one document's tokens).
    /// @param a_scales One fp32 scale per row of `a`.
    /// @param m Number of rows of `a`. 0 sets every lane of `out` to -infinity.
    /// @param b The query, packed once by the caller.
    /// @param out Caller-owned buffer of exactly `b.n()` floats, overwritten in full.
    static void column_max(
        const int8_t* a,
        const float* a_scales,
        size_t m,
        const PackedInt8Operand& b,
        float* out
    ) {
        switch (runtime_isa()) {
            case AVX_AVAILABILITY::AMX:
#if defined(SVS_ISA_LEVEL_AMX)
                InnerProductMatrixInt8Impl<AVX_AVAILABILITY::AMX>::column_max(
                    a, a_scales, m, b, out
                );
                return;
#else
                [[fallthrough]];
#endif
            case AVX_AVAILABILITY::AVX512:
                InnerProductMatrixInt8Impl<AVX_AVAILABILITY::AVX512>::column_max(
                    a, a_scales, m, b, out
                );
                return;
            case AVX_AVAILABILITY::AVX2:
            case AVX_AVAILABILITY::NONE:
                InnerProductMatrixInt8Impl<AVX_AVAILABILITY::NONE>::column_max(
                    a, a_scales, m, b, out
                );
                return;
        }
        __builtin_unreachable();
    }

    /// @brief The level `column_max` runs given the two CPU capabilities it depends on.
    /// AMX is chosen only when this build compiled amx.cpp.
    static constexpr AVX_AVAILABILITY select_isa(bool amx, bool avx512_vnni) {
#if defined(SVS_ISA_LEVEL_AMX)
        if (amx) {
            return AVX_AVAILABILITY::AMX;
        }
#endif
        if (avx512_vnni) {
            return AVX_AVAILABILITY::AVX512;
        }
        return AVX_AVAILABILITY::NONE;
    }

    /// @brief The level `column_max` runs on this CPU.
    static AVX_AVAILABILITY runtime_isa() {
        const auto& flags = svs::detail::avx_runtime_flags;
        return select_isa(
            svs::detail::amx_tile_bf16_available(),
            flags.is_avx512f_supported() && flags.is_avx512vnni_supported()
        );
    }
};

} // namespace svs::distance
