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

// Portions of this file may be derived from Faiss (MIT License, Copyright (c) Meta
// Platforms, Inc. and affiliates); see THIRD-PARTY-PROGRAMS.

#pragma once

#if SVS_ENABLE_PQ

// svs
#include "svs/core/data/simple.h"
#include "svs/core/distance.h"
#include "svs/core/kmeans_emeans.h"
#include "svs/core/kmeans_training.h"
#include "svs/lib/avx_detection.h"
#include "svs/lib/exception.h"
#include "svs/lib/float16.h"
#include "svs/lib/memory.h"
#include "svs/lib/narrow.h"
#include "svs/lib/preprocessor.h"
#include "svs/lib/static.h"
#include "svs/lib/threads.h"
#include "svs/lib/version.h"

// stl
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <utility>
#include <vector>

#if defined(__x86_64__)
#include <immintrin.h>
#endif

#if defined(__unix__) || defined(__APPLE__)
#include <unistd.h>
#endif

namespace svs {
namespace quantization {
namespace pq {

/// One byte per subspace: a centroid id in [0, num_centroids()).
using code_type = std::uint8_t;

/// Upper bound on centroids per subspace imposed by the one-byte code (Jegou et al. 2011).
inline constexpr size_t max_centroids_per_subspace = 256;

/// Element type a per-query lookup table is stored as. `UInt8` additionally carries a
/// per-subspace (scale, min) pair. `AsymmetricDistance` defaults to `Float32`; fp16 and
/// uint8 showed no speed gain in single-core benchmarking and uint8 costs up to 10%
/// relative error. `Auto` (the `PQDataset` default) instead picks by whether the table
/// fits L2, which only shows up under full-socket load; see `resolve_auto_table_type`.
enum class TableType { Float32, Float16, UInt8, Auto };

namespace detail {

using svs::distance::AVX_AVAILABILITY;

// Sum of per-subspace table lookups: acc = sum_sp table[sp * num_centroids + codes[sp]].
// Always-correct reference for every table element type; the AVX-512 paths below are
// checked against this in tests.
inline float table_lookup_sum_scalar(
    const float* table, const code_type* codes, size_t num_subspaces, size_t num_centroids
) {
    float acc = 0.0F;
    for (size_t sp = 0; sp < num_subspaces; ++sp) {
        acc += table[sp * num_centroids + codes[sp]];
    }
    return acc;
}

inline float table_lookup_sum_scalar_f16(
    const Float16* table, const code_type* codes, size_t num_subspaces, size_t num_centroids
) {
    float acc = 0.0F;
    for (size_t sp = 0; sp < num_subspaces; ++sp) {
        acc += float{table[sp * num_centroids + codes[sp]]};
    }
    return acc;
}

// Returns sum_sp code[sp] * scale[sp]; the caller adds the constant per-subspace bias
// total separately (see `QuantizedTable`), since it does not depend on the chosen codes.
inline float table_lookup_sum_scalar_u8(
    const std::uint8_t* table,
    const float* scale,
    const code_type* codes,
    size_t num_subspaces,
    size_t num_centroids
) {
    float acc = 0.0F;
    for (size_t sp = 0; sp < num_subspaces; ++sp) {
        acc += static_cast<float>(table[sp * num_centroids + codes[sp]]) * scale[sp];
    }
    return acc;
}

/// @brief Per-ISA table-lookup kernel, selected at runtime by `AVX_AVAILABILITY`.
///
/// The generic (unspecialized) template is the scalar fallback used for `AVX_AVAILABILITY
/// ::NONE` and for any ISA this header was not explicitly specialized for; `avx512.cpp`
/// and `avx2.cpp` instantiate the `AVX512` and `AVX2` specializations below at
/// `-march=cascadelake` and `-march=haswell`, following the pattern of the distance
/// kernels in `svs/multi-arch/x86/preprocessor.h`.
///
/// The unused second parameter keeps each ISA case a partial (not full) specialization:
/// a full specialization's in-class member bodies get ordinary per-TU `inline` linkage and
/// are dropped by the optimizer whenever this TU never calls them, so `avx512.cpp`'s
/// `template struct PQTableLookupImpl<AVX_AVAILABILITY::AVX512>;` would silently emit
/// nothing for the baseline TUs' `extern template` declaration to link against.
template <AVX_AVAILABILITY Avx, typename = void> struct PQTableLookupImpl {
    SVS_NOINLINE static float compute(
        const float* table,
        const code_type* codes,
        size_t num_subspaces,
        size_t num_centroids
    ) {
        return table_lookup_sum_scalar(table, codes, num_subspaces, num_centroids);
    }

    SVS_NOINLINE static float compute_f16(
        const Float16* table,
        const code_type* codes,
        size_t num_subspaces,
        size_t num_centroids
    ) {
        return table_lookup_sum_scalar_f16(table, codes, num_subspaces, num_centroids);
    }

    SVS_NOINLINE static float compute_u8(
        const std::uint8_t* table,
        const float* scale,
        const code_type* codes,
        size_t num_subspaces,
        size_t num_centroids
    ) {
        return table_lookup_sum_scalar_u8(
            table, scale, codes, num_subspaces, num_centroids
        );
    }
};

#if defined(__x86_64__)
SVS_VALIDATE_BOOL_ENV(SVS_AVX512_F)
#if SVS_AVX512_F

template <typename Unused> struct PQTableLookupImpl<AVX_AVAILABILITY::AVX512, Unused> {
    // Gather throughput bounds this loop: four accumulators plus a code-row prefetch
    // measured slower at every size in pq_benchmark.cpp, so it keeps one accumulator.
    SVS_NOINLINE static float compute(
        const float* table,
        const code_type* codes,
        size_t num_subspaces,
        size_t num_centroids
    ) {
        const __m512i stride = _mm512_set1_epi32(static_cast<int>(num_centroids));
        const __m512i lane_iota =
            _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
        __m512 acc0 = _mm512_setzero_ps();

        size_t sp = 0;
        for (; sp + 16 <= num_subspaces; sp += 16) {
            acc0 = _mm512_add_ps(acc0, block_f32(table, codes, sp, stride, lane_iota));
        }

        float sum = _mm512_reduce_add_ps(acc0);
        for (; sp < num_subspaces; ++sp) {
            sum += table[sp * num_centroids + codes[sp]];
        }
        return sum;
    }

    // fp16 table: the gather reads 4 bytes at a 2-byte stride (two adjacent fp16 entries)
    // and keeps only the low 16 bits, so the table buffer must have one fp16 of padding
    // past the last valid entry (`QuantizedTable` allocates it) to avoid an out-of-bounds
    // read on the final lane.
    SVS_NOINLINE static float compute_f16(
        const Float16* table,
        const code_type* codes,
        size_t num_subspaces,
        size_t num_centroids
    ) {
        const __m512i stride = _mm512_set1_epi32(static_cast<int>(num_centroids));
        const __m512i lane_iota =
            _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
        __m512 acc0 = _mm512_setzero_ps();
        const auto* table_raw = reinterpret_cast<const std::uint16_t*>(table);

        size_t sp = 0;
        for (; sp + 16 <= num_subspaces; sp += 16) {
            acc0 = _mm512_add_ps(acc0, block_f16(table_raw, codes, sp, stride, lane_iota));
        }

        float sum = _mm512_reduce_add_ps(acc0);
        for (; sp < num_subspaces; ++sp) {
            sum += float{table[sp * num_centroids + codes[sp]]};
        }
        return sum;
    }

    // uint8 table: byte-gather trick (4-byte dword at 1-byte stride, masked to the low
    // byte), scaled per subspace by a plain (non-gathered) vector load since `scale` is
    // indexed by subspace alone. Same padding requirement as the fp16 path.
    SVS_NOINLINE static float compute_u8(
        const std::uint8_t* table,
        const float* scale,
        const code_type* codes,
        size_t num_subspaces,
        size_t num_centroids
    ) {
        const __m512i stride = _mm512_set1_epi32(static_cast<int>(num_centroids));
        const __m512i lane_iota =
            _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
        const __m512i byte_mask = _mm512_set1_epi32(0xFF);
        __m512 acc0 = _mm512_setzero_ps();

        size_t sp = 0;
        for (; sp + 16 <= num_subspaces; sp += 16) {
            __m512i sp_idx =
                _mm512_add_epi32(_mm512_set1_epi32(static_cast<int>(sp)), lane_iota);
            __m128i raw_codes =
                _mm_loadu_si128(reinterpret_cast<const __m128i*>(codes + sp));
            __m512i code_idx = _mm512_cvtepu8_epi32(raw_codes);
            __m512i flat_idx =
                _mm512_add_epi32(_mm512_mullo_epi32(sp_idx, stride), code_idx);
            __m512i raw =
                _mm512_and_epi32(_mm512_i32gather_epi32(flat_idx, table, 1), byte_mask);
            __m512 vals = _mm512_cvtepi32_ps(raw);
            __m512 scales = _mm512_loadu_ps(scale + sp);
            acc0 = _mm512_fmadd_ps(vals, scales, acc0);
        }

        float sum = _mm512_reduce_add_ps(acc0);
        for (; sp < num_subspaces; ++sp) {
            sum += static_cast<float>(table[sp * num_centroids + codes[sp]]) * scale[sp];
        }
        return sum;
    }

  private:
    static __m512 block_f32(
        const float* table,
        const code_type* codes,
        size_t sp,
        __m512i stride,
        __m512i lane_iota
    ) {
        __m512i sp_idx =
            _mm512_add_epi32(_mm512_set1_epi32(static_cast<int>(sp)), lane_iota);
        __m128i raw_codes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(codes + sp));
        __m512i code_idx = _mm512_cvtepu8_epi32(raw_codes);
        __m512i flat_idx = _mm512_add_epi32(_mm512_mullo_epi32(sp_idx, stride), code_idx);
        return _mm512_i32gather_ps(flat_idx, table, 4);
    }

    static __m512 block_f16(
        const std::uint16_t* table_raw,
        const code_type* codes,
        size_t sp,
        __m512i stride,
        __m512i lane_iota
    ) {
        __m512i sp_idx =
            _mm512_add_epi32(_mm512_set1_epi32(static_cast<int>(sp)), lane_iota);
        __m128i raw_codes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(codes + sp));
        __m512i code_idx = _mm512_cvtepu8_epi32(raw_codes);
        __m512i flat_idx = _mm512_add_epi32(_mm512_mullo_epi32(sp_idx, stride), code_idx);
        // Each gathered dword holds the target fp16 in its low 16 bits (the gather
        // scale of 2 addresses by fp16 element, reading 2 bytes beyond it); truncating
        // down to 16 bits (vpmovdw) packs exactly those low halves, ready for
        // vcvtph2ps's half-to-float widen with no scalar extraction step.
        __m512i gathered = _mm512_i32gather_epi32(flat_idx, table_raw, 2);
        __m256i packed = _mm512_cvtepi32_epi16(gathered);
        return _mm512_cvtph_ps(packed);
    }
};

#endif // SVS_AVX512_F

SVS_VALIDATE_BOOL_ENV(SVS_AVX2)
#if !SVS_AVX512_F && SVS_AVX2

// Needs F16C and FMA from avx2.cpp's `-march=haswell`. On SPR, f32/u8 gathers beat scalar
// loads (u8 1.3x at 112 threads); for f16, scalar loads beat the gather 1.4x on one core.
template <typename Unused> struct PQTableLookupImpl<AVX_AVAILABILITY::AVX2, Unused> {
    SVS_NOINLINE static float compute(
        const float* table,
        const code_type* codes,
        size_t num_subspaces,
        size_t num_centroids
    ) {
        const __m256i row_offsets = lane_row_offsets(num_centroids);
        __m256 acc = _mm256_setzero_ps();

        size_t sp = 0;
        for (; sp + 8 <= num_subspaces; sp += 8) {
            __m256i idx = _mm256_add_epi32(row_offsets, load_codes(codes + sp));
            acc =
                _mm256_add_ps(acc, _mm256_i32gather_ps(table + sp * num_centroids, idx, 4));
        }

        float sum = reduce_add(acc);
        for (; sp < num_subspaces; ++sp) {
            sum += table[sp * num_centroids + codes[sp]];
        }
        return sum;
    }

    SVS_NOINLINE static float compute_f16(
        const Float16* table,
        const code_type* codes,
        size_t num_subspaces,
        size_t num_centroids
    ) {
        const auto* table_raw = reinterpret_cast<const std::uint16_t*>(table);
        __m256 acc = _mm256_setzero_ps();

        size_t sp = 0;
        for (; sp + 8 <= num_subspaces; sp += 8) {
            __m128i halves = load_halves(
                table_raw + sp * num_centroids,
                codes + sp,
                num_centroids,
                std::make_index_sequence<8>{}
            );
            acc = _mm256_add_ps(acc, _mm256_cvtph_ps(halves));
        }

        float sum = reduce_add(acc);
        for (; sp < num_subspaces; ++sp) {
            sum += float{table[sp * num_centroids + codes[sp]]};
        }
        return sum;
    }

    SVS_NOINLINE static float compute_u8(
        const std::uint8_t* table,
        const float* scale,
        const code_type* codes,
        size_t num_subspaces,
        size_t num_centroids
    ) {
        const __m256i row_offsets = lane_row_offsets(num_centroids);
        const __m256i byte_mask = _mm256_set1_epi32(0xFF);
        __m256 acc = _mm256_setzero_ps();

        size_t sp = 0;
        for (; sp + 8 <= num_subspaces; sp += 8) {
            __m256i idx = _mm256_add_epi32(row_offsets, load_codes(codes + sp));
            const auto* base = reinterpret_cast<const int*>(table + sp * num_centroids);
            __m256i raw = _mm256_and_si256(_mm256_i32gather_epi32(base, idx, 1), byte_mask);
            acc =
                _mm256_fmadd_ps(_mm256_cvtepi32_ps(raw), _mm256_loadu_ps(scale + sp), acc);
        }

        float sum = reduce_add(acc);
        for (; sp < num_subspaces; ++sp) {
            sum += static_cast<float>(table[sp * num_centroids + codes[sp]]) * scale[sp];
        }
        return sum;
    }

  private:
    // Offsets are relative to the block's first row, so 32-bit lanes never overflow
    // however large `num_subspaces * num_centroids` gets.
    static __m256i lane_row_offsets(size_t num_centroids) {
        return _mm256_mullo_epi32(
            _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7),
            _mm256_set1_epi32(static_cast<int>(num_centroids))
        );
    }

    static __m256i load_codes(const code_type* codes) {
        return _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(codes))
        );
    }

    template <size_t... Lane>
    static __m128i load_halves(
        const std::uint16_t* rows,
        const code_type* codes,
        size_t num_centroids,
        std::index_sequence<Lane...> /*lanes*/
    ) {
        __m128i v = _mm_setzero_si128();
        ((v = _mm_insert_epi16(v, rows[Lane * num_centroids + codes[Lane]], Lane)), ...);
        return v;
    }

    static float reduce_add(__m256 v) {
        __m128 x = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
        x = _mm_add_ps(x, _mm_movehl_ps(x, x));
        x = _mm_add_ss(x, _mm_movehdup_ps(x));
        return _mm_cvtss_f32(x);
    }
};

#endif // !SVS_AVX512_F && SVS_AVX2
#endif // defined(__x86_64__)

#if defined(__x86_64__)
extern template struct PQTableLookupImpl<AVX_AVAILABILITY::AVX512>;
extern template struct PQTableLookupImpl<AVX_AVAILABILITY::AVX2>;
#endif

// Single place that maps the running CPU to a kernel level; `f` receives an empty
// `PQTableLookupImpl<level>` and calls the static member it needs.
template <typename F> float dispatch_table_lookup(F&& f) {
#if defined(__x86_64__)
    if (svs::detail::avx_runtime_flags.is_avx512f_supported()) {
        return f(PQTableLookupImpl<AVX_AVAILABILITY::AVX512>{});
    }
    if (svs::detail::avx_runtime_flags.is_avx2_supported()) {
        return f(PQTableLookupImpl<AVX_AVAILABILITY::AVX2>{});
    }
#endif
    return f(PQTableLookupImpl<AVX_AVAILABILITY::NONE>{});
}

inline float table_lookup_sum(
    const float* table, const code_type* codes, size_t num_subspaces, size_t num_centroids
) {
    return dispatch_table_lookup([&](auto impl) {
        return decltype(impl)::compute(table, codes, num_subspaces, num_centroids);
    });
}

// Kept only so the "AVX-512 kernel matches scalar" unit test can still call the AVX-512
// path by name directly, bypassing runtime dispatch.
#if defined(__x86_64__)
inline float table_lookup_sum_avx512(
    const float* table, const code_type* codes, size_t num_subspaces, size_t num_centroids
) {
    return PQTableLookupImpl<AVX_AVAILABILITY::AVX512>::compute(
        table, codes, num_subspaces, num_centroids
    );
}
#endif

inline float table_lookup_sum_f16(
    const Float16* table, const code_type* codes, size_t num_subspaces, size_t num_centroids
) {
    return dispatch_table_lookup([&](auto impl) {
        return decltype(impl)::compute_f16(table, codes, num_subspaces, num_centroids);
    });
}

inline float table_lookup_sum_u8(
    const std::uint8_t* table,
    const float* scale,
    const code_type* codes,
    size_t num_subspaces,
    size_t num_centroids
) {
    return dispatch_table_lookup([&](auto impl) {
        return decltype(impl
        )::compute_u8(table, scale, codes, num_subspaces, num_centroids);
    });
}

// Per-core L2 size in bytes, or 1 MiB if the host does not report one (`sysconf`
// returns -1 on a kernel/libc that lacks `_SC_LEVEL2_CACHE_SIZE`, e.g. non-Linux).
inline size_t l2_cache_bytes_per_core() {
#if defined(_SC_LEVEL2_CACHE_SIZE)
    long sz = sysconf(_SC_LEVEL2_CACHE_SIZE);
    if (sz > 0) {
        return static_cast<size_t>(sz);
    }
#endif
    return size_t{1} << 20;
}

// Bytes a table of `type` occupies for `num_subspaces * num_centroids` entries,
// including the uint8 path's per-subspace scale array.
inline size_t table_type_bytes(TableType type, size_t num_subspaces, size_t num_centroids) {
    size_t entries = num_subspaces * num_centroids;
    switch (type) {
        case TableType::Float32:
            return entries * sizeof(float);
        case TableType::Float16:
            return entries * sizeof(Float16);
        case TableType::UInt8:
            return entries * sizeof(code_type) + num_subspaces * sizeof(float);
        case TableType::Auto:
            break;
    }
    throw ANNEXCEPTION("Unreachable: table_type_bytes called with TableType::Auto!");
}

// Picks the widest table representation (fp32, then fp16, then uint8) whose bytes fit
// `budget_bytes`, falling back to uint8 (the narrowest) when even that does not fit:
// a table that spills L2 sends every subsequent gather to DRAM under full-socket load,
// so narrower is still better than spilling. Takes an explicit budget so it is
// deterministic in tests; the runtime entry point below supplies the real one.
inline TableType
resolve_auto_table_type(size_t num_subspaces, size_t num_centroids, size_t budget_bytes) {
    if (table_type_bytes(TableType::Float32, num_subspaces, num_centroids) <=
        budget_bytes) {
        return TableType::Float32;
    }
    if (table_type_bytes(TableType::Float16, num_subspaces, num_centroids) <=
        budget_bytes) {
        return TableType::Float16;
    }
    return TableType::UInt8;
}

// Runtime `Auto` rule: budget is half the per-core L2, because the table shares L2 with
// the graph-node and code-row working set under full-socket load.
inline TableType resolve_auto_table_type(size_t num_subspaces, size_t num_centroids) {
    return resolve_auto_table_type(
        num_subspaces, num_centroids, l2_cache_bytes_per_core() / 2
    );
}

} // namespace detail

/// @brief K-means algorithm used to train each subspace's codebook.
enum class PQTrainer { EMeans, Lloyd };

/// @brief Parameters controlling per-subspace k-means training.
struct PQTrainingParameters {
    /// K-means algorithm for each subspace's codebook.
    PQTrainer trainer = PQTrainer::EMeans;
    /// E-means settings; read only when `trainer` is `PQTrainer::EMeans`.
    kmeans::EMeansParameters emeans{};
    /// Lloyd iterations per subspace; read only when `trainer` is `PQTrainer::Lloyd`.
    size_t num_iterations = 25;
    /// Minibatch size passed to the Lloyd trainer; read only for `PQTrainer::Lloyd`.
    size_t minibatch_size = 1 << 16;
    /// How many whole vectors to sample once, up front, for all subspaces.
    size_t max_training_vectors = 1 << 17;
    /// RNG seed; subspace `i` derives its own stream as `seed + 1 + i`.
    size_t seed = 0xc0ffee;
};

inline constexpr std::string_view pq_codebooks_serialization_schema = "pq_codebooks";
inline constexpr lib::Version pq_codebooks_save_version = lib::Version(0, 0, 0);

/// @brief Trained PQ codebooks: `num_subspaces` groups of up to 256 centroids, each
/// `subspace_width` dimensions wide. Row `subspace * num_centroids + code` of the
/// backing dataset is the centroid for `code` in `subspace`.
class Codebooks {
  public:
    Codebooks() = default;

    Codebooks(data::SimpleData<float> centroids, size_t num_subspaces, size_t num_centroids)
        : centroids_{std::move(centroids)}
        , num_subspaces_{num_subspaces}
        , num_centroids_{num_centroids} {
        if (num_subspaces_ * num_centroids_ != centroids_.size()) {
            throw ANNEXCEPTION(
                "Codebook row count {} does not match num_subspaces ({}) * num_centroids "
                "({})!",
                centroids_.size(),
                num_subspaces_,
                num_centroids_
            );
        }
    }

    size_t num_subspaces() const { return num_subspaces_; }
    size_t num_centroids() const { return num_centroids_; }
    size_t subspace_width() const { return centroids_.dimensions(); }
    size_t dimensions() const { return num_subspaces_ * subspace_width(); }

    std::span<const float> centroid(size_t subspace, code_type code) const {
        return centroids_.get_datum(subspace * num_centroids_ + code);
    }

    /// @brief Build the per-query lookup table used by the asymmetric distance: for each
    /// subspace and centroid, the partial L2 or inner-product contribution of that
    /// centroid against `query`. `table` is resized to `num_subspaces() * num_centroids()`.
    template <typename Distance, typename T>
    void build_table(
        const Distance& distance, std::span<const T> query, std::vector<float>& table
    ) const {
        size_t ns = num_subspaces_;
        size_t nc = num_centroids_;
        size_t w = subspace_width();
        table.resize(ns * nc);

        std::vector<float> qf(w);
        for (size_t sp = 0; sp < ns; ++sp) {
            auto src = query.subspan(sp * w, w);
            std::transform(src.begin(), src.end(), qf.begin(), [](T v) {
                return static_cast<float>(v);
            });
            for (size_t c = 0; c < nc; ++c) {
                table[sp * nc + c] = distance::compute(
                    distance, std::span<const float>(qf), centroid(sp, c)
                );
            }
        }
    }

    static constexpr lib::Version save_version = pq_codebooks_save_version;
    static constexpr std::string_view serialization_schema =
        pq_codebooks_serialization_schema;
    lib::SaveTable save(const lib::SaveContext& ctx) const {
        return lib::SaveTable(
            serialization_schema,
            save_version,
            {SVS_LIST_SAVE_(centroids, ctx),
             {"num_subspaces", lib::save(num_subspaces_)},
             {"num_centroids", lib::save(num_centroids_)}}
        );
    }

    template <typename... Args>
    static Codebooks load(const lib::LoadTable& table, Args&&... args) {
        return Codebooks{
            SVS_LOAD_MEMBER_AT_(table, centroids, std::forward<Args>(args)...),
            lib::load_at<size_t>(table, "num_subspaces"),
            lib::load_at<size_t>(table, "num_centroids")};
    }

    // Single-stream save/load: a Vamana/flat index type-erases over its data type, so
    // every data type must support `save(ostream&)`, not just the directory format above.
    lib::SaveTable metadata() const {
        return lib::SaveTable(
            serialization_schema,
            save_version,
            {{"centroids", lib::detail::exit_hook(centroids_.metadata())},
             {"num_subspaces", lib::save(num_subspaces_)},
             {"num_centroids", lib::save(num_centroids_)}}
        );
    }

    void save(std::ostream& os) const { centroids_.save(os); }

    template <typename... Args>
    static Codebooks
    load(const lib::ContextFreeLoadTable& table, std::istream& is, Args&&... args) {
        return Codebooks{
            SVS_LOAD_MEMBER_AT_(table, centroids, is, std::forward<Args>(args)...),
            lib::load_at<size_t>(table, "num_subspaces"),
            lib::load_at<size_t>(table, "num_centroids")};
    }

  private:
    data::SimpleData<float> centroids_;
    size_t num_subspaces_ = 0;
    size_t num_centroids_ = 0;
};

namespace detail {

// A random sample of whole vectors, reused to train every subspace so subspaces are
// trained against the same rows.
template <data::ImmutableMemoryDataset Dataset, threads::ThreadPool Pool>
data::SimpleData<float> sample_training_set(
    const Dataset& data, size_t num_training, std::mt19937& rng, Pool& threadpool
) {
    std::vector<size_t> ids(num_training);
    return svs::kmeans::make_training_set<float, Dataset, lib::Allocator<float>>(
        data, ids, num_training, rng, threadpool
    );
}

// Shared by both trainers so each subspace starts from the same centroids and rng state.
struct SubspaceProblem {
    data::SimpleData<float> sub_train;
    data::SimpleData<float> initial;
    std::mt19937 rng;
};

template <threads::ThreadPool Pool>
SubspaceProblem make_subspace_problem(
    const data::SimpleData<float>& sample,
    size_t subspace,
    size_t width,
    size_t num_centroids,
    const PQTrainingParameters& params,
    Pool& inner_pool
) {
    size_t num_training = sample.size();
    data::SimpleData<float> sub_train{num_training, width};
    for (size_t i = 0; i < num_training; ++i) {
        sub_train.set_datum(i, sample.get_datum(i).subspan(subspace * width, width));
    }

    std::mt19937 local_rng(params.seed + 1 + subspace);
    std::vector<size_t> cids(num_centroids);
    auto centroids = svs::kmeans::init_centroids<float>(
        sub_train, cids, num_centroids, local_rng, inner_pool
    );
    return SubspaceProblem{std::move(sub_train), std::move(centroids), local_rng};
}

inline void store_subspace_codebook(
    const data::SimpleData<float>& trained,
    size_t subspace,
    size_t num_centroids,
    data::SimpleData<float>& codebook_out
) {
    for (size_t c = 0; c < num_centroids; ++c) {
        codebook_out.set_datum(subspace * num_centroids + c, trained.get_datum(c));
    }
}

// Both trainers are always L2, per Jegou et al. 2011: the per-subspace quantizer
// minimizes residual error, independent of the whole-vector metric.
inline void train_subspace_lloyd(
    const data::SimpleData<float>& sample,
    size_t subspace,
    size_t width,
    size_t num_centroids,
    const PQTrainingParameters& params,
    data::SimpleData<float>& codebook_out
) {
    auto inner_pool = threads::as_threadpool(1);
    auto problem =
        make_subspace_problem(sample, subspace, width, num_centroids, params, inner_pool);

    size_t minibatch = std::min(params.minibatch_size, sample.size());
    auto matmul = data::SimpleData<float>{minibatch, num_centroids};
    auto distance = distance::DistanceL2{};
    auto timer = lib::Timer{};
    auto trained_params =
        svs::kmeans::KMeansTrainingParameters{params.num_iterations, minibatch};
    auto trained = svs::kmeans::kmeans_training(
        trained_params,
        problem.sub_train,
        distance,
        problem.initial,
        matmul,
        problem.rng,
        inner_pool,
        timer
    );
    store_subspace_codebook(trained, subspace, num_centroids, codebook_out);
}

inline void train_subspace_emeans(
    const data::SimpleData<float>& sample,
    size_t subspace,
    size_t width,
    size_t num_centroids,
    const PQTrainingParameters& params,
    data::SimpleData<float>& codebook_out
) {
    auto inner_pool = threads::as_threadpool(1);
    auto problem =
        make_subspace_problem(sample, subspace, width, num_centroids, params, inner_pool);
    auto timer = lib::Timer{};
    auto emeans_params = params.emeans;
    emeans_params.compute_objective = false;
    auto trained = svs::kmeans::emeans_train(
        emeans_params,
        problem.sub_train,
        std::move(problem.initial),
        problem.rng,
        inner_pool,
        timer
    );
    store_subspace_codebook(trained.centroids, subspace, num_centroids, codebook_out);
}

// `train_codebooks` clamps `num_centroids` to the sample size, which emeans_train requires.
inline void train_subspace(
    const data::SimpleData<float>& sample,
    size_t subspace,
    size_t width,
    size_t num_centroids,
    const PQTrainingParameters& params,
    data::SimpleData<float>& codebook_out
) {
    if (params.trainer == PQTrainer::Lloyd) {
        train_subspace_lloyd(sample, subspace, width, num_centroids, params, codebook_out);
    } else {
        train_subspace_emeans(sample, subspace, width, num_centroids, params, codebook_out);
    }
}

} // namespace detail

/// @brief Train PQ codebooks on `data`: `dimensions() / subspace_width` subspaces, each
/// quantized to `num_centroids` centroids (clamped to the training sample size and to
/// `max_centroids_per_subspace`).
template <data::ImmutableMemoryDataset Dataset, threads::ThreadPool Pool>
Codebooks train_codebooks(
    const Dataset& data,
    size_t subspace_width,
    size_t num_centroids,
    Pool& threadpool,
    const PQTrainingParameters& params = {}
) {
    size_t dims = data.dimensions();
    if (subspace_width == 0 || dims % subspace_width != 0) {
        throw ANNEXCEPTION(
            "Dataset dimensionality {} is not a multiple of subspace width {}!",
            dims,
            subspace_width
        );
    }
    num_centroids = std::min(num_centroids, max_centroids_per_subspace);
    size_t num_subspaces = dims / subspace_width;
    size_t num_training = std::min({data.size(), params.max_training_vectors});
    num_centroids = std::min(num_centroids, num_training);
    if (num_centroids == 0) {
        throw ANNEXCEPTION("Cannot train PQ codebooks: no training vectors available!");
    }

    std::mt19937 rng(params.seed);
    auto sample = detail::sample_training_set(data, num_training, rng, threadpool);

    data::SimpleData<float> centroids{num_subspaces * num_centroids, subspace_width};
    threads::parallel_for(
        threadpool,
        threads::StaticPartition{num_subspaces},
        [&](const auto& indices, uint64_t /*tid*/) {
            for (auto sp : indices) {
                detail::train_subspace(
                    sample, sp, subspace_width, num_centroids, params, centroids
                );
            }
        }
    );

    return Codebooks{std::move(centroids), num_subspaces, num_centroids};
}

/// @brief Encode `data` against `codebooks`: for each vector and subspace, the id of the
/// nearest centroid (L2), matching the metric `train_codebooks` trains with.
template <data::ImmutableMemoryDataset Dataset, threads::ThreadPool Pool>
data::SimpleData<code_type>
encode(const Dataset& data, const Codebooks& codebooks, Pool& threadpool) {
    if (data.dimensions() != codebooks.dimensions()) {
        throw ANNEXCEPTION(
            "Dataset dimensionality {} does not match codebook dimensionality {}!",
            data.dimensions(),
            codebooks.dimensions()
        );
    }
    size_t ns = codebooks.num_subspaces();
    size_t w = codebooks.subspace_width();
    size_t nc = codebooks.num_centroids();
    data::SimpleData<code_type> codes{data.size(), ns};

    threads::parallel_for(
        threadpool,
        threads::StaticPartition{data.size()},
        [&](const auto& indices, uint64_t /*tid*/) {
            std::vector<code_type> buffer(ns);
            for (auto i : indices) {
                auto datum = data.get_datum(i);
                for (size_t sp = 0; sp < ns; ++sp) {
                    auto slice = datum.subspan(sp * w, w);
                    float best_dist = std::numeric_limits<float>::max();
                    code_type best = 0;
                    for (size_t c = 0; c < nc; ++c) {
                        float d = distance::compute(
                            distance::DistanceL2{}, slice, codebooks.centroid(sp, c)
                        );
                        if (d < best_dist) {
                            best_dist = d;
                            best = lib::narrow_cast<code_type>(c);
                        }
                    }
                    buffer[sp] = best;
                }
                codes.set_datum(i, buffer);
            }
        }
    );
    return codes;
}

/// @brief A per-query lookup table in one of `TableType`'s representations, plus the
/// lookup-sum over a code sequence. `AsymmetricDistance` owns one of these instead of a
/// bare `std::vector<float>`, so the representation (fp32 by default, or whatever
/// `AsymmetricDistance` was constructed with) is chosen once per `fix_argument` call
/// rather than baked into the type.
class QuantizedTable {
  public:
    // `type` must already be a literal type (`Float32`/`Float16`/`UInt8`); callers
    // resolve `Auto` first, since the resolution needs the codebook shape this function
    // already has but a caller holding only a `TableType` may not.
    template <typename Distance, typename T>
    void build(
        const Codebooks& codebooks,
        const Distance& distance,
        std::span<const T> query,
        TableType type
    ) {
        type_ = type;
        ns_ = codebooks.num_subspaces();
        nc_ = codebooks.num_centroids();
        codebooks.build_table(distance, query, f32_);
        switch (type_) {
            case TableType::Float32:
                break;
            case TableType::Float16:
                quantize_f16();
                break;
            case TableType::UInt8:
                quantize_u8();
                break;
            case TableType::Auto:
                throw ANNEXCEPTION("Unreachable: QuantizedTable::build got TableType::Auto!"
                );
        }
    }

    float compute(std::span<const code_type> codes) const {
        switch (type_) {
            case TableType::Float32:
                return detail::table_lookup_sum(f32_.data(), codes.data(), ns_, nc_);
            case TableType::Float16:
                return detail::table_lookup_sum_f16(f16_.data(), codes.data(), ns_, nc_) *
                       f16_scale_;
            case TableType::UInt8:
                return detail::table_lookup_sum_u8(
                           u8_.data(), scale_.data(), codes.data(), ns_, nc_
                       ) +
                       bias_total_;
            case TableType::Auto:
                break;
        }
        throw ANNEXCEPTION("Unreachable: unknown PQ table type!");
    }

  private:
    // The AVX-512 and AVX2 f16/u8 gathers read a 4-byte dword at a sub-4-byte stride, so
    // the last valid lane's read runs past the logical end of the table; this padding
    // keeps that inside the allocation. See `PQTableLookupImpl::compute_f16`/`compute_u8`.
    static constexpr size_t f16_padding = 1;
    static constexpr size_t u8_padding = 4;

    // Unscaled entries above fp16's 65504 (unnormalized data) become inf or NaN codes. A
    // power-of-two scale only shifts the exponent, so it costs no mantissa precision.
    void quantize_f16() {
        constexpr float f16_max = 65504.0F;
        size_t n = ns_ * nc_;
        float max_abs = 0.0F;
        for (size_t i = 0; i < n; ++i) {
            max_abs = std::max(max_abs, std::abs(f32_[i]));
        }
        int exponent = 0;
        while (std::isfinite(max_abs) && std::ldexp(max_abs, -exponent) > f16_max) {
            ++exponent;
        }
        f16_scale_ = std::ldexp(1.0F, exponent);
        f16_.assign(n + f16_padding, Float16(0.0F));
        for (size_t i = 0; i < n; ++i) {
            f16_[i] = Float16(std::ldexp(f32_[i], -exponent));
        }
    }

    // Faiss/ScaNN-style 8-bit LUT: per-subspace (scale, min), not a single global pair,
    // so each subspace's dynamic range is quantized independently. Reconstruction is
    // `code * scale[sp] + min[sp]`; `min[sp]` doesn't depend on the chosen code, so its
    // sum across subspaces is a per-query constant folded into `bias_total_` once here
    // rather than re-added inside the hot gather loop.
    void quantize_u8() {
        u8_.assign(ns_ * nc_ + u8_padding, code_type{0});
        scale_.assign(ns_, 0.0F);
        bias_total_ = 0.0F;
        for (size_t sp = 0; sp < ns_; ++sp) {
            float lo = std::numeric_limits<float>::max();
            float hi = std::numeric_limits<float>::lowest();
            for (size_t c = 0; c < nc_; ++c) {
                float v = f32_[sp * nc_ + c];
                lo = std::min(lo, v);
                hi = std::max(hi, v);
            }
            float range = hi - lo;
            float s = range > 0.0F ? range / 255.0F : 1.0F;
            scale_[sp] = s;
            bias_total_ += lo;
            for (size_t c = 0; c < nc_; ++c) {
                float q = (f32_[sp * nc_ + c] - lo) / s;
                int qi = std::clamp(static_cast<int>(q + 0.5F), 0, 255);
                u8_[sp * nc_ + c] = static_cast<code_type>(qi);
            }
        }
    }

    TableType type_ = TableType::Float32;
    size_t ns_ = 0;
    size_t nc_ = 0;
    std::vector<float> f32_;
    std::vector<Float16> f16_;
    float f16_scale_ = 1.0F;
    std::vector<code_type> u8_;
    std::vector<float> scale_;
    float bias_total_ = 0.0F;
};

/// @brief Asymmetric distance: builds a per-query lookup table in `fix_argument`, then
/// sums table entries over a code sequence in `compute`. `MetricDistance` is the plain
/// (uncompressed) distance whose per-subspace contribution the table stores.
template <typename MetricDistance> class AsymmetricDistance {
  public:
    using compare = distance::compare_t<MetricDistance>;
    static constexpr bool implicit_broadcast = false;
    static constexpr bool must_fix_argument = true;

    // The benchmark found no speed gain from fp16 or uint8 tables at any size tried, and
    // uint8 adds up to 10% relative distance error, so the default is always fp32; pass
    // `table_type` explicitly to opt into fp16 or uint8.
    explicit AsymmetricDistance(
        const Codebooks& codebooks, TableType table_type = TableType::Float32
    )
        : codebooks_{&codebooks}
        , table_type_{table_type} {}

    AsymmetricDistance shallow_copy() const {
        return AsymmetricDistance(*codebooks_, table_type_);
    }

    // Returns the configured type, which may be `Auto`; see `resolved_table_type` for
    // what a query actually builds.
    TableType table_type() const { return table_type_; }

    // The literal type `fix_argument` resolves `Auto` to for this codebook shape;
    // identical to `table_type()` when the configured type is already literal.
    TableType resolved_table_type() const {
        return table_type_ == TableType::Auto
                   ? detail::resolve_auto_table_type(
                         codebooks_->num_subspaces(), codebooks_->num_centroids()
                     )
                   : table_type_;
    }

    template <typename T> void fix_argument(const std::span<T>& query) {
        table_.build(
            *codebooks_, MetricDistance{}, std::span<const T>(query), resolved_table_type()
        );
    }

    template <typename T>
    float compute(const T& codes) const
        requires(lib::is_spanlike_v<T>)
    {
        return table_.compute(std::span<const code_type>(codes.data(), codes.size()));
    }

  private:
    const Codebooks* codebooks_;
    TableType table_type_;
    QuantizedTable table_;
};

using PQEuclidean = AsymmetricDistance<distance::DistanceL2>;
using PQInnerProduct = AsymmetricDistance<distance::DistanceIP>;

namespace detail {

template <typename T, typename ElementType> struct AsymmetricFor;
template <typename ElementType> struct AsymmetricFor<distance::DistanceL2, ElementType> {
    using type = PQEuclidean;
};
template <typename ElementType> struct AsymmetricFor<distance::DistanceIP, ElementType> {
    using type = PQInnerProduct;
};

template <typename T, typename = void> struct pq_data_trait : std::false_type {};
template <typename T>
struct pq_data_trait<T, std::void_t<decltype(T::uses_pq_data)>>
    : std::bool_constant<T::uses_pq_data> {};
template <typename T> inline constexpr bool pq_data_trait_v = pq_data_trait<T>::value;

} // namespace detail

template <typename Distance, typename ElementType>
using asymmetric_distance_t = typename detail::AsymmetricFor<Distance, ElementType>::type;

template <typename T>
concept IsPQData = detail::pq_data_trait_v<T>;

/// @brief A reference decoder: reconstructs the fp32 vector a code sequence stands for.
/// Used by Vamana's `reconstruct` extension point, exactly like `scalar::Decompressor`.
class Decoder {
  public:
    explicit Decoder(const Codebooks& codebooks)
        : codebooks_{&codebooks}
        , buffer_(codebooks.dimensions()) {}

    template <typename T> std::span<const float> operator()(const T& codes) {
        size_t w = codebooks_->subspace_width();
        for (size_t sp = 0; sp < codebooks_->num_subspaces(); ++sp) {
            auto centroid = codebooks_->centroid(sp, codes[sp]);
            std::copy(centroid.begin(), centroid.end(), buffer_.begin() + sp * w);
        }
        return lib::as_const_span(buffer_);
    }

  private:
    const Codebooks* codebooks_;
    std::vector<float> buffer_;
};

class DecodeAccessor {
  public:
    template <IsPQData Data>
    explicit DecodeAccessor(const Data& data)
        : decoder_{data.get_codebooks()} {}

    template <IsPQData Data> std::span<const float> operator()(const Data& data, size_t i) {
        return decoder_(data.get_datum(i));
    }

  private:
    Decoder decoder_;
};

inline constexpr std::string_view pq_dataset_serialization_schema = "pq_dataset";
inline constexpr lib::Version pq_dataset_save_version = lib::Version(0, 0, 0);

/// @brief A PQ-compressed dataset: one `code_type` per subspace, plus the shared
/// codebooks. Mirrors `scalar::SQDataset`'s shape (storage type, distance overloads,
/// save/load) so it plugs into the same Vamana and flat extension points.
template <size_t Extent = svs::Dynamic, typename Alloc = lib::Allocator<code_type>>
class PQDataset {
  public:
    constexpr static size_t extent = Extent;
    constexpr static bool uses_pq_data = true;

    using allocator_type = Alloc;
    using element_type = code_type;
    using data_type = data::SimpleData<code_type, Extent, allocator_type>;
    using const_value_type = typename data_type::const_value_type;
    using value_type = typename data_type::value_type;

    using lib_alloc_data_type = PQDataset<Extent, lib::Allocator<code_type>>;
    using lib_blocked_alloc_data_type =
        PQDataset<Extent, data::Blocked<lib::Allocator<code_type>>>;

    PQDataset(data_type codes, Codebooks codebooks)
        : codebooks_{std::move(codebooks)}
        , codes_{std::move(codes)} {}

    size_t size() const { return codes_.size(); }
    size_t dimensions() const { return codebooks_.dimensions(); }
    size_t element_size() const { return sizeof(element_type) * codes_.dimensions(); }

    const Codebooks& get_codebooks() const { return codebooks_; }

    // Search-time only: not part of the save format, so codes saved before this setting
    // existed still load, and reloading never silently changes which table a query gets.
    TableType table_type() const { return table_type_; }
    void set_table_type(TableType type) { table_type_ = type; }

    const_value_type get_datum(size_t i) const { return codes_.get_datum(i); }
    value_type get_datum(size_t i) { return codes_.get_datum(i); }

    template <typename U, size_t N> void set_datum(size_t i, std::span<U, N> datum) {
        codes_.set_datum(i, datum);
    }

    std::vector<float> decompress_datum(size_t i) const {
        Decoder decode{codebooks_};
        auto decoded = decode(get_datum(i));
        return std::vector<float>(decoded.begin(), decoded.end());
    }

    DecodeAccessor decompressor() const { return DecodeAccessor{*this}; }

    template <data::ImmutableMemoryDataset Dataset, threads::ThreadPool Pool>
    static PQDataset compress(
        const Dataset& data,
        size_t subspace_width,
        size_t num_centroids,
        Pool& threadpool,
        const allocator_type& allocator = {},
        const PQTrainingParameters& params = {}
    ) {
        auto codebooks =
            train_codebooks(data, subspace_width, num_centroids, threadpool, params);
        auto codes_generic = pq::encode(data, codebooks, threadpool);
        data_type codes{codes_generic.size(), codes_generic.dimensions(), allocator};
        for (size_t i = 0, imax = codes_generic.size(); i < imax; ++i) {
            codes.set_datum(i, codes_generic.get_datum(i));
        }
        return PQDataset{std::move(codes), std::move(codebooks)};
    }

    static constexpr lib::Version save_version = pq_dataset_save_version;
    static constexpr std::string_view serialization_schema =
        pq_dataset_serialization_schema;
    lib::SaveTable save(const lib::SaveContext& ctx) const {
        return lib::SaveTable(
            serialization_schema,
            save_version,
            {SVS_LIST_SAVE_(codes, ctx), SVS_LIST_SAVE_(codebooks, ctx)}
        );
    }

    template <typename... Args>
    static PQDataset load(const lib::LoadTable& table, Args&&... args) {
        return PQDataset{
            SVS_LOAD_MEMBER_AT_(table, codes, std::forward<Args>(args)...),
            SVS_LOAD_MEMBER_AT_(table, codebooks)};
    }

    // Single-stream save/load (required by the type-erased Vamana/flat orchestrators,
    // which call `save(ostream&)` on their data member regardless of whether a given
    // test exercises that path): codes and codebooks' centroids are written back to back,
    // in the same order their metadata nests them in.
    lib::SaveTable metadata() const {
        return lib::SaveTable(
            serialization_schema,
            save_version,
            {{"codes", lib::detail::exit_hook(codes_.metadata())},
             {"codebooks", lib::detail::exit_hook(codebooks_.metadata())}}
        );
    }

    void save(std::ostream& os) const {
        codes_.save(os);
        codebooks_.save(os);
    }

    template <typename... Args>
    static PQDataset
    load(const lib::ContextFreeLoadTable& table, std::istream& is, Args&&... args) {
        return PQDataset{
            SVS_LOAD_MEMBER_AT_(table, codes, is, std::forward<Args>(args)...),
            SVS_LOAD_MEMBER_AT_(table, codebooks, is)};
    }

    void prefetch(size_t i) const { codes_.prefetch(i); }

  private:
    Codebooks codebooks_;
    data_type codes_;
    TableType table_type_ = TableType::Auto;
};

/// @brief Adapts an `AsymmetricDistance` for node-to-node comparisons during Vamana
/// build, where both sides are PQ codes rather than a raw query: decodes the left-hand
/// code sequence back to float, then feeds it to the inner distance's own
/// `fix_argument`. Mirrors `scalar::DecompressionAdaptor`.
template <typename Distance> class DecodeAdaptor {
  public:
    using distance_type = Distance;
    using compare = distance::compare_t<distance_type>;
    static constexpr bool implicit_broadcast = false;
    static constexpr bool must_fix_argument = true;

    DecodeAdaptor(distance_type inner, const Codebooks& codebooks)
        : inner_{std::move(inner)}
        , codebooks_{&codebooks}
        , decoded_(codebooks.dimensions()) {}

    DecodeAdaptor shallow_copy() const { return DecodeAdaptor(inner_, *codebooks_); }

    template <typename Left> void fix_argument(Left left) {
        size_t w = codebooks_->subspace_width();
        for (size_t sp = 0, ns = codebooks_->num_subspaces(); sp < ns; ++sp) {
            auto c = codebooks_->centroid(sp, left[sp]);
            std::copy(
                c.begin(), c.end(), decoded_.begin() + lib::narrow_cast<ptrdiff_t>(sp * w)
            );
        }
        inner_.fix_argument(std::span<const float>(decoded_));
    }

    template <typename Right> float compute(const Right& right) const {
        return inner_.compute(right);
    }

  private:
    distance_type inner_;
    const Codebooks* codebooks_;
    std::vector<float> decoded_;
};

template <IsPQData Data, typename Distance>
DecodeAdaptor<AsymmetricDistance<Distance>>
adapt_for_self(const Data& data, const Distance& SVS_UNUSED(distance)) {
    return DecodeAdaptor<AsymmetricDistance<Distance>>(
        AsymmetricDistance<Distance>(data.get_codebooks(), data.table_type()),
        data.get_codebooks()
    );
}

} // namespace pq
} // namespace quantization
} // namespace svs

#else

#error \
    "svs/quantization/pq/pq.h needs SVS_ENABLE_PQ=1 (cmake: SVS_EXPERIMENTAL_ENABLE_PQ=YES); it pulls in Intel MKL through kmeans_training.h and kmeans_emeans.h."

#endif // SVS_ENABLE_PQ
