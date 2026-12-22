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

// Shared by gem_index_impl.h and gem_flat_index_impl.h: a precision's save layout written
// by one and read by the other's loader must stay identical.

#include "svs_runtime_utils.h"

#include <svs/core/data/int8_scaled_vector_set.h>
#include <svs/core/data/simple.h>
#include <svs/core/data/vector_set.h>
#include <svs/core/data/vector_set_view.h>
#include <svs/core/distance/maxsim.h>
#include <svs/core/distance/maxsim_int8.h>
#include <svs/lib/float16.h>
#include <svs/lib/narrow.h>
#include <svs/lib/saveload.h>
#include <svs/lib/threads.h>

#include <fmt/format.h>

#include <cstddef>
#include <cstdint>
#include <istream>
#include <ostream>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

namespace svs {
namespace runtime {

// On-disk values of GemFlatIndex's precision byte: renumbering one misreads saved streams.
enum class GemFlatPrecisionTag : uint8_t { FP32 = 0, BF16 = 1, INT8 = 2 };

[[noreturn]] inline void throw_unknown_has_tokens(uint8_t has_tokens) {
    throw StatusException{
        ErrorCode::INVALID_ARGUMENT,
        fmt::format("GemIndex::load: unknown has_tokens value {}", has_tokens)};
}

// Reachable only through GemFlatIndex's precision-less `build()`; GemTokenPrecision has
// no fp32 value.
struct Fp32TokenPrecision {
    using TokenStore = svs::data::VectorSetData<float>;
    using Distance = svs::distance::MaxSim<float>;
    static constexpr GemFlatPrecisionTag tag = GemFlatPrecisionTag::FP32;
    // quantize() below ignores the pool argument; callers skip building a real one.
    static constexpr bool needs_pool = false;

    static TokenStore quantize(
        const float* tokens,
        const std::vector<uint64_t>& offsets64,
        size_t dim,
        svs::threads::ThreadPoolHandle& /*pool*/
    ) {
        auto view = svs::data::ConstVectorSetView<float>(
            std::span<const float>(tokens, offsets64.back() * dim),
            std::span<const uint64_t>(offsets64),
            dim
        );
        return TokenStore::copy_from(view);
    }

    static void save(const TokenStore& store, std::ostream& out) {
        svs::lib::save_to_stream(store.tokens(), out);
        save_offsets(store.offsets(), out);
    }

    static TokenStore load(std::istream& in) {
        auto matrix = svs::lib::load_from_stream<svs::data::SimpleData<float>>(in);
        auto offsets = load_offsets(in);
        return TokenStore(std::move(matrix), std::move(offsets));
    }

    static size_t token_bytes(const TokenStore& store) {
        return store.tokens().size() * store.dimensions() * sizeof(float);
    }
};

// Default: bf16, one element per token component, no scale. Also the only precision a
// stream saved before GemTokenPrecision existed (has_tokens == 1 or 2) can hold.
struct Bf16TokenPrecision {
    using TokenStore = svs::data::VectorSetData<svs::BFloat16>;
    using Distance = svs::distance::MaxSim<svs::BFloat16>;
    // GemIndexImpl's ConfigHeader::has_tokens tag for this precision; 1 is the legacy fp16
    // layout, also read into this store.
    static constexpr uint8_t layout = 2;
    static constexpr GemFlatPrecisionTag tag = GemFlatPrecisionTag::BF16;
    static constexpr bool needs_pool = true;

    // The flat input buffer is already laid out exactly as the CSR token matrix wants it
    // (same order, same row width), so this is a per-element cast, not a per-document copy.
    // `T` is float or svs::Float16; fp16 is widened to fp32 first, so both round alike.
    template <typename T>
    static TokenStore quantize(
        const T* tokens,
        const std::vector<uint64_t>& offsets64,
        size_t dim,
        svs::threads::ThreadPoolHandle& pool
    ) {
        size_t total = static_cast<size_t>(offsets64.back());
        auto matrix = svs::data::SimpleData<svs::BFloat16>(total, dim);
        svs::BFloat16* dst = matrix.data();
        svs::threads::parallel_for(
            pool,
            svs::threads::StaticPartition{total * dim},
            [&](const auto& range, uint64_t /*tid*/) {
                for (size_t i : range) {
                    dst[i] = svs::BFloat16(static_cast<float>(tokens[i]));
                }
            }
        );
        return TokenStore(std::move(matrix), offsets64);
    }

    static void save(const TokenStore& store, std::ostream& out) {
        svs::lib::save_to_stream(store.tokens(), out);
        save_offsets(store.offsets(), out);
    }

    static TokenStore load(std::istream& in) {
        auto matrix = svs::lib::load_from_stream<svs::data::SimpleData<svs::BFloat16>>(in);
        auto offsets = load_offsets(in);
        return TokenStore(std::move(matrix), std::move(offsets));
    }

    // has_tokens == 1 streams: converted once so native_rerank always runs the bf16 kernel.
    static TokenStore load_legacy_fp16(std::istream& in) {
        auto fp16_matrix =
            svs::lib::load_from_stream<svs::data::SimpleData<svs::Float16>>(in);
        auto offsets = load_offsets(in);
        auto matrix = svs::data::SimpleData<svs::BFloat16>(
            fp16_matrix.size(), fp16_matrix.dimensions()
        );
        svs::BFloat16* dst = matrix.data();
        const svs::Float16* src = fp16_matrix.data();
        for (size_t i = 0, n = fp16_matrix.size() * fp16_matrix.dimensions(); i < n; ++i) {
            dst[i] = svs::BFloat16(static_cast<float>(src[i]));
        }
        return TokenStore(std::move(matrix), std::move(offsets));
    }

    static TokenStore load_for_header(uint8_t has_tokens, std::istream& in) {
        switch (has_tokens) {
            case 1:
                return load_legacy_fp16(in);
            case layout:
                return load(in);
            default:
                throw_unknown_has_tokens(has_tokens);
        }
    }

    static size_t token_bytes(const TokenStore& store) {
        return store.tokens().size() * store.dimensions() * sizeof(svs::BFloat16);
    }
};

// int8 with one fp32 scale per token (`svs::data::ScaledInt8VectorSetData`), quantized
// from the fp32 source tokens directly, never through an intermediate bf16 copy.
struct Int8TokenPrecision {
    using TokenStore = svs::data::ScaledInt8VectorSetData<>;
    using Distance = svs::distance::MaxSimInt8;
    // GemIndexImpl's ConfigHeader::has_tokens tag for this precision; no legacy stream
    // ever used it, unlike Bf16TokenPrecision's 1.
    static constexpr uint8_t layout = 3;
    static constexpr GemFlatPrecisionTag tag = GemFlatPrecisionTag::INT8;
    static constexpr bool needs_pool = true;

    // Quantizes straight from the caller's fp32 or fp16 buffer: an fp32 copy would double
    // peak memory (about 305 GB at 8.8M ColBERT documents).
    template <typename T>
    static TokenStore quantize(
        const T* tokens,
        const std::vector<uint64_t>& offsets64,
        size_t dim,
        svs::threads::ThreadPoolHandle& pool
    ) {
        auto view = svs::data::ConstVectorSetView<T>(
            std::span<const T>(tokens, offsets64.back() * dim),
            std::span<const uint64_t>(offsets64),
            dim
        );
        try {
            if constexpr (std::is_same_v<T, svs::Float16>) {
                return TokenStore::from_fp16(view, pool);
            } else {
                return TokenStore::from_fp32(view, pool);
            }
        } catch (const svs::ANNException& e) {
            throw StatusException{ErrorCode::INVALID_ARGUMENT, e.what()};
        }
    }

    static void save(const TokenStore& store, std::ostream& out) {
        svs::lib::save_to_stream(store.tokens().tokens(), out);
        save_offsets(store.tokens().offsets(), out);
        uint64_t num_scales = store.scales().size();
        out.write(reinterpret_cast<const char*>(&num_scales), sizeof(num_scales));
        out.write(
            reinterpret_cast<const char*>(store.scales().data()),
            svs::lib::narrow<std::streamsize>(num_scales * sizeof(float))
        );
    }

    static TokenStore load(std::istream& in) {
        auto matrix = svs::lib::load_from_stream<svs::data::SimpleData<int8_t>>(in);
        auto offsets = load_offsets(in);
        uint64_t num_scales = 0;
        in.read(reinterpret_cast<char*>(&num_scales), sizeof(num_scales));
        if (!in || num_scales != matrix.size()) {
            throw StatusException{
                ErrorCode::RUNTIME_ERROR,
                fmt::format(
                    "GemTokenPrecision::INT8: stream has {} scales for {} tokens",
                    num_scales,
                    matrix.size()
                )};
        }
        std::vector<float> scales(num_scales);
        in.read(
            reinterpret_cast<char*>(scales.data()),
            svs::lib::narrow<std::streamsize>(num_scales * sizeof(float))
        );
        if (!in) {
            throw StatusException{
                ErrorCode::RUNTIME_ERROR, "GemTokenPrecision::INT8: short read for scales"};
        }
        return TokenStore(
            svs::data::VectorSetData<int8_t>(std::move(matrix), std::move(offsets)),
            std::move(scales)
        );
    }

    static TokenStore load_for_header(uint8_t has_tokens, std::istream& in) {
        if (has_tokens != layout) {
            throw_unknown_has_tokens(has_tokens);
        }
        return load(in);
    }

    static size_t token_bytes(const TokenStore& store) {
        return store.tokens().tokens().size() * store.dimensions() * sizeof(int8_t) +
               store.scales().size() * sizeof(float);
    }
};

} // namespace runtime
} // namespace svs
