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

// One place for the token-store precision policies both gem_index_impl.h (the graph
// tier's native-rerank store) and gem_flat_index_impl.h (the flat tier's primary store)
// select between, so the two never diverge on what a precision means or how it is
// saved/loaded.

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

#include <cstddef>
#include <cstdint>
#include <istream>
#include <ostream>
#include <span>
#include <utility>
#include <vector>

namespace svs {
namespace runtime {

// GemFlatIndexImpl's on-disk precision tag (gem_flat_index_impl.h's
// ConfigHeader::precision); GemIndexImpl uses its own `layout` tag instead, since it also
// has a "no tokens kept" state and a legacy fp16 layout that GemFlatIndex's header never
// had.
enum class GemFlatPrecisionTag : uint8_t { FP32 = 0, BF16 = 1, INT8 = 2 };

// Exact fp32: the flat tier's original, lossless store. Never selected by
// GemTokenPrecision (which only names the two lossy options); reachable only through
// GemFlatIndex's precision-less legacy `build()` overload.
struct Fp32TokenPrecision {
    using TokenStore = svs::data::VectorSetData<float>;
    using Distance = svs::distance::MaxSim<float>;
    static constexpr GemFlatPrecisionTag tag = GemFlatPrecisionTag::FP32;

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

    // The flat input buffer is already laid out exactly as the CSR token matrix wants it
    // (same order, same row width), so this is a per-element cast, not a per-document copy.
    static TokenStore quantize(
        const float* tokens,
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
                    dst[i] = svs::BFloat16(tokens[i]);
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

    // Legacy load path only (has_tokens == 1 in GemIndexImpl's stream): converts a fp16
    // token matrix once, so native_rerank always runs the bf16 kernel regardless of
    // vintage.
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

    // Dispatches has_tokens == 1 (legacy fp16) vs 2 (bf16, this precision's own layout);
    // GemIndexImpl only calls this with one of those two values.
    static TokenStore load_for_header(uint8_t has_tokens, std::istream& in) {
        return has_tokens == 1 ? load_legacy_fp16(in) : load(in);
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
        auto fp32_store = svs::data::VectorSetData<float>::copy_from(view);
        return TokenStore::from_fp32(fp32_store);
    }

    // The token matrix is `store.tokens().tokens()` (the raw int8 rows, with CSR offsets
    // saved alongside): `store.tokens()` on its own is a `VectorSetData<int8_t>`, one
    // level above the raw matrix `save_to_stream` wants, matching Bf16/Fp32's `.tokens()`.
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

    // GemIndexImpl only calls this with has_tokens == layout (3); kept for a uniform
    // interface with Bf16TokenPrecision's two-value dispatch.
    static TokenStore load_for_header(uint8_t /*has_tokens*/, std::istream& in) {
        return load(in);
    }

    static size_t token_bytes(const TokenStore& store) {
        return store.tokens().tokens().size() * store.dimensions() * sizeof(int8_t) +
               store.scales().size() * sizeof(float);
    }
};

} // namespace runtime
} // namespace svs
