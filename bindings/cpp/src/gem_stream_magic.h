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

#include <cstdint>

namespace svs {
namespace runtime {
namespace detail {

// Per-type header tags, shared between gem_index_impl.h and gem_flat_index_impl.h so
// each can name the other's stream in a load error instead of misreading it.
inline constexpr uint64_t kGemIndexStreamMagic = 0x47454d494e445801ULL; // "GEMINDX"+v1
// v1: {magic, dim}, always an exact fp32 store. v2 adds a trailing precision byte so
// GemFlatIndex can also save bf16/int8; load() tells the two apart by magic, since v1's
// header has no field to hold a precision tag.
inline constexpr uint64_t kGemFlatIndexStreamMagicV1 =
    0x47454d464c415401ULL; // "GEMFLAT"+v1
inline constexpr uint64_t kGemFlatIndexStreamMagicV2 =
    0x47454d464c415402ULL; // "GEMFLAT"+v2

} // namespace detail
} // namespace runtime
} // namespace svs
