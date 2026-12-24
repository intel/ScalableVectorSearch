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
inline constexpr uint64_t kGemIndexStreamMagic = 0x47454d494e445801ULL;     // "GEMINDX"+v1
inline constexpr uint64_t kGemFlatIndexStreamMagic = 0x47454d464c415401ULL; // "GEMFLAT"+v1

} // namespace detail
} // namespace runtime
} // namespace svs
