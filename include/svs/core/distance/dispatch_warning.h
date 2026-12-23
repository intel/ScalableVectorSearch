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

// Included by the public dispatcher headers only, never by the *_kernels.h headers or
// the per-ISA translation units: logging must not reach the per-ISA objects.

// svs
#include "svs/core/distance/dispatch_surface.h"
#include "svs/core/distance/distance_core.h"
#include "svs/core/logging.h"
#include "svs/lib/preprocessor.h"

// stl
#include <atomic>
#include <string_view>

namespace svs::distance::detail {

// True for the levels in the generated dispatch surface. Identical in every translation
// unit of a build because the surface header is.
template <AVX_AVAILABILITY L> inline constexpr bool level_in_surface = false;
#define SVS_LEVEL_IN_SURFACE_ENTRY(level) \
    template <> inline constexpr bool level_in_surface<AVX_AVAILABILITY::level> = true;
SVS_FOR_EACH_ISA_LEVEL(SVS_LEVEL_IN_SURFACE_ENTRY)
#undef SVS_LEVEL_IN_SURFACE_ENTRY

// `{0}` is the ISA level name.
inline constexpr std::string_view dispatch_warning_message =
    "SVS: this CPU supports {0}, but {0} is not in the SVS dispatch surface, so "
    "distance kernels run at this program's compile flags, which may be slower generic "
    "code. Add {0} to cmake/dispatch-surface.cmake. "
    "To silence this warning, raise the SVS log level above warning with "
    "svs::logging::set_level or SVS_LOG_LEVEL.";

template <AVX_AVAILABILITY L> constexpr const char* level_name() {
    return L == AVX_AVAILABILITY::AVX512 ? "AVX512"
           : L == AVX_AVAILABILITY::AVX2 ? "AVX2"
                                         : "NONE";
}

// One flag per level, shared by every dispatcher.
template <AVX_AVAILABILITY L> inline std::atomic<bool> dispatch_warned{false};

// Decision logic, separated from the global state so it can be tested directly.
// Returns true if `sink` was invoked; `warned` makes the sink fire at most once.
template <typename Sink> bool warn_once_if_needed(std::atomic<bool>& warned, Sink&& sink) {
    if (warned.load(std::memory_order_relaxed) || warned.exchange(true)) {
        return false;
    }
    sink();
    return true;
}

// Cold and out of line so a dispatcher branch gains only the inline flag check.
template <AVX_AVAILABILITY L> [[gnu::cold, gnu::noinline]] void warn_not_in_surface() {
    warn_once_if_needed(dispatch_warned<L>, []() {
        svs::logging::warn(fmt::runtime(dispatch_warning_message), level_name<L>());
    });
}

// Cost: 0 instructions in the surface; else one load, test and branch per call, warning
// once per process. Silence it by raising the log level (svs::logging::set_level,
// SVS_LOG_LEVEL).
template <AVX_AVAILABILITY L> SVS_FORCE_INLINE void warn_if_not_in_surface() {
    if constexpr (!level_in_surface<L>) {
        if (__builtin_expect(!dispatch_warned<L>.load(std::memory_order_relaxed), 0)) {
            warn_not_in_surface<L>();
        }
    }
}

} // namespace svs::distance::detail
