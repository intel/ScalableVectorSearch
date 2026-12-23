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

// svs
#include "svs/core/distance/dispatch_surface.h"
#include "svs/core/distance/distance_core.h"
#include "svs/core/logging.h"

// stl
#include <atomic>
#include <cstdlib>
#include <string_view>

namespace svs::distance::detail {

// `{}` is the ISA level name.
inline constexpr std::string_view dispatch_warning_message =
    "SVS: this CPU supports {0}, but {0} is not in the SVS dispatch surface, so "
    "distance kernels run slower code of a lower ISA level. Add {0} to "
    "cmake/dispatch-surface.cmake. Set SVS_SUPPRESS_DISPATCH_WARNING=1 to silence.";

inline constexpr const char* dispatch_warning_env_name() {
    return "SVS_SUPPRESS_DISPATCH_WARNING";
}

// Treat unset, empty and "0" as not suppressed.
inline bool suppression_requested(const char* value) {
    return value != nullptr && value[0] != '\0' && std::string_view(value) != "0";
}

// Decision logic, separated from the global state so it can be tested directly.
// Returns true if `sink` was invoked. `warned` makes the sink fire at most once.
template <typename Sink>
bool warn_once_if_needed(bool suppressed, std::atomic<bool>& warned, Sink&& sink) {
    if (warned.load(std::memory_order_relaxed) || warned.exchange(true)) {
        return false;
    }
    if (suppressed) {
        return false;
    }
    sink();
    return true;
}

// One flag per level, shared by every dispatcher. Set by the first warn attempt.
template <AVX_AVAILABILITY Level> inline std::atomic<bool> dispatch_warned{false};

// Cold and out of line so a dispatcher branch gains only the inline flag check.
template <AVX_AVAILABILITY Level>
[[gnu::cold, gnu::noinline]] void warn_not_in_surface(const char* level_name) {
    warn_once_if_needed(
        suppression_requested(std::getenv(dispatch_warning_env_name())),
        dispatch_warned<Level>,
        [level_name]() {
            svs::logging::warn(fmt::runtime(dispatch_warning_message), level_name);
        }
    );
}

template <AVX_AVAILABILITY Level>
inline void check_warned_not_in_surface(const char* name) {
    if (__builtin_expect(!dispatch_warned<Level>.load(std::memory_order_relaxed), 0)) {
        warn_not_in_surface<Level>(name);
    }
}

} // namespace svs::distance::detail

// Presence test for a generated `SVS_ISA_LEVEL_<level>` macro, which is defined to 1 only
// for levels in the surface; plain `#if` cannot take the level as a macro argument.
#define SVS_PP_CAT_(a, b) a##b
#define SVS_PP_CAT(a, b) SVS_PP_CAT_(a, b)
#define SVS_PP_SECOND_(...) SVS_PP_SECOND(__VA_ARGS__)
#define SVS_PP_SECOND(a, b, ...) b
#define SVS_PP_PROBE_1 ~, 1
#define SVS_LEVEL_IN_SURFACE(level) \
    SVS_PP_SECOND_(SVS_PP_CAT(SVS_PP_PROBE_, SVS_PP_CAT(SVS_ISA_LEVEL_, level)), 0, ~)
#define SVS_WARN_WHEN_0(level)                            \
    ::svs::distance::detail::check_warned_not_in_surface< \
        ::svs::distance::AVX_AVAILABILITY::level>(#level)
#define SVS_WARN_WHEN_1(level) ((void)0)

// Hot-path cost: level in the surface compiles to nothing (0 instructions); not in it, one
// load, test and branch per call, and the warning itself once per process.
#if defined(SVS_NO_DISPATCH_WARNING)
#define SVS_WARN_IF_NOT_IN_SURFACE(level) ((void)0)
#else
#define SVS_WARN_IF_NOT_IN_SURFACE(level) \
    SVS_PP_CAT(SVS_WARN_WHEN_, SVS_LEVEL_IN_SURFACE(level))(level)
#endif
