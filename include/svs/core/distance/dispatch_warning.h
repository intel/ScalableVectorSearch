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
#include "svs/core/logging.h"

// stl
#include <atomic>
#include <cstdlib>
#include <string_view>

namespace svs::distance::detail {

inline constexpr std::string_view dispatch_warning_message =
    "SVS: this CPU supports AVX512, but AVX512 is not in the SVS dispatch surface, so "
    "distance kernels run slower non-AVX512 code. Add AVX512 to "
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

// Cold and out of line so the dispatcher's AVX512 branch gains only a call.
[[gnu::cold, gnu::noinline]] inline void warn_avx512_not_in_surface() {
    static std::atomic<bool> warned{false};
    warn_once_if_needed(
        suppression_requested(std::getenv(dispatch_warning_env_name())),
        warned,
        []() { svs::logging::warn("{}", dispatch_warning_message); }
    );
}

} // namespace svs::distance::detail

// Used in the AVX512 branch of the dispatchers. The surface header is the same for every
// TU of a build, so the inline dispatchers agree. With AVX512 in the surface it is empty.
#if defined(SVS_ISA_LEVEL_AVX512) || defined(SVS_NO_DISPATCH_WARNING)
#define SVS_WARN_IF_AVX512_NOT_IN_SURFACE() ((void)0)
#else
#define SVS_WARN_IF_AVX512_NOT_IN_SURFACE() \
    ::svs::distance::detail::warn_avx512_not_in_surface()
#endif
