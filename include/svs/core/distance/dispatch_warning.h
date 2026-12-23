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
#include "svs/core/logging.h"
#include "svs/lib/preprocessor.h"

// stl
#include <atomic>
#include <cstdlib>
#include <string_view>

namespace svs::distance::detail {

// True if the AVX512 kernels of this translation unit were compiled with AVX512F. The
// AVX512 kernel specializations are defined exactly when this holds; otherwise the
// dispatcher falls back to the generic kernel under the AVX512 tag.
inline constexpr bool avx512_kernels_compiled = SVS_AVX512_F != 0;

inline constexpr std::string_view dispatch_warning_message =
    "SVS: AVX512 host, but this distance kernel was compiled without AVX512; it runs "
    "slower non-AVX512 code. Add AVX512 to the SVS dispatch surface or build with "
    "-mavx512f. Set SVS_SUPPRESS_DISPATCH_WARNING=1 to silence.";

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
bool warn_once_if_needed(
    bool host_has_avx512,
    bool kernel_has_avx512,
    bool suppressed,
    std::atomic<bool>& warned,
    Sink&& sink
) {
    if (!host_has_avx512 || kernel_has_avx512) {
        return false;
    }
    if (warned.load(std::memory_order_relaxed) || warned.exchange(true)) {
        return false;
    }
    if (suppressed) {
        return false;
    }
    sink(dispatch_warning_message);
    return true;
}

// Called from the AVX512 branch of the dispatchers, so the host is known to have AVX512.
// After the first call the cost is one relaxed load and a predictable branch.
inline void warn_avx512_dispatch_without_avx512_kernel() {
    static std::atomic<bool> warned{false};
    if (__builtin_expect(warned.load(std::memory_order_relaxed), 1)) {
        return;
    }
    warn_once_if_needed(
        true,
        false,
        suppression_requested(std::getenv(dispatch_warning_env_name())),
        warned,
        [](std::string_view message) { svs::logging::warn("{}", message); }
    );
}

} // namespace svs::distance::detail

// Call in the AVX512 branch of a dispatcher. Opt out with SVS_SUPPRESS_DISPATCH_WARNING=1
// in the environment, or compile with SVS_NO_DISPATCH_WARNING to remove the check.
#if defined(SVS_NO_DISPATCH_WARNING)
#define SVS_CHECK_AVX512_DISPATCH() ((void)0)
#else
#define SVS_CHECK_AVX512_DISPATCH()                                                \
    do {                                                                           \
        if constexpr (!::svs::distance::detail::avx512_kernels_compiled) {         \
            ::svs::distance::detail::warn_avx512_dispatch_without_avx512_kernel(); \
        }                                                                          \
    } while (0)
#endif
