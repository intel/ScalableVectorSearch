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
#include "svs/core/distance/dispatch_probe.h"
#include "svs/core/distance/dispatch_surface.h"
#include "svs/core/logging.h"

// stl
#include <atomic>
#include <cstdlib>
#include <string_view>

namespace svs::distance::detail {

// The advice depends on the dispatch surface, which is the same for the whole build.
#if defined(SVS_ISA_LEVEL_AVX512)
inline constexpr std::string_view dispatch_warning_format =
    "SVS: AVX512 host, but distance kernel {} was compiled without AVX512 and runs slower "
    "generic code. Expected for a type pair SVS does not dispatch; for a dispatched pair, "
    "the SVS AVX512 object was built without AVX512 (SVS_NO_AVX512). "
    "Set SVS_SUPPRESS_DISPATCH_WARNING=1 to silence.";
#else
inline constexpr std::string_view dispatch_warning_format =
    "SVS: AVX512 host, but distance kernel {} was compiled without AVX512 and runs slower "
    "generic code. Add AVX512 to the SVS dispatch surface or build with -mavx512f. "
    "Set SVS_SUPPRESS_DISPATCH_WARNING=1 to silence.";
#endif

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

// Takes `T` out of GCC's and Clang's "[... T = <type>]" in __PRETTY_FUNCTION__.
constexpr std::string_view template_argument_name(std::string_view pretty) {
    constexpr std::string_view key = "Kernel = ";
    auto begin = pretty.find(key);
    auto end = pretty.rfind(']');
    if (begin == std::string_view::npos || end == std::string_view::npos || end < begin) {
        return pretty;
    }
    begin += key.size();
    return pretty.substr(begin, end - begin);
}

// Called once per non-AVX512 kernel; logs at most once per process. The host has AVX512.
[[gnu::cold, gnu::noinline]] inline void
warn_avx512_dispatch_without_avx512_kernel(std::string_view kernel) {
    static std::atomic<bool> warned{false};
    warn_once_if_needed(
        suppression_requested(std::getenv(dispatch_warning_env_name())),
        warned,
        [kernel]() { svs::logging::warn(dispatch_warning_format, kernel); }
    );
}

// One gate per kernel, since each kernel may come from a different object.
template <typename Kernel> inline std::atomic<bool> avx512_kernel_checked{false};

// Out of line so the dispatcher's fast path needs no stack frame for the first call.
template <typename Kernel>
[[gnu::cold, gnu::noinline]] void check_avx512_kernel_first_call() {
    avx512_kernel_checked<Kernel>.store(true, std::memory_order_relaxed);
    if (!Kernel::compiled_with_avx512()) {
        warn_avx512_dispatch_without_avx512_kernel(
            template_argument_name(__PRETTY_FUNCTION__)
        );
    }
}

// After the first call per kernel: one relaxed load and a predictable branch.
template <typename Kernel> inline void check_avx512_kernel() {
    if (__builtin_expect(
            !avx512_kernel_checked<Kernel>.load(std::memory_order_relaxed), 0
        )) {
        check_avx512_kernel_first_call<Kernel>();
    }
}

} // namespace svs::distance::detail

// Call in the AVX512 branch of a dispatcher with the kernel it is about to call. Opt out
// with SVS_SUPPRESS_DISPATCH_WARNING=1, or define SVS_NO_DISPATCH_WARNING program-wide.

// The macro changes the inline dispatchers, so every TU must agree. SVS_NO_AVX512=ON
// sets it on the svs target's interface, since the warning would fire on every call site.
#if defined(SVS_NO_DISPATCH_WARNING)
#define SVS_CHECK_AVX512_DISPATCH(Kernel) ((void)0)
#else
#define SVS_CHECK_AVX512_DISPATCH(Kernel) \
    ::svs::distance::detail::check_avx512_kernel<Kernel>()
#endif
