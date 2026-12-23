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

// Called at most once per process via `check_avx512_kernel`; the host has AVX512.
[[gnu::cold, gnu::noinline]] inline void warn_avx512_dispatch_without_avx512_kernel() {
    static std::atomic<bool> warned{false};
    warn_once_if_needed(
        true,
        false,
        suppression_requested(std::getenv(dispatch_warning_env_name())),
        warned,
        [](std::string_view message) { svs::logging::warn("{}", message); }
    );
}

// One gate per kernel, since each kernel may come from a different object.
template <typename Kernel> inline std::atomic<bool> avx512_kernel_checked{false};

// Out of line so the dispatcher's fast path needs no stack frame for the first call.
template <typename Kernel>
[[gnu::cold, gnu::noinline]] void check_avx512_kernel_first_call() {
    avx512_kernel_checked<Kernel>.store(true, std::memory_order_relaxed);
    if (!Kernel::compiled_with_avx512()) {
        warn_avx512_dispatch_without_avx512_kernel();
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

// Must not be inlined or constant-propagated into the caller: the answer has to come from
// the object holding the kernel's explicit instantiation (see dispatch_surface.h).
#if defined(__clang__)
#define SVS_DISPATCH_PROBE_ATTRIBUTES [[gnu::noinline]]
#else
#define SVS_DISPATCH_PROBE_ATTRIBUTES [[gnu::noinline, gnu::noipa]]
#endif

// Member of every kernel the AVX512 branch can call, instantiated along with `compute`.
#define SVS_DISPATCH_ISA_PROBE()                                       \
    SVS_DISPATCH_PROBE_ATTRIBUTES static bool compiled_with_avx512() { \
        return SVS_AVX512_F != 0;                                      \
    }

// Call in the AVX512 branch of a dispatcher with the kernel it is about to call. Opt out
// with SVS_SUPPRESS_DISPATCH_WARNING=1, or compile with SVS_NO_DISPATCH_WARNING.
#if defined(SVS_NO_DISPATCH_WARNING)
#define SVS_CHECK_AVX512_DISPATCH(Kernel) ((void)0)
#else
#define SVS_CHECK_AVX512_DISPATCH(Kernel) \
    ::svs::distance::detail::check_avx512_kernel<Kernel>()
#endif
