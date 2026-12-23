/*
 * Copyright 2025 Intel Corporation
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

#include "svs/lib/preprocessor.h"

#include <atomic>
#include <dlfcn.h>

namespace svs::detail {

#ifdef __x86_64__
struct AVXRuntimeFlags {
    struct Undetected {};
    // All false, for constant initialization; detection is the default constructor.
    constexpr explicit AVXRuntimeFlags(Undetected) noexcept
        : avx2{false}
        , avx512f{false}
        , avx512vnni{false} {}

    AVXRuntimeFlags() {
        unsigned int eax, ebx, ecx, edx;

        __asm__ __volatile__("cpuid" : "=a"(eax), "=b"(ebx), "=c"(ecx), "=d"(edx) : "a"(0));

        bool extended_features = eax >= 7;

        __asm__ __volatile__("cpuid"
                             : "=a"(eax), "=b"(ebx), "=c"(ecx), "=d"(edx)
                             : "a"(7), "c"(0));

        avx2 = extended_features && ((ebx & (1 << 5)) != 0);
        avx512f = extended_features && ((ebx & (1 << 16)) != 0);
        avx512vnni = extended_features && ((ecx & (1 << 11)) != 0);
    }

    bool is_avx2_supported() const noexcept { return avx2; }
    bool is_avx512f_supported() const noexcept { return avx512f; }
    bool is_avx512vnni_supported() const noexcept { return avx512vnni; }

    bool avx2;
    bool avx512f;
    bool avx512vnni;
};
#else
struct AVXRuntimeFlags {
    bool is_avx2_supported() const noexcept { return false; }
    bool is_avx512f_supported() const noexcept { return false; }
    bool is_avx512vnni_supported() const noexcept { return false; }
};
#endif

#ifdef __x86_64__
// Constant-initialized: no includer runs cpuid at startup. Not const: tests patch flags.
struct AVXRuntimeFlagsStorage {
    AVXRuntimeFlags flags{AVXRuntimeFlags::Undetected{}};
    std::atomic<bool> ready{false};
};
inline constinit AVXRuntimeFlagsStorage avx_runtime_flags_storage{};

[[gnu::cold, gnu::noinline]] inline const AVXRuntimeFlags& init_avx_runtime_flags() {
    static const bool done = [] {
        avx_runtime_flags_storage.flags = AVXRuntimeFlags{};
        avx_runtime_flags_storage.ready.store(true, std::memory_order_release);
        return true;
    }();
    static_cast<void>(done);
    return avx_runtime_flags_storage.flags;
}

// Null until the first detection.
SVS_FORCE_INLINE const AVXRuntimeFlags* detected_avx_runtime_flags() {
    return avx_runtime_flags_storage.ready.load(std::memory_order_acquire)
               ? &avx_runtime_flags_storage.flags
               : nullptr;
}
#else
inline const AVXRuntimeFlags& init_avx_runtime_flags() {
    static constexpr AVXRuntimeFlags flags{};
    return flags;
}

SVS_FORCE_INLINE const AVXRuntimeFlags* detected_avx_runtime_flags() {
    return &init_avx_runtime_flags();
}
#endif

// For code in the per-ISA objects: a macro, so it emits no symbol there; reads the compiler
// runtime's CPU features, which also require OS support for the AVX512 register state.
#ifdef __x86_64__
#define SVS_CPU_SUPPORTS_AVX512VNNI() __builtin_cpu_supports("avx512vnni")
#else
#define SVS_CPU_SUPPORTS_AVX512VNNI() false
#endif

// Detected on first use.
SVS_FORCE_INLINE const AVXRuntimeFlags& avx_runtime_flags() {
    const auto* flags = detected_avx_runtime_flags();
    if (__builtin_expect(flags != nullptr, 1)) {
        return *flags;
    }
    return init_avx_runtime_flags();
}

// For hot callers: tail-calling this when detected_avx_runtime_flags() is null keeps the
// detection call, and the register frame around it, out of the caller.
template <typename F, typename... Args>
[[gnu::cold, gnu::noinline]] auto call_after_avx_detection(F f, Args... args) {
    init_avx_runtime_flags();
    return f(args...);
}

} // namespace svs::detail
