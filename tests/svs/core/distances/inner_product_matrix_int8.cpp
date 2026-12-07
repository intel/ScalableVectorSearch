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

// Header under test
#include "svs/core/distance/inner_product_matrix_int8.h"

// svs
#include "svs/lib/avx_detection.h"

// catch2
#include "catch2/catch_test_macros.hpp"

// stdlib
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <random>
#include <vector>

namespace {

using svs::distance::AVX_AVAILABILITY;
using svs::distance::InnerProductMatrixInt8;
using svs::distance::InnerProductMatrixInt8Impl;
using svs::distance::PackedInt8Operand;

std::vector<int8_t> random_int8(size_t count, std::mt19937& rng) {
    std::uniform_int_distribution<int> dist(-127, 127);
    std::vector<int8_t> v(count);
    for (auto& x : v) {
        x = static_cast<int8_t>(dist(rng));
    }
    return v;
}

std::vector<float> random_scales(size_t count, std::mt19937& rng) {
    std::uniform_real_distribution<float> dist(1e-4F, 1e-1F);
    std::vector<float> v(count);
    for (auto& x : v) {
        x = dist(rng);
    }
    return v;
}

// Written out independently of the primary template, in MaxSimInt8Reference's order.
std::vector<float> oracle(
    const std::vector<int8_t>& a,
    const std::vector<float>& a_scales,
    size_t m,
    const std::vector<int8_t>& b,
    const std::vector<float>& b_scales,
    size_t n,
    size_t d
) {
    std::vector<float> out(n, -std::numeric_limits<float>::infinity());
    for (size_t j = 0; j < n; ++j) {
        for (size_t i = 0; i < m; ++i) {
            int32_t raw = 0;
            for (size_t k = 0; k < d; ++k) {
                raw += int32_t{a[i * d + k]} * int32_t{b[j * d + k]};
            }
            out[j] = std::max(out[j], static_cast<float>(raw) * b_scales[j] * a_scales[i]);
        }
    }
    return out;
}

// Every tail the kernels have: m crosses the 8-row VNNI block and 16-row AMX tile, n the
// 16-lane block and the two-tile pairing, d the 4-byte quad and the 64-byte k-chunk.
const std::vector<size_t> ms{0, 1, 7, 8, 9, 15, 16, 17, 33, 67, 180};
const std::vector<size_t> ns{1, 15, 16, 17, 32, 33, 48};
const std::vector<size_t> ds{1, 3, 4, 5, 63, 64, 65, 127, 128, 129};

template <AVX_AVAILABILITY Avx> void check_level_bit_exact() {
    std::mt19937 rng(static_cast<unsigned>(Avx) + 4242);
    for (size_t d : ds) {
        for (size_t m : ms) {
            for (size_t n : ns) {
                auto a = random_int8(m * d, rng);
                auto a_scales = random_scales(m, rng);
                auto b = random_int8(n * d, rng);
                auto b_scales = random_scales(n, rng);
                PackedInt8Operand packed;
                packed.pack(b.data(), b_scales.data(), n, d);

                std::vector<float> out(n, 12345.0F);
                InnerProductMatrixInt8Impl<Avx>::column_max(
                    a.data(), a_scales.data(), m, packed, out.data()
                );
                CATCH_REQUIRE(out == oracle(a, a_scales, m, b, b_scales, n, d));
            }
        }
    }

    // Saturated operands: the largest |dot| (127^2 * d) and the VNNI offset's extremes.
    for (size_t d : {128UL, 129UL}) {
        size_t m = 9;
        size_t n = 17;
        std::vector<int8_t> a(m * d, int8_t{-127});
        std::vector<int8_t> b(n * d, int8_t{127});
        for (size_t k = 0; k < d; k += 2) {
            a[k] = 127;
        }
        std::vector<float> a_scales(m, 0.5F);
        std::vector<float> b_scales(n, 0.25F);
        PackedInt8Operand packed;
        packed.pack(b.data(), b_scales.data(), n, d);
        std::vector<float> out(n);
        InnerProductMatrixInt8Impl<Avx>::column_max(
            a.data(), a_scales.data(), m, packed, out.data()
        );
        CATCH_REQUIRE(out == oracle(a, a_scales, m, b, b_scales, n, d));
    }
}

} // namespace

CATCH_TEST_CASE(
    "InnerProductMatrixInt8Impl matches the scalar oracle bit for bit at every level this "
    "CPU runs",
    "[distance][inner_product_matrix][int8]"
) {
    check_level_bit_exact<AVX_AVAILABILITY::NONE>();
#if defined(__x86_64__)
    const auto& flags = svs::detail::avx_runtime_flags;
    if (flags.is_avx512f_supported() && flags.is_avx512vnni_supported()) {
        check_level_bit_exact<AVX_AVAILABILITY::AVX512>();
    }
#endif
#if defined(SVS_ISA_LEVEL_AMX)
    if (svs::detail::amx_tile_int8_available()) {
        check_level_bit_exact<AVX_AVAILABILITY::AMX>();
    }
#endif
}

CATCH_TEST_CASE(
    "InnerProductMatrixInt8Impl<AMX> matches the scalar oracle bit for bit",
    "[distance][inner_product_matrix][int8][amx]"
) {
#if defined(SVS_ISA_LEVEL_AMX)
    if (!svs::detail::amx_tile_int8_available()) {
        CATCH_SKIP("AMX is not available on this CPU");
    }
    check_level_bit_exact<AVX_AVAILABILITY::AMX>();
#else
    CATCH_SKIP("this build has no AMX level");
#endif
}

CATCH_TEST_CASE(
    "InnerProductMatrixInt8 picks AMX, then AVX-512 VNNI, then the scalar kernel",
    "[distance][inner_product_matrix][int8][amx]"
) {
    CATCH_SECTION("Selection rule") {
#if defined(SVS_ISA_LEVEL_AMX)
        CATCH_REQUIRE(
            InnerProductMatrixInt8::select_isa(true, true) == AVX_AVAILABILITY::AMX
        );
#else
        CATCH_REQUIRE(
            InnerProductMatrixInt8::select_isa(true, true) == AVX_AVAILABILITY::AVX512
        );
#endif
        // AMX masked: VNNI.
        CATCH_REQUIRE(
            InnerProductMatrixInt8::select_isa(false, true) == AVX_AVAILABILITY::AVX512
        );
        CATCH_REQUIRE(
            InnerProductMatrixInt8::select_isa(false, false) == AVX_AVAILABILITY::NONE
        );
    }

    CATCH_SECTION("This CPU") {
        const auto& flags = svs::detail::avx_runtime_flags;
        bool vnni = flags.is_avx512f_supported() && flags.is_avx512vnni_supported();
        auto expected = InnerProductMatrixInt8::select_isa(
            svs::detail::amx_tile_int8_available(), vnni
        );
        CATCH_REQUIRE(InnerProductMatrixInt8::runtime_isa() == expected);
#if defined(SVS_ISA_LEVEL_AMX)
        if (svs::detail::amx_tile_int8_available()) {
            CATCH_REQUIRE(InnerProductMatrixInt8::runtime_isa() == AVX_AVAILABILITY::AMX);
        }
#endif
    }

    CATCH_SECTION("Dispatch result equals the oracle") {
        std::mt19937 rng(7);
        size_t m = 70;
        size_t n = 32;
        size_t d = 128;
        auto a = random_int8(m * d, rng);
        auto a_scales = random_scales(m, rng);
        auto b = random_int8(n * d, rng);
        auto b_scales = random_scales(n, rng);
        PackedInt8Operand packed;
        packed.pack(b.data(), b_scales.data(), n, d);
        std::vector<float> out(n);
        InnerProductMatrixInt8::column_max(
            a.data(), a_scales.data(), m, packed, out.data()
        );
        CATCH_REQUIRE(out == oracle(a, a_scales, m, b, b_scales, n, d));
    }
}
