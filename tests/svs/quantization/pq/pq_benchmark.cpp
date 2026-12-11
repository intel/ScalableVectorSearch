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

// svs
#include "svs/core/distance.h"
#include "svs/lib/avx_detection.h"
#include "svs/lib/float16.h"
#include "svs/quantization/pq/pq.h"

// fmt
#include "fmt/core.h"

// catch2
#include "catch2/catch_test_macros.hpp"

// stl
#include <chrono>
#include <cstdint>
#include <random>
#include <vector>

namespace pq = svs::quantization::pq;

namespace {

// Runs `fn` enough times to make per-call overhead negligible against its own cost, then
// reports nanoseconds per call. `fn` returns a value that is accumulated into a volatile
// sink so the optimizer cannot hoist the loop out from under the timer.
template <typename Fn> double ns_per_call(Fn&& fn, size_t iterations = 200000) {
    volatile float sink = 0.0F;
    auto start = std::chrono::steady_clock::now();
    for (size_t i = 0; i < iterations; ++i) {
        sink = fn();
    }
    auto end = std::chrono::steady_clock::now();
    (void)sink;
    double total_ns =
        std::chrono::duration_cast<std::chrono::duration<double, std::nano>>(end - start)
            .count();
    return total_ns / static_cast<double>(iterations);
}

} // namespace

// Single-core microbenchmark by nature (ns/call of one table-lookup or inner-product
// call): intentionally not parallelized, unlike the build/encode paths elsewhere in PQ.
CATCH_TEST_CASE(
    "PQ Table-Lookup Kernel Benchmark", "[quantization][pq][distance][!benchmark]"
) {
    const size_t num_centroids = 256;
    const size_t width = 8;
    std::mt19937 rng(0x6b656e6e);
    std::uniform_real_distribution<float> value_dist(-10.0F, 10.0F);

    fmt::print(
        "{:>14} {:>10} {:>12} {:>12} {:>12} {:>12} {:>12} {:>12} {:>12} {:>14}\n",
        "num_subspaces",
        "dims",
        "scalar_ns",
        "f32_avx512_ns",
        "f16_avx512_ns",
        "u8_avx512_ns",
        "f32_avx2_ns",
        "f16_avx2_ns",
        "u8_avx2_ns",
        "fp16_ip_ns"
    );

    for (size_t num_subspaces : {16UL, 120UL, 192UL, 1280UL, 2560UL}) {
        size_t dims = num_subspaces * width;
        size_t table_size = num_subspaces * num_centroids;

        std::vector<float> table_f32(table_size);
        for (auto& v : table_f32) {
            v = value_dist(rng);
        }
        std::vector<svs::Float16> table_f16(table_size);
        for (size_t i = 0; i < table_size; ++i) {
            table_f16[i] = svs::Float16(table_f32[i]);
        }
        std::vector<pq::code_type> table_u8(table_size);
        std::vector<float> scale(num_subspaces, 20.0F / 255.0F);
        std::uniform_int_distribution<int> byte_dist(0, 255);
        for (auto& v : table_u8) {
            v = static_cast<pq::code_type>(byte_dist(rng));
        }

        std::vector<pq::code_type> codes(num_subspaces);
        std::uniform_int_distribution<int> code_dist(0, int(num_centroids) - 1);
        for (auto& c : codes) {
            c = static_cast<pq::code_type>(code_dist(rng));
        }

        double scalar_ns = ns_per_call([&] {
            return pq::detail::table_lookup_sum_scalar(
                table_f32.data(), codes.data(), num_subspaces, num_centroids
            );
        });

        double f32_avx512_ns = 0.0;
        double f16_avx512_ns = 0.0;
        double u8_avx512_ns = 0.0;
#if defined(__x86_64__)
        if (svs::detail::avx_runtime_flags.is_avx512f_supported()) {
            f32_avx512_ns = ns_per_call([&] {
                return pq::detail::table_lookup_sum_avx512(
                    table_f32.data(), codes.data(), num_subspaces, num_centroids
                );
            });
            f16_avx512_ns = ns_per_call([&] {
                return pq::detail::table_lookup_sum_f16(
                    table_f16.data(), codes.data(), num_subspaces, num_centroids
                );
            });
            u8_avx512_ns = ns_per_call([&] {
                return pq::detail::table_lookup_sum_u8(
                    table_u8.data(),
                    scale.data(),
                    codes.data(),
                    num_subspaces,
                    num_centroids
                );
            });
        }
        double f32_avx2_ns = 0.0;
        double f16_avx2_ns = 0.0;
        double u8_avx2_ns = 0.0;
        if (svs::detail::avx_runtime_flags.is_avx2_supported()) {
            using Avx2 =
                pq::detail::PQTableLookupImpl<svs::distance::AVX_AVAILABILITY::AVX2>;
            f32_avx2_ns = ns_per_call([&] {
                return Avx2::compute(
                    table_f32.data(), codes.data(), num_subspaces, num_centroids
                );
            });
            f16_avx2_ns = ns_per_call([&] {
                return Avx2::compute_f16(
                    table_f16.data(), codes.data(), num_subspaces, num_centroids
                );
            });
            u8_avx2_ns = ns_per_call([&] {
                return Avx2::compute_u8(
                    table_u8.data(),
                    scale.data(),
                    codes.data(),
                    num_subspaces,
                    num_centroids
                );
            });
        }
#endif

        // Full-precision comparandum: plain fp16 inner product at the same dimension,
        // via the standard (non-PQ) distance path, not a table lookup at all.
        std::vector<svs::Float16> query_f16(dims);
        std::vector<svs::Float16> doc_f16(dims);
        for (size_t i = 0; i < dims; ++i) {
            query_f16[i] = svs::Float16(value_dist(rng));
            doc_f16[i] = svs::Float16(value_dist(rng));
        }
        auto ip = svs::distance::DistanceIP{};
        double fp16_ip_ns = ns_per_call([&] {
            return svs::distance::compute(
                ip,
                std::span<const svs::Float16>(query_f16),
                std::span<const svs::Float16>(doc_f16)
            );
        });

        fmt::print(
            "{:>14} {:>10} {:>12.2f} {:>12.2f} {:>12.2f} {:>12.2f} {:>12.2f} {:>12.2f} "
            "{:>12.2f} {:>14.2f}\n",
            num_subspaces,
            dims,
            scalar_ns,
            f32_avx512_ns,
            f16_avx512_ns,
            u8_avx512_ns,
            f32_avx2_ns,
            f16_avx2_ns,
            u8_avx2_ns,
            fp16_ip_ns
        );
    }
    CATCH_REQUIRE(true);
}
