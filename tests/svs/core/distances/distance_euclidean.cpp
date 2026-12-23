/*
 * Copyright 2023 Intel Corporation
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

// stdlib
#include <algorithm>
#include <atomic>
#include <cassert>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <optional>
#include <string>
#include <string_view>
#include <tuple>
#include <vector>

// svs
#include "svs/concepts/distance.h"
#include "svs/core/distance/dispatch_warning.h"
#include "svs/core/distance/euclidean.h"
#include "svs/lib/array.h"
#include "svs/lib/float16.h"
#include "svs/lib/static.h"

// catch2
#include "catch2/benchmark/catch_benchmark_all.hpp"
#include "catch2/catch_approx.hpp"
#include "catch2/catch_test_macros.hpp"

// tests
#include "tests/utils/benchmarks.h"
#include "tests/utils/generators.h"
#include "tests/utils/utils.h"

template <typename Ea, typename Eb>
double euclidean_reference(const std::vector<Ea>& a, const std::vector<Eb>& b) {
    assert(a.size() == b.size());
    double result = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        auto x = svs_test::promote(a[i]) - svs_test::promote(b[i]);
        result += x * x;
    }
    return result;
}

// Testing utilities for common patterns
namespace {
template <typename Ea, typename Eb, size_t N, typename T>
void test_types(T lo, T hi, size_t num_tests) {
    // Vectors to hold populated random numbers.
    std::vector<Ea> a;
    std::vector<Eb> b;

    // Random number generators, one for each vector to support mixed types.
    auto generator_a = svs_test::make_generator<Ea>(lo, hi);
    auto generator_b = svs_test::make_generator<Eb>(lo, hi);

    for (size_t i = 0; i < num_tests; ++i) {
        svs_test::populate(a, generator_a, N);
        svs_test::populate(b, generator_b, N);
        auto expected = Catch::Approx(euclidean_reference(a, b));

        // Statically Sized Computation
        CATCH_REQUIRE((svs::distance::L2::compute<N>(a.data(), b.data()) == expected));
        // Dynamically Sized Computation
        CATCH_REQUIRE((svs::distance::L2::compute(a.data(), b.data(), N) == expected));
    }
}
} // namespace

#if defined(NDEBUG)
const size_t NTESTS = 100000;
#else
const size_t NTESTS = 1000;
#endif

CATCH_TEST_CASE("Testing Euclidean Distance", "[distance][euclidean_distance]") {
    auto ntests = NTESTS;
    CATCH_SECTION("Even number of dimensions") {
        constexpr size_t ndims = 160;

        CATCH_SECTION("Float-Float") { test_types<float, float, ndims>(-1, 1, ntests); }
        CATCH_SECTION("Float-Float16") {
            test_types<float, svs::Float16, ndims>(-1, 1, ntests);
        }
        CATCH_SECTION("Float16-Float16") {
            test_types<svs::Float16, svs::Float16, ndims>(-1, 1, ntests);
        }
        CATCH_SECTION("Float-UInt8") { test_types<float, uint8_t, ndims>(0, 255, ntests); }
        CATCH_SECTION("UInt8-UInt8") {
            test_types<uint8_t, uint8_t, ndims>(0, 255, ntests);
        }
        CATCH_SECTION("Float-Int8") { test_types<float, int8_t, ndims>(-128, 127, ntests); }
        CATCH_SECTION("Int8-Int8") { test_types<int8_t, int8_t, ndims>(-128, 127, ntests); }
    }

    CATCH_SECTION("Ragged number of dimensions") {
        constexpr size_t ndims = 223;

        CATCH_SECTION("Float-Float") { test_types<float, float, ndims>(-1, 1, ntests); }
        CATCH_SECTION("Float-Float16") {
            test_types<float, svs::Float16, ndims>(-1, 1, ntests);
        }
        CATCH_SECTION("Float16-Float16") {
            test_types<svs::Float16, svs::Float16, ndims>(-1, 1, ntests);
        }
        CATCH_SECTION("Float-UInt8") { test_types<float, uint8_t, ndims>(0, 255, ntests); }
        CATCH_SECTION("UInt8-UInt8") {
            test_types<uint8_t, uint8_t, ndims>(0, 255, ntests);
        }
        CATCH_SECTION("Float-Int8") { test_types<float, int8_t, ndims>(-128, 127, ntests); }
        CATCH_SECTION("Int8-Int8") { test_types<int8_t, int8_t, ndims>(-128, 127, ntests); }
    }

    // Saving and Loading
    CATCH_SECTION("Saving and Loading") {
        svs_test::cleanup_temp_directory();
        auto x = svs::distance::DistanceL2{};
        CATCH_REQUIRE(svs::lib::test_self_save_load(x, svs_test::temp_directory()));
    }
}

// This function is capable of running both the static and dynamically sized versions
// of the distance computation kernels.
//
// For the statically sized versions, pass the nonzero number of dimensions as the third
// template parameter.
//
// For the dynamically sized version, pass '0' for the template parameter and specify
// the number of dimensions as the trailing function argument.
namespace {

template <size_t N> auto constexpr forward_extent(size_t /*unused*/) {
    return svs::lib::Val<N>{};
}
template <> auto constexpr forward_extent<0>(size_t x) { return x; }

template <typename Ea, typename Eb, size_t N, typename T>
void run_benchmark(size_t num_elements, T lo, T hi, size_t ndims = N) {
    auto data = svs::make_dense_array<Eb>(num_elements, forward_extent<N>(ndims));
    CATCH_REQUIRE((svs::getsize<1>(data) == ndims));
    CATCH_REQUIRE((svs::getsize<0>(data) == num_elements));

    // Randomly populate the dataset.
    std::vector<Ea> a;
    std::vector<Eb> b;

    auto generator_a = svs_test::make_generator<Ea>(lo, hi, 0xcafe);
    svs_test::populate(a, generator_a, ndims);

    auto generator_b = svs_test::make_generator<Eb>(lo, hi, 0xbeef);
    std::vector<double> reference_distances{};
    for (size_t i = 0; i < svs::getsize<0>(data); ++i) {
        svs_test::populate(b, generator_b, ndims);
        reference_distances.emplace_back(euclidean_reference(a, b));
        auto slice = data.slice(i);
        CATCH_REQUIRE((slice.size() == ndims));
        if (N != 0) {
            CATCH_REQUIRE((decltype(slice)::extent == N));
        }
        std::copy(b.begin(), b.end(), slice.begin());
    }

    std::vector<float> results(num_elements);
    auto distance = svs::distance::DistanceL2{};
    auto aspan = std::span(a);
    NAMED_TEMPLATE_BENCHMARK("EuclideanDistance", (Ea, Eb, svs_test::Val<N>), ndims) {
        for (uint32_t i = 0; i < svs::getsize<0>(data); ++i) {
            results[i] = svs::distance::compute(distance, aspan, data.slice(i));
        }
    };

    // Sanity Check
    bool check = std::equal(
        results.begin(),
        results.end(),
        reference_distances.begin(),
        [](const float& x, const float& y) { return x == Catch::Approx(y); }
    );
    CATCH_REQUIRE(check == true);
}
} // anonymous namespace

/////
///// Benchmarks
/////

CATCH_TEST_CASE(
    "Benchmark Euclidean Distance",
    "[distance][euclidean_distance][benchmark_suite][!benchmark]"
) {
    auto num_elements = 1000000;
    // Types: `float` and `float`
    run_benchmark<float, float, 128>(num_elements, -100.0f, 100.0f);
    run_benchmark<float, float, 0>(num_elements, -100.0f, 100.0f, 128);
    run_benchmark<float, float, 100>(num_elements, -100.0f, 100.0f);
    run_benchmark<float, float, 0>(num_elements, -100.0f, 100.0f, 100);

    // Types: `float` and `svs::Float16`
    run_benchmark<float, svs::Float16, 128>(num_elements, -100.0f, 100.0f);
    run_benchmark<float, svs::Float16, 0>(num_elements, -100.0f, 100.0f, 128);
    run_benchmark<float, svs::Float16, 100>(num_elements, -100.0f, 100.0f);
    run_benchmark<float, svs::Float16, 0>(num_elements, -100.0f, 100.0f, 100);

    // Types: `svs::Float16` and `svs::Float16`
    run_benchmark<svs::Float16, svs::Float16, 128>(num_elements, -100.0f, 100.0f);
    run_benchmark<svs::Float16, svs::Float16, 0>(num_elements, -100.0f, 100.0f, 128);
    run_benchmark<svs::Float16, svs::Float16, 100>(num_elements, -100.0f, 100.0f);
    run_benchmark<svs::Float16, svs::Float16, 0>(num_elements, -100.0f, 100.0f, 100);

    // Types: `float` and `int8_t`
    run_benchmark<float, int8_t, 128>(num_elements, -128, 127);
    run_benchmark<float, int8_t, 0>(num_elements, -128, 127, 128);
    run_benchmark<float, int8_t, 100>(num_elements, -128, 127);
    run_benchmark<float, int8_t, 0>(num_elements, -128, 127, 100);

    // Types: `float` and `uint8_t`
    run_benchmark<float, uint8_t, 128>(num_elements, 0, 255);
    run_benchmark<float, uint8_t, 0>(num_elements, 0, 255, 128);
    run_benchmark<float, uint8_t, 100>(num_elements, 0, 255);
    run_benchmark<float, uint8_t, 0>(num_elements, 0, 255, 100);

    // Types: `uint8_t` and `uint8_t`
    run_benchmark<uint8_t, uint8_t, 128>(num_elements, 0, 255);
    run_benchmark<uint8_t, uint8_t, 0>(num_elements, 0, 255, 128);
    run_benchmark<uint8_t, uint8_t, 100>(num_elements, 0, 255);
    run_benchmark<uint8_t, uint8_t, 0>(num_elements, 0, 255, 100);

    // Types: `int8_t` and `int8_t`
    run_benchmark<int8_t, int8_t, 128>(num_elements, -128, 127);
    run_benchmark<int8_t, int8_t, 0>(num_elements, -128, 127, 128);
    run_benchmark<int8_t, int8_t, 100>(num_elements, -128, 127);
    run_benchmark<int8_t, int8_t, 0>(num_elements, -128, 127, 100);
}

namespace {
// Stand-in kernel: counts probe calls to check the once-per-kernel gate.
struct CountingKernel {
    static inline int probe_calls = 0;
    static bool compiled_with_avx512() {
        ++probe_calls;
        return true;
    }
};
} // namespace

CATCH_TEST_CASE("AVX512 dispatch warning", "[core][distance][dispatch]") {
    namespace detail = svs::distance::detail;
    using svs::distance::AVX_AVAILABILITY;
    int count = 0;
    auto sink = [&]() { ++count; };

    CATCH_SECTION("message") {
        CATCH_REQUIRE(
            detail::dispatch_warning_format.find(detail::dispatch_warning_env_name()) !=
            std::string_view::npos
        );
        CATCH_REQUIRE(detail::dispatch_warning_format.find("{}") != std::string_view::npos);
        constexpr std::string_view gcc = "void f() [with Kernel = A<1, B>]";
        constexpr std::string_view clang = "void f() [Kernel = A<1, B>]";
        CATCH_REQUIRE(detail::template_argument_name(gcc) == "A<1, B>");
        CATCH_REQUIRE(detail::template_argument_name(clang) == "A<1, B>");
        CATCH_REQUIRE(detail::template_argument_name("f()") == "f()");
    }

    CATCH_SECTION("exactly one warning per process flag") {
        std::atomic<bool> warned{false};
        CATCH_REQUIRE(detail::warn_once_if_needed(false, warned, sink));
        for (size_t i = 0; i < 5; ++i) {
            CATCH_REQUIRE(!detail::warn_once_if_needed(false, warned, sink));
        }
        CATCH_REQUIRE(count == 1);
    }

    CATCH_SECTION("suppressed: no warning") {
        std::atomic<bool> warned{false};
        CATCH_REQUIRE(!detail::warn_once_if_needed(true, warned, sink));
        CATCH_REQUIRE(!detail::warn_once_if_needed(false, warned, sink));
        CATCH_REQUIRE(count == 0);
    }

    CATCH_SECTION("probe runs once per kernel") {
        for (size_t i = 0; i < 4; ++i) {
            detail::check_avx512_kernel<CountingKernel>();
        }
        CATCH_REQUIRE(CountingKernel::probe_calls == 1);
        CATCH_REQUIRE(detail::avx512_kernel_checked<CountingKernel>.load());
    }

    CATCH_SECTION("probe answers from where the kernel is compiled") {
        // Outside the dispatch surface, so instantiated in this TU at its own flags.
        CATCH_REQUIRE(
            svs::distance::L2Impl<svs::Dynamic, double, double, AVX_AVAILABILITY::AVX512>::
                compiled_with_avx512() == (SVS_AVX512_F != 0)
        );
#if defined(__x86_64__) && defined(SVS_ISA_LEVEL_AVX512) && \
    !defined(SVS_NO_DISPATCH_WARNING)
        // In the surface: the probe comes from the AVX512 object, whatever this TU's flags.
        CATCH_REQUIRE(
            svs::distance::L2Impl<svs::Dynamic, float, float, AVX_AVAILABILITY::AVX512>::
                compiled_with_avx512()
        );
        CATCH_REQUIRE(svs::distance::L2Impl<128, int8_t, int8_t, AVX_AVAILABILITY::AVX512>::
                          compiled_with_avx512());
#endif
    }

    CATCH_SECTION("environment variable parsing") {
        CATCH_REQUIRE(!detail::suppression_requested(nullptr));
        CATCH_REQUIRE(!detail::suppression_requested(""));
        CATCH_REQUIRE(!detail::suppression_requested("0"));
        CATCH_REQUIRE(detail::suppression_requested("1"));

        const char* name = detail::dispatch_warning_env_name();
        const char* previous = std::getenv(name);
        std::optional<std::string> saved;
        if (previous != nullptr) {
            saved = previous;
        }
        setenv(name, "1", 1);
        CATCH_REQUIRE(detail::suppression_requested(std::getenv(name)));
        unsetenv(name);
        CATCH_REQUIRE(!detail::suppression_requested(std::getenv(name)));
        if (saved) {
            setenv(name, saved->c_str(), 1);
        }
    }
}
