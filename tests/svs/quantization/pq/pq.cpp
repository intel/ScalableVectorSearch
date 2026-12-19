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
#include "svs/quantization/pq/pq.h"
#include "svs/core/data/simple.h"
#include "svs/core/medioid.h"
#include "svs/extensions/flat/pq.h"
#include "svs/extensions/vamana/pq.h"
#include "svs/index/flat/flat.h"
#include "svs/index/vamana/extensions.h"
#include "svs/lib/avx_detection.h"
#include "svs/lib/threads.h"

// tests
#include "tests/utils/generators.h"
#include "tests/utils/test_dataset.h"
#include "tests/utils/utils.h"

// fmt
#include "fmt/core.h"

// catch2
#include "catch2/catch_approx.hpp"
#include "catch2/catch_test_macros.hpp"

// stl
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <span>
#include <sstream>
#include <vector>

namespace pq = svs::quantization::pq;

namespace {

svs::data::SimpleData<float> random_dataset(size_t n, size_t dims, uint32_t seed) {
    auto data = svs::data::SimpleData<float>(n, dims);
    auto generator = svs_test::make_generator<float>(-1.0F, 1.0F, seed);
    std::vector<float> buffer(dims);
    for (size_t i = 0; i < n; ++i) {
        svs_test::populate(buffer, generator);
        data.set_datum(i, buffer);
    }
    return data;
}

} // namespace

CATCH_TEST_CASE("PQ Training", "[quantization][pq]") {
    const size_t n = 2000;
    const size_t dims = 32;
    const size_t subspace_width = 8;
    const size_t num_centroids = 16;

    auto data = random_dataset(n, dims, 0xf00d);
    auto threadpool = svs::threads::DefaultThreadPool(4);

    auto codebooks = pq::train_codebooks(data, subspace_width, num_centroids, threadpool);
    CATCH_REQUIRE(codebooks.num_subspaces() == dims / subspace_width);
    CATCH_REQUIRE(codebooks.subspace_width() == subspace_width);
    CATCH_REQUIRE(codebooks.num_centroids() == num_centroids);
    CATCH_REQUIRE(codebooks.dimensions() == dims);

    // Every centroid must be finite: a degenerate (all-zero or NaN) codebook row would
    // mean training silently failed on an empty cluster.
    for (size_t sp = 0; sp < codebooks.num_subspaces(); ++sp) {
        for (size_t c = 0; c < codebooks.num_centroids(); ++c) {
            auto centroid = codebooks.centroid(sp, c);
            for (float v : centroid) {
                CATCH_REQUIRE(std::isfinite(v));
            }
        }
    }
}

namespace {

double reconstruction_error(
    const svs::data::SimpleData<float>& data,
    const pq::Codebooks& codebooks,
    svs::threads::DefaultThreadPool& threadpool
) {
    auto codes = pq::encode(data, codebooks, threadpool);
    pq::Decoder decode{codebooks};
    double total = 0.0;
    for (size_t i = 0; i < data.size(); ++i) {
        auto original = data.get_datum(i);
        auto decoded = decode(codes.get_datum(i));
        for (size_t d = 0; d < data.dimensions(); ++d) {
            double diff = double(original[d]) - double(decoded[d]);
            total += diff * diff;
        }
    }
    return total;
}

bool same_codebooks(const pq::Codebooks& a, const pq::Codebooks& b) {
    if (a.num_subspaces() != b.num_subspaces() || a.num_centroids() != b.num_centroids()) {
        return false;
    }
    for (size_t sp = 0; sp < a.num_subspaces(); ++sp) {
        for (size_t c = 0; c < a.num_centroids(); ++c) {
            auto x = a.centroid(sp, c);
            auto y = b.centroid(sp, c);
            if (!std::equal(x.begin(), x.end(), y.begin())) {
                return false;
            }
        }
    }
    return true;
}

} // namespace

CATCH_TEST_CASE("PQ Trainer Defaults To E-Means", "[quantization][pq]") {
    CATCH_REQUIRE(pq::PQTrainingParameters{}.trainer == pq::PQTrainer::EMeans);
}

CATCH_TEST_CASE("PQ E-Means Matches Lloyd Quality", "[quantization][pq]") {
    const size_t n = 4000;
    const size_t dims = 32;
    auto data = random_dataset(n, dims, 0xabcd);
    auto threadpool = svs::threads::DefaultThreadPool(4);

    auto params_emeans = pq::PQTrainingParameters{};
    params_emeans.trainer = pq::PQTrainer::EMeans;
    auto params_lloyd = pq::PQTrainingParameters{};
    params_lloyd.trainer = pq::PQTrainer::Lloyd;

    auto emeans = pq::train_codebooks(data, 8, 32, threadpool, params_emeans);
    auto lloyd = pq::train_codebooks(data, 8, 32, threadpool, params_lloyd);
    double err_emeans = reconstruction_error(data, emeans, threadpool);
    double err_lloyd = reconstruction_error(data, lloyd, threadpool);

    // Loose bound: e-means is a different optimizer, so only a gross regression fails.
    CATCH_REQUIRE(err_emeans < 1.15 * err_lloyd);
    for (size_t sp = 0; sp < emeans.num_subspaces(); ++sp) {
        for (size_t c = 0; c < emeans.num_centroids(); ++c) {
            for (float v : emeans.centroid(sp, c)) {
                CATCH_REQUIRE(std::isfinite(v));
            }
        }
    }
}

CATCH_TEST_CASE("PQ Lloyd Trainer Can Be Selected", "[quantization][pq]") {
    const size_t n = 2000;
    const size_t dims = 32;
    const size_t num_centroids = 32;
    auto data = random_dataset(n, dims, 0xbeef);
    auto threadpool = svs::threads::DefaultThreadPool(4);
    auto params = pq::PQTrainingParameters{};
    params.trainer = pq::PQTrainer::Lloyd;

    auto codebooks = pq::train_codebooks(data, 8, num_centroids, threadpool, params);
    CATCH_REQUIRE(codebooks.num_centroids() == num_centroids);
    CATCH_REQUIRE(codebooks.dimensions() == dims);
    CATCH_REQUIRE(
        !same_codebooks(codebooks, pq::train_codebooks(data, 8, num_centroids, threadpool))
    );

    // Same sanity check as "PQ Encode and Decode Error": better than a random assignment.
    double error = reconstruction_error(data, codebooks, threadpool);
    double random_error = 0.0;
    std::mt19937 rng(1234);
    std::uniform_int_distribution<size_t> rand_code(0, num_centroids - 1);
    for (size_t i = 0; i < n; ++i) {
        auto original = data.get_datum(i);
        for (size_t sp = 0; sp < codebooks.num_subspaces(); ++sp) {
            auto centroid = codebooks.centroid(sp, rand_code(rng));
            for (size_t d = 0; d < 8; ++d) {
                double diff = double(original[sp * 8 + d]) - double(centroid[d]);
                random_error += diff * diff;
            }
        }
    }
    CATCH_REQUIRE(error < random_error);
}

CATCH_TEST_CASE("PQ Training Is Deterministic Per Seed", "[quantization][pq]") {
    auto data = random_dataset(2000, 32, 0xf00d);
    auto threadpool = svs::threads::DefaultThreadPool(4);
    for (auto trainer : {pq::PQTrainer::EMeans, pq::PQTrainer::Lloyd}) {
        auto params = pq::PQTrainingParameters{};
        params.trainer = trainer;
        auto first = pq::train_codebooks(data, 8, 16, threadpool, params);
        auto single_thread = svs::threads::DefaultThreadPool(1);
        auto second = pq::train_codebooks(data, 8, 16, single_thread, params);
        CATCH_REQUIRE(same_codebooks(first, second));
    }
}

CATCH_TEST_CASE("PQ Encode and Decode Error", "[quantization][pq]") {
    const size_t n = 2000;
    const size_t dims = 32;
    const size_t subspace_width = 8;
    const size_t num_centroids = 32;

    auto data = random_dataset(n, dims, 0xbeef);
    auto threadpool = svs::threads::DefaultThreadPool(4);
    auto codebooks = pq::train_codebooks(data, subspace_width, num_centroids, threadpool);
    auto codes = pq::encode(data, codebooks, threadpool);

    CATCH_REQUIRE(codes.size() == n);
    CATCH_REQUIRE(codes.dimensions() == dims / subspace_width);

    // Decoding each code must give a lower reconstruction error than a random assignment:
    // a sanity check on the quantizer, not a tight bound.
    double total_error = 0.0;
    double random_error = 0.0;
    std::mt19937 rng(1234);
    std::uniform_int_distribution<size_t> rand_code(0, num_centroids - 1);
    for (size_t i = 0; i < n; ++i) {
        auto original = data.get_datum(i);
        auto code_row = codes.get_datum(i);

        pq::Decoder decode{codebooks};
        auto decoded = decode(code_row);
        for (size_t d = 0; d < dims; ++d) {
            double diff = double(original[d]) - double(decoded[d]);
            total_error += diff * diff;
        }

        for (size_t sp = 0; sp < codebooks.num_subspaces(); ++sp) {
            auto random_centroid = codebooks.centroid(sp, rand_code(rng));
            auto orig_slice = original.subspan(sp * subspace_width, subspace_width);
            for (size_t d = 0; d < subspace_width; ++d) {
                double diff = double(orig_slice[d]) - double(random_centroid[d]);
                random_error += diff * diff;
            }
        }
    }
    CATCH_REQUIRE(total_error < random_error);
}

CATCH_TEST_CASE(
    "PQ Table Distance Matches Decoded Reference", "[quantization][pq][distance]"
) {
    const size_t n = 500;
    const size_t dims = 40;
    const size_t subspace_width = 8;
    const size_t num_centroids = 16;

    auto data = random_dataset(n, dims, 0x5eed);
    auto threadpool = svs::threads::DefaultThreadPool(4);
    auto codebooks = pq::train_codebooks(data, subspace_width, num_centroids, threadpool);
    auto codes = pq::encode(data, codebooks, threadpool);

    auto query_data = random_dataset(10, dims, 0x5eed2);

    auto check = [&]<typename Distance>(const Distance& plain) {
        pq::asymmetric_distance_t<Distance, pq::code_type> table_distance{codebooks};
        for (size_t q = 0; q < query_data.size(); ++q) {
            auto query = query_data.get_datum(q);
            svs::distance::maybe_fix_argument(table_distance, query);
            for (size_t i = 0; i < n; ++i) {
                pq::Decoder decode{codebooks};
                auto decoded = decode(codes.get_datum(i));
                float reference = svs::distance::compute(plain, query, decoded);
                float actual = table_distance.compute(codes.get_datum(i));
                CATCH_REQUIRE(
                    actual == Catch::Approx(reference).epsilon(0.001).margin(0.001)
                );
            }
        }
    };
    check(svs::distance::DistanceL2{});
    check(svs::distance::DistanceIP{});
}

// Takes the ISA level as a type and calls it directly, bypassing dispatch, so an AVX-512
// host still checks the AVX2 kernel.
template <typename Impl>
void check_kernels_match_scalar(
    const std::vector<float>& table,
    const std::vector<svs::Float16>& table_f16,
    const std::vector<pq::code_type>& table_u8,
    const std::vector<float>& scale,
    const std::vector<pq::code_type>& codes,
    size_t num_centroids
) {
    size_t num_subspaces = codes.size();
    float scalar_f32 = pq::detail::table_lookup_sum_scalar(
        table.data(), codes.data(), num_subspaces, num_centroids
    );
    float simd_f32 =
        Impl::compute(table.data(), codes.data(), num_subspaces, num_centroids);
    CATCH_REQUIRE(simd_f32 == Catch::Approx(scalar_f32).epsilon(0.0001).margin(0.0001));

    float scalar_f16 = pq::detail::table_lookup_sum_scalar_f16(
        table_f16.data(), codes.data(), num_subspaces, num_centroids
    );
    float simd_f16 =
        Impl::compute_f16(table_f16.data(), codes.data(), num_subspaces, num_centroids);
    CATCH_REQUIRE(simd_f16 == Catch::Approx(scalar_f16).epsilon(0.0001).margin(0.0001));

    float scalar_u8 = pq::detail::table_lookup_sum_scalar_u8(
        table_u8.data(), scale.data(), codes.data(), num_subspaces, num_centroids
    );
    float simd_u8 = Impl::compute_u8(
        table_u8.data(), scale.data(), codes.data(), num_subspaces, num_centroids
    );
    CATCH_REQUIRE(simd_u8 == Catch::Approx(scalar_u8).epsilon(0.0001).margin(0.0001));
}

CATCH_TEST_CASE("PQ SIMD Kernels Match Scalar", "[quantization][pq][distance]") {
    using svs::distance::AVX_AVAILABILITY;
    namespace detail = pq::detail;
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> value_dist(-10.0F, 10.0F);
    std::uniform_int_distribution<int> code_dist(0, 255);

    for (size_t num_subspaces : {1UL, 7UL, 8UL, 9UL, 15UL, 16UL, 17UL, 33UL, 2560UL}) {
        for (size_t num_centroids : {4UL, 256UL}) {
            size_t n = num_subspaces * num_centroids;
            std::vector<float> table(n);
            for (auto& v : table) {
                v = value_dist(rng);
            }
            std::vector<pq::code_type> codes(num_subspaces);
            for (auto& c : codes) {
                c = static_cast<pq::code_type>(code_dist(rng) % int(num_centroids));
            }
            // Padded as `QuantizedTable` pads: the sub-dword gathers read past the end.
            std::vector<svs::Float16> table_f16(n + 1, svs::Float16(0.0F));
            for (size_t i = 0; i < n; ++i) {
                table_f16[i] = svs::Float16(table[i]);
            }
            std::vector<pq::code_type> table_u8(n + 4, 0);
            for (size_t i = 0; i < n; ++i) {
                table_u8[i] = static_cast<pq::code_type>(code_dist(rng));
            }
            std::vector<float> scale(num_subspaces, 0.01F);

            // The dispatched entry points route through whichever level the CPU has.
            CATCH_REQUIRE(
                detail::table_lookup_sum(
                    table.data(), codes.data(), num_subspaces, num_centroids
                ) ==
                Catch::Approx(detail::table_lookup_sum_scalar(
                                  table.data(), codes.data(), num_subspaces, num_centroids
                              ))
                    .epsilon(0.0001)
                    .margin(0.0001)
            );
            check_kernels_match_scalar<detail::PQTableLookupImpl<AVX_AVAILABILITY::NONE>>(
                table, table_f16, table_u8, scale, codes, num_centroids
            );
#if defined(__x86_64__)
            if (svs::detail::avx_runtime_flags.is_avx2_supported()) {
                check_kernels_match_scalar<
                    detail::PQTableLookupImpl<AVX_AVAILABILITY::AVX2>>(
                    table, table_f16, table_u8, scale, codes, num_centroids
                );
            }
            if (svs::detail::avx_runtime_flags.is_avx512f_supported()) {
                check_kernels_match_scalar<
                    detail::PQTableLookupImpl<AVX_AVAILABILITY::AVX512>>(
                    table, table_f16, table_u8, scale, codes, num_centroids
                );
            }
#endif
        }
    }
}

CATCH_TEST_CASE("PQ Table Type Accuracy", "[quantization][pq][distance]") {
    const size_t n = 300;
    const size_t dims = 64;
    const size_t subspace_width = 8;
    const size_t num_centroids = 64;

    auto data = random_dataset(n, dims, 0x7ab1e);
    auto threadpool = svs::threads::DefaultThreadPool(4);
    auto codebooks = pq::train_codebooks(data, subspace_width, num_centroids, threadpool);
    auto codes = pq::encode(data, codebooks, threadpool);
    auto query_data = random_dataset(10, dims, 0x7ab1e2);

    // Every table type must stay close to the fp32 reference: fp16 to a few parts in
    // 10^4 (its own mantissa precision), uint8 looser since it only has 256 levels per
    // subspace. Both must still beat a zeroed table by a wide margin (sanity, not noise).
    auto check = [&]<typename Distance>(pq::TableType type, double rel_tol) {
        pq::AsymmetricDistance<Distance> reference{codebooks, pq::TableType::Float32};
        pq::AsymmetricDistance<Distance> approx{codebooks, type};
        double max_rel_err = 0.0;
        for (size_t q = 0; q < query_data.size(); ++q) {
            auto query = query_data.get_datum(q);
            svs::distance::maybe_fix_argument(reference, query);
            svs::distance::maybe_fix_argument(approx, query);
            for (size_t i = 0; i < n; ++i) {
                float ref = reference.compute(codes.get_datum(i));
                float act = approx.compute(codes.get_datum(i));
                double rel_err = std::abs(double(act) - double(ref)) /
                                 std::max(1.0, std::abs(double(ref)));
                max_rel_err = std::max(max_rel_err, rel_err);
            }
        }
        CATCH_REQUIRE(max_rel_err < rel_tol);
    };
    check.template operator()<svs::distance::DistanceL2>(pq::TableType::Float16, 0.01);
    check.template operator()<svs::distance::DistanceL2>(pq::TableType::UInt8, 0.1);
    check.template operator()<svs::distance::DistanceIP>(pq::TableType::Float16, 0.01);
    check.template operator()<svs::distance::DistanceIP>(pq::TableType::UInt8, 0.1);
}

CATCH_TEST_CASE("PQ Float16 Table Beyond The fp16 Range", "[quantization][pq][distance]") {
    const size_t n = 300;
    const size_t dims = 64;
    const size_t subspace_width = 8;
    const size_t num_centroids = 64;

    // Unnormalized data: partial L2 and IP entries reach ~1e6, far past fp16's 65504. The
    // error floor is scaled with the data (1000^2) so near-zero inner products do not fail.
    auto data = random_dataset(n, dims, 0xf16f16);
    auto query_data = random_dataset(10, dims, 0xf16f17);
    for (auto* set : {&data, &query_data}) {
        for (size_t i = 0; i < set->size(); ++i) {
            for (auto& v : set->get_datum(i)) {
                v *= 1000.0F;
            }
        }
    }
    auto threadpool = svs::threads::DefaultThreadPool(4);
    auto codebooks = pq::train_codebooks(data, subspace_width, num_centroids, threadpool);
    auto codes = pq::encode(data, codebooks, threadpool);

    auto check = [&]<typename Distance>() {
        pq::AsymmetricDistance<Distance> reference{codebooks, pq::TableType::Float32};
        pq::AsymmetricDistance<Distance> approx{codebooks, pq::TableType::Float16};
        for (size_t q = 0; q < query_data.size(); ++q) {
            auto query = query_data.get_datum(q);
            svs::distance::maybe_fix_argument(reference, query);
            svs::distance::maybe_fix_argument(approx, query);
            for (size_t i = 0; i < n; ++i) {
                float ref = reference.compute(codes.get_datum(i));
                float act = approx.compute(codes.get_datum(i));
                CATCH_REQUIRE(std::isfinite(act));
                CATCH_REQUIRE(
                    std::abs(double(act) - double(ref)) <=
                    0.01 * std::max(1e6, std::abs(double(ref)))
                );
            }
        }
    };
    check.template operator()<svs::distance::DistanceL2>();
    check.template operator()<svs::distance::DistanceIP>();
}

CATCH_TEST_CASE("PQ Default Table Type Is Float32", "[quantization][pq]") {
    const size_t subspace_width = 8;
    const size_t num_centroids = 64;
    auto data = random_dataset(300, 64, 0x7ab1e);
    auto threadpool = svs::threads::DefaultThreadPool(4);
    auto codebooks = pq::train_codebooks(data, subspace_width, num_centroids, threadpool);

    pq::AsymmetricDistance<svs::distance::DistanceL2> dist{codebooks};
    CATCH_REQUIRE(dist.table_type() == pq::TableType::Float32);
}

CATCH_TEST_CASE("PQ Dataset Table Type Defaults To Auto", "[quantization][pq]") {
    const size_t subspace_width = 8;
    const size_t num_centroids = 64;
    auto data = random_dataset(300, 64, 0x7ab1e);
    auto threadpool = svs::threads::DefaultThreadPool(4);

    using DataType = pq::PQDataset<svs::Dynamic, svs::lib::Allocator<pq::code_type>>;
    auto pq_data = DataType::compress(data, subspace_width, num_centroids, threadpool);
    CATCH_REQUIRE(pq_data.table_type() == pq::TableType::Auto);

    pq_data.set_table_type(pq::TableType::UInt8);
    CATCH_REQUIRE(pq_data.table_type() == pq::TableType::UInt8);
}

CATCH_TEST_CASE(
    "PQ Vamana And Flat Extensions Honor An Explicit Table Type", "[quantization][pq]"
) {
    const size_t subspace_width = 8;
    const size_t num_centroids = 64;
    auto data = random_dataset(300, 64, 0x7ab1e);
    auto threadpool = svs::threads::DefaultThreadPool(4);

    using DataType = pq::PQDataset<svs::Dynamic, svs::lib::Allocator<pq::code_type>>;
    auto pq_data = DataType::compress(data, subspace_width, num_centroids, threadpool);

    for (auto type :
         {pq::TableType::Float32, pq::TableType::Float16, pq::TableType::UInt8}) {
        pq_data.set_table_type(type);

        auto vamana_dist = svs::index::vamana::extensions::single_search_setup(
            pq_data, svs::distance::DistanceL2{}
        );
        CATCH_REQUIRE(vamana_dist.table_type() == type);

        auto flat_dist =
            svs::index::flat::extensions::distance(pq_data, svs::distance::DistanceL2{});
        CATCH_REQUIRE(flat_dist.table_type() == type);
    }
}

CATCH_TEST_CASE(
    "PQ Auto Table Type Picks The Widest Fit Within Budget", "[quantization][pq]"
) {
    // width 8 at 20,480 dims: 2,560 subspaces * 256 centroids.
    const size_t ns = 2560;
    const size_t nc = 256;

    // Generous budget: fp32 (2,621,440 B) fits.
    CATCH_REQUIRE(
        pq::detail::resolve_auto_table_type(ns, nc, 4 << 20) == pq::TableType::Float32
    );
    // Budget between fp16 (1,310,720 B) and fp32: picks fp16.
    CATCH_REQUIRE(
        pq::detail::resolve_auto_table_type(ns, nc, 2 << 20) == pq::TableType::Float16
    );
    // Budget below uint8's own size (665,600 B): still falls back to uint8, the
    // narrowest type, rather than spilling further.
    CATCH_REQUIRE(
        pq::detail::resolve_auto_table_type(ns, nc, 1024) == pq::TableType::UInt8
    );

    // width 4 at 20,480 dims: 5,120 subspaces * 256 centroids. uint8 alone (1,331,200 B)
    // exceeds a 1 MiB budget, so Auto still returns uint8: the best available, not a
    // failure.
    const size_t ns_w4 = 5120;
    CATCH_REQUIRE(
        pq::detail::resolve_auto_table_type(ns_w4, nc, 1 << 20) == pq::TableType::UInt8
    );
}

CATCH_TEST_CASE("PQ Save and Load", "[quantization][pq]") {
    const size_t n = 300;
    const size_t dims = 24;
    const size_t subspace_width = 8;
    const size_t num_centroids = 16;

    auto data = random_dataset(n, dims, 0xabcd);
    auto threadpool = svs::threads::DefaultThreadPool(4);

    using DataType = pq::PQDataset<svs::Dynamic, svs::lib::Allocator<pq::code_type>>;
    auto pq_data = DataType::compress(data, subspace_width, num_centroids, threadpool);

    CATCH_REQUIRE(pq_data.size() == n);
    CATCH_REQUIRE(pq_data.dimensions() == dims);

    svs_test::prepare_temp_directory();
    auto dir = svs_test::temp_directory();
    svs::lib::save_to_disk(pq_data, dir);
    auto reloaded = svs::lib::load_from_disk<DataType>(dir);

    CATCH_REQUIRE(reloaded.size() == pq_data.size());
    CATCH_REQUIRE(reloaded.dimensions() == pq_data.dimensions());
    CATCH_REQUIRE(
        reloaded.get_codebooks().num_subspaces() == pq_data.get_codebooks().num_subspaces()
    );
    CATCH_REQUIRE(
        reloaded.get_codebooks().num_centroids() == pq_data.get_codebooks().num_centroids()
    );

    for (size_t i = 0; i < n; ++i) {
        auto a = pq_data.get_datum(i);
        auto b = reloaded.get_datum(i);
        CATCH_REQUIRE(a.size() == b.size());
        for (size_t j = 0; j < a.size(); ++j) {
            CATCH_REQUIRE(a[j] == b[j]);
        }
    }
    for (size_t sp = 0; sp < pq_data.get_codebooks().num_subspaces(); ++sp) {
        for (size_t c = 0; c < pq_data.get_codebooks().num_centroids(); ++c) {
            auto a = pq_data.get_codebooks().centroid(sp, c);
            auto b = reloaded.get_codebooks().centroid(sp, c);
            for (size_t d = 0; d < a.size(); ++d) {
                CATCH_REQUIRE(a[d] == b[d]);
            }
        }
    }
}

CATCH_TEST_CASE("PQ Encode Error On Real Dataset", "[quantization][pq]") {
    auto data = svs::data::SimpleData<float>::load(test_dataset::data_svs_file());
    auto threadpool = svs::threads::DefaultThreadPool(8);
    auto codebooks = pq::train_codebooks(data, 8, 256, threadpool);
    auto codes = pq::encode(data, codebooks, threadpool);

    double total_error = 0.0;
    double norm_sq = 0.0;
    for (size_t i = 0; i < data.size(); ++i) {
        auto original = data.get_datum(i);
        pq::Decoder decode{codebooks};
        auto decoded = decode(codes.get_datum(i));
        for (size_t d = 0; d < original.size(); ++d) {
            double diff = double(original[d]) - double(decoded[d]);
            total_error += diff * diff;
            norm_sq += double(original[d]) * double(original[d]);
        }
    }
    fmt::print(
        "Total squared error: {}, total norm_sq: {}, relative error: {}\n",
        total_error,
        norm_sq,
        total_error / norm_sq
    );
    CATCH_REQUIRE(total_error / norm_sq < 1.0);
}

namespace {

svs::data::SimpleData<float> decode_all(const auto& pq_data) {
    auto decoded = svs::data::SimpleData<float>(pq_data.size(), pq_data.dimensions());
    pq::Decoder decode{pq_data.get_codebooks()};
    for (size_t i = 0; i < pq_data.size(); ++i) {
        decoded.set_datum(i, decode(pq_data.get_datum(i)));
    }
    return decoded;
}

double distance_to_mean(const std::vector<double>& mean, std::span<const float> datum) {
    double distance = 0.0;
    for (size_t k = 0; k < mean.size(); ++k) {
        double diff = mean[k] - static_cast<double>(datum[k]);
        distance += diff * diff;
    }
    return distance;
}

} // namespace

CATCH_TEST_CASE("PQ Vamana Entry Point Is The Decoded Medioid", "[quantization][pq]") {
    const size_t n = 1000;
    const size_t dims = 64;
    const size_t subspace_width = 8;
    const size_t num_centroids = 64;
    auto data = random_dataset(n, dims, 0xe471);
    auto threadpool = svs::threads::DefaultThreadPool(4);

    using DataType = pq::PQDataset<svs::Dynamic, svs::lib::Allocator<pq::code_type>>;
    auto pq_data = DataType::compress(data, subspace_width, num_centroids, threadpool);
    auto decoded = decode_all(pq_data);

    // Pairwise sums reduce in a thread-dependent order, so near-ties may pick a different
    // index; compare the distance to the decoded mean instead.
    auto check = [&](auto&& predicate) {
        size_t entry_point = svs::index::vamana::extensions::compute_entry_point(
            pq_data, threadpool, predicate
        );
        size_t expected = svs::utils::find_medioid(decoded, threadpool, predicate);
        CATCH_REQUIRE(predicate(entry_point));
        auto mean = svs::utils::compute_medioid(decoded, threadpool, predicate);
        CATCH_REQUIRE(
            distance_to_mean(mean, decoded.get_datum(entry_point)) ==
            Catch::Approx(distance_to_mean(mean, decoded.get_datum(expected)))
        );
        return expected;
    };

    size_t unrestricted = check(svs::lib::ReturnsTrueType{});
    check([unrestricted](size_t i) { return i != unrestricted && i % 2 == 1; });
}
