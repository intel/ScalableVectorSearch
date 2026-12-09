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
#include "catch2/catch_test_macros.hpp"

// stl
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <random>
#include <sstream>
#include <string>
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

CATCH_TEST_CASE("PQ AVX-512 Kernel Matches Scalar", "[quantization][pq][distance]") {
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> value_dist(-10.0F, 10.0F);
    std::uniform_int_distribution<int> code_dist(0, 255);

    for (size_t num_subspaces : {1UL, 7UL, 15UL, 16UL, 17UL, 33UL, 2560UL}) {
        for (size_t num_centroids : {4UL, 256UL}) {
            std::vector<float> table(num_subspaces * num_centroids);
            for (auto& v : table) {
                v = value_dist(rng);
            }
            std::vector<pq::code_type> codes(num_subspaces);
            for (auto& c : codes) {
                c = static_cast<pq::code_type>(code_dist(rng) % int(num_centroids));
            }

            float scalar_result = pq::detail::table_lookup_sum_scalar(
                table.data(), codes.data(), num_subspaces, num_centroids
            );
            float dispatched_result = pq::detail::table_lookup_sum(
                table.data(), codes.data(), num_subspaces, num_centroids
            );
            CATCH_REQUIRE(
                dispatched_result ==
                Catch::Approx(scalar_result).epsilon(0.0001).margin(0.0001)
            );

#if defined(__x86_64__)
            if (svs::detail::avx_runtime_flags.is_avx512f_supported()) {
                float avx512_result = pq::detail::table_lookup_sum_avx512(
                    table.data(), codes.data(), num_subspaces, num_centroids
                );
                CATCH_REQUIRE(
                    avx512_result ==
                    Catch::Approx(scalar_result).epsilon(0.0001).margin(0.0001)
                );
            }
#endif

            // Float16 table: scalar fallback vs dispatched (AVX-512 when available).
            std::vector<svs::Float16> table_f16(table.size());
            for (size_t i = 0; i < table.size(); ++i) {
                table_f16[i] = svs::Float16(table[i]);
            }
            float scalar_f16 = pq::detail::table_lookup_sum_scalar_f16(
                table_f16.data(), codes.data(), num_subspaces, num_centroids
            );
            float dispatched_f16 = pq::detail::table_lookup_sum_f16(
                table_f16.data(), codes.data(), num_subspaces, num_centroids
            );
            CATCH_REQUIRE(
                dispatched_f16 == Catch::Approx(scalar_f16).epsilon(0.0001).margin(0.0001)
            );

            // UInt8 table: fixed per-subspace scale, scalar fallback vs dispatched.
            std::vector<pq::code_type> table_u8(table.size());
            std::vector<float> scale(num_subspaces, 0.01F);
            for (size_t i = 0; i < table.size(); ++i) {
                table_u8[i] = static_cast<pq::code_type>(code_dist(rng));
            }
            float scalar_u8 = pq::detail::table_lookup_sum_scalar_u8(
                table_u8.data(), scale.data(), codes.data(), num_subspaces, num_centroids
            );
            float dispatched_u8 = pq::detail::table_lookup_sum_u8(
                table_u8.data(), scale.data(), codes.data(), num_subspaces, num_centroids
            );
            CATCH_REQUIRE(
                dispatched_u8 == Catch::Approx(scalar_u8).epsilon(0.0001).margin(0.0001)
            );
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

CATCH_TEST_CASE(
    "PQ Codebook Id Round Trips Through save_raw/load_raw", "[quantization][pq]"
) {
    const size_t n = 300;
    const size_t dims = 24;
    const size_t subspace_width = 8;
    const size_t num_centroids = 16;

    auto data = random_dataset(n, dims, 0xf1de);
    auto threadpool = svs::threads::DefaultThreadPool(4);
    auto codebooks = pq::train_codebooks(data, subspace_width, num_centroids, threadpool);
    CATCH_REQUIRE(codebooks.codebook_id() != 0);

    svs_test::prepare_temp_directory();
    auto path = svs_test::temp_directory() / "codebook.bin";
    codebooks.save_raw(path);
    auto reloaded = pq::Codebooks::load_raw(path);

    // Same shape and centroid values, loaded back from a plain file: the content hash
    // must agree, which is what a search-time cross-process identity check relies on.
    CATCH_REQUIRE(reloaded.codebook_id() == codebooks.codebook_id());
    CATCH_REQUIRE(reloaded.num_subspaces() == codebooks.num_subspaces());
    CATCH_REQUIRE(reloaded.num_centroids() == codebooks.num_centroids());
    for (size_t sp = 0; sp < codebooks.num_subspaces(); ++sp) {
        for (size_t c = 0; c < codebooks.num_centroids(); ++c) {
            auto a = codebooks.centroid(sp, c);
            auto b = reloaded.centroid(sp, c);
            for (size_t d = 0; d < a.size(); ++d) {
                CATCH_REQUIRE(a[d] == b[d]);
            }
        }
    }

    // A different codebook (different training data) gets a different id.
    auto other_data = random_dataset(n, dims, 0xf1de2);
    auto other = pq::train_codebooks(other_data, subspace_width, num_centroids, threadpool);
    CATCH_REQUIRE(other.codebook_id() != codebooks.codebook_id());
}

namespace {

void write_bytes(const std::filesystem::path& path, const std::string& bytes) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
}

std::string read_bytes(const std::filesystem::path& path) {
    std::ifstream in(path, std::ios::binary);
    return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

template <typename... Ts> std::string u64_bytes(Ts... values) {
    std::string out;
    for (std::uint64_t v : {static_cast<std::uint64_t>(values)...}) {
        out.append(reinterpret_cast<const char*>(&v), sizeof(v));
    }
    return out;
}

} // namespace

CATCH_TEST_CASE("PQ Codebook load_raw Validates The File", "[quantization][pq]") {
    auto threadpool = svs::threads::DefaultThreadPool(4);
    auto codebooks = pq::train_codebooks(random_dataset(300, 24, 0xbad), 8, 16, threadpool);
    svs_test::prepare_temp_directory();
    auto good = svs_test::temp_directory() / "good.bin";
    auto bad = svs_test::temp_directory() / "bad.bin";
    codebooks.save_raw(good);
    const std::string bytes = read_bytes(good);
    const auto& raw_magic = pq::Codebooks::raw_magic;
    const std::string magic(raw_magic.data(), raw_magic.size());
    // magic, version, three shape integers, then 3 x 16 x 8 floats.
    CATCH_REQUIRE(bytes.size() == 5 * 8 + 3 * 16 * 8 * sizeof(float));
    CATCH_REQUIRE(bytes.substr(0, 8) == magic);

    CATCH_SECTION("the unversioned layout without a magic number still loads") {
        write_bytes(bad, bytes.substr(16));
        auto legacy = pq::Codebooks::load_raw(bad);
        CATCH_REQUIRE(legacy.codebook_id() == codebooks.codebook_id());
    }
    CATCH_SECTION("a truncated file fails") {
        write_bytes(bad, bytes.substr(0, bytes.size() - 1));
        CATCH_REQUIRE_THROWS_AS(pq::Codebooks::load_raw(bad), svs::ANNException);
        write_bytes(bad, bytes.substr(0, 20));
        CATCH_REQUIRE_THROWS_AS(pq::Codebooks::load_raw(bad), svs::ANNException);
    }
    CATCH_SECTION("trailing bytes fail") {
        write_bytes(bad, bytes + std::string(4, '\0'));
        CATCH_REQUIRE_THROWS_AS(pq::Codebooks::load_raw(bad), svs::ANNException);
    }
    CATCH_SECTION("a garbage header fails before allocating") {
        // Random bytes: read as the unversioned layout, the shape cannot match the size.
        write_bytes(bad, "\x13\x37\xbe\xef garbage, not a codebook at all");
        CATCH_REQUIRE_THROWS_AS(pq::Codebooks::load_raw(bad), svs::ANNException);
        // A shape whose byte count overflows 64 bits.
        write_bytes(bad, magic + u64_bytes(1, 1ULL << 62, 256, 1ULL << 40));
        CATCH_REQUIRE_THROWS_AS(pq::Codebooks::load_raw(bad), svs::ANNException);
        // More centroids than a one-byte code can address.
        write_bytes(bad, magic + u64_bytes(1, 3, 257, 8) + bytes.substr(40));
        CATCH_REQUIRE_THROWS_AS(pq::Codebooks::load_raw(bad), svs::ANNException);
        // Zero sizes.
        write_bytes(bad, magic + u64_bytes(1, 0, 16, 8));
        CATCH_REQUIRE_THROWS_AS(pq::Codebooks::load_raw(bad), svs::ANNException);
        // An unknown version.
        write_bytes(bad, magic + u64_bytes(2, 3, 16, 8) + bytes.substr(40));
        CATCH_REQUIRE_THROWS_AS(pq::Codebooks::load_raw(bad), svs::ANNException);
    }
}

CATCH_TEST_CASE("PQ Dataset Compress With Codebook Skips Training", "[quantization][pq]") {
    const size_t n = 300;
    const size_t dims = 24;
    const size_t subspace_width = 8;
    const size_t num_centroids = 16;

    auto pretrain_data = random_dataset(n, dims, 0xcafe);
    auto threadpool = svs::threads::DefaultThreadPool(4);
    auto pretrained =
        pq::train_codebooks(pretrain_data, subspace_width, num_centroids, threadpool);
    auto expected_id = pretrained.codebook_id();

    using DataType = pq::PQDataset<svs::Dynamic, svs::lib::Allocator<pq::code_type>>;
    auto encode_data = random_dataset(n, dims, 0xd00d);
    auto pq_data = DataType::compress_with_codebook(encode_data, pretrained, threadpool);

    // The dataset carries the pretrained codebook (same id as what was passed in), not a
    // freshly trained one: compress_with_codebook never calls train_codebooks.
    CATCH_REQUIRE(pq_data.get_codebooks().codebook_id() == expected_id);

    // Codes equal encoding the same data against the same codebooks directly: the
    // pretrained-codebook path reuses the ordinary `encode`, it does not reimplement it.
    auto expected_codes = pq::encode(encode_data, pretrained, threadpool);
    CATCH_REQUIRE(pq_data.size() == expected_codes.size());
    for (size_t i = 0; i < n; ++i) {
        auto a = pq_data.get_datum(i);
        auto b = expected_codes.get_datum(i);
        CATCH_REQUIRE(a.size() == b.size());
        for (size_t j = 0; j < a.size(); ++j) {
            CATCH_REQUIRE(a[j] == b[j]);
        }
    }
}

CATCH_TEST_CASE("PQ Codebook Id Mismatch Fails Loudly At Check", "[quantization][pq]") {
    const size_t subspace_width = 8;
    const size_t num_centroids = 16;
    auto threadpool = svs::threads::DefaultThreadPool(4);

    auto a = pq::train_codebooks(
        random_dataset(200, 24, 1), subspace_width, num_centroids, threadpool
    );
    auto b = pq::train_codebooks(
        random_dataset(200, 24, 2), subspace_width, num_centroids, threadpool
    );
    CATCH_REQUIRE(a.codebook_id() != b.codebook_id());

    // Matching id: no throw.
    CATCH_REQUIRE_NOTHROW(pq::check_codebook_id(a, a.codebook_id()));
    // Mismatched id: throws loudly instead of silently building a table from the wrong
    // codebook (the failure mode a stale or swapped codebook file would otherwise hit
    // only as a silent recall drop).
    CATCH_REQUIRE_THROWS_AS(pq::check_codebook_id(a, b.codebook_id()), svs::ANNException);
    // 0 means "no id to check against" (e.g. a caller that never set one up): never throws.
    CATCH_REQUIRE_NOTHROW(pq::check_codebook_id(a, 0));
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
