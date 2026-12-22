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

#include "svs/runtime/api_defs.h"
#include "svs/runtime/dynamic_vamana_index.h"
#include "svs/runtime/flat_index.h"
#include "svs/runtime/training.h"
#include "svs/runtime/vamana_index.h"

#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>

// For memory tracking
#include <fstream>
#include <optional>
#include <sys/resource.h>
#include <type_traits>
#include <unistd.h>

#include "utils.h"

namespace {

// Generate test data
std::vector<float> create_test_data(size_t n, size_t d, unsigned int seed = 123) {
    std::vector<float> data(n * d);
    std::mt19937 gen(seed);
    std::uniform_real_distribution<float> dis(0.0f, 1.0f);
    for (size_t i = 0; i < data.size(); ++i) {
        data[i] = dis(gen);
    }
    return data;
}

constexpr size_t test_d = 64;
constexpr size_t test_n = 100;

// Global test data - generated once and reused across all tests
inline const std::vector<float>& get_test_data() {
    static const std::vector<float> test_data = create_test_data(test_n, test_d, 123);
    return test_data;
}

size_t get_current_rss() {
    std::ifstream statm("/proc/self/statm");
    if (!statm.is_open()) {
        return 0;
    }
    size_t vsize, rss;
    statm >> vsize >> rss;
    size_t page_size = sysconf(_SC_PAGESIZE);
    return rss * page_size;
}

struct UsageInfo {
    size_t file_size;
    size_t rss_increase;
};

// ids 0-89: one crowded group next to the origin; ids 90-99: singletons at
// distances 10..19.
constexpr size_t grouped_crowd_size = 90;
constexpr size_t grouped_num_groups = 11;

std::vector<float> create_grouped_test_data() {
    std::vector<float> data(test_n * test_d, 0.0f);
    for (size_t i = 0; i < grouped_crowd_size; ++i) {
        data[i * test_d] = 0.001f * static_cast<float>(i);
    }
    for (size_t i = grouped_crowd_size; i < test_n; ++i) {
        data[i * test_d] = 10.0f + static_cast<float>(i - grouped_crowd_size);
    }
    return data;
}

std::vector<size_t> create_grouped_test_table() {
    std::vector<size_t> table(test_n, 0);
    for (size_t i = grouped_crowd_size; i < test_n; ++i) {
        table[i] = i - grouped_crowd_size + 1;
    }
    return table;
}

// Runs every `fn(i)` serially on the calling thread and counts the `parallel_for` calls,
// so a test can assert a build used the pool it was given instead of spawning its own.
struct CountingThreadPool : svs::runtime::v0::ThreadPoolInterface {
    size_t pool_size = 1;
    size_t num_calls = 0;
    bool fail = false;

    size_t size() const override { return pool_size; }

    void parallel_for(size_t n, const std::function<void(size_t)>& fn) override {
        ++num_calls;
        if (fail) {
            throw std::runtime_error("injected pool failed");
        }
        for (size_t i = 0; i < n; ++i) {
            fn(i);
        }
    }
};

} // namespace

// Template function to write and read an index
template <typename Index, typename BuildFunc>
void write_and_read_index(
    BuildFunc build_func,
    const std::vector<float>& xb,
    size_t n,
    size_t d,
    std::optional<svs::runtime::v0::StorageKind> storage_kind = std::nullopt,
    svs::runtime::v0::MetricType metric = svs::runtime::v0::MetricType::L2
) {
    // Build index
    Index* index = nullptr;
    svs::runtime::v0::Status status = build_func(&index);

    // Stop here if storage kind is not supported on this platform
    if constexpr (std::is_base_of_v<svs::runtime::v0::VamanaIndex, Index>) {
        if (storage_kind.has_value()) {
            if (!Index::check_storage_kind(*storage_kind).ok()) {
                CATCH_REQUIRE(!status.ok());
                return;
            }
        }
    }
    CATCH_REQUIRE(status.ok());
    CATCH_REQUIRE(index != nullptr);

    // Add data to index
    if constexpr (std::is_same_v<Index, svs::runtime::v0::FlatIndex> || std::is_same_v<Index, svs::runtime::v0::VamanaIndex>) {
        status = index->add(n, xb.data());
    } else {
        std::vector<size_t> labels(n);
        std::iota(labels.begin(), labels.end(), 0);
        status = index->add(n, labels.data(), xb.data());
    }
    CATCH_REQUIRE(status.ok());

    svs_test::prepare_temp_directory();
    auto temp_dir = svs_test::temp_directory();
    auto filename = temp_dir / "index_test.bin";

    // Serialize
    std::ofstream out(filename, std::ios::binary);
    CATCH_REQUIRE(out.is_open());
    status = index->save(out);
    CATCH_REQUIRE(status.ok());
    out.close();

    // Deserialize
    Index* loaded = nullptr;
    std::ifstream in(filename, std::ios::binary);
    CATCH_REQUIRE(in.is_open());

    if constexpr (std::is_same_v<Index, svs::runtime::v0::FlatIndex>) {
        status = Index::load(&loaded, in, metric);
    } else {
        CATCH_REQUIRE(storage_kind.has_value());
        status = Index::load(&loaded, in, metric, *storage_kind);
    }
    CATCH_REQUIRE(status.ok());
    CATCH_REQUIRE(loaded != nullptr);
    in.close();

    // Test basic functionality of loaded index
    const int nq = 5;
    const float* xq = xb.data();
    const int k = 10;

    std::vector<float> distances(nq * k);
    std::vector<size_t> result_labels(nq * k);

    status = loaded->search(nq, xq, k, distances.data(), result_labels.data());
    CATCH_REQUIRE(status.ok());

    // Clean up
    Index::destroy(index);
    Index::destroy(loaded);
}

// Template function to write and map an index
template <typename Index, typename BuildFunc>
void write_and_map_index(
    BuildFunc build_func,
    const std::vector<float>& xb,
    size_t n,
    size_t d,
    std::optional<svs::runtime::v0::StorageKind> storage_kind = std::nullopt,
    svs::runtime::v0::MetricType metric = svs::runtime::v0::MetricType::L2
) {
    // Build index
    Index* index = nullptr;
    svs::runtime::v0::Status status = build_func(&index);

    // Stop here if storage kind is not supported on this platform
    if constexpr (std::is_base_of_v<svs::runtime::v0::VamanaIndex, Index>) {
        if (storage_kind.has_value()) {
            if (!Index::check_storage_kind(*storage_kind).ok()) {
                CATCH_REQUIRE(!status.ok());
                return;
            }
        }
    }
    CATCH_REQUIRE(status.ok());
    CATCH_REQUIRE(index != nullptr);

    // Add data to index
    if constexpr (std::is_same_v<Index, svs::runtime::v0::FlatIndex> || std::is_same_v<Index, svs::runtime::v0::VamanaIndex>) {
        status = index->add(n, xb.data());
    } else {
        std::vector<size_t> labels(n);
        std::iota(labels.begin(), labels.end(), 0);
        status = index->add(n, labels.data(), xb.data());
    }
    CATCH_REQUIRE(status.ok());

    svs_test::prepare_temp_directory();
    auto temp_dir = svs_test::temp_directory();
    auto filename = temp_dir / "index_test.bin";

    // Serialize
    std::ofstream out(filename, std::ios::binary);
    CATCH_REQUIRE(out.is_open());
    status = index->save(out);
    CATCH_REQUIRE(status.ok());
    out.close();

    // Deserialize
    Index* loaded = nullptr;

    if constexpr (std::is_same_v<Index, svs::runtime::v0::FlatIndex>) {
        status = Index::map_to_file(&loaded, filename.c_str(), metric);
    } else {
        CATCH_REQUIRE(storage_kind.has_value());
        status = Index::map_to_file(&loaded, filename.c_str(), metric, *storage_kind);
    }
    CATCH_REQUIRE(status.ok());
    CATCH_REQUIRE(loaded != nullptr);

    // Test basic functionality of loaded index
    const int nq = 5;
    const float* xq = xb.data();
    const int k = 10;

    std::vector<float> distances(nq * k);
    std::vector<size_t> result_labels(nq * k);

    status = loaded->search(nq, xq, k, distances.data(), result_labels.data());
    CATCH_REQUIRE(status.ok());

    // Clean up
    Index::destroy(index);
    Index::destroy(loaded);
}

// Template function to write and map an index from an in-memory buffer
template <typename Index, typename BuildFunc>
void write_and_map_index_from_memory(
    BuildFunc build_func,
    const std::vector<float>& xb,
    size_t n,
    size_t d,
    std::optional<svs::runtime::v0::StorageKind> storage_kind = std::nullopt,
    svs::runtime::v0::MetricType metric = svs::runtime::v0::MetricType::L2
) {
    // Build index
    Index* index = nullptr;
    svs::runtime::v0::Status status = build_func(&index);

    // Stop here if storage kind is not supported on this platform
    if constexpr (std::is_base_of_v<svs::runtime::v0::VamanaIndex, Index>) {
        if (storage_kind.has_value()) {
            if (!Index::check_storage_kind(*storage_kind).ok()) {
                CATCH_REQUIRE(!status.ok());
                return;
            }
        }
    }
    CATCH_REQUIRE(status.ok());
    CATCH_REQUIRE(index != nullptr);

    // Add data to index
    if constexpr (std::is_same_v<Index, svs::runtime::v0::FlatIndex> || std::is_same_v<Index, svs::runtime::v0::VamanaIndex>) {
        status = index->add(n, xb.data());
    } else {
        std::vector<size_t> labels(n);
        std::iota(labels.begin(), labels.end(), 0);
        status = index->add(n, labels.data(), xb.data());
    }
    CATCH_REQUIRE(status.ok());

    std::stringstream ss{};
    status = index->save(ss);
    CATCH_REQUIRE(status.ok());

    auto payload = ss.str();
    CATCH_REQUIRE(!payload.empty());
    const size_t serialized_size = payload.size();

    std::vector<char> serialized(payload.size() + 1); // +1 for sentinel
    std::copy(payload.begin(), payload.end(), serialized.begin());
    // Keep a trailing sentinel to validate read_bytes for map_to_memory.
    serialized[payload.size()] = static_cast<char>(0x5A);

    Index* loaded = nullptr;
    size_t read_bytes = 0;
    if constexpr (std::is_same_v<Index, svs::runtime::v0::FlatIndex>) {
        status = Index::map_to_memory(
            &loaded, serialized.data(), serialized.size(), metric, &read_bytes
        );
    } else {
        CATCH_REQUIRE(storage_kind.has_value());
        status = Index::map_to_memory(
            &loaded,
            serialized.data(),
            serialized.size(),
            metric,
            *storage_kind,
            &read_bytes
        );
    }
    CATCH_REQUIRE(status.ok());
    CATCH_REQUIRE(loaded != nullptr);

    CATCH_REQUIRE(read_bytes < serialized.size());
    CATCH_REQUIRE(read_bytes == serialized_size);
    CATCH_REQUIRE(serialized[read_bytes] == static_cast<char>(0x5A));

    // Basic query against mapped index
    const int nq = 5;
    const float* xq = xb.data();
    const int k = 10;
    std::vector<float> distances(nq * k);
    std::vector<size_t> result_labels(nq * k);
    status = loaded->search(nq, xq, k, distances.data(), result_labels.data());
    CATCH_REQUIRE(status.ok());

    // Verify nullptr read_bytes path for map_to_memory.
    Index* loaded_without_read_bytes = nullptr;
    if constexpr (std::is_same_v<Index, svs::runtime::v0::FlatIndex>) {
        status = Index::map_to_memory(
            &loaded_without_read_bytes,
            serialized.data(),
            serialized.size(),
            metric,
            nullptr
        );
        CATCH_REQUIRE(status.ok());
        CATCH_REQUIRE(loaded_without_read_bytes != nullptr);
    } else {
        status = Index::map_to_memory(
            &loaded_without_read_bytes,
            serialized.data(),
            serialized.size(),
            metric,
            *storage_kind,
            nullptr
        );
        CATCH_REQUIRE(status.ok());
        CATCH_REQUIRE(loaded_without_read_bytes != nullptr);
    }

    // Clean up
    Index::destroy(index);
    Index::destroy(loaded);
    Index::destroy(loaded_without_read_bytes);
}

// Helper that writes and reads and index of requested size
// Reports memory usage
UsageInfo run_save_and_load_test(
    const size_t target_mibytes, size_t d, size_t graph_max_degree, size_t blocksize_exp
) {
    // Generate requested MiB of test data
    const size_t target_bytes = target_mibytes * 1024 * 1024;
    const size_t mem_test_n = target_bytes / (d * sizeof(float));

    svs_test::prepare_temp_directory();
    auto temp_dir = svs_test::temp_directory();
    auto filename = temp_dir / "memory_test_index.bin";

    {
        // Build Vamana FP32 index, scoped for memory cleanup
        auto large_test_data = create_test_data(mem_test_n, d, 456);

        // Add data to index
        std::vector<size_t> labels(mem_test_n);
        std::iota(labels.begin(), labels.end(), 0);

        size_t mem_before = get_current_rss();
        svs::runtime::v0::DynamicVamanaIndex* index = nullptr;
        svs::runtime::v0::VamanaIndex::BuildParams build_params{graph_max_degree};
        svs::runtime::v0::VamanaIndex::DynamicIndexParams dynamic_index_params{
            blocksize_exp};
        svs::runtime::v0::Status status = svs::runtime::v0::DynamicVamanaIndex::build(
            &index,
            d,
            svs::runtime::v0::MetricType::L2,
            svs::runtime::v0::StorageKind::FP32,
            build_params,
            {},
            dynamic_index_params
        );
        CATCH_REQUIRE(status.ok());
        CATCH_REQUIRE(index != nullptr);
        status = index->add(mem_test_n, labels.data(), large_test_data.data());
        CATCH_REQUIRE(status.ok());

        std::ofstream out(filename, std::ios::binary);
        CATCH_REQUIRE(out.is_open());
        status = index->save(out);
        CATCH_REQUIRE(status.ok());
        out.close();

        svs::runtime::v0::DynamicVamanaIndex::destroy(index);
        index = nullptr;
    }

    // Investigate the file size on disk
    size_t file_size = std::filesystem::file_size(filename);

    // Load the index from disk
    std::ifstream in(filename, std::ios::binary);
    CATCH_REQUIRE(in.is_open());

    // Monitor RSS increase
    size_t rss_before = get_current_rss();

    svs::runtime::v0::DynamicVamanaIndex* loaded = nullptr;
    auto status = svs::runtime::v0::DynamicVamanaIndex::load(
        &loaded, in, svs::runtime::v0::MetricType::L2, svs::runtime::v0::StorageKind::FP32
    );
    CATCH_REQUIRE(status.ok());
    CATCH_REQUIRE(loaded != nullptr);
    in.close();

    size_t rss_delta = get_current_rss() - rss_before;

    // Clean up
    svs::runtime::v0::DynamicVamanaIndex::destroy(loaded);
    loaded = nullptr;

    return {file_size, rss_delta};
}

CATCH_TEST_CASE("WriteAndReadIndexSVS", "[runtime]") {
    const auto& test_data = get_test_data();
    auto build_func = [](svs::runtime::v0::DynamicVamanaIndex** index) {
        svs::runtime::v0::VamanaIndex::BuildParams build_params{64};
        svs::runtime::v0::VamanaIndex::DynamicIndexParams dynamic_index_params{15};
        return svs::runtime::v0::DynamicVamanaIndex::build(
            index,
            test_d,
            svs::runtime::v0::MetricType::L2,
            svs::runtime::v0::StorageKind::FP32,
            build_params,
            {},
            dynamic_index_params
        );
    };
    write_and_read_index<svs::runtime::v0::DynamicVamanaIndex>(
        build_func, test_data, test_n, test_d, svs::runtime::v0::StorageKind::FP32
    );
}

CATCH_TEST_CASE("WriteAndReadIndexSVSFP16", "[runtime]") {
    const auto& test_data = get_test_data();
    auto build_func = [](svs::runtime::v0::DynamicVamanaIndex** index) {
        svs::runtime::v0::VamanaIndex::BuildParams build_params{64};
        svs::runtime::v0::VamanaIndex::DynamicIndexParams dynamic_index_params{16};
        return svs::runtime::v0::DynamicVamanaIndex::build(
            index,
            test_d,
            svs::runtime::v0::MetricType::L2,
            svs::runtime::v0::StorageKind::FP16,
            build_params,
            {},
            dynamic_index_params
        );
    };
    write_and_read_index<svs::runtime::v0::DynamicVamanaIndex>(
        build_func, test_data, test_n, test_d, svs::runtime::v0::StorageKind::FP16
    );
}

CATCH_TEST_CASE("WriteAndReadIndexSVSSQI8", "[runtime]") {
    const auto& test_data = get_test_data();
    auto build_func = [](svs::runtime::v0::DynamicVamanaIndex** index) {
        svs::runtime::v0::VamanaIndex::BuildParams build_params{64};
        svs::runtime::v0::VamanaIndex::DynamicIndexParams dynamic_index_params{17};
        return svs::runtime::v0::DynamicVamanaIndex::build(
            index,
            test_d,
            svs::runtime::v0::MetricType::L2,
            svs::runtime::v0::StorageKind::SQI8,
            build_params,
            {},
            dynamic_index_params
        );
    };
    write_and_read_index<svs::runtime::v0::DynamicVamanaIndex>(
        build_func, test_data, test_n, test_d, svs::runtime::v0::StorageKind::SQI8
    );
}

CATCH_TEST_CASE("WriteAndReadIndexSVSLVQ4x4", "[runtime]") {
    const auto& test_data = get_test_data();
    auto build_func = [](svs::runtime::v0::DynamicVamanaIndex** index) {
        svs::runtime::v0::VamanaIndex::BuildParams build_params{64};
        svs::runtime::v0::VamanaIndex::DynamicIndexParams dynamic_index_params{18};
        return svs::runtime::v0::DynamicVamanaIndex::build(
            index,
            test_d,
            svs::runtime::v0::MetricType::L2,
            svs::runtime::v0::StorageKind::LVQ4x4,
            build_params,
            {},
            dynamic_index_params
        );
    };
    write_and_read_index<svs::runtime::v0::DynamicVamanaIndex>(
        build_func, test_data, test_n, test_d, svs::runtime::v0::StorageKind::LVQ4x4
    );
}

CATCH_TEST_CASE("WriteAndReadIndexSVSVamanaLeanVec4x4", "[runtime]") {
    const auto& test_data = get_test_data();
    auto build_func = [](svs::runtime::v0::DynamicVamanaIndex** index) {
        svs::runtime::v0::VamanaIndex::BuildParams build_params{64};
        svs::runtime::v0::VamanaIndex::DynamicIndexParams dynamic_index_params{19};
        return svs::runtime::v0::DynamicVamanaIndexLeanVec::build(
            index,
            test_d,
            svs::runtime::v0::MetricType::L2,
            svs::runtime::v0::StorageKind::LeanVec4x4,
            32,
            build_params,
            {},
            dynamic_index_params
        );
    };
    write_and_read_index<svs::runtime::v0::DynamicVamanaIndex>(
        build_func, test_data, test_n, test_d, svs::runtime::v0::StorageKind::LeanVec4x4
    );
}

CATCH_TEST_CASE("WriteAndReadIndexSVSVamanaLeanVecLVQ4PrimaryOnly", "[runtime]") {
    const auto& test_data = get_test_data();
    auto build_func = [](svs::runtime::v0::DynamicVamanaIndex** index) {
        svs::runtime::v0::VamanaIndex::BuildParams build_params{64};
        svs::runtime::v0::VamanaIndex::DynamicIndexParams dynamic_index_params{19};
        return svs::runtime::v0::DynamicVamanaIndexLeanVec::build(
            index,
            test_d,
            svs::runtime::v0::MetricType::L2,
            svs::runtime::v0::StorageKind::LeanVecLVQ4PrimaryOnly,
            32,
            build_params,
            {},
            dynamic_index_params
        );
    };
    write_and_read_index<svs::runtime::v0::DynamicVamanaIndex>(
        build_func,
        test_data,
        test_n,
        test_d,
        svs::runtime::v0::StorageKind::LeanVecLVQ4PrimaryOnly
    );
}

CATCH_TEST_CASE("WriteAndReadIndexSVSVamanaLeanVecLVQ8PrimaryOnly", "[runtime]") {
    const auto& test_data = get_test_data();
    auto build_func = [](svs::runtime::v0::DynamicVamanaIndex** index) {
        svs::runtime::v0::VamanaIndex::BuildParams build_params{64};
        svs::runtime::v0::VamanaIndex::DynamicIndexParams dynamic_index_params{19};
        return svs::runtime::v0::DynamicVamanaIndexLeanVec::build(
            index,
            test_d,
            svs::runtime::v0::MetricType::L2,
            svs::runtime::v0::StorageKind::LeanVecLVQ8PrimaryOnly,
            32,
            build_params,
            {},
            dynamic_index_params
        );
    };
    write_and_read_index<svs::runtime::v0::DynamicVamanaIndex>(
        build_func,
        test_data,
        test_n,
        test_d,
        svs::runtime::v0::StorageKind::LeanVecLVQ8PrimaryOnly
    );
}

namespace {
// Search, filtered search, and the disabled range search on a primary-only LeanVec index.
template <typename Index> void check_primary_only_search_paths(Index* index) {
    const auto& test_data = get_test_data();
    const int nq = 8;
    const float* xq = test_data.data();
    const int k = 10;
    std::vector<float> distances(nq * k);
    std::vector<size_t> result_labels(nq * k);

    // Regular search: every query is a database vector, so it should find itself.
    auto status = index->search(nq, xq, k, distances.data(), result_labels.data());
    CATCH_REQUIRE(status.ok());
    size_t self_found = 0;
    for (int q = 0; q < nq; ++q) {
        auto begin = result_labels.begin() + q * k;
        auto end = begin + k;
        for (auto it = begin; it != end; ++it) {
            CATCH_REQUIRE(*it < test_n);
        }
        if (std::find(begin, end, static_cast<size_t>(q)) != end) {
            ++self_found;
        }
    }
    CATCH_REQUIRE(self_found == static_cast<size_t>(nq));

    // Filtered search: all results come from the selected range.
    size_t min_id = test_n / 5;
    size_t max_id = test_n * 4 / 5;
    test_utils::IDFilterRange selector(min_id, max_id);
    status = index->search(
        nq, xq, k, distances.data(), result_labels.data(), nullptr, &selector
    );
    CATCH_REQUIRE(status.ok());
    for (int i = 0; i < nq * k; ++i) {
        CATCH_REQUIRE(result_labels[i] >= min_id);
        CATCH_REQUIRE(result_labels[i] < max_id);
    }

    // Range search is disabled for primary-only storage.
    test_utils::TestResultsAllocator allocator;
    status = index->range_search(nq, xq, 5.0f, allocator);
    CATCH_REQUIRE(!status.ok());
    CATCH_REQUIRE(status.code == svs::runtime::v0::ErrorCode::NOT_IMPLEMENTED);
}
} // namespace

CATCH_TEST_CASE("LeanVecPrimaryOnlySearchDynamic", "[runtime]") {
    auto kind = GENERATE(
        svs::runtime::v0::StorageKind::LeanVecLVQ4PrimaryOnly,
        svs::runtime::v0::StorageKind::LeanVecLVQ8PrimaryOnly
    );
    if (!svs::runtime::v0::DynamicVamanaIndex::check_storage_kind(kind).ok()) {
        CATCH_SKIP("Storage kind is not supported, skipping test.");
    }
    const auto& test_data = get_test_data();
    svs::runtime::v0::DynamicVamanaIndex* index = nullptr;
    svs::runtime::v0::VamanaIndex::BuildParams build_params{64};
    auto status = svs::runtime::v0::DynamicVamanaIndexLeanVec::build(
        &index, test_d, svs::runtime::v0::MetricType::L2, kind, 32, build_params
    );
    CATCH_REQUIRE(status.ok());
    CATCH_REQUIRE(index != nullptr);

    std::vector<size_t> labels(test_n);
    std::iota(labels.begin(), labels.end(), 0);
    status = index->add(test_n, labels.data(), test_data.data());
    CATCH_REQUIRE(status.ok());

    check_primary_only_search_paths(index);
    svs::runtime::v0::DynamicVamanaIndex::destroy(index);
}

CATCH_TEST_CASE("LeanVecPrimaryOnlySearchStatic", "[runtime][static_vamana]") {
    auto kind = GENERATE(
        svs::runtime::v0::StorageKind::LeanVecLVQ4PrimaryOnly,
        svs::runtime::v0::StorageKind::LeanVecLVQ8PrimaryOnly
    );
    if (!svs::runtime::v0::VamanaIndex::check_storage_kind(kind).ok()) {
        CATCH_SKIP("Storage kind is not supported, skipping test.");
    }
    const auto& test_data = get_test_data();
    svs::runtime::v0::VamanaIndex* index = nullptr;
    svs::runtime::v0::VamanaIndex::BuildParams build_params{64};
    auto status = svs::runtime::v0::VamanaIndexLeanVec::build(
        &index, test_d, svs::runtime::v0::MetricType::L2, kind, 32, build_params
    );
    CATCH_REQUIRE(status.ok());
    CATCH_REQUIRE(index != nullptr);

    status = index->add(test_n, test_data.data());
    CATCH_REQUIRE(status.ok());

    check_primary_only_search_paths(index);
    svs::runtime::v0::VamanaIndex::destroy(index);
}

CATCH_TEST_CASE("LeanVecWithTrainingData", "[runtime]") {
    const auto& test_data = get_test_data();
    // Build LeanVec index with explicit training
    svs::runtime::v0::DynamicVamanaIndex* index = nullptr;
    svs::runtime::v0::VamanaIndex::BuildParams build_params{64};
    svs::runtime::v0::Status status = svs::runtime::v0::DynamicVamanaIndexLeanVec::build(
        &index,
        test_d,
        svs::runtime::v0::MetricType::L2,
        svs::runtime::v0::StorageKind::LeanVec4x4,
        32,
        build_params
    );
    if (!svs::runtime::v0::DynamicVamanaIndex::check_storage_kind(
             svs::runtime::v0::StorageKind::LeanVec4x4
        )
             .ok()) {
        CATCH_REQUIRE(!status.ok());
        CATCH_SKIP("Storage kind is not supported, skipping test.");
    }
    CATCH_REQUIRE(status.ok());
    CATCH_REQUIRE(index != nullptr);

    // Add data - should work with provided leanvec dims
    std::vector<size_t> labels(test_n);
    std::iota(labels.begin(), labels.end(), 0);

    status = index->add(test_n, labels.data(), test_data.data());
    CATCH_REQUIRE(status.ok());

    svs::runtime::v0::DynamicVamanaIndex::destroy(index);
}

CATCH_TEST_CASE("LeanVecWithTrainingDataCustomBlockSize", "[runtime]") {
    const auto& test_data = get_test_data();
    size_t block_size_exp = 17; // block_size_bytes = 2^block_size_exp
    // Build LeanVec index with explicit training
    svs::runtime::v0::DynamicVamanaIndex* index = nullptr;
    svs::runtime::v0::VamanaIndex::BuildParams build_params{64};
    svs::runtime::v0::VamanaIndex::DynamicIndexParams dynamic_index_params{block_size_exp};
    svs::runtime::v0::Status status = svs::runtime::v0::DynamicVamanaIndexLeanVec::build(
        &index,
        test_d,
        svs::runtime::v0::MetricType::L2,
        svs::runtime::v0::StorageKind::LeanVec4x4,
        32,
        build_params,
        {},
        dynamic_index_params
    );
    if (!svs::runtime::v0::DynamicVamanaIndex::check_storage_kind(
             svs::runtime::v0::StorageKind::LeanVec4x4
        )
             .ok()) {
        CATCH_REQUIRE(!status.ok());
        CATCH_SKIP("Storage kind is not supported, skipping test.");
    }
    CATCH_REQUIRE(status.ok());
    CATCH_REQUIRE(index != nullptr);

    // Add data - should work with provided leanvec dims
    std::vector<size_t> labels(test_n);
    std::iota(labels.begin(), labels.end(), 0);

    status = index->add(test_n, labels.data(), test_data.data());
    CATCH_REQUIRE(status.ok());

    CATCH_REQUIRE(index->blocksize_bytes() == 1u << block_size_exp);

    svs::runtime::v0::DynamicVamanaIndex::destroy(index);
}

CATCH_TEST_CASE("TrainingDataCustomBlockSize", "[runtime]") {
    const auto& test_data = get_test_data();
    size_t block_size_exp = 17; // block_size_bytes = 2^block_size_exp
    // Build LeanVec index with explicit training
    svs::runtime::v0::DynamicVamanaIndex* index = nullptr;
    svs::runtime::v0::VamanaIndex::BuildParams build_params{64};
    svs::runtime::v0::VamanaIndex::DynamicIndexParams dynamic_index_params{block_size_exp};
    svs::runtime::v0::Status status = svs::runtime::v0::DynamicVamanaIndex::build(
        &index,
        test_d,
        svs::runtime::v0::MetricType::L2,
        svs::runtime::v0::StorageKind::FP32,
        build_params,
        {},
        dynamic_index_params
    );
    if (!svs::runtime::v0::DynamicVamanaIndex::check_storage_kind(
             svs::runtime::v0::StorageKind::FP32
        )
             .ok()) {
        CATCH_REQUIRE(!status.ok());
        CATCH_SKIP("Storage kind is not supported, skipping test.");
    }
    CATCH_REQUIRE(status.ok());
    CATCH_REQUIRE(index != nullptr);

    // Add data - should work with provided leanvec dims
    std::vector<size_t> labels(test_n);
    std::iota(labels.begin(), labels.end(), 0);

    status = index->add(test_n, labels.data(), test_data.data());
    CATCH_REQUIRE(status.ok());

    CATCH_REQUIRE(index->blocksize_bytes() == 1u << block_size_exp);

    svs::runtime::v0::DynamicVamanaIndex::destroy(index);
}

CATCH_TEST_CASE("FlatIndexWriteAndRead", "[runtime]") {
    const auto& test_data = get_test_data();
    auto build_func = [](svs::runtime::v0::FlatIndex** index) {
        return svs::runtime::v0::FlatIndex::build(
            index, test_d, svs::runtime::v0::MetricType::L2
        );
    };
    write_and_read_index<svs::runtime::v0::FlatIndex>(
        build_func, test_data, test_n, test_d
    );
}

CATCH_TEST_CASE("FlatIndexWriteAndMap", "[runtime]") {
    const auto& test_data = get_test_data();
    auto build_func = [](svs::runtime::v0::FlatIndex** index) {
        return svs::runtime::v0::FlatIndex::build(
            index, test_d, svs::runtime::v0::MetricType::L2
        );
    };
    write_and_map_index<svs::runtime::v0::FlatIndex>(build_func, test_data, test_n, test_d);
}

CATCH_TEST_CASE("FlatIndexWriteAndMapToMemory", "[runtime]") {
    const auto& test_data = get_test_data();
    auto build_func = [](svs::runtime::v0::FlatIndex** index) {
        return svs::runtime::v0::FlatIndex::build(
            index, test_d, svs::runtime::v0::MetricType::L2
        );
    };
    write_and_map_index_from_memory<svs::runtime::v0::FlatIndex>(
        build_func, test_data, test_n, test_d
    );
}

CATCH_TEST_CASE("SearchWithIDFilter", "[runtime]") {
    const auto& test_data = get_test_data();
    // Build index
    svs::runtime::v0::DynamicVamanaIndex* index = nullptr;
    svs::runtime::v0::VamanaIndex::BuildParams build_params{64};
    svs::runtime::v0::Status status = svs::runtime::v0::DynamicVamanaIndex::build(
        &index,
        test_d,
        svs::runtime::v0::MetricType::L2,
        svs::runtime::v0::StorageKind::FP32,
        build_params
    );
    CATCH_REQUIRE(status.ok());
    CATCH_REQUIRE(index != nullptr);

    // Add data
    std::vector<size_t> labels(test_n);
    std::iota(labels.begin(), labels.end(), 0);
    status = index->add(test_n, labels.data(), test_data.data());
    CATCH_REQUIRE(status.ok());

    const int nq = 8;
    const float* xq = test_data.data();
    const int k = 10;

    size_t min_id = test_n / 5;
    size_t max_id = test_n * 4 / 5;
    test_utils::IDFilterRange selector(min_id, max_id);

    std::vector<float> distances(nq * k);
    std::vector<size_t> result_labels(nq * k);

    status = index->search(
        nq, xq, k, distances.data(), result_labels.data(), nullptr, &selector
    );
    CATCH_REQUIRE(status.ok());

    // All returned labels must fall inside the selected range
    for (int i = 0; i < nq * k; ++i) {
        CATCH_REQUIRE(result_labels[i] >= min_id);
        CATCH_REQUIRE(result_labels[i] < max_id);
    }

    svs::runtime::v0::DynamicVamanaIndex::destroy(index);
}

CATCH_TEST_CASE("SearchWithRestrictiveFilter", "[runtime][filtered_search]") {
    const auto& test_data = get_test_data();
    // Build index
    svs::runtime::v0::DynamicVamanaIndex* index = nullptr;
    svs::runtime::v0::VamanaIndex::BuildParams build_params{64};
    svs::runtime::v0::Status status = svs::runtime::v0::DynamicVamanaIndex::build(
        &index,
        test_d,
        svs::runtime::v0::MetricType::L2,
        svs::runtime::v0::StorageKind::FP32,
        build_params
    );
    CATCH_REQUIRE(status.ok());
    CATCH_REQUIRE(index != nullptr);

    // Add data
    std::vector<size_t> labels(test_n);
    std::iota(labels.begin(), labels.end(), 0);
    status = index->add(test_n, labels.data(), test_data.data());
    CATCH_REQUIRE(status.ok());

    const int nq = 5;
    const float* xq = test_data.data();
    const int k = 5;

    // 10% selectivity: accept only IDs 0-9 out of 100
    size_t min_id = 0;
    size_t max_id = test_n / 10;
    test_utils::IDFilterRange filter(min_id, max_id);

    std::vector<float> distances(nq * k);
    std::vector<size_t> result_labels(nq * k);

    status =
        index->search(nq, xq, k, distances.data(), result_labels.data(), nullptr, &filter);
    CATCH_REQUIRE(status.ok());

    // All returned labels must fall inside the filter range
    for (int i = 0; i < nq * k; ++i) {
        if (svs::runtime::v0::is_specified(result_labels[i])) {
            CATCH_REQUIRE(result_labels[i] >= min_id);
            CATCH_REQUIRE(result_labels[i] < max_id);
        }
    }

    svs::runtime::v0::DynamicVamanaIndex::destroy(index);
}

CATCH_TEST_CASE("FilterStopEarlyExit", "[runtime][filtered_search]") {
    const auto& test_data = get_test_data();
    // Build index
    svs::runtime::v0::DynamicVamanaIndex* index = nullptr;
    svs::runtime::v0::VamanaIndex::BuildParams build_params{64};
    svs::runtime::v0::Status status = svs::runtime::v0::DynamicVamanaIndex::build(
        &index,
        test_d,
        svs::runtime::v0::MetricType::L2,
        svs::runtime::v0::StorageKind::FP32,
        build_params
    );
    CATCH_REQUIRE(status.ok());
    CATCH_REQUIRE(index != nullptr);

    // Add data
    std::vector<size_t> labels(test_n);
    std::iota(labels.begin(), labels.end(), 0);
    status = index->add(test_n, labels.data(), test_data.data());
    CATCH_REQUIRE(status.ok());

    const int nq = 5;
    const float* xq = test_data.data();
    const int k = 5;

    // 10% selectivity: accept only IDs 0-9 out of 100
    size_t min_id = 0;
    size_t max_id = test_n / 10;
    test_utils::IDFilterRange filter(min_id, max_id);

    std::vector<float> distances(nq * k);
    std::vector<size_t> result_labels(nq * k);

    // Set filter_stop = 0.5 (50%). With ~10% hit rate, search should give up
    // and return unspecified results.
    svs::runtime::v0::VamanaIndex::SearchParams search_params;
    search_params.filter_stop = 0.5f;

    status = index->search(
        nq, xq, k, distances.data(), result_labels.data(), &search_params, &filter
    );
    CATCH_REQUIRE(status.ok());

    // All results should be unspecified (early exit returned empty)
    for (int i = 0; i < nq * k; ++i) {
        CATCH_REQUIRE(!svs::runtime::v0::is_specified(result_labels[i]));
    }

    // Now search without filter_stop — should find valid results
    std::vector<float> distances2(nq * k);
    std::vector<size_t> result_labels2(nq * k);

    status = index->search(
        nq, xq, k, distances2.data(), result_labels2.data(), nullptr, &filter
    );
    CATCH_REQUIRE(status.ok());

    // Should have valid results in the filter range
    for (int i = 0; i < nq * k; ++i) {
        if (svs::runtime::v0::is_specified(result_labels2[i])) {
            CATCH_REQUIRE(result_labels2[i] >= min_id);
            CATCH_REQUIRE(result_labels2[i] < max_id);
        }
    }

    svs::runtime::v0::DynamicVamanaIndex::destroy(index);
}

namespace {
// Builds an FP32 L2 index of `n` vectors with labels 0..n-1.
template <typename Index>
Index* build_fp32_index(const std::vector<float>& data, size_t n) {
    Index* index = nullptr;
    svs::runtime::v0::VamanaIndex::BuildParams build_params{64};
    auto status = Index::build(
        &index,
        test_d,
        svs::runtime::v0::MetricType::L2,
        svs::runtime::v0::StorageKind::FP32,
        build_params
    );
    CATCH_REQUIRE(status.ok());
    CATCH_REQUIRE(index != nullptr);
    if constexpr (std::is_base_of_v<svs::runtime::v0::DynamicVamanaIndex, Index>) {
        std::vector<size_t> labels(n);
        std::iota(labels.begin(), labels.end(), 0);
        status = index->add(n, labels.data(), data.data());
    } else {
        status = index->add(n, data.data());
    }
    CATCH_REQUIRE(status.ok());
    return index;
}

// filter_stop > 0 with the pre-search sample off: only the hit rate seen during the
// search can give up, and only once enough ids were checked.
template <typename Index> void run_filter_stop_during_search() {
    const int nq = 5;
    const int k = 5;
    auto search = [&](Index* index,
                      svs::runtime::v0::IDFilter& filter,
                      const std::vector<float>& queries,
                      float filter_stop) {
        svs::runtime::v0::VamanaIndex::SearchParams params;
        params.search_window_size = 100;
        params.filter_estimate_batch = false;
        if (filter_stop > 0) {
            params.filter_stop = filter_stop;
        }
        std::vector<float> distances(nq * k);
        std::vector<size_t> labels(nq * k);
        auto status = index->search(
            nq, queries.data(), k, distances.data(), labels.data(), &params, &filter
        );
        CATCH_REQUIRE(status.ok());
        return std::make_pair(labels, distances);
    };

    // The rate is judged after at least 200 checks per concurrent query: the index must
    // be larger than the shared test data for the search to check that many.
    const size_t n = 2000;
    const auto data = create_test_data(n, test_d, 456);
    Index* index = build_fp32_index<Index>(data, n);
    // 10% of the ids pass.
    test_utils::IDFilterRange filter(0, n / 10);

    CATCH_SECTION("Hit rate below filter_stop gives up during the search") {
        const auto [labels, distances] = search(index, filter, data, 0.5f);
        for (int i = 0; i < nq * k; ++i) {
            CATCH_REQUIRE(!svs::runtime::v0::is_specified(labels[i]));
            CATCH_REQUIRE(distances[i] == std::numeric_limits<float>::infinity());
        }
    }

    CATCH_SECTION("Hit rate above filter_stop returns the results without filter_stop") {
        const auto stopped = search(index, filter, data, 0.01f);
        const auto unstopped = search(index, filter, data, 0.0f);
        CATCH_REQUIRE(stopped.first == unstopped.first);
        CATCH_REQUIRE(stopped.second == unstopped.second);
        CATCH_REQUIRE(svs::runtime::v0::is_specified(stopped.first[0]));
    }

    CATCH_SECTION("Searches checking too few ids do not give up") {
        const auto& small_data = get_test_data();
        Index* small_index = build_fp32_index<Index>(small_data, test_n);
        test_utils::IDFilterRange small_filter(0, test_n / 10);
        const auto [labels, distances] =
            search(small_index, small_filter, small_data, 0.5f);
        CATCH_REQUIRE(svs::runtime::v0::is_specified(labels[0]));
        Index::destroy(small_index);
    }

    Index::destroy(index);
}
} // namespace

CATCH_TEST_CASE("FilterStopDuringSearch", "[runtime][filtered_search]") {
    run_filter_stop_during_search<svs::runtime::v0::DynamicVamanaIndex>();
}

CATCH_TEST_CASE(
    "FilterStopDuringSearchStatic", "[runtime][filtered_search][static_vamana]"
) {
    run_filter_stop_during_search<svs::runtime::v0::VamanaIndex>();
}

namespace {
// Searches `index` with a filter admitting ids in [min_id, max_id) and checks the
// in-graph filtered search contract: every returned label passes the filter and is not
// in `removed`, each row returns min(k, number of passing ids) entries, and unfilled
// entries are {SIZE_MAX, +inf}. For FP32 storage the rows are also checked for
// nearest-first order and against the brute-force filtered nearest neighbors (recall
// threshold).
template <typename Index>
void check_filtered_topk(
    Index* index,
    svs::runtime::v0::MetricType metric,
    svs::runtime::v0::StorageKind storage_kind,
    const svs::runtime::v0::VamanaIndex::SearchParams* search_params,
    size_t k,
    size_t min_id,
    size_t max_id,
    const std::vector<size_t>& removed = {}
) {
    const auto& test_data = get_test_data();
    const size_t nq = 8;
    test_utils::IDFilterRange filter(min_id, max_id);

    std::vector<size_t> passing;
    for (size_t id = min_id; id < max_id; ++id) {
        if (std::find(removed.begin(), removed.end(), id) == removed.end()) {
            passing.push_back(id);
        }
    }
    const size_t expected = std::min(k, passing.size());

    std::vector<float> distances(nq * k);
    std::vector<size_t> result_labels(nq * k);
    auto status = index->search(
        nq,
        test_data.data(),
        k,
        distances.data(),
        result_labels.data(),
        search_params,
        &filter
    );
    CATCH_REQUIRE(status.ok());

    // Larger is nearer for both metrics (negated squared L2, or inner product).
    auto score = [&](const float* q, size_t id) {
        const float* x = test_data.data() + id * test_d;
        float acc = 0;
        for (size_t d = 0; d < test_d; ++d) {
            acc += (metric == svs::runtime::v0::MetricType::L2)
                       ? -(q[d] - x[d]) * (q[d] - x[d])
                       : q[d] * x[d];
        }
        return acc;
    };

    size_t hits = 0;
    for (size_t i = 0; i < nq; ++i) {
        const float* q = test_data.data() + i * test_d;
        const size_t* row = result_labels.data() + i * k;
        for (size_t j = 0; j < k; ++j) {
            if (j < expected) {
                CATCH_REQUIRE(
                    std::find(passing.begin(), passing.end(), row[j]) != passing.end()
                );
                CATCH_REQUIRE(std::isfinite(distances[i * k + j]));
            } else {
                CATCH_REQUIRE(row[j] == std::numeric_limits<size_t>::max());
                CATCH_REQUIRE(std::isinf(distances[i * k + j]));
                CATCH_REQUIRE(distances[i * k + j] > 0);
            }
        }
        if (storage_kind != svs::runtime::v0::StorageKind::FP32) {
            continue;
        }
        // Nearest first.
        for (size_t j = 1; j < expected; ++j) {
            CATCH_REQUIRE(score(q, row[j - 1]) >= score(q, row[j]));
        }
        // Brute-force filtered top-k.
        std::partial_sort(
            passing.begin(),
            passing.begin() + expected,
            passing.end(),
            [&](size_t a, size_t b) { return score(q, a) > score(q, b); }
        );
        for (size_t j = 0; j < expected; ++j) {
            hits += std::count(passing.begin(), passing.begin() + expected, row[j]);
        }
    }
    if (storage_kind == svs::runtime::v0::StorageKind::FP32) {
        CATCH_REQUIRE(hits >= static_cast<size_t>(0.9 * nq * expected));
    }
}

template <typename Index, typename BuildFunc>
void run_filtered_topk(
    BuildFunc build_func,
    svs::runtime::v0::MetricType metric,
    svs::runtime::v0::StorageKind storage_kind
) {
    constexpr bool is_dynamic =
        std::is_base_of_v<svs::runtime::v0::DynamicVamanaIndex, Index>;
    const auto& test_data = get_test_data();
    Index* index = nullptr;
    auto status = build_func(&index);
    if (!Index::check_storage_kind(storage_kind).ok()) {
        CATCH_REQUIRE(!status.ok());
        return;
    }
    CATCH_REQUIRE(status.ok());
    CATCH_REQUIRE(index != nullptr);

    if constexpr (is_dynamic) {
        std::vector<size_t> labels(test_n);
        std::iota(labels.begin(), labels.end(), 0);
        status = index->add(test_n, labels.data(), test_data.data());
    } else {
        status = index->add(test_n, test_data.data());
    }
    CATCH_REQUIRE(status.ok());

    // Exhaustive search window (test_n points) so every passing id is reachable.
    svs::runtime::v0::VamanaIndex::SearchParams exhaustive;
    exhaustive.search_window_size = test_n;

    CATCH_SECTION("MoreThanKPassing") {
        check_filtered_topk(index, metric, storage_kind, &exhaustive, 10, 20, 80);
    }
    CATCH_SECTION("FewerThanKPassing") {
        check_filtered_topk(index, metric, storage_kind, &exhaustive, 10, 0, 3);
    }
    CATCH_SECTION("NonePassing") {
        check_filtered_topk(index, metric, storage_kind, &exhaustive, 10, 0, 0);
    }
    CATCH_SECTION("DefaultSearchParameters") {
        check_filtered_topk(index, metric, storage_kind, nullptr, 10, 20, 80);
    }
    if constexpr (is_dynamic) {
        CATCH_SECTION("DeletedLabelsWithFilter") {
            std::vector<size_t> removed(10);
            std::iota(removed.begin(), removed.end(), 0);
            status = index->remove(removed.size(), removed.data());
            CATCH_REQUIRE(status.ok());
            // Filter admits ids [0, 15): only [10, 15) are still present.
            check_filtered_topk(
                index, metric, storage_kind, &exhaustive, 10, 0, 15, removed
            );
        }
    }

    Index::destroy(index);
}
} // namespace

CATCH_TEST_CASE("FilteredTopKDynamic", "[runtime][filtered_search]") {
    using namespace svs::runtime::v0;
    const auto metric = GENERATE(MetricType::L2, MetricType::INNER_PRODUCT);
    const auto storage_kind =
        GENERATE(StorageKind::FP32, StorageKind::LVQ4x8, StorageKind::LeanVec4x8);
    auto build_func = [&](DynamicVamanaIndex** index) {
        VamanaIndex::BuildParams build_params{64};
        VamanaIndex::DynamicIndexParams dynamic_index_params{18};
        if (storage_kind == StorageKind::LeanVec4x8) {
            return DynamicVamanaIndexLeanVec::build(
                index,
                test_d,
                metric,
                storage_kind,
                32,
                build_params,
                {},
                dynamic_index_params
            );
        }
        return DynamicVamanaIndex::build(
            index, test_d, metric, storage_kind, build_params, {}, dynamic_index_params
        );
    };
    run_filtered_topk<DynamicVamanaIndex>(build_func, metric, storage_kind);
}

CATCH_TEST_CASE("FilteredTopKStatic", "[runtime][filtered_search][static_vamana]") {
    using namespace svs::runtime::v0;
    const auto metric = GENERATE(MetricType::L2, MetricType::INNER_PRODUCT);
    const auto storage_kind =
        GENERATE(StorageKind::FP32, StorageKind::LVQ4x8, StorageKind::LeanVec4x8);
    auto build_func = [&](VamanaIndex** index) {
        VamanaIndex::BuildParams build_params{64};
        if (storage_kind == StorageKind::LeanVec4x8) {
            return VamanaIndexLeanVec::build(
                index, test_d, metric, storage_kind, 32, build_params
            );
        }
        return VamanaIndex::build(index, test_d, metric, storage_kind, build_params);
    };
    run_filtered_topk<VamanaIndex>(build_func, metric, storage_kind);
}

CATCH_TEST_CASE("RangeSearchFunctional", "[runtime]") {
    const auto& test_data = get_test_data();
    // Build index
    svs::runtime::v0::DynamicVamanaIndex* index = nullptr;
    svs::runtime::v0::VamanaIndex::BuildParams build_params{64};
    svs::runtime::v0::Status status = svs::runtime::v0::DynamicVamanaIndex::build(
        &index,
        test_d,
        svs::runtime::v0::MetricType::L2,
        svs::runtime::v0::StorageKind::FP32,
        build_params
    );
    CATCH_REQUIRE(status.ok());
    CATCH_REQUIRE(index != nullptr);

    // Add data
    std::vector<size_t> labels(test_n);
    std::iota(labels.begin(), labels.end(), 0);
    status = index->add(test_n, labels.data(), test_data.data());
    CATCH_REQUIRE(status.ok());

    const int nq = 5;
    const float* xq = test_data.data();

    // Small radius search
    test_utils::TestResultsAllocator allocator_small;
    status = index->range_search(nq, xq, 0.05f, allocator_small);
    CATCH_REQUIRE(status.ok());

    // Larger radius to exercise loop continuation
    test_utils::TestResultsAllocator allocator_big;
    status = index->range_search(nq, xq, 5.0f, allocator_big);
    CATCH_REQUIRE(status.ok());

    svs::runtime::v0::DynamicVamanaIndex::destroy(index);
}

CATCH_TEST_CASE("SearchWithIDGrouper", "[runtime][grouped_search]") {
    const auto data = create_grouped_test_data();
    // Build index
    svs::runtime::v0::DynamicVamanaIndex* index = nullptr;
    svs::runtime::v0::VamanaIndex::BuildParams build_params{64};
    svs::runtime::v0::Status status = svs::runtime::v0::DynamicVamanaIndex::build(
        &index,
        test_d,
        svs::runtime::v0::MetricType::L2,
        svs::runtime::v0::StorageKind::FP32,
        build_params
    );
    CATCH_REQUIRE(status.ok());
    CATCH_REQUIRE(index != nullptr);

    // Add data
    std::vector<size_t> labels(test_n);
    std::iota(labels.begin(), labels.end(), 0);
    status = index->add(test_n, labels.data(), data.data());
    CATCH_REQUIRE(status.ok());

    test_utils::IDGrouperTable grouper(create_grouped_test_table());
    const std::vector<float> query(test_d, 0.0f);
    const size_t k = 5;

    std::vector<float> distances(k);
    std::vector<size_t> result_labels(k);
    status = index->search(1, query.data(), k, distances.data(), result_labels.data());
    CATCH_REQUIRE(status.ok());
    for (size_t i = 0; i < k; ++i) {
        CATCH_REQUIRE(result_labels[i] < grouped_crowd_size);
    }

    status = index->search(
        1,
        query.data(),
        k,
        distances.data(),
        result_labels.data(),
        nullptr,
        nullptr,
        &grouper
    );
    CATCH_REQUIRE(status.ok());
    const std::vector<size_t> expected{0, 90, 91, 92, 93};
    for (size_t i = 0; i < k; ++i) {
        CATCH_REQUIRE(result_labels[i] == expected[i]);
        if (i > 0) {
            CATCH_REQUIRE(distances[i - 1] <= distances[i]);
        }
    }

    const size_t big_k = grouped_num_groups + 4;
    std::vector<float> big_distances(big_k);
    std::vector<size_t> big_labels(big_k);
    status = index->search(
        1,
        query.data(),
        big_k,
        big_distances.data(),
        big_labels.data(),
        nullptr,
        nullptr,
        &grouper
    );
    CATCH_REQUIRE(status.ok());
    std::set<size_t> groups_seen;
    for (size_t i = 0; i < grouped_num_groups; ++i) {
        CATCH_REQUIRE(svs::runtime::v0::is_specified(big_labels[i]));
        groups_seen.insert(grouper.get_group(big_labels[i]));
    }
    CATCH_REQUIRE(groups_seen.size() == grouped_num_groups);
    for (size_t i = grouped_num_groups; i < big_k; ++i) {
        CATCH_REQUIRE(!svs::runtime::v0::is_specified(big_labels[i]));
    }

    svs::runtime::v0::DynamicVamanaIndex::destroy(index);
}

CATCH_TEST_CASE("SearchWithIDGrouperAndFilter", "[runtime][grouped_search]") {
    const auto data = create_grouped_test_data();
    // Build index
    svs::runtime::v0::DynamicVamanaIndex* index = nullptr;
    svs::runtime::v0::VamanaIndex::BuildParams build_params{64};
    svs::runtime::v0::Status status = svs::runtime::v0::DynamicVamanaIndex::build(
        &index,
        test_d,
        svs::runtime::v0::MetricType::L2,
        svs::runtime::v0::StorageKind::FP32,
        build_params
    );
    CATCH_REQUIRE(status.ok());
    CATCH_REQUIRE(index != nullptr);

    // Add data
    std::vector<size_t> labels(test_n);
    std::iota(labels.begin(), labels.end(), 0);
    status = index->add(test_n, labels.data(), data.data());
    CATCH_REQUIRE(status.ok());

    test_utils::IDGrouperTable grouper(create_grouped_test_table());
    test_utils::IDFilterRange filter(grouped_crowd_size, test_n);
    const std::vector<float> query(test_d, 0.0f);
    const size_t k = 5;

    std::vector<float> distances(k);
    std::vector<size_t> result_labels(k);
    status = index->search(
        1,
        query.data(),
        k,
        distances.data(),
        result_labels.data(),
        nullptr,
        &filter,
        &grouper
    );
    CATCH_REQUIRE(status.ok());

    for (size_t i = 0; i < k; ++i) {
        CATCH_REQUIRE(result_labels[i] == grouped_crowd_size + i);
    }

    svs::runtime::v0::DynamicVamanaIndex::destroy(index);
}

CATCH_TEST_CASE("SearchWithNoGroupIsUngrouped", "[runtime][grouped_search]") {
    const auto data = create_grouped_test_data();
    // Build index
    svs::runtime::v0::DynamicVamanaIndex* index = nullptr;
    svs::runtime::v0::VamanaIndex::BuildParams build_params{64};
    svs::runtime::v0::Status status = svs::runtime::v0::DynamicVamanaIndex::build(
        &index,
        test_d,
        svs::runtime::v0::MetricType::L2,
        svs::runtime::v0::StorageKind::FP32,
        build_params
    );
    CATCH_REQUIRE(status.ok());
    CATCH_REQUIRE(index != nullptr);

    // Add data
    std::vector<size_t> labels(test_n);
    std::iota(labels.begin(), labels.end(), 0);
    status = index->add(test_n, labels.data(), data.data());
    CATCH_REQUIRE(status.ok());

    test_utils::IDGrouperNone grouper;
    const std::vector<float> query(test_d, 0.0f);
    const size_t k = 5;

    std::vector<float> plain_distances(k);
    std::vector<size_t> plain_labels(k);
    status = index->search(1, query.data(), k, plain_distances.data(), plain_labels.data());
    CATCH_REQUIRE(status.ok());

    std::vector<float> distances(k);
    std::vector<size_t> result_labels(k);
    status = index->search(
        1,
        query.data(),
        k,
        distances.data(),
        result_labels.data(),
        nullptr,
        nullptr,
        &grouper
    );
    CATCH_REQUIRE(status.ok());

    for (size_t i = 0; i < k; ++i) {
        CATCH_REQUIRE(result_labels[i] == plain_labels[i]);
        CATCH_REQUIRE(distances[i] == plain_distances[i]);
    }

    svs::runtime::v0::DynamicVamanaIndex::destroy(index);
}

CATCH_TEST_CASE("SearchWithIDGrouperStatic", "[runtime][static_vamana][grouped_search]") {
    const auto data = create_grouped_test_data();
    // Build index
    svs::runtime::v0::VamanaIndex* index = nullptr;
    svs::runtime::v0::VamanaIndex::BuildParams build_params{64};
    svs::runtime::v0::Status status = svs::runtime::v0::VamanaIndex::build(
        &index,
        test_d,
        svs::runtime::v0::MetricType::L2,
        svs::runtime::v0::StorageKind::FP32,
        build_params
    );
    CATCH_REQUIRE(status.ok());
    CATCH_REQUIRE(index != nullptr);

    // Add data
    status = index->add(test_n, data.data());
    CATCH_REQUIRE(status.ok());

    test_utils::IDGrouperTable grouper(create_grouped_test_table());
    const std::vector<float> query(test_d, 0.0f);
    const size_t k = 5;

    std::vector<float> distances(k);
    std::vector<size_t> result_labels(k);
    status = index->search(
        1,
        query.data(),
        k,
        distances.data(),
        result_labels.data(),
        nullptr,
        nullptr,
        &grouper
    );
    CATCH_REQUIRE(status.ok());

    const std::vector<size_t> expected{0, 90, 91, 92, 93};
    for (size_t i = 0; i < k; ++i) {
        CATCH_REQUIRE(result_labels[i] == expected[i]);
    }

    svs::runtime::v0::VamanaIndex::destroy(index);
}

CATCH_TEST_CASE("RangeSearchWithIDGrouper", "[runtime][grouped_search]") {
    const auto data = create_grouped_test_data();
    // Build index
    svs::runtime::v0::DynamicVamanaIndex* index = nullptr;
    svs::runtime::v0::VamanaIndex::BuildParams build_params{64};
    svs::runtime::v0::Status status = svs::runtime::v0::DynamicVamanaIndex::build(
        &index,
        test_d,
        svs::runtime::v0::MetricType::L2,
        svs::runtime::v0::StorageKind::FP32,
        build_params
    );
    CATCH_REQUIRE(status.ok());
    CATCH_REQUIRE(index != nullptr);

    // Add data
    std::vector<size_t> labels(test_n);
    std::iota(labels.begin(), labels.end(), 0);
    status = index->add(test_n, labels.data(), data.data());
    CATCH_REQUIRE(status.ok());

    test_utils::IDGrouperTable grouper(create_grouped_test_table());
    const std::vector<float> query(test_d, 0.0f);
    const float radius = 150.0f;

    test_utils::TestResultsAllocator plain_allocator;
    status = index->range_search(1, query.data(), radius, plain_allocator);
    CATCH_REQUIRE(status.ok());

    test_utils::TestResultsAllocator grouped_allocator;
    status = index->range_search(
        1, query.data(), radius, grouped_allocator, nullptr, nullptr, &grouper
    );
    CATCH_REQUIRE(status.ok());

    std::map<size_t, std::pair<size_t, float>> expected;
    const auto& plain_labels = plain_allocator.labels();
    const auto& plain_distances = plain_allocator.distances();
    for (size_t i = 0; i < plain_labels.size(); ++i) {
        const size_t group = grouper.get_group(plain_labels[i]);
        auto [it, inserted] =
            expected.try_emplace(group, plain_labels[i], plain_distances[i]);
        if (!inserted && plain_distances[i] < it->second.second) {
            it->second = {plain_labels[i], plain_distances[i]};
        }
    }

    const auto& grouped_labels = grouped_allocator.labels();
    const auto& grouped_distances = grouped_allocator.distances();
    CATCH_REQUIRE(grouped_labels.size() == expected.size());
    for (size_t i = 0; i < grouped_labels.size(); ++i) {
        const size_t group = grouper.get_group(grouped_labels[i]);
        auto it = expected.find(group);
        CATCH_REQUIRE(it != expected.end());
        CATCH_REQUIRE(grouped_labels[i] == it->second.first);
        CATCH_REQUIRE(grouped_distances[i] == it->second.second);
    }

    svs::runtime::v0::DynamicVamanaIndex::destroy(index);
}

CATCH_TEST_CASE("GrouperExceptionBecomesStatus", "[runtime][grouped_search]") {
    const auto data = create_grouped_test_data();
    svs::runtime::v0::DynamicVamanaIndex* index = nullptr;
    svs::runtime::v0::VamanaIndex::BuildParams build_params{64};
    svs::runtime::v0::Status status = svs::runtime::v0::DynamicVamanaIndex::build(
        &index,
        test_d,
        svs::runtime::v0::MetricType::L2,
        svs::runtime::v0::StorageKind::FP32,
        build_params
    );
    CATCH_REQUIRE(status.ok());
    CATCH_REQUIRE(index != nullptr);

    std::vector<size_t> labels(test_n);
    std::iota(labels.begin(), labels.end(), 0);
    status = index->add(test_n, labels.data(), data.data());
    CATCH_REQUIRE(status.ok());

    test_utils::IDGrouperThrows grouper;
    const std::vector<float> query(test_d, 0.0f);
    const size_t k = 5;
    std::vector<float> distances(k);
    std::vector<size_t> result_labels(k);
    status = index->search(
        1,
        query.data(),
        k,
        distances.data(),
        result_labels.data(),
        nullptr,
        nullptr,
        &grouper
    );
    CATCH_REQUIRE(!status.ok());
    CATCH_REQUIRE(status.code == svs::runtime::v0::ErrorCode::RUNTIME_ERROR);

    test_utils::TestResultsAllocator allocator;
    status =
        index->range_search(1, query.data(), 150.0f, allocator, nullptr, nullptr, &grouper);
    CATCH_REQUIRE(!status.ok());
    CATCH_REQUIRE(status.code == svs::runtime::v0::ErrorCode::RUNTIME_ERROR);

    svs::runtime::v0::DynamicVamanaIndex::destroy(index);
}

CATCH_TEST_CASE(
    "GroupedSearchFilterStopEarlyExit", "[runtime][grouped_search][filtered_search]"
) {
    const auto data = create_grouped_test_data();
    // Build index
    svs::runtime::v0::DynamicVamanaIndex* index = nullptr;
    svs::runtime::v0::VamanaIndex::BuildParams build_params{64};
    svs::runtime::v0::Status status = svs::runtime::v0::DynamicVamanaIndex::build(
        &index,
        test_d,
        svs::runtime::v0::MetricType::L2,
        svs::runtime::v0::StorageKind::FP32,
        build_params
    );
    CATCH_REQUIRE(status.ok());
    CATCH_REQUIRE(index != nullptr);

    // Add data
    std::vector<size_t> labels(test_n);
    std::iota(labels.begin(), labels.end(), 0);
    status = index->add(test_n, labels.data(), data.data());
    CATCH_REQUIRE(status.ok());

    test_utils::IDGrouperTable grouper(create_grouped_test_table());
    test_utils::IDFilterRange filter(grouped_crowd_size, test_n);
    const std::vector<float> query(test_d, 0.0f);
    const size_t k = 5;

    std::vector<float> distances(k);
    std::vector<size_t> result_labels(k);

    svs::runtime::v0::VamanaIndex::SearchParams search_params;
    search_params.filter_stop = 0.5f;
    status = index->search(
        1,
        query.data(),
        k,
        distances.data(),
        result_labels.data(),
        &search_params,
        &filter,
        &grouper
    );
    CATCH_REQUIRE(status.ok());
    for (size_t i = 0; i < k; ++i) {
        CATCH_REQUIRE(!svs::runtime::v0::is_specified(result_labels[i]));
    }

    search_params.filter_estimate_batch = false;
    search_params.search_window_size = 10;
    status = index->search(
        1,
        query.data(),
        k,
        distances.data(),
        result_labels.data(),
        &search_params,
        &filter,
        &grouper
    );
    CATCH_REQUIRE(status.ok());
    for (size_t i = 0; i < k; ++i) {
        CATCH_REQUIRE(!svs::runtime::v0::is_specified(result_labels[i]));
    }

    status = index->search(
        1,
        query.data(),
        k,
        distances.data(),
        result_labels.data(),
        nullptr,
        &filter,
        &grouper
    );
    CATCH_REQUIRE(status.ok());
    for (size_t i = 0; i < k; ++i) {
        CATCH_REQUIRE(result_labels[i] == grouped_crowd_size + i);
    }

    svs::runtime::v0::DynamicVamanaIndex::destroy(index);
}

CATCH_TEST_CASE(
    "GroupedSearchFilterStopEarlyExitStatic",
    "[runtime][static_vamana][grouped_search][filtered_search]"
) {
    const auto data = create_grouped_test_data();
    // Build index
    svs::runtime::v0::VamanaIndex* index = nullptr;
    svs::runtime::v0::VamanaIndex::BuildParams build_params{64};
    svs::runtime::v0::Status status = svs::runtime::v0::VamanaIndex::build(
        &index,
        test_d,
        svs::runtime::v0::MetricType::L2,
        svs::runtime::v0::StorageKind::FP32,
        build_params
    );
    CATCH_REQUIRE(status.ok());
    CATCH_REQUIRE(index != nullptr);

    // Add data
    status = index->add(test_n, data.data());
    CATCH_REQUIRE(status.ok());

    test_utils::IDGrouperTable grouper(create_grouped_test_table());
    test_utils::IDFilterRange filter(grouped_crowd_size, test_n);
    const std::vector<float> query(test_d, 0.0f);
    const size_t k = 5;

    std::vector<float> distances(k);
    std::vector<size_t> result_labels(k);

    svs::runtime::v0::VamanaIndex::SearchParams search_params;
    search_params.filter_stop = 0.5f;
    status = index->search(
        1,
        query.data(),
        k,
        distances.data(),
        result_labels.data(),
        &search_params,
        &filter,
        &grouper
    );
    CATCH_REQUIRE(status.ok());
    for (size_t i = 0; i < k; ++i) {
        CATCH_REQUIRE(!svs::runtime::v0::is_specified(result_labels[i]));
    }

    search_params.filter_estimate_batch = false;
    search_params.search_window_size = 10;
    status = index->search(
        1,
        query.data(),
        k,
        distances.data(),
        result_labels.data(),
        &search_params,
        &filter,
        &grouper
    );
    CATCH_REQUIRE(status.ok());
    for (size_t i = 0; i < k; ++i) {
        CATCH_REQUIRE(!svs::runtime::v0::is_specified(result_labels[i]));
    }

    status = index->search(
        1,
        query.data(),
        k,
        distances.data(),
        result_labels.data(),
        nullptr,
        &filter,
        &grouper
    );
    CATCH_REQUIRE(status.ok());
    for (size_t i = 0; i < k; ++i) {
        CATCH_REQUIRE(result_labels[i] == grouped_crowd_size + i);
    }

    svs::runtime::v0::VamanaIndex::destroy(index);
}

CATCH_TEST_CASE("MemoryUsageOnLoad", "[runtime][memory]") {
    constexpr auto file_threshold =
        [](size_t generated_data_bytes, size_t dim, size_t graph_max_degree) {
            // The index consists of the vectors (d * float) plus the graph (i.e., neighbor
            // indices; R * size_t). With d=128 and R=64, the graph overhead is 50% of the
            // vector size. So the total size is ~1.5x the vector size. Using 1.5x should be
            // safe, as R is the max degree, and thus the average degree is usually lower.
            size_t num_vectors = generated_data_bytes / (dim * sizeof(float));
            size_t graph_size = num_vectors * graph_max_degree * sizeof(size_t);
            return generated_data_bytes + graph_size;
        };

    constexpr auto rss_threshold = [](size_t generated_data_bytes,
                                      size_t allocator_block_size) {
        // Alias long names
        const size_t g = generated_data_bytes;
        const size_t a = allocator_block_size;
        // On load, the allocator allocates blocks of block_size
        // We allow for size_on_disk / block_size + 1 for the graph
        size_t per_entity = size_t((g + a - 1) / a * a);
        // Graph and Data can both be loaded with blocked allocators, therefore
        // we allow two times the aligned size calculated from the data size
        return per_entity + per_entity;
    };

    constexpr size_t MiB = 1024 * 1024;

    CATCH_SECTION("SmallIndex") {
        auto stats = run_save_and_load_test(10, 128, 64, 30);
        CATCH_REQUIRE(stats.file_size < file_threshold(10 * MiB, 128, 64));
        CATCH_REQUIRE(stats.rss_increase < rss_threshold(10 * MiB, 1024 * MiB));
    }

    CATCH_SECTION("MediumIndex") {
        auto stats = run_save_and_load_test(50, 128, 64, 30);
        CATCH_REQUIRE(stats.file_size < file_threshold(50 * MiB, 128, 64));
        CATCH_REQUIRE(stats.rss_increase < rss_threshold(50 * MiB, 1024 * MiB));
    }

    CATCH_SECTION("LargeIndex") {
        auto stats = run_save_and_load_test(200, 128, 64, 30);
        CATCH_REQUIRE(stats.file_size < file_threshold(200 * MiB, 128, 64));
        CATCH_REQUIRE(stats.rss_increase < rss_threshold(200 * MiB, 1024 * MiB));
    }
}

CATCH_TEST_CASE("SetIfSpecifiedUtility", "[runtime]") {
    using svs::runtime::set_if_specified;
    using svs::runtime::v0::is_specified;
    using svs::runtime::v0::OptionalBool;
    using svs::runtime::v0::Unspecify;

    CATCH_SECTION("OptionalBool") {
        OptionalBool undef;
        OptionalBool t(true);
        OptionalBool f(false);

        CATCH_REQUIRE(!is_specified(undef));
        CATCH_REQUIRE(is_specified(t));
        CATCH_REQUIRE(is_specified(f));

        bool target = true;
        set_if_specified(target, undef);
        CATCH_REQUIRE(target);
        set_if_specified(target, f);
        CATCH_REQUIRE(!target);
        set_if_specified(target, undef);
        CATCH_REQUIRE(!target);
        set_if_specified(target, t);
        CATCH_REQUIRE(target);
    }

    CATCH_SECTION("size_t") {
        size_t undef = Unspecify<size_t>();
        size_t val = 42;

        CATCH_REQUIRE(!is_specified(undef));
        CATCH_REQUIRE(is_specified(val));

        size_t target = 100;
        set_if_specified(target, undef);
        CATCH_REQUIRE(target == 100);
        set_if_specified(target, val);
        CATCH_REQUIRE(target == 42);
        set_if_specified(target, size_t{0});
        CATCH_REQUIRE(target == 0);
    }

    CATCH_SECTION("float") {
        float undef = Unspecify<float>();
        float val = 3.14f;

        CATCH_REQUIRE(!is_specified(undef));
        CATCH_REQUIRE(is_specified(val));

        float target = 1.0f;
        set_if_specified(target, undef);
        CATCH_REQUIRE(target == 1.0f);
        set_if_specified(target, val);
        CATCH_REQUIRE(target == 3.14f);
        set_if_specified(target, 0.0f);
        CATCH_REQUIRE(target == 0.0f);
    }

    CATCH_SECTION("int") {
        int undef = Unspecify<int>();
        int val = -7;

        CATCH_REQUIRE(!is_specified(undef));
        CATCH_REQUIRE(is_specified(val));

        int target = 10;
        set_if_specified(target, undef);
        CATCH_REQUIRE(target == 10);
        set_if_specified(target, val);
        CATCH_REQUIRE(target == -7);
        set_if_specified(target, 0);
        CATCH_REQUIRE(target == 0);
    }

    CATCH_SECTION("bool") {
        auto undef = Unspecify<bool>();
        auto val = true;

        CATCH_REQUIRE(!is_specified(undef));
        CATCH_REQUIRE(is_specified(val));

        bool target = false;
        set_if_specified(target, undef);
        CATCH_REQUIRE(target == false);
        set_if_specified(target, val);
        CATCH_REQUIRE(target == true);
        set_if_specified(target, false);
        CATCH_REQUIRE(target == false);
    }
}

CATCH_TEST_CASE(
    "Static Vamana build runs on the injected pool", "[runtime][static_vamana]"
) {
    const auto& test_data = get_test_data();
    CountingThreadPool pool;
    pool.pool_size = 4;

    svs::runtime::v0::VamanaIndex* index = nullptr;
    svs::runtime::v0::VamanaIndex::BuildParams build_params{64};
    auto status = svs::runtime::v0::VamanaIndex::build(
        &index,
        test_d,
        svs::runtime::v0::MetricType::L2,
        svs::runtime::v0::StorageKind::FP32,
        pool,
        build_params
    );
    CATCH_REQUIRE(status.ok());
    CATCH_REQUIRE(index != nullptr);

    // The graph build happens inside add(), not build(): nothing ran on the pool yet.
    CATCH_REQUIRE(pool.num_calls == 0);
    status = index->add(test_n, test_data.data());
    CATCH_REQUIRE(status.ok());
    CATCH_REQUIRE(pool.num_calls > 0);

    // Searches run on the runtime's own pool, never on the borrowed one.
    const size_t nq = 8;
    const size_t k = 10;
    std::vector<float> distances(nq * k);
    std::vector<size_t> labels(nq * k);
    const size_t calls_after_add = pool.num_calls;
    status = index->search(nq, test_data.data(), k, distances.data(), labels.data());
    CATCH_REQUIRE(status.ok());
    CATCH_REQUIRE(pool.num_calls == calls_after_add);

    svs::runtime::v0::VamanaIndex::destroy(index);
}

CATCH_TEST_CASE(
    "Static Vamana retries a failed add without the injected pool",
    "[runtime][static_vamana]"
) {
    const auto& test_data = get_test_data();
    CountingThreadPool pool;
    pool.pool_size = 4;
    pool.fail = true;

    svs::runtime::v0::VamanaIndex* index = nullptr;
    svs::runtime::v0::VamanaIndex::BuildParams build_params{64};
    auto status = svs::runtime::v0::VamanaIndex::build(
        &index,
        test_d,
        svs::runtime::v0::MetricType::L2,
        svs::runtime::v0::StorageKind::FP32,
        pool,
        build_params
    );
    CATCH_REQUIRE(status.ok());
    status = index->add(test_n, test_data.data());
    CATCH_REQUIRE(!status.ok());
    const size_t calls_after_failure = pool.num_calls;
    CATCH_REQUIRE(calls_after_failure > 0);

    // The borrowed pool is released by the failed add(), so the retry builds without it.
    status = index->add(test_n, test_data.data());
    CATCH_REQUIRE(status.ok());
    CATCH_REQUIRE(pool.num_calls == calls_after_failure);

    svs::runtime::v0::VamanaIndex::destroy(index);
}

CATCH_TEST_CASE(
    "Static Vamana searches after the injected pool is gone", "[runtime][static_vamana]"
) {
    const auto& test_data = get_test_data();
    auto pool = std::make_unique<CountingThreadPool>();
    pool->pool_size = 4;

    svs::runtime::v0::VamanaIndex* index = nullptr;
    svs::runtime::v0::VamanaIndex::BuildParams build_params{64};
    auto status = svs::runtime::v0::VamanaIndex::build(
        &index,
        test_d,
        svs::runtime::v0::MetricType::L2,
        svs::runtime::v0::StorageKind::FP32,
        *pool,
        build_params
    );
    CATCH_REQUIRE(status.ok());
    status = index->add(test_n, test_data.data());
    CATCH_REQUIRE(status.ok());
    pool.reset();

    const size_t nq = 8;
    const size_t k = 10;
    std::vector<float> distances(nq * k);
    std::vector<size_t> labels(nq * k);
    status = index->search(nq, test_data.data(), k, distances.data(), labels.data());
    CATCH_REQUIRE(status.ok());
    for (size_t q = 0; q < nq; ++q) {
        CATCH_REQUIRE(labels[q * k] == q);
    }

    svs::runtime::v0::VamanaIndex::destroy(index);
}

CATCH_TEST_CASE("WriteAndReadStaticIndexSVS", "[runtime][static_vamana]") {
    const auto& test_data = get_test_data();
    auto build_func = [](svs::runtime::v0::VamanaIndex** index) {
        svs::runtime::v0::VamanaIndex::BuildParams build_params{64};
        return svs::runtime::v0::VamanaIndex::build(
            index,
            test_d,
            svs::runtime::v0::MetricType::L2,
            svs::runtime::v0::StorageKind::FP32,
            build_params
        );
    };
    write_and_read_index<svs::runtime::v0::VamanaIndex>(
        build_func, test_data, test_n, test_d, svs::runtime::v0::StorageKind::FP32
    );
}

CATCH_TEST_CASE("WriteAndMapStaticIndexSVS", "[runtime][static_vamana]") {
    const auto& test_data = get_test_data();
    auto build_func = [](svs::runtime::v0::VamanaIndex** index) {
        svs::runtime::v0::VamanaIndex::BuildParams build_params{64};
        return svs::runtime::v0::VamanaIndex::build(
            index,
            test_d,
            svs::runtime::v0::MetricType::L2,
            svs::runtime::v0::StorageKind::FP32,
            build_params
        );
    };
    write_and_map_index<svs::runtime::v0::VamanaIndex>(
        build_func, test_data, test_n, test_d, svs::runtime::v0::StorageKind::FP32
    );
}

CATCH_TEST_CASE("WriteAndMapToMemoryStaticIndexSVS", "[runtime][static_vamana]") {
    const auto& test_data = get_test_data();
    auto build_func = [](svs::runtime::v0::VamanaIndex** index) {
        svs::runtime::v0::VamanaIndex::BuildParams build_params{64};
        return svs::runtime::v0::VamanaIndex::build(
            index,
            test_d,
            svs::runtime::v0::MetricType::L2,
            svs::runtime::v0::StorageKind::FP32,
            build_params
        );
    };
    write_and_map_index_from_memory<svs::runtime::v0::VamanaIndex>(
        build_func, test_data, test_n, test_d, svs::runtime::v0::StorageKind::FP32
    );
}

CATCH_TEST_CASE("WriteAndReadStaticIndexSVSFP16", "[runtime][static_vamana]") {
    const auto& test_data = get_test_data();
    auto build_func = [](svs::runtime::v0::VamanaIndex** index) {
        svs::runtime::v0::VamanaIndex::BuildParams build_params{64};
        return svs::runtime::v0::VamanaIndex::build(
            index,
            test_d,
            svs::runtime::v0::MetricType::L2,
            svs::runtime::v0::StorageKind::FP16,
            build_params
        );
    };
    write_and_read_index<svs::runtime::v0::VamanaIndex>(
        build_func, test_data, test_n, test_d, svs::runtime::v0::StorageKind::FP16
    );
}

CATCH_TEST_CASE("WriteAndMapStaticIndexSVSFP16", "[runtime][static_vamana]") {
    const auto& test_data = get_test_data();
    auto build_func = [](svs::runtime::v0::VamanaIndex** index) {
        svs::runtime::v0::VamanaIndex::BuildParams build_params{64};
        return svs::runtime::v0::VamanaIndex::build(
            index,
            test_d,
            svs::runtime::v0::MetricType::L2,
            svs::runtime::v0::StorageKind::FP16,
            build_params
        );
    };
    write_and_map_index<svs::runtime::v0::VamanaIndex>(
        build_func, test_data, test_n, test_d, svs::runtime::v0::StorageKind::FP16
    );
}

CATCH_TEST_CASE("WriteAndReadStaticIndexSVSSQI8", "[runtime][static_vamana]") {
    const auto& test_data = get_test_data();
    auto build_func = [](svs::runtime::v0::VamanaIndex** index) {
        svs::runtime::v0::VamanaIndex::BuildParams build_params{64};
        return svs::runtime::v0::VamanaIndex::build(
            index,
            test_d,
            svs::runtime::v0::MetricType::L2,
            svs::runtime::v0::StorageKind::SQI8,
            build_params
        );
    };
    write_and_read_index<svs::runtime::v0::VamanaIndex>(
        build_func, test_data, test_n, test_d, svs::runtime::v0::StorageKind::SQI8
    );
}

CATCH_TEST_CASE("WriteAndMapStaticIndexSVSSQI8", "[runtime][static_vamana]") {
    const auto& test_data = get_test_data();
    auto build_func = [](svs::runtime::v0::VamanaIndex** index) {
        svs::runtime::v0::VamanaIndex::BuildParams build_params{64};
        return svs::runtime::v0::VamanaIndex::build(
            index,
            test_d,
            svs::runtime::v0::MetricType::L2,
            svs::runtime::v0::StorageKind::SQI8,
            build_params
        );
    };
    write_and_map_index<svs::runtime::v0::VamanaIndex>(
        build_func, test_data, test_n, test_d, svs::runtime::v0::StorageKind::SQI8
    );
}

CATCH_TEST_CASE("WriteAndReadStaticIndexSVSLVQ4x4", "[runtime][static_vamana]") {
    const auto& test_data = get_test_data();
    auto build_func = [](svs::runtime::v0::VamanaIndex** index) {
        svs::runtime::v0::VamanaIndex::BuildParams build_params{64};
        return svs::runtime::v0::VamanaIndex::build(
            index,
            test_d,
            svs::runtime::v0::MetricType::L2,
            svs::runtime::v0::StorageKind::LVQ4x4,
            build_params
        );
    };
    write_and_read_index<svs::runtime::v0::VamanaIndex>(
        build_func, test_data, test_n, test_d, svs::runtime::v0::StorageKind::LVQ4x4
    );
}

CATCH_TEST_CASE("WriteAndMapStaticIndexSVSLVQ4x4", "[runtime][static_vamana]") {
    const auto& test_data = get_test_data();
    auto build_func = [](svs::runtime::v0::VamanaIndex** index) {
        svs::runtime::v0::VamanaIndex::BuildParams build_params{64};
        return svs::runtime::v0::VamanaIndex::build(
            index,
            test_d,
            svs::runtime::v0::MetricType::L2,
            svs::runtime::v0::StorageKind::LVQ4x4,
            build_params
        );
    };
    write_and_map_index<svs::runtime::v0::VamanaIndex>(
        build_func, test_data, test_n, test_d, svs::runtime::v0::StorageKind::LVQ4x4
    );
}

CATCH_TEST_CASE("WriteAndMapToMemoryStaticIndexSVSLVQ4x4", "[runtime][static_vamana]") {
    const auto& test_data = get_test_data();
    auto build_func = [](svs::runtime::v0::VamanaIndex** index) {
        svs::runtime::v0::VamanaIndex::BuildParams build_params{64};
        return svs::runtime::v0::VamanaIndex::build(
            index,
            test_d,
            svs::runtime::v0::MetricType::L2,
            svs::runtime::v0::StorageKind::LVQ4x4,
            build_params
        );
    };
    write_and_map_index_from_memory<svs::runtime::v0::VamanaIndex>(
        build_func, test_data, test_n, test_d, svs::runtime::v0::StorageKind::LVQ4x4
    );
}

CATCH_TEST_CASE("WriteAndReadStaticIndexSVSVamanaLeanVec4x4", "[runtime][static_vamana]") {
    const auto& test_data = get_test_data();
    auto build_func = [](svs::runtime::v0::VamanaIndex** index) {
        svs::runtime::v0::VamanaIndex::BuildParams build_params{64};
        return svs::runtime::v0::VamanaIndexLeanVec::build(
            index,
            test_d,
            svs::runtime::v0::MetricType::L2,
            svs::runtime::v0::StorageKind::LeanVec4x4,
            32,
            build_params
        );
    };
    write_and_read_index<svs::runtime::v0::VamanaIndex>(
        build_func, test_data, test_n, test_d, svs::runtime::v0::StorageKind::LeanVec4x4
    );
}

CATCH_TEST_CASE("WriteAndMapStaticIndexSVSVamanaLeanVec4x4", "[runtime][static_vamana]") {
    const auto& test_data = get_test_data();
    auto build_func = [](svs::runtime::v0::VamanaIndex** index) {
        svs::runtime::v0::VamanaIndex::BuildParams build_params{64};
        return svs::runtime::v0::VamanaIndexLeanVec::build(
            index,
            test_d,
            svs::runtime::v0::MetricType::L2,
            svs::runtime::v0::StorageKind::LeanVec4x4,
            32,
            build_params
        );
    };
    write_and_map_index<svs::runtime::v0::VamanaIndex>(
        build_func, test_data, test_n, test_d, svs::runtime::v0::StorageKind::LeanVec4x4
    );
}

CATCH_TEST_CASE("WriteAndMapToMemoryStaticIndexSVSLeanVec4x4", "[runtime][static_vamana]") {
    const auto& test_data = get_test_data();
    auto build_func = [](svs::runtime::v0::VamanaIndex** index) {
        svs::runtime::v0::VamanaIndex::BuildParams build_params{64};
        return svs::runtime::v0::VamanaIndexLeanVec::build(
            index,
            test_d,
            svs::runtime::v0::MetricType::L2,
            svs::runtime::v0::StorageKind::LeanVec4x4,
            32,
            build_params
        );
    };
    write_and_map_index_from_memory<svs::runtime::v0::VamanaIndex>(
        build_func, test_data, test_n, test_d, svs::runtime::v0::StorageKind::LeanVec4x4
    );
}

CATCH_TEST_CASE("StaticIndexLeanVecWithTrainingData", "[runtime][static_vamana]") {
    const auto& test_data = get_test_data();
    const size_t leanvec_dims = 32;
    // Build LeanVec index with explicit training
    svs::runtime::v0::VamanaIndex* index = nullptr;
    svs::runtime::v0::VamanaIndex::BuildParams build_params{64};

    // Prepare training data
    svs::runtime::v0::LeanVecTrainingData* training_data = nullptr;
    svs::runtime::v0::Status status = svs::runtime::v0::LeanVecTrainingData::build(
        &training_data, test_d, test_n, test_data.data(), leanvec_dims
    );
    if (!svs::runtime::v0::VamanaIndexLeanVec::check_storage_kind(
             svs::runtime::v0::StorageKind::LeanVec4x4
        )
             .ok()) {
        CATCH_REQUIRE(!status.ok());
        CATCH_SKIP("Storage kind is not supported, skipping test.");
    }

    status = svs::runtime::v0::VamanaIndexLeanVec::build(
        &index,
        test_d,
        svs::runtime::v0::MetricType::L2,
        svs::runtime::v0::StorageKind::LeanVec4x4,
        training_data,
        build_params
    );
    CATCH_REQUIRE(status.ok());
    CATCH_REQUIRE(index != nullptr);

    status = index->add(test_n, test_data.data());
    CATCH_REQUIRE(status.ok());

    svs::runtime::v0::VamanaIndex::destroy(index);
    svs::runtime::v0::LeanVecTrainingData::destroy(training_data);
}

CATCH_TEST_CASE("SearchWithIDFilterStatic", "[runtime][static_vamana]") {
    const auto& test_data = get_test_data();
    // Build index
    svs::runtime::v0::VamanaIndex* index = nullptr;
    svs::runtime::v0::VamanaIndex::BuildParams build_params{64};
    svs::runtime::v0::Status status = svs::runtime::v0::VamanaIndex::build(
        &index,
        test_d,
        svs::runtime::v0::MetricType::L2,
        svs::runtime::v0::StorageKind::FP32,
        build_params
    );
    CATCH_REQUIRE(status.ok());
    CATCH_REQUIRE(index != nullptr);

    // Add data
    status = index->add(test_n, test_data.data());
    CATCH_REQUIRE(status.ok());

    // Second attempt to add data should fail on static index
    status = index->add(test_n, test_data.data());
    CATCH_REQUIRE(!status.ok());

    const int nq = 8;
    const float* xq = test_data.data();
    const int k = 10;

    size_t min_id = test_n / 5;
    size_t max_id = test_n * 4 / 5;
    test_utils::IDFilterRange selector(min_id, max_id);

    std::vector<float> distances(nq * k);
    std::vector<size_t> result_labels(nq * k);

    status = index->search(
        nq, xq, k, distances.data(), result_labels.data(), nullptr, &selector
    );
    CATCH_REQUIRE(status.ok());

    // All returned labels must fall inside the selected range
    for (int i = 0; i < nq * k; ++i) {
        CATCH_REQUIRE(result_labels[i] >= min_id);
        CATCH_REQUIRE(result_labels[i] < max_id);
    }

    svs::runtime::v0::VamanaIndex::destroy(index);
}

CATCH_TEST_CASE("RangeSearchFunctionalStatic", "[runtime][static_vamana]") {
    const auto& test_data = get_test_data();
    // Build index
    svs::runtime::v0::VamanaIndex* index = nullptr;
    svs::runtime::v0::VamanaIndex::BuildParams build_params{64};
    svs::runtime::v0::Status status = svs::runtime::v0::VamanaIndex::build(
        &index,
        test_d,
        svs::runtime::v0::MetricType::L2,
        svs::runtime::v0::StorageKind::FP32,
        build_params
    );
    CATCH_REQUIRE(status.ok());
    CATCH_REQUIRE(index != nullptr);

    // Add data
    status = index->add(test_n, test_data.data());
    CATCH_REQUIRE(status.ok());

    const int nq = 5;
    const float* xq = test_data.data();

    // Small radius search
    test_utils::TestResultsAllocator allocator_small;
    status = index->range_search(nq, xq, 0.05f, allocator_small);
    CATCH_REQUIRE(status.ok());

    // Larger radius to exercise loop continuation
    test_utils::TestResultsAllocator allocator_big;
    status = index->range_search(nq, xq, 5.0f, allocator_big);
    CATCH_REQUIRE(status.ok());

    svs::runtime::v0::VamanaIndex::destroy(index);
}

CATCH_TEST_CASE("GetDistanceDynamic", "[runtime]") {
    const auto& test_data = get_test_data();
    svs::runtime::v0::DynamicVamanaIndex* index = nullptr;
    svs::runtime::v0::VamanaIndex::BuildParams build_params{64};
    auto status = svs::runtime::v0::DynamicVamanaIndex::build(
        &index,
        test_d,
        svs::runtime::v0::MetricType::L2,
        svs::runtime::v0::StorageKind::FP32,
        build_params
    );
    CATCH_REQUIRE(status.ok());

    std::vector<size_t> labels(test_n);
    std::iota(labels.begin(), labels.end(), 0);
    status = index->add(test_n, labels.data(), test_data.data());
    CATCH_REQUIRE(status.ok());

    // Self-distance should be approximately 0
    float dist = -1.0f;
    const float* vec0 = test_data.data();
    status = index->get_distance(0, vec0, &dist);
    CATCH_REQUIRE(status.ok());
    CATCH_REQUIRE(dist < 1e-6);

    // Distance to a different vector should be positive
    const float* vec1 = test_data.data() + test_d;
    status = index->get_distance(0, vec1, &dist);
    CATCH_REQUIRE(status.ok());
    CATCH_REQUIRE(dist > 0.0);

    svs::runtime::v0::DynamicVamanaIndex::destroy(index);
}

CATCH_TEST_CASE("GetDistanceStatic", "[runtime][static_vamana]") {
    const auto& test_data = get_test_data();
    svs::runtime::v0::VamanaIndex* index = nullptr;
    svs::runtime::v0::VamanaIndex::BuildParams build_params{64};
    auto status = svs::runtime::v0::VamanaIndex::build(
        &index,
        test_d,
        svs::runtime::v0::MetricType::L2,
        svs::runtime::v0::StorageKind::FP32,
        build_params
    );
    CATCH_REQUIRE(status.ok());

    status = index->add(test_n, test_data.data());
    CATCH_REQUIRE(status.ok());

    // Self-distance should be approximately 0
    float dist = -1.0f;
    const float* vec0 = test_data.data();
    status = index->get_distance(0, vec0, &dist);
    CATCH_REQUIRE(status.ok());
    CATCH_REQUIRE(dist < 1e-6);

    // Distance to a different vector should be positive
    const float* vec1 = test_data.data() + test_d;
    status = index->get_distance(0, vec1, &dist);
    CATCH_REQUIRE(status.ok());
    CATCH_REQUIRE(dist > 0.0);

    svs::runtime::v0::VamanaIndex::destroy(index);
}

CATCH_TEST_CASE("ReconstructAtDynamic", "[runtime]") {
    const auto& test_data = get_test_data();
    svs::runtime::v0::DynamicVamanaIndex* index = nullptr;
    svs::runtime::v0::VamanaIndex::BuildParams build_params{64};
    auto status = svs::runtime::v0::DynamicVamanaIndex::build(
        &index,
        test_d,
        svs::runtime::v0::MetricType::L2,
        svs::runtime::v0::StorageKind::FP32,
        build_params
    );
    CATCH_REQUIRE(status.ok());

    std::vector<size_t> labels(test_n);
    std::iota(labels.begin(), labels.end(), 0);
    status = index->add(test_n, labels.data(), test_data.data());
    CATCH_REQUIRE(status.ok());

    // Reconstruct first 5 vectors
    constexpr size_t nrecon = 5;
    std::vector<size_t> ids(nrecon);
    std::iota(ids.begin(), ids.end(), 0);
    std::vector<float> output(nrecon * test_d, 0.0f);

    status = index->reconstruct_at(nrecon, ids.data(), output.data());
    CATCH_REQUIRE(status.ok());

    // For FP32 storage, reconstructed vectors should match originals exactly
    for (size_t i = 0; i < nrecon; ++i) {
        for (size_t j = 0; j < test_d; ++j) {
            CATCH_REQUIRE(output[i * test_d + j] == test_data[i * test_d + j]);
        }
    }

    svs::runtime::v0::DynamicVamanaIndex::destroy(index);
}

CATCH_TEST_CASE("ReconstructAtStatic", "[runtime][static_vamana]") {
    const auto& test_data = get_test_data();
    svs::runtime::v0::VamanaIndex* index = nullptr;
    svs::runtime::v0::VamanaIndex::BuildParams build_params{64};
    auto status = svs::runtime::v0::VamanaIndex::build(
        &index,
        test_d,
        svs::runtime::v0::MetricType::L2,
        svs::runtime::v0::StorageKind::FP32,
        build_params
    );
    CATCH_REQUIRE(status.ok());

    status = index->add(test_n, test_data.data());
    CATCH_REQUIRE(status.ok());

    // Reconstruct first 5 vectors
    constexpr size_t nrecon = 5;
    std::vector<size_t> ids(nrecon);
    std::iota(ids.begin(), ids.end(), 0);
    std::vector<float> output(nrecon * test_d, 0.0f);

    status = index->reconstruct_at(nrecon, ids.data(), output.data());
    CATCH_REQUIRE(status.ok());

    // For FP32 storage, reconstructed vectors should match originals exactly
    for (size_t i = 0; i < nrecon; ++i) {
        for (size_t j = 0; j < test_d; ++j) {
            CATCH_REQUIRE(output[i * test_d + j] == test_data[i * test_d + j]);
        }
    }

    svs::runtime::v0::VamanaIndex::destroy(index);
}

CATCH_TEST_CASE("GetMemoryUsageDynamic", "[runtime][memory]") {
    const auto& test_data = get_test_data();
    svs::runtime::v0::DynamicVamanaIndex* index = nullptr;
    svs::runtime::v0::VamanaIndex::BuildParams build_params{64};
    svs::runtime::v0::Status status = svs::runtime::v0::DynamicVamanaIndex::build(
        &index,
        test_d,
        svs::runtime::v0::MetricType::L2,
        svs::runtime::v0::StorageKind::FP32,
        build_params
    );
    if (!svs::runtime::v0::DynamicVamanaIndex::check_storage_kind(
             svs::runtime::v0::StorageKind::FP32
        )
             .ok()) {
        CATCH_REQUIRE(!status.ok());
        CATCH_SKIP("Storage kind is not supported, skipping test.");
    }
    CATCH_REQUIRE(status.ok());
    CATCH_REQUIRE(index != nullptr);

    std::vector<size_t> labels(test_n);
    std::iota(labels.begin(), labels.end(), 0);

    status = index->add(test_n, labels.data(), test_data.data());
    CATCH_REQUIRE(status.ok());

    // After adding points, the index must report non-zero memory usage and the
    // component breakdown must sum to the same value.
    const auto dynamic_usage = index->get_memory_usage();
    CATCH_REQUIRE(dynamic_usage > 0);
    svs::runtime::v0::MemoryBreakdown dynamic_breakdown{};
    status = index->get_memory_breakdown(&dynamic_breakdown);
    CATCH_REQUIRE(status.ok());
    CATCH_REQUIRE(dynamic_breakdown.graph_bytes > 0);
    CATCH_REQUIRE(dynamic_breakdown.data_bytes > 0);
    CATCH_REQUIRE(dynamic_breakdown.metadata_bytes > 0);
    CATCH_REQUIRE(dynamic_breakdown.total() == dynamic_usage);
    status = index->get_memory_breakdown(nullptr);
    CATCH_REQUIRE(!status.ok());
    CATCH_REQUIRE(status.code == svs::runtime::v0::ErrorCode::INVALID_ARGUMENT);

    svs::runtime::v0::DynamicVamanaIndex::destroy(index);

    // A larger index (more points) should use at least as much memory as a
    // smaller one built with the same storage kind / parameters.
    svs::runtime::v0::DynamicVamanaIndex* small_index = nullptr;
    status = svs::runtime::v0::DynamicVamanaIndex::build(
        &small_index,
        test_d,
        svs::runtime::v0::MetricType::L2,
        svs::runtime::v0::StorageKind::FP32,
        build_params
    );
    CATCH_REQUIRE(status.ok());
    CATCH_REQUIRE(small_index != nullptr);

    const size_t small_n = test_n / 2;
    std::vector<size_t> small_labels(small_n);
    std::iota(small_labels.begin(), small_labels.end(), 0);
    status = small_index->add(small_n, small_labels.data(), test_data.data());
    CATCH_REQUIRE(status.ok());
    const size_t small_usage = small_index->get_memory_usage();
    CATCH_REQUIRE(small_usage > 0);

    svs::runtime::v0::DynamicVamanaIndex* large_index = nullptr;
    status = svs::runtime::v0::DynamicVamanaIndex::build(
        &large_index,
        test_d,
        svs::runtime::v0::MetricType::L2,
        svs::runtime::v0::StorageKind::FP32,
        build_params
    );
    CATCH_REQUIRE(status.ok());
    CATCH_REQUIRE(large_index != nullptr);
    std::vector<size_t> large_labels(test_n);
    std::iota(large_labels.begin(), large_labels.end(), 0);
    status = large_index->add(test_n, large_labels.data(), test_data.data());
    CATCH_REQUIRE(status.ok());
    const size_t large_usage = large_index->get_memory_usage();
    CATCH_REQUIRE(large_usage > 0);

    CATCH_REQUIRE(large_usage >= small_usage);

    svs::runtime::v0::DynamicVamanaIndex::destroy(small_index);
    svs::runtime::v0::DynamicVamanaIndex::destroy(large_index);
}

CATCH_TEST_CASE("GetMemoryUsageStatic", "[runtime][static_vamana][memory]") {
    const auto& test_data = get_test_data();
    svs::runtime::v0::VamanaIndex* index = nullptr;
    svs::runtime::v0::VamanaIndex::BuildParams build_params{64};
    svs::runtime::v0::Status status = svs::runtime::v0::VamanaIndex::build(
        &index,
        test_d,
        svs::runtime::v0::MetricType::L2,
        svs::runtime::v0::StorageKind::FP32,
        build_params
    );
    if (!svs::runtime::v0::VamanaIndex::check_storage_kind(
             svs::runtime::v0::StorageKind::FP32
        )
             .ok()) {
        CATCH_REQUIRE(!status.ok());
        CATCH_SKIP("Storage kind is not supported, skipping test.");
    }
    CATCH_REQUIRE(status.ok());
    CATCH_REQUIRE(index != nullptr);

    status = index->add(test_n, test_data.data());
    CATCH_REQUIRE(status.ok());

    // After adding points, the static index must report non-zero memory usage and the
    // component breakdown must sum to the same value.
    const auto static_usage = index->get_memory_usage();
    CATCH_REQUIRE(static_usage > 0);
    svs::runtime::v0::MemoryBreakdown static_breakdown{};
    status = index->get_memory_breakdown(&static_breakdown);
    CATCH_REQUIRE(status.ok());
    CATCH_REQUIRE(static_breakdown.graph_bytes > 0);
    CATCH_REQUIRE(static_breakdown.data_bytes > 0);
    CATCH_REQUIRE(static_breakdown.metadata_bytes > 0);
    CATCH_REQUIRE(static_breakdown.total() == static_usage);

    svs::runtime::v0::VamanaIndex::destroy(index);
}
