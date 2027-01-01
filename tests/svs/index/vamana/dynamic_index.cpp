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

// header under test.
#include "svs/index/vamana/dynamic_index.h"
#include "svs/index/vamana/consolidate.h"
#include "svs/index/vamana/index.h"

// stl
#include <algorithm>
#include <atomic>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <set>
#include <sstream>
#include <string>
#include <unordered_map>

// svs
#include "svs/core/recall.h"
#include "svs/lib/timing.h"
#include "svs/orchestrators/dynamic_vamana.h"

// catch2
#include "catch2/catch_template_test_macros.hpp"
#include "catch2/catch_test_macros.hpp"
#include <catch2/catch_approx.hpp>

// tests
#include "tests/utils/filtered_search.h"
#include "tests/utils/test_dataset.h"
#include "tests/utils/utils.h"

// The MutableVamanaIndex "Soft Deletion" test uses outdated API.
#if 0
namespace {
template <typename T> auto copy_dataset(const T& data) {
    auto copy = svs::data::SimplePolymorphicData<typename T::element_type, T::extent>{
        data.size(), data.dimensions()};
    for (size_t i = 0; i < data.size(); ++i) {
        copy.set_datum(i, data.get_datum(i));
    }
    return copy;
}

template <typename T, typename U> void check_results(const T& results, const U& deleted) {
    for (size_t i = 0; i < svs::getsize<0>(results); ++i) {
        for (size_t j = 0; j < svs::getsize<1>(results); ++j) {
            CATCH_REQUIRE(!deleted.contains(results.at(i, j)));
        }
    }
}

template <typename T, typename U>
void check_deleted(const T& index, const U& deleted, size_t imax) {
    for (size_t i = 0; i < imax; ++i) {
        if (deleted.contains(i)) {
            CATCH_REQUIRE(index.is_deleted(i));
        } else {
            CATCH_REQUIRE(!index.is_deleted(i));
        }
    }
}

template <typename Left, typename Right>
void check_equal(const Left& left, const Right& right) {
    CATCH_REQUIRE(left.size() == right.size());
    CATCH_REQUIRE(left.dimensions() == right.dimensions());

    for (size_t i = 0, imax = left.size(); i < imax; ++i) {
        const auto& datum_left = left.get_datum(i);
        const auto& datum_right = right.get_datum(i);
        CATCH_REQUIRE(std::equal(datum_left.begin(), datum_left.end(), datum_right.begin())
        );
    }
}

} // namespace

#if defined(NDEBUG)
const double DELETE_PERCENT = 0.3;
#else
const double DELETE_PERCENT = 0.05;
#endif

CATCH_TEST_CASE("MutableVamanaIndex", "[graph_index]") {
    const size_t num_threads = 2;
    const size_t num_neighbors = 10;

    const auto base_data = test_dataset::data_blocked_f32();
    // const auto base_data = test_dataset::data_f32();
    const auto queries = test_dataset::queries();
    const auto groundtruth = test_dataset::groundtruth_euclidean();

    CATCH_SECTION("Soft Deletion") {
        // In this section, we test soft deletion.
        // The idea is as follows:
        //
        // (1) Load the test index.
        // (2) Run a round of queries to ensure that everything loading correctly.
        // (3) Set a target deletion percentage where all the neighbors returned by
        //     all results returned by the previous query plus a random collection of extras
        //     are deleted.
        //
        // (4) Rerun queries, make sure accuracy is still high and that no deleted indices
        //     are present in the results.
        auto entry_point = svs::index::load_entry_point(test_dataset::metadata_file());

        auto index = svs::index::MutableVamanaIndex{
            test_dataset::graph_blocked(),
            base_data.copy(),
            entry_point,
            svs::distance::DistanceL2(),
            svs::threads::UnitRange<size_t>(0, base_data.size()),
            num_threads};

        check_equal(base_data, index);
        index.debug_check_graph_consistency(false);

        auto results = svs::QueryResult<size_t>(queries.size(), num_neighbors);
        index.set_search_window_size(num_neighbors);

        auto tic = svs::lib::now();
        index.search(queries.view(), num_neighbors, results.view());
        auto original_time = svs::lib::time_difference(svs::lib::now(), tic);
        auto original_recall = svs::k_recall_at_n(groundtruth, results);
        CATCH_REQUIRE(index.entry_point() == entry_point);

        std::unordered_set<uint32_t> ids_to_delete{};
        double delete_percent = DELETE_PERCENT;
        for (size_t i = 0; i < groundtruth.size(); ++i) {
            auto slice = groundtruth.get_datum(i);
            for (size_t j = 0; j < num_neighbors; ++j) {
                auto id = slice[j];

                // For now - don't delete the entry point.
                if (id != entry_point) {
                    ids_to_delete.insert(slice[j]);
                }
            }

            if (ids_to_delete.size() > delete_percent * base_data.size()) {
                break;
            }
        }

        index.set_threadpool(threads::CppAsyncThreadPool(num_threads));

        std::cout << "Deleting " << ids_to_delete.size() << " entries!" << std::endl;
        index.delete_entries(ids_to_delete);
        check_deleted(index, ids_to_delete, base_data.size());
        index.debug_check_graph_consistency(true);
        CATCH_REQUIRE_THROWS_AS(
            index.debug_check_graph_consistency(false), svs::ANNException
        );
        CATCH_REQUIRE(index.entry_point() == entry_point);
        // Make sure the correct points were deleted.
        tic = svs::lib::now();
        index.search(queries.view(), num_neighbors, results.view());
        auto new_time = svs::lib::time_difference(tic);

        // Make sure none of the returned results are in the deleted list.
        check_results(results.indices(), ids_to_delete);

        index.set_threadpool(threads::QueueThreadPoolWrapper(num_threads));

        auto results_reference = svs::QueryResult<size_t>(queries.size(), num_neighbors);
        index.exhaustive_search(queries.view(), num_neighbors, results_reference.view());
        auto new_recall = svs::k_recall_at_n(results_reference.indices(), results);

        // Perform graph consolidation and see how the results are effected.
        index.set_alpha(1.2);
        index.consolidate();
        index.debug_check_graph_consistency(false);
        tic = svs::lib::now();
        index.search(queries.view(), num_neighbors, results.view());
        auto post_consolidate_time = svs::lib::time_difference(tic);
        auto post_consolidate_recall =
            svs::k_recall_at_n(results_reference.indices(), results);

        // Check deletion again.
        check_deleted(index, ids_to_delete, base_data.size());
        CATCH_REQUIRE(index.entry_point() == entry_point);

        std::cout << "Original recall: " << original_recall
                  << ", New Recall: " << new_recall
                  << ", Post Recall: " << post_consolidate_recall << std::endl;
        std::cout << "Original Time: " << original_time << " (s), New Time: " << new_time
                  << " (s) Post Time: " << post_consolidate_time << std::endl;
        CATCH_REQUIRE(new_recall > original_recall);
        check_results(results.indices(), ids_to_delete);

        // Now - delete the entry point and consolidate.
        ids_to_delete.insert(entry_point);
        std::vector<size_t> entry_point_vector{};
        entry_point_vector.push_back(entry_point);
        index.delete_entries(entry_point_vector);
        index.set_alpha(1.2);
        index.consolidate();
        index.debug_check_graph_consistency(false);

        auto& threadpool =
            index.get_threadpool_handle().get<threads::CppAsyncThreadPool>.get();
        threadpool.resize(3);
        CATCH_REQUIRE(index.get_num_threads() == 3);
        threadpool.resize(num_threads);
        CATCH_REQUIRE(index.get_num_threads() == num_threads);

        CATCH_REQUIRE(index.entry_point() != entry_point);
        index.search(queries.view(), num_neighbors, results.view());
        auto post_entrypoint_recall =
            svs::k_recall_at_n(results_reference.indices(), results);
        std::cout << "Post entry-point deletion recall: " << post_entrypoint_recall
                  << std::endl;

        // Add the deleted points back in.
        auto points = svs::data::SimpleData<float, svs::Dynamic>(
            ids_to_delete.size(), base_data.dimensions()
        );

        size_t i = 0;
        for (const auto& j : ids_to_delete) {
            points.set_datum(i, base_data.get_datum(j));
            ++i;
        }

        index.set_threadpool(threads::DefaultThreadPool(num_threads));
        tic = svs::lib::now();
        index.add_points(points, ids_to_delete);
        auto insert_time = svs::lib::time_difference(tic);
        std::cout << "Insertion took: " << insert_time << " seconds!" << std::endl;

        // Check that the stored dataset and the original dataset are equal.
        check_equal(base_data, index);
        index.debug_check_graph_consistency(false);

        tic = svs::lib::now();
        index.search(queries.view(), num_neighbors, results.view());
        auto post_add_time = svs::lib::time_difference(tic);
        auto post_reinsertion_recall = svs::k_recall_at_n(groundtruth, results);
        std::cout << "Post reinsertion recall: " << post_reinsertion_recall << " in "
                  << post_add_time << " seconds." << std::endl;
    }
}
#endif

CATCH_TEST_CASE(
    "MutableVamana Index Save and Load", "[graph_index][dynamic_index][saveload]"
) {
    const size_t num_threads = 2;
    using Distance = svs::distance::DistanceL2;

    auto data = test_dataset::data_blocked_f32();
    std::vector<size_t> indices(data.size());
    std::iota(indices.begin(), indices.end(), 0);

    svs::index::vamana::VamanaBuildParameters parameters{1.2, 64, 10, 20, 10, true};
    auto index = svs::index::vamana::MutableVamanaIndex(
        parameters, std::move(data), indices, Distance(), num_threads
    );

    const size_t num_neighbors = 10;
    auto queries = test_dataset::queries();
    auto search_params = svs::index::vamana::VamanaSearchParameters{};
    search_params.buffer_config_ = svs::index::vamana::SearchBufferConfig{num_neighbors};
    auto results = svs::QueryResult<size_t>(queries.size(), num_neighbors);
    index.search(results.view(), queries.cview(), search_params);

    CATCH_SECTION("Load MutableVamana Index being serialized natively to stream") {
        std::stringstream stream;
        index.save(stream);
        {
            using Data_t = svs::data::BlockedData<float>;

            auto loaded = svs::DynamicVamana::assemble<float, Data_t>(
                stream, Distance(), num_threads
            );

            CATCH_REQUIRE(loaded.size() == index.size());
            CATCH_REQUIRE(loaded.dimensions() == index.dimensions());
            CATCH_REQUIRE(loaded.get_alpha() == index.get_alpha());
            CATCH_REQUIRE(loaded.get_graph_max_degree() == index.get_graph_max_degree());
            CATCH_REQUIRE(loaded.get_max_candidates() == index.get_max_candidates());
            CATCH_REQUIRE(
                loaded.get_construction_window_size() ==
                index.get_construction_window_size()
            );
            CATCH_REQUIRE(loaded.get_prune_to() == index.get_prune_to());
            CATCH_REQUIRE(
                loaded.get_full_search_history() == index.get_full_search_history()
            );
            index.on_ids([&](size_t e) { CATCH_REQUIRE(loaded.has_id(e)); });

            auto loaded_results = svs::QueryResult<size_t>(queries.size(), num_neighbors);
            loaded.search(loaded_results.view(), queries.cview(), search_params);
            for (size_t q = 0; q < queries.size(); ++q) {
                for (size_t i = 0; i < num_neighbors; ++i) {
                    CATCH_REQUIRE(loaded_results.index(q, i) == results.index(q, i));
                    CATCH_REQUIRE(
                        loaded_results.distance(q, i) ==
                        Catch::Approx(results.distance(q, i)).epsilon(1e-5)
                    );
                }
            }
        }
    }

    CATCH_SECTION("Load MutableVamana Index being serialized with intermediate files") {
        std::stringstream stream;
        {
            svs::lib::UniqueTempDirectory tempdir{"svs_dynvamana_save"};
            const auto config_dir = tempdir.get() / "config";
            const auto graph_dir = tempdir.get() / "graph";
            const auto data_dir = tempdir.get() / "data";
            std::filesystem::create_directories(config_dir);
            std::filesystem::create_directories(graph_dir);
            std::filesystem::create_directories(data_dir);
            index.save(config_dir, graph_dir, data_dir);
            svs::lib::DirectoryArchiver::pack(tempdir, stream);
        }
        {
            using Data_t = svs::data::BlockedData<float>;

            auto loaded = svs::DynamicVamana::assemble<float, Data_t>(
                stream, Distance(), num_threads
            );

            CATCH_REQUIRE(loaded.size() == index.size());
            CATCH_REQUIRE(loaded.dimensions() == index.dimensions());
            CATCH_REQUIRE(loaded.get_alpha() == index.get_alpha());
            CATCH_REQUIRE(loaded.get_graph_max_degree() == index.get_graph_max_degree());
            CATCH_REQUIRE(loaded.get_max_candidates() == index.get_max_candidates());
            CATCH_REQUIRE(
                loaded.get_construction_window_size() ==
                index.get_construction_window_size()
            );
            CATCH_REQUIRE(loaded.get_prune_to() == index.get_prune_to());
            CATCH_REQUIRE(
                loaded.get_full_search_history() == index.get_full_search_history()
            );
            index.on_ids([&](size_t e) { CATCH_REQUIRE(loaded.has_id(e)); });

            auto loaded_results = svs::QueryResult<size_t>(queries.size(), num_neighbors);
            loaded.search(loaded_results.view(), queries.cview(), search_params);
            for (size_t q = 0; q < queries.size(); ++q) {
                for (size_t i = 0; i < num_neighbors; ++i) {
                    CATCH_REQUIRE(loaded_results.index(q, i) == results.index(q, i));
                    CATCH_REQUIRE(
                        loaded_results.distance(q, i) ==
                        Catch::Approx(results.distance(q, i)).epsilon(1e-5)
                    );
                }
            }
        }
    }
}

CATCH_TEST_CASE("MutableVamana Index Relabel", "[graph_index][dynamic_index]") {
    const size_t num_threads = 2;
    using Distance = svs::distance::DistanceL2;

    auto data = test_dataset::data_blocked_f32();
    std::vector<size_t> indices(data.size());
    std::iota(indices.begin(), indices.end(), 0);

    svs::index::vamana::VamanaBuildParameters parameters{1.2, 64, 10, 20, 10, true};
    auto index = svs::index::vamana::MutableVamanaIndex(
        parameters, std::move(data), indices, Distance(), num_threads
    );

    const size_t old_id = indices.front();
    const size_t new_id = 999'999;
    CATCH_REQUIRE(index.has_id(old_id));
    CATCH_REQUIRE(!index.has_id(new_id));

    auto internal_id_before = index.translate_external_id(old_id);
    auto datum_before = index.get_datum(old_id);
    auto datum_copy = std::vector<float>(datum_before.begin(), datum_before.end());
    auto size_before = index.size();

    index.replace_external_id(old_id, new_id);

    // The old label is gone, the new one exists, and nothing moved: same internal id,
    // same stored data, same count -- this is a pure rename, not a delete + re-add.
    CATCH_REQUIRE(!index.has_id(old_id));
    CATCH_REQUIRE(index.has_id(new_id));
    CATCH_REQUIRE(index.size() == size_before);
    CATCH_REQUIRE(index.translate_external_id(new_id) == internal_id_before);
    auto datum_after = index.get_datum(new_id);
    CATCH_REQUIRE(std::equal(datum_after.begin(), datum_after.end(), datum_copy.begin()));

    // Every other id is untouched.
    for (size_t i = 1; i < indices.size(); ++i) {
        CATCH_REQUIRE(index.has_id(indices[i]));
    }

    CATCH_SECTION("Renaming a non-existent ID throws") {
        // `old_id` was already renamed away above, so it no longer exists either.
        CATCH_REQUIRE_THROWS_AS(
            index.replace_external_id(old_id, new_id + 1), svs::ANNException
        );
        CATCH_REQUIRE(!index.has_id(old_id));
        CATCH_REQUIRE(!index.has_id(new_id + 1));
    }

    CATCH_SECTION("Renaming onto an existing ID throws") {
        auto other_id = indices[1];
        CATCH_REQUIRE_THROWS_AS(
            index.replace_external_id(new_id, other_id), svs::ANNException
        );
        // State unchanged: the relabel performed above still holds.
        CATCH_REQUIRE(index.has_id(new_id));
        CATCH_REQUIRE(index.has_id(other_id));
    }
}

CATCH_TEST_CASE("MutableVamana Index Memory Usage", "[graph_index][dynamic_index]") {
    const size_t num_threads = 2;
    using Distance = svs::distance::DistanceL2;

    auto data = test_dataset::data_blocked_f32();
    const size_t data_size = data.size();
    // Expected data bytes are capacity-based; capture them before the dataset is moved
    // into the index so the test can pin the exact value.
    const size_t expected_data_bytes = data.capacity() * data.element_size();
    std::vector<size_t> indices(data_size);
    std::iota(indices.begin(), indices.end(), 0);

    svs::index::vamana::VamanaBuildParameters parameters{1.2, 64, 10, 20, 10, true};
    auto index = svs::index::vamana::MutableVamanaIndex(
        parameters, std::move(data), indices, Distance(), num_threads
    );

    const size_t expected_graph_bytes = index.view_graph().get_data().capacity() *
                                        index.view_graph().get_data().element_size();
    using Index = decltype(index);
    using ExternalId = typename Index::external_id_type;
    using InternalId = typename Index::internal_id_type;
    const size_t translator_bytes = index.view_translator().get_memory_usage();
    CATCH_REQUIRE(
        translator_bytes >= indices.size() * (sizeof(ExternalId) + sizeof(InternalId)) +
                                indices.size() * sizeof(ExternalId)
    );
    const size_t expected_metadata_bytes =
        data_size * sizeof(svs::index::vamana::SlotMetadata) + sizeof(InternalId) +
        translator_bytes;
    const size_t expected_total_bytes =
        expected_data_bytes + expected_graph_bytes + expected_metadata_bytes;

    // Dynamic get_memory_usage() should exactly match the capacity-based graph and data
    // bytes plus the deterministic metadata implied by the input ids.
    const auto breakdown = index.get_memory_breakdown();
    CATCH_REQUIRE(breakdown.graph_bytes == expected_graph_bytes);
    CATCH_REQUIRE(breakdown.data_bytes == expected_data_bytes);
    CATCH_REQUIRE(breakdown.metadata_bytes == expected_metadata_bytes);
    CATCH_REQUIRE(breakdown.total() == expected_total_bytes);
    const size_t usage = index.get_memory_breakdown().total();
    CATCH_REQUIRE(usage == expected_total_bytes);
}

CATCH_TEST_CASE("Vamana Cancelled Search", "[graph_index][dynamic_index][cancel]") {
    using Distance = svs::distance::DistanceL2;
    const size_t num_neighbors = 10;
    auto data = test_dataset::data_f32();
    auto queries = test_dataset::queries();
    auto sp = svs::index::vamana::VamanaSearchParameters{};
    sp.buffer_config_ = svs::index::vamana::SearchBufferConfig{20};
    svs::index::vamana::VamanaBuildParameters parameters{1.2, 64, 10, 20, 10, true};

    // ``to_row`` maps a returned ID to the row of ``data`` holding its vector; ``live``
    // says whether that row is still in the index.
    auto check = [&](auto& index, auto to_row, auto live) {
        auto exact = [&](size_t id, size_t q) {
            float sum = 0;
            for (size_t d = 0; d < queries.dimensions(); ++d) {
                float diff = data.get_datum(to_row(id))[d] - queries.get_datum(q)[d];
                sum += diff * diff;
            }
            return sum;
        };
        const size_t marker = std::numeric_limits<size_t>::max();
        auto search = [&](auto cancel) {
            svs::QueryResult<size_t> results{queries.size(), num_neighbors};
            index.search(results.view(), queries.cview(), sp, cancel);
            return results;
        };

        // A predicate that never fires gives the same results as no predicate.
        svs::QueryResult<size_t> reference{queries.size(), num_neighbors};
        index.search(reference.view(), queries.cview(), sp);
        auto never = search(svs::lib::ReturnsFalseType{});
        for (size_t q = 0; q < queries.size(); ++q) {
            for (size_t j = 0; j < num_neighbors; ++j) {
                CATCH_REQUIRE(reference.index(q, j) != marker);
                CATCH_REQUIRE(live(to_row(reference.index(q, j))));
                CATCH_REQUIRE(never.index(q, j) == reference.index(q, j));
                CATCH_REQUIRE(never.distance(q, j) == reference.distance(q, j));
            }
        }

        // Fire after a number of polls: each row is a prefix of live neighbors (nearest
        // first, exact distances), followed only by markers.
        std::atomic<size_t> polls{0};
        auto results = search([&]() { return polls.fetch_add(1) >= 500; });
        size_t partial = 0;
        for (size_t q = 0; q < queries.size(); ++q) {
            size_t valid = 0;
            while (valid < num_neighbors && results.index(q, valid) != marker) {
                size_t id = results.index(q, valid);
                CATCH_REQUIRE(live(to_row(id)));
                CATCH_REQUIRE(results.distance(q, valid) == Catch::Approx(exact(id, q)));
                CATCH_REQUIRE(
                    (valid == 0 ||
                     results.distance(q, valid - 1) <= results.distance(q, valid))
                );
                ++valid;
            }
            for (size_t j = valid; j < num_neighbors; ++j) {
                CATCH_REQUIRE(results.index(q, j) == marker);
            }
            partial += valid < num_neighbors;
        }
        CATCH_REQUIRE(partial > 0);
    };

    CATCH_SECTION("Static index") {
        auto index = svs::index::vamana::auto_build(parameters, data, Distance(), 2);
        check(
            index, [](size_t id) { return id; }, [](size_t) { return true; }
        );
    }

    CATCH_SECTION("Dynamic index with deletions and external IDs") {
        std::vector<size_t> ids(data.size());
        for (size_t i = 0; i < ids.size(); ++i) {
            ids[i] = 1000 + 3 * i;
        }
        auto index = svs::index::vamana::MutableVamanaIndex(
            parameters, test_dataset::data_blocked_f32(), ids, Distance(), 2
        );
        std::vector<size_t> deleted;
        for (size_t i = 0; i < ids.size(); i += 7) {
            deleted.push_back(ids[i]);
        }
        // Row `i` has external ID `1000 + 3 * i`; delete every 7th row.
        index.delete_entries(deleted);
        check(
            index,
            [](size_t id) { return (id - 1000) / 3; },
            [](size_t row) { return row % 7 != 0; }
        );

        // The batch iterator forwards ``cancel`` too: a search cancelled before it starts
        // is not topped up from the live IDs, while an uncancelled one fills the batch.
        const size_t batch = 50;
        auto query_datum = queries.get_datum(0);
        auto query = std::span<const float>(query_datum.data(), query_datum.size());
        auto full = index.make_batch_iterator(query);
        full.next(batch);
        CATCH_REQUIRE(full.size() == batch);
        auto cancelled = index.make_batch_iterator(query);
        cancelled.next(batch, []() { return true; });
        CATCH_REQUIRE(cancelled.size() < batch);
    }

    // Without any cancel, a row with fewer than k live points holds them first, then
    // markers.
    auto check_short = [&](auto& index, auto to_row, size_t live) {
        const size_t marker = std::numeric_limits<size_t>::max();
        svs::QueryResult<size_t> results{queries.size(), num_neighbors};
        index.search(results.view(), queries.cview(), sp);
        for (size_t q = 0; q < queries.size(); ++q) {
            std::set<size_t> seen;
            for (size_t j = 0; j < live; ++j) {
                CATCH_REQUIRE(results.index(q, j) != marker);
                CATCH_REQUIRE(to_row(results.index(q, j)) < live);
                seen.insert(results.index(q, j));
            }
            CATCH_REQUIRE(seen.size() == live);
            for (size_t j = live; j < num_neighbors; ++j) {
                CATCH_REQUIRE(results.index(q, j) == marker);
            }
        }
    };

    CATCH_SECTION("Static index with fewer than k points") {
        const size_t live = 5;
        svs::data::SimpleData<float> small(live, data.dimensions());
        for (size_t i = 0; i < live; ++i) {
            small.set_datum(i, data.get_datum(i));
        }
        auto index = svs::index::vamana::auto_build(parameters, small, Distance(), 2);
        check_short(
            index, [](size_t id) { return id; }, live
        );
    }

    CATCH_SECTION("Dynamic index with fewer than k live points") {
        const size_t live = 5;
        std::vector<size_t> ids(data.size());
        std::iota(ids.begin(), ids.end(), size_t{0});
        auto index = svs::index::vamana::MutableVamanaIndex(
            parameters, test_dataset::data_blocked_f32(), ids, Distance(), 2
        );
        index.delete_entries(std::span<const size_t>(ids).subspan(live));
        check_short(
            index, [](size_t id) { return id; }, live
        );
    }
}

CATCH_TEST_CASE(
    "Build and populate an empty DynamicVamana",
    "[graph_index][dynamic_index][empty_dynamic_vamana]"
) {
    using Data = svs::data::BlockedData<float>;
    using Distance = svs::distance::DistanceL2;
    const svs::index::vamana::VamanaBuildParameters parameters{1.2f, 8, 10, 20, 8, true};
    const auto ids = std::vector<size_t>{};
    auto points = svs::data::SimpleData<float>(1, 2);
    points.set_datum(0, std::vector<float>{1, 2});

    CATCH_SECTION("Direct construction") {
        auto index = svs::index::vamana::MutableVamanaIndex(
            parameters, Data(0, 2), ids, Distance(), 1
        );
        CATCH_REQUIRE(index.size() == 0);
        CATCH_REQUIRE(index.dimensions() == 2);
        auto empty = svs::data::SimpleData<float>(0, 2);
        CATCH_REQUIRE_THROWS_AS(
            index.add_points(empty.cview(), std::vector<size_t>{42}), svs::ANNException
        );
        CATCH_REQUIRE(index.add_points(empty.cview(), ids).empty());
        auto results = svs::QueryResult<size_t>(1, 1);
        const svs::index::vamana::VamanaSearchParameters sp{{1, 1}, false, 0, 0};
        CATCH_REQUIRE(index.search(results.view(), points.cview(), sp));
        CATCH_REQUIRE(results.index(0, 0) == std::numeric_limits<size_t>::max());
        index.add_points(points.cview(), std::vector<size_t>{42});
        CATCH_REQUIRE(index.search(results.view(), points.cview(), sp));
        CATCH_REQUIRE(results.index(0, 0) == 42);
    }

    CATCH_SECTION("Save and load before the first insertion") {
        auto index =
            svs::DynamicVamana::build<float>(parameters, Data(0, 2), ids, Distance(), 1);
        std::stringstream stream;
        index.save(stream);
        auto loaded = svs::DynamicVamana::assemble<float, Data>(stream, Distance(), 1);
        CATCH_REQUIRE(loaded.size() == 0);
        CATCH_REQUIRE(loaded.dimensions() == 2);
        loaded.add_points(points.cview(), std::vector<size_t>{42});
        CATCH_REQUIRE(loaded.search(points.cview(), 1).index(0, 0) == 42);
    }
}

CATCH_TEST_CASE(
    "Repopulate DynamicVamana after deleting every point",
    "[graph_index][dynamic_index][empty_dynamic_vamana]"
) {
    const svs::index::vamana::VamanaBuildParameters parameters{1.2f, 8, 10, 20, 8, true};
    const svs::index::vamana::VamanaSearchParameters sp{{3, 3}, false, 0, 0};
    auto data = svs::data::BlockedData<float>(2, 2);
    data.set_datum(0, std::vector<float>{0, 0});
    data.set_datum(1, std::vector<float>{1, 0});
    const auto ids = std::vector<size_t>{42, 87};
    auto index = svs::index::vamana::MutableVamanaIndex(
        parameters, std::move(data), ids, svs::distance::DistanceL2(), 1
    );
    auto queries = svs::data::SimpleData<float>(1, 2);
    queries.set_datum(0, std::vector<float>{0, 0});
    auto results = svs::QueryResult<size_t>(1, 3);
    CATCH_REQUIRE(index.search(results.view(), queries.cview(), sp));
    CATCH_REQUIRE(results.index(0, 0) == 42);
    index.delete_entries(ids);
    CATCH_REQUIRE(index.size() == 0);

    bool reuse_empty = false;
    CATCH_SECTION("Before consolidation") {
        CATCH_REQUIRE_THROWS_AS(index.compact(), std::logic_error);
    }
    CATCH_SECTION("Reuse consolidated slots") {
        index.consolidate();
        reuse_empty = true;
    }
    CATCH_SECTION("After compaction") {
        index.consolidate();
        index.compact();
        CATCH_REQUIRE(index.view_data().size() == 0);
    }

    CATCH_REQUIRE(index.search(results.view(), queries.cview(), sp));
    const auto marker = std::numeric_limits<size_t>::max();
    for (size_t i = 0; i < results.n_neighbors(); ++i) {
        CATCH_REQUIRE(results.index(0, i) == marker);
    }
    auto range = svs::RangeQueryResult<size_t>{};
    CATCH_REQUIRE(index.range_search(
        range, queries.cview(), 100.0f, svs::index::vamana::no_result_limit, sp
    ));
    CATCH_REQUIRE(range.n_queries() == 1);
    CATCH_REQUIRE(range.n_results() == 0);

    auto points = svs::data::SimpleData<float>(2, 2);
    points.set_datum(0, std::vector<float>{5, 0});
    points.set_datum(1, std::vector<float>{0, 2});
    const auto slots = index.add_points(points.cview(), ids, reuse_empty);
    CATCH_REQUIRE(index.entry_point() == slots.front());
    index.consolidate();
    index.compact();
    index.debug_check_invariants(false);
    CATCH_REQUIRE(index.search(results.view(), queries.cview(), sp));
    CATCH_REQUIRE(results.index(0, 0) == 87);
    CATCH_REQUIRE(results.distance(0, 0) == 4.0f);
    CATCH_REQUIRE(results.index(0, 1) == 42);
    CATCH_REQUIRE(results.index(0, 2) == marker);
}

// The entry point reaches only a few of the points: a search pads its row instead of
// filling it with points the graph does not lead to.
CATCH_TEST_CASE("Vamana Search Of A Disconnected Graph", "[graph_index][dynamic_index]") {
    const size_t num_points = 16;
    const size_t num_reachable = 4;
    const size_t num_neighbors = 8;

    auto data = svs::data::BlockedData<float>(num_points, 2);
    auto graph = svs::graphs::SimpleBlockedGraph<uint32_t>(num_points, num_points);
    for (uint32_t i = 0; i < num_points; ++i) {
        data.set_datum(i, std::vector<float>{svs::lib::narrow<float>(i), 0.0f});
        if (i != 0 && i < num_reachable) {
            graph.add_edge(0, i);
            graph.add_edge(i, 0);
        }
    }
    auto index = svs::index::vamana::MutableVamanaIndex{
        std::move(graph),
        std::move(data),
        uint32_t{0},
        svs::distance::DistanceL2(),
        svs::threads::UnitRange<size_t>(0, num_points),
        1};

    auto queries = svs::data::SimpleData<float>(1, 2);
    queries.set_datum(0, std::vector<float>{0.0f, 0.0f});
    auto results = svs::QueryResult<size_t>(1, num_neighbors);
    index.search(
        results.view(),
        queries.cview(),
        svs::index::vamana::VamanaSearchParameters{
            {num_neighbors, num_neighbors}, false, 0, 0}
    );
    for (size_t j = 0; j < num_neighbors; ++j) {
        const size_t marker = std::numeric_limits<size_t>::max();
        CATCH_REQUIRE(results.index(0, j) == (j < num_reachable ? j : marker));
    }
}

CATCH_TEMPLATE_TEST_CASE(
    "MutableVamana Index Filtered Search",
    "[graph_index][dynamic_index][filtered]",
    svs::distance::DistanceL2,
    svs::distance::DistanceIP
) {
    using Distance = TestType;
    const size_t num_threads = 2;
    const size_t num_neighbors = 10;

    // Labels differ from internal ids, so a filter applied to the wrong kind of id fails.
    // Enough queries for each search thread to get a batch of its own.
    auto reference = svs_test::FilteredSearchReference<Distance>(64, 1'000'003);
    const auto& queries = reference.queries();
    const auto& ids = reference.ids();
    const auto parameters = reference.build_parameters();
    auto search_parameters = svs::index::vamana::VamanaSearchParameters{};
    search_parameters.buffer_config_ = svs::index::vamana::SearchBufferConfig{100};
    auto unfiltered = svs::QueryResult<size_t>(queries.size(), num_neighbors);

    CATCH_SECTION("Index") {
        auto index = svs::index::vamana::MutableVamanaIndex(
            parameters, test_dataset::data_blocked_f32(), ids, Distance(), num_threads
        );
        auto search = [&](const auto& filter) {
            auto results = svs::QueryResult<size_t>(queries.size(), num_neighbors);
            index.search(
                results.view(),
                queries.cview(),
                search_parameters,
                svs::lib::ReturnsFalseType{},
                filter
            );
            return results;
        };
        index.search(unfiltered.view(), queries.cview(), search_parameters);
        svs_test::check_filtered_search(reference, search, unfiltered);

        auto cancelled_search = [&](const auto& cancel, const auto& filter) {
            auto results = svs::QueryResult<size_t>(queries.size(), num_neighbors);
            const bool completed = index.search(
                results.view(), queries.cview(), search_parameters, cancel, filter
            );
            return std::make_pair(std::move(results), completed);
        };
        svs_test::check_cancelled_search(reference, cancelled_search);

        // The filter sees the current label of a relabeled entry.
        const size_t old_id = ids[43];
        const size_t new_id = 7;
        index.replace_external_id(old_id, new_id);
        reference.relabel(old_id, new_id);
        const auto only_new = [=](size_t id) { return id == new_id; };
        CATCH_REQUIRE(reference.check(search(only_new), only_new) == 1.0);
        const auto only_old = [=](size_t id) { return id == old_id; };
        CATCH_REQUIRE(reference.check(search(only_old), only_old) == 1.0);

        // Deleted entries are never returned, before or after consolidation.
        auto deleted = std::vector<size_t>{};
        for (size_t i = 0; i < ids.size(); i += 3) {
            deleted.push_back(ids[i]);
        }
        index.delete_entries(deleted);
        reference.erase(deleted);
        const auto every_tenth = [](size_t id) { return id % 10 == 0; };
        CATCH_REQUIRE(
            reference.check(search(every_tenth), every_tenth) >
            reference.min_selective_recall
        );
        // Consolidating a quick build costs recall, so only require well-formed rows.
        index.consolidate();
        reference.check(search(every_tenth), every_tenth);
    }

    CATCH_SECTION("Orchestrator") {
        auto index = svs::DynamicVamana::build<float>(
            parameters, test_dataset::data_blocked_f32(), ids, Distance(), num_threads
        );
        auto search = [&](const std::function<bool(size_t)>& filter) {
            auto results = svs::QueryResult<size_t>(queries.size(), num_neighbors);
            index.filtered_search(
                results.view(),
                queries.cview(),
                search_parameters,
                svs::lib::ReturnsFalseType{},
                filter
            );
            return results;
        };
        index.search(unfiltered.view(), queries.cview(), search_parameters);
        svs_test::check_filtered_search(reference, search, unfiltered);

        auto cancelled_search = [&](const svs::lib::DefaultPredicate& cancel,
                                    const std::function<bool(size_t)>& filter) {
            auto results = svs::QueryResult<size_t>(queries.size(), num_neighbors);
            const bool completed = index.filtered_search(
                results.view(), queries.cview(), search_parameters, cancel, filter
            );
            return std::make_pair(std::move(results), completed);
        };
        svs_test::check_cancelled_search(reference, cancelled_search);
    }
}

CATCH_TEMPLATE_TEST_CASE(
    "MutableVamana Index Range Search",
    "[graph_index][dynamic_index][range]",
    svs::distance::DistanceL2,
    svs::distance::DistanceIP
) {
    using Distance = TestType;
    using RangeResults = svs::RangeQueryResult<size_t>;
    using svs::index::vamana::SearchBufferConfig;
    const size_t num_threads = 2;

    // Labels differ from internal ids, so a result left untranslated fails.
    // Enough queries for each search thread to get a batch of its own.
    auto reference = svs_test::FilteredSearchReference<Distance>(64, 1'000'003);
    const auto& queries = reference.queries();
    const auto& ids = reference.ids();
    const auto parameters = reference.range_build_parameters();
    auto search_parameters = svs::index::vamana::VamanaSearchParameters{};

    CATCH_SECTION("Index") {
        auto index = svs::index::vamana::MutableVamanaIndex(
            parameters, test_dataset::data_blocked_f32(), ids, Distance(), num_threads
        );
        auto search = [&](float radius,
                          SearchBufferConfig buffer_config,
                          size_t max_results,
                          const auto& cancel,
                          const auto& filter) {
            search_parameters.buffer_config_ = buffer_config;
            auto results = RangeResults{};
            const bool completed = index.range_search(
                results,
                queries.cview(),
                radius,
                max_results,
                search_parameters,
                cancel,
                filter
            );
            return std::make_pair(std::move(results), completed);
        };
        svs_test::check_range_search(reference, search);

        const auto never = svs::lib::ReturnsFalseType{};
        const auto unfiltered = svs::index::vamana::AcceptAll{};
        const auto window_only = SearchBufferConfig{100};
        const size_t unlimited = svs::index::vamana::no_result_limit;

        // A relabeled entry is returned with its current label.
        const size_t old_id = ids[43];
        const size_t new_id = 7;
        index.replace_external_id(old_id, new_id);
        reference.relabel(old_id, new_id);
        const float full_radius = reference.full_radius();
        const auto either = [=](size_t id) { return id == new_id || id == old_id; };
        auto results = search(full_radius, window_only, unlimited, never, either).first;
        CATCH_REQUIRE(reference.check_range(results, full_radius, either) == 1.0);

        // Deleted entries are never returned, before or after consolidation.
        auto deleted = std::vector<size_t>{};
        for (size_t i = 0; i < ids.size(); i += 3) {
            deleted.push_back(ids[i]);
        }
        index.delete_entries(deleted);
        reference.erase(deleted);
        const float radius = reference.radius_for(200);
        results = search(radius, window_only, unlimited, never, unfiltered).first;
        CATCH_REQUIRE(
            reference.check_range(results, radius, unfiltered) > reference.min_range_recall
        );
        // Consolidation costs recall, so only require well-formed rows.
        index.consolidate();
        results = search(radius, window_only, unlimited, never, unfiltered).first;
        reference.check_range(results, radius, unfiltered);
    }

    CATCH_SECTION("Orchestrator") {
        auto index = svs::DynamicVamana::build<float>(
            parameters, test_dataset::data_blocked_f32(), ids, Distance(), num_threads
        );
        auto search = [&](float radius,
                          SearchBufferConfig buffer_config,
                          size_t max_results,
                          const svs::lib::DefaultPredicate& cancel,
                          const std::function<bool(size_t)>& filter) {
            search_parameters.buffer_config_ = buffer_config;
            auto results = RangeResults{};
            const bool completed = index.range_search(
                results,
                queries.cview(),
                radius,
                max_results,
                search_parameters,
                cancel,
                filter
            );
            return std::make_pair(std::move(results), completed);
        };
        svs_test::check_range_search(reference, search);
    }
}
