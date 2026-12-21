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
#include "svs/concurrent/dynamic_index.h"
#include "svs/concurrent/consolidate.h"

// stl
#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <iostream>
#include <memory>
#include <numeric>
#include <span>
#include <sstream>
#include <string>
#include <unordered_map>

// svs
#include "svs/core/recall.h"
#include "svs/lib/spinlock.h"
#include "svs/lib/timing.h"
#include "svs/orchestrators/concurrent_dynamic_vamana.h"

// catch2
#include "catch2/catch_template_test_macros.hpp"
#include "catch2/catch_test_macros.hpp"
#include "catch2/matchers/catch_matchers_string.hpp"
#include <catch2/catch_approx.hpp>

// tests
#include "tests/utils/filtered_search.h"
#include "tests/utils/test_dataset.h"
#include "tests/utils/utils.h"

// The concurrent index is a separate type from `svs::index::vamana::MutableVamanaIndex`;
// the pre-existing static and dynamic indexes are untouched by these tests.
namespace cc = svs::index::vamana::concurrent;
namespace ccg = svs::index::vamana::concurrent::graphs;

namespace {

// `test_dataset::data_blocked_f32()` returns `svs::data::BlockedData<float>`. The
// concurrent index is built on the grow-stable variant of the same storage, so load
// the same file into that type instead.
cc::SegmentedBlockedData<float> data_segmented_f32() {
    return cc::SegmentedBlockedData<float>::load(test_dataset::data_svs_file());
}

using ConcurrentGraph = ccg::SimpleBlockedGraph<uint32_t>;
using ConcurrentData = cc::SegmentedBlockedData<float>;

} // namespace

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

CATCH_TEST_CASE("Concurrent MutableVamanaIndex", "[concurrent][graph_index]") {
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

namespace {

// Build a one-row dataset holding a copy of `source[row]`, to feed add_points.
svs::data::SimpleData<float, svs::Dynamic>
one_point_from(const cc::SegmentedBlockedData<float>& source, size_t row) {
    auto points = svs::data::SimpleData<float, svs::Dynamic>(1, source.dimensions());
    points.set_datum(0, source.get_datum(row));
    return points;
}

} // namespace

// Re-adding an external ID that already exists must throw *without mutating the
// index*. These tests pin the two failure modes the transactional-insert +
// Phase-1-rollback fix addresses: a leaked reserved slot (Defect A) and a
// half-inserted "ghost" ID that would later hang delete (Defect B).
CATCH_TEST_CASE(
    "Concurrent MutableVamana add_points duplicate external IDs",
    "[concurrent][graph_index][dynamic_index]"
) {
    const size_t num_threads = 2;
    using Distance = svs::distance::DistanceL2;

    auto base = data_segmented_f32();
    const size_t n = base.size();
    std::vector<size_t> indices(n);
    std::iota(indices.begin(), indices.end(), 0);

    svs::index::vamana::VamanaBuildParameters parameters{1.2, 64, 10, 20, 10, true};
    auto index =
        cc::MutableVamanaIndex(parameters, base.copy(), indices, Distance(), num_threads);

    CATCH_SECTION("Re-adding a live ID throws and leaks no slot") {
        // All n slots are Valid, so a re-add must grow to reserve a slot, then
        // throw. With the fix that slot is rolled back to Empty and reused by the
        // next add — the physical footprint grows by exactly one across both
        // operations. Without the fix the reserved slot leaks (stuck Pending) and
        // the footprint grows by two.
        const size_t footprint_before = index.view_data().size();
        CATCH_REQUIRE(index.size() == n);

        auto dup = one_point_from(base, 0);
        CATCH_REQUIRE_THROWS_AS(
            index.add_points(dup, std::vector<size_t>{0}), svs::ANNException
        );
        // Throw left the live mapping intact and added nothing.
        CATCH_REQUIRE(index.size() == n);
        CATCH_REQUIRE(index.has_id(0));

        // A subsequent fresh add must reuse the rolled-back slot.
        const size_t fresh_id = n + 100;
        auto fresh = one_point_from(base, 1);
        index.add_points(fresh, std::vector<size_t>{fresh_id});
        CATCH_REQUIRE(index.has_id(fresh_id));
        CATCH_REQUIRE(index.size() == n + 1);
        CATCH_REQUIRE(index.view_data().size() == footprint_before + 1);
        index.debug_check_invariants(false);
    }

    CATCH_SECTION("Mixed [fresh, live] batch throws without a ghost ID") {
        // The batch validates fully before mutating the translator, so the fresh
        // ID is never committed. It must not be searchable, and a later delete of
        // it must be a prompt no-op (not spin forever on a Pending slot).
        const size_t fresh_id = n + 100;
        auto points = svs::data::SimpleData<float, svs::Dynamic>(2, base.dimensions());
        points.set_datum(0, base.get_datum(1)); // fresh_id
        points.set_datum(1, base.get_datum(0)); // live id 0 -> triggers throw

        CATCH_REQUIRE_THROWS_AS(
            index.add_points(points, std::vector<size_t>{fresh_id, 0}), svs::ANNException
        );

        CATCH_REQUIRE_FALSE(index.has_id(fresh_id)); // no ghost mapping
        CATCH_REQUIRE(index.size() == n);
        // Deleting the never-added ID resolves nothing and returns immediately.
        CATCH_REQUIRE(index.delete_entries(std::vector<size_t>{fresh_id}) == 0);
        index.debug_check_invariants(false);
    }

    CATCH_SECTION("Re-adding a soft-deleted (stale) ID still succeeds") {
        // The stale-replacement path must be unaffected by the transactional split.
        index.delete_entries(std::vector<size_t>{0});
        CATCH_REQUIRE(index.size() == n - 1);

        auto readd = one_point_from(base, 0);
        CATCH_REQUIRE_NOTHROW(index.add_points(readd, std::vector<size_t>{0}));
        CATCH_REQUIRE(index.has_id(0));
        CATCH_REQUIRE(index.size() == n);
        index.debug_check_invariants(true);
    }
}

CATCH_TEST_CASE(
    "Concurrent MutableVamana Index Relabel", "[concurrent][graph_index][dynamic_index]"
) {
    const size_t num_threads = 2;
    using Distance = svs::distance::DistanceL2;

    auto data = data_segmented_f32();
    std::vector<size_t> indices(data.size());
    std::iota(indices.begin(), indices.end(), 0);

    svs::index::vamana::VamanaBuildParameters parameters{1.2, 64, 10, 20, 10, true};
    auto index = cc::MutableVamanaIndex(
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

    CATCH_REQUIRE(
        index.replace_external_id(old_id, new_id) == cc::ReplaceExternalIdResult::Ok
    );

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

    CATCH_SECTION("Renaming a non-existent ID reports OldIdMissing") {
        // `old_id` was already renamed away above, so it no longer exists either.
        CATCH_REQUIRE(
            index.replace_external_id(old_id, new_id + 1) ==
            cc::ReplaceExternalIdResult::OldIdMissing
        );
        CATCH_REQUIRE(!index.has_id(old_id));
        CATCH_REQUIRE(!index.has_id(new_id + 1));
    }

    CATCH_SECTION("Renaming onto an existing ID reports NewIdExists") {
        auto other_id = indices[1];
        CATCH_REQUIRE(
            index.replace_external_id(new_id, other_id) ==
            cc::ReplaceExternalIdResult::NewIdExists
        );
        // State unchanged: the relabel performed above still holds.
        CATCH_REQUIRE(index.has_id(new_id));
        CATCH_REQUIRE(index.has_id(other_id));
    }
}

CATCH_TEST_CASE(
    "Concurrent MutableVamana Index Save and Load",
    "[concurrent][graph_index][dynamic_index][saveload]"
) {
    const size_t num_threads = 2;
    using Distance = svs::distance::DistanceL2;

    auto data = data_segmented_f32();
    std::vector<size_t> indices(data.size());
    std::iota(indices.begin(), indices.end(), 0);

    svs::index::vamana::VamanaBuildParameters parameters{1.2, 64, 10, 20, 10, true};
    auto index = cc::MutableVamanaIndex(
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
            // `svs::DynamicVamana::assemble(stream, ...)` peels the archive header off the
            // stream before delegating, and `auto_dynamic_assemble` expects a stream
            // positioned just past it. Do the same here.
            auto deserializer = svs::lib::detail::Deserializer::build(stream);
            CATCH_REQUIRE(deserializer.is_native());

            // Reassembled directly through the concurrent index's own loader rather
            // than through `svs::DynamicVamana`: the type-erased orchestrator wraps the
            // pre-existing dynamic index, which this stack deliberately leaves alone.
            auto loaded = cc::auto_dynamic_assemble(
                stream,
                [&]() -> ConcurrentGraph { return ConcurrentGraph::load(stream); },
                [&]() -> ConcurrentData {
                    return svs::lib::load_from_stream<ConcurrentData>(stream);
                },
                Distance(),
                num_threads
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
            svs::lib::UniqueTempDirectory tempdir{"svs_concurrent_dynvamana_load"};
            // Read the archive header first: `unpack` consumes the rest of the stream.
            auto deserializer = svs::lib::detail::Deserializer::build(stream);
            svs::lib::DirectoryArchiver::unpack(stream, tempdir, deserializer.magic());

            auto loaded = cc::auto_dynamic_assemble(
                tempdir.get() / "config",
                svs::lib::Lazy([&]() {
                    return ConcurrentGraph::load(tempdir.get() / "graph");
                }),
                svs::lib::Lazy([&]() {
                    return ConcurrentData::load(tempdir.get() / "data");
                }),
                Distance(),
                num_threads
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

    CATCH_SECTION("Save keeps deleted and empty slots") {
        // Ids [0, 100) are consolidated (Empty slots) but the index is not compacted;
        // ids [200, 300) are soft-deleted (Deleted slots).
        std::vector<size_t> consolidated(100);
        std::iota(consolidated.begin(), consolidated.end(), 0);
        index.delete_entries(consolidated);
        index.consolidate();
        std::vector<size_t> soft_deleted(100);
        std::iota(soft_deleted.begin(), soft_deleted.end(), 200);
        index.delete_entries(soft_deleted);

        const auto status_before = index.status_snapshot();
        const auto num_slots = index.view_data().size();
        const auto size_before = index.size();
        CATCH_REQUIRE(
            std::count(
                status_before.begin(), status_before.end(), cc::SlotMetadata::Empty
            ) > 0
        );
        CATCH_REQUIRE(
            std::count(
                status_before.begin(), status_before.end(), cc::SlotMetadata::Deleted
            ) > 0
        );

        std::stringstream stream;
        index.save(stream);

        // Saving does not compact the source.
        CATCH_REQUIRE(index.view_data().size() == num_slots);
        CATCH_REQUIRE(index.size() == size_before);
        CATCH_REQUIRE(index.status_snapshot() == status_before);

        auto deserializer = svs::lib::detail::Deserializer::build(stream);
        CATCH_REQUIRE(deserializer.is_native());
        auto loaded = cc::auto_dynamic_assemble(
            stream,
            [&]() -> ConcurrentGraph { return ConcurrentGraph::load(stream); },
            [&]() -> ConcurrentData {
                return svs::lib::load_from_stream<ConcurrentData>(stream);
            },
            Distance(),
            num_threads
        );

        CATCH_REQUIRE(loaded.view_data().size() == num_slots);
        CATCH_REQUIRE(loaded.size() == size_before);
        CATCH_REQUIRE(loaded.status_snapshot() == status_before);
        for (size_t i = 0; i < 400; ++i) {
            const bool removed = (i < 100) || (i >= 200 && i < 300);
            CATCH_REQUIRE(loaded.has_id(i) == !removed);
        }

        auto expected = svs::QueryResult<size_t>(queries.size(), num_neighbors);
        index.search(expected.view(), queries.cview(), search_params);
        auto actual = svs::QueryResult<size_t>(queries.size(), num_neighbors);
        loaded.search(actual.view(), queries.cview(), search_params);
        for (size_t q = 0; q < queries.size(); ++q) {
            for (size_t i = 0; i < num_neighbors; ++i) {
                CATCH_REQUIRE(actual.index(q, i) == expected.index(q, i));
            }
        }

        // The same save must also load into the dynamic index: same size, same
        // visible ids, same search results.
        auto check_loaded = [&](auto& dynamic) {
            CATCH_REQUIRE(dynamic.size() == size_before);
            for (size_t i = 0; i < 400; ++i) {
                const bool removed = (i < 100) || (i >= 200 && i < 300);
                CATCH_REQUIRE(dynamic.has_id(i) == !removed);
            }
            auto got = svs::QueryResult<size_t>(queries.size(), num_neighbors);
            dynamic.search(got.view(), queries.cview(), search_params);
            for (size_t q = 0; q < queries.size(); ++q) {
                for (size_t i = 0; i < num_neighbors; ++i) {
                    CATCH_REQUIRE(got.index(q, i) == expected.index(q, i));
                }
            }
        };

        stream.clear();
        stream.seekg(0);
        auto stream_deserializer = svs::lib::detail::Deserializer::build(stream);
        CATCH_REQUIRE(stream_deserializer.is_native());
        std::istream& is = stream; // select the `std::istream&` overload
        auto from_stream = svs::index::vamana::auto_dynamic_assemble(
            is,
            svs::lib::Lazy([&]() {
                return svs::graphs::SimpleBlockedGraph<uint32_t>::load(stream);
            }),
            svs::lib::Lazy([&]() {
                return svs::lib::load_from_stream<svs::data::BlockedData<float>>(stream);
            }),
            Distance(),
            num_threads
        );
        check_loaded(from_stream);

        svs::lib::UniqueTempDirectory tempdir{"svs_concurrent_save_to_dynamic"};
        std::filesystem::create_directories(tempdir.get() / "config");
        std::filesystem::create_directories(tempdir.get() / "graph");
        std::filesystem::create_directories(tempdir.get() / "data");
        index.save(
            tempdir.get() / "config", tempdir.get() / "graph", tempdir.get() / "data"
        );
        auto from_directory = svs::index::vamana::auto_dynamic_assemble(
            tempdir.get() / "config",
            svs::lib::Lazy([&]() {
                return svs::graphs::SimpleBlockedGraph<uint32_t>::load(
                    tempdir.get() / "graph"
                );
            }),
            svs::lib::Lazy([&]() {
                return svs::data::BlockedData<float>::load(tempdir.get() / "data");
            }),
            Distance(),
            num_threads
        );
        check_loaded(from_directory);
    }
}

CATCH_TEST_CASE(
    "Concurrent MutableVamana Index Memory Usage",
    "[concurrent][graph_index][dynamic_index]"
) {
    const size_t num_threads = 2;
    using Distance = svs::distance::DistanceL2;

    auto data = data_segmented_f32();
    const size_t data_size = data.size();
    // Expected data bytes are capacity-based; capture them before the dataset is moved
    // into the index so the test can pin the exact value.
    const size_t expected_data_bytes = data.capacity() * data.element_size();
    std::vector<size_t> indices(data_size);
    std::iota(indices.begin(), indices.end(), 0);

    svs::index::vamana::VamanaBuildParameters parameters{1.2, 64, 10, 20, 10, true};
    auto index = cc::MutableVamanaIndex(
        parameters, std::move(data), indices, Distance(), num_threads
    );

    const size_t expected_graph_bytes = index.view_graph().get_data().capacity() *
                                        index.view_graph().get_data().element_size();
    using Index = decltype(index);
    // Both the per-slot status array and the reverse-edge directories are
    // `SegmentedVector`s sized by the number of slots, whose capacity rounds up to the
    // power-of-two bucket layout rather than tracking size() exactly.
    const size_t segmented_capacity =
        svs::lib::SegmentedVector<cc::SlotMetadata>(data_size).capacity();
    const size_t expected_status_bytes = segmented_capacity * sizeof(cc::SlotMetadata);
    // The translator holds one id pair per translation plus an internal-to-external table,
    // another `SegmentedVector` with one external id per slot.
    using ExternalId = typename Index::external_id_type;
    using InternalId = typename Index::internal_id_type;
    const size_t expected_translator_bytes =
        indices.size() * (sizeof(ExternalId) + sizeof(InternalId)) +
        svs::lib::SegmentedVector<ExternalId>(indices.size()).capacity() *
            sizeof(ExternalId);
    // The running sum of the Valid vectors holds one double per dimension.
    const size_t expected_metadata_bytes = expected_status_bytes + sizeof(InternalId) +
                                           expected_translator_bytes +
                                           index.dimensions() * sizeof(double);

    // The reverse-edge index holds one in-neighbor list plus one lock per slot, so its
    // directory overhead is deterministic. The payload is not: the index records every
    // in-edge, whose count depends on the (thread-order dependent) graph,
    // and the per-node lists are `std::vector`s with an implementation-defined growth
    // policy. So pin the directory and require a non-empty payload on top of it.
    using ReverseList = typename ConcurrentGraph::reverse_edges_type::list_type;
    const size_t expected_reverse_directory_bytes =
        segmented_capacity * (sizeof(ReverseList) + sizeof(svs::SpinLock));

    // Dynamic get_memory_usage() should exactly match the capacity-based graph and data
    // bytes plus the deterministic metadata implied by the input ids, plus the
    // reverse-edge index.
    const auto breakdown = index.get_memory_breakdown();
    CATCH_REQUIRE(breakdown.graph_bytes == expected_graph_bytes);
    CATCH_REQUIRE(breakdown.data_bytes == expected_data_bytes);
    CATCH_REQUIRE(breakdown.metadata_bytes == expected_metadata_bytes);
    CATCH_REQUIRE(breakdown.reverse_edges_bytes > expected_reverse_directory_bytes);

    const size_t expected_total_bytes = expected_data_bytes + expected_graph_bytes +
                                        expected_metadata_bytes +
                                        breakdown.reverse_edges_bytes;
    CATCH_REQUIRE(breakdown.total() == expected_total_bytes);
    const size_t usage = index.get_memory_breakdown().total();
    CATCH_REQUIRE(usage == expected_total_bytes);
}

// A deleted anchor's successor is the Valid slot nearest the running mean. After deletes
// and adds, it must be among the points nearest the true mean.
CATCH_TEST_CASE(
    "Concurrent MutableVamana anchor successor after compaction",
    "[concurrent][graph_index][dynamic_index]"
) {
    const size_t num_threads = 2;
    using Distance = svs::distance::DistanceL2;

    auto base = data_segmented_f32();
    const size_t n = base.size();
    std::vector<size_t> indices(n);
    std::iota(indices.begin(), indices.end(), 0);

    svs::index::vamana::VamanaBuildParameters parameters{1.2, 64, 10, 20, 10, true};
    auto index =
        cc::MutableVamanaIndex(parameters, base.copy(), indices, Distance(), num_threads);

    size_t max_closer = 0;
    CATCH_SECTION("Default search parameters") {
        // Window and capacity 0: the search runs with a beam of 1, which only gets near
        // the mean.
        max_closer = n / 100;
    }
    CATCH_SECTION("Search window 30") {
        index.set_search_parameters(index.get_search_parameters().buffer_config({30}));
        max_closer = 10;
    }

    // Delete the anchor and every point whose first component is at least its own, so
    // the mean moves. Re-add every 4th of them under new IDs, so adds count too.
    const auto anchor = index.entry_point();
    const float threshold = base.get_datum(anchor)[0];
    std::vector<size_t> to_delete;
    for (size_t i = 0; i < n; ++i) {
        if (base.get_datum(i)[0] >= threshold) {
            to_delete.push_back(i);
        }
    }
    CATCH_REQUIRE(index.delete_entries(to_delete) == to_delete.size());

    const size_t num_readded = (to_delete.size() + 3) / 4;
    auto points =
        svs::data::SimpleData<float, svs::Dynamic>(num_readded, base.dimensions());
    std::vector<size_t> new_ids(num_readded);
    for (size_t r = 0; r < num_readded; ++r) {
        points.set_datum(r, base.get_datum(to_delete[4 * r]));
        new_ids[r] = n + r;
    }
    index.add_points(points, new_ids);

    bool reloaded = false;
    CATCH_SECTION("Reload with Deleted and Empty slots") {
        // Leave both types of hole for the loader. The deleted anchor forces
        // compact() to use the reconstructed sum when choosing its successor.
        const auto subset = std::span{to_delete}.first(to_delete.size() / 2);
        CATCH_REQUIRE(index.consolidate(subset) == subset.size());
        std::stringstream stream;
        index.save(stream);
        auto deserializer = svs::lib::detail::Deserializer::build(stream);
        CATCH_REQUIRE(deserializer.is_native());
        index = cc::auto_dynamic_assemble(
            stream,
            [&]() { return ConcurrentGraph::load(stream); },
            [&]() { return svs::lib::load_from_stream<ConcurrentData>(stream); },
            Distance(),
            num_threads
        );
        reloaded = true;
        index.set_search_parameters(index.get_search_parameters().buffer_config({30}));
        max_closer = 10;
    }
    index.compact();

    // Compaction leaves only Valid slots, so every row counts toward the mean.
    const auto& data = index.view_data();
    const size_t num_slots = data.size();
    CATCH_REQUIRE(num_slots == index.size());
    auto mean = std::vector<double>(data.dimensions(), 0.0);
    for (size_t i = 0; i < num_slots; ++i) {
        const auto row = data.get_datum(i);
        for (size_t j = 0; j < mean.size(); ++j) {
            mean[j] += row[j];
        }
    }
    for (auto& m : mean) {
        m /= static_cast<double>(num_slots);
    }
    auto distance_to_mean = [&](size_t i) {
        const auto row = data.get_datum(i);
        double sum = 0;
        for (size_t j = 0; j < mean.size(); ++j) {
            const double diff = row[j] - mean[j];
            sum += diff * diff;
        }
        return sum;
    };

    const size_t successor = index.entry_point();
    CATCH_REQUIRE(successor < num_slots);
    const double successor_distance = distance_to_mean(successor);
    size_t closer = 0;
    for (size_t i = 0; i < num_slots; ++i) {
        if (distance_to_mean(i) < successor_distance) {
            ++closer;
        }
    }
    CATCH_REQUIRE(closer < max_closer);

    if (reloaded) {
        index.compact();
        CATCH_REQUIRE(index.view_data().size() == num_slots);
        CATCH_REQUIRE(index.entry_point() == successor);
        index.debug_check_invariants(false);
    }
}

CATCH_TEMPLATE_TEST_CASE(
    "Concurrent MutableVamana Index Filtered Search",
    "[concurrent][graph_index][dynamic_index][filtered]",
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
        auto index = cc::MutableVamanaIndex(
            parameters, data_segmented_f32(), ids, Distance(), num_threads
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
        CATCH_REQUIRE(
            index.replace_external_id(old_id, new_id) == cc::ReplaceExternalIdResult::Ok
        );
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
        auto index = svs::ConcurrentDynamicVamana::build<float>(
            parameters, data_segmented_f32(), ids, Distance(), num_threads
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
    "Concurrent MutableVamana Index Range Search",
    "[concurrent][graph_index][dynamic_index][range]",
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
        auto index = cc::MutableVamanaIndex(
            parameters, data_segmented_f32(), ids, Distance(), num_threads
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
        CATCH_REQUIRE(
            index.replace_external_id(old_id, new_id) == cc::ReplaceExternalIdResult::Ok
        );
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
        auto index = svs::ConcurrentDynamicVamana::build<float>(
            parameters, data_segmented_f32(), ids, Distance(), num_threads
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

CATCH_TEST_CASE(
    "Concurrent MutableVamana Index Filter Reentrancy",
    "[concurrent][graph_index][dynamic_index][filtered]"
) {
    using Distance = svs::distance::DistanceL2;
    const size_t num_threads = 2;
    const size_t num_neighbors = 10;

    auto reference = svs_test::FilteredSearchReference<Distance>(64);
    const auto& queries = reference.queries();
    const auto& ids = reference.ids();
    const auto parameters = reference.build_parameters();
    auto search_parameters = svs::index::vamana::VamanaSearchParameters{};
    search_parameters.buffer_config_ = svs::index::vamana::SearchBufferConfig{100};

    auto index = cc::MutableVamanaIndex(
        parameters, data_segmented_f32(), ids, Distance(), num_threads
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

    const auto reentrant = [&](size_t id) { return index.get_datum(id).size() != 0; };
    CATCH_REQUIRE_THROWS_WITH(
        search(reentrant),
        Catch::Matchers::ContainsSubstring("filter must not call into the same index")
    );

    // Only the index being filtered is off limits, and only while its filter runs.
    auto other = cc::MutableVamanaIndex(
        parameters, data_segmented_f32(), ids, Distance(), num_threads
    );
    const auto calls_other = [&](size_t id) { return other.get_datum(id).size() != 0; };
    reference.check(search(calls_other), calls_other);
}
