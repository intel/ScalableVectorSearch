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
#include "svs/core/recall.h"
#include "svs/extensions/vamana/pq.h"
#include "svs/lib/saveload.h"
#include "svs/orchestrators/vamana.h"

// tests
#include "tests/utils/test_dataset.h"
#include "tests/utils/utils.h"

// catch2
#include "catch2/catch_test_macros.hpp"

// stl
#include <filesystem>

namespace pq = svs::quantization::pq;

namespace {

// Assembles a static Vamana index from a graph built on raw float vectors (the
// pre-generated reference graph shared by the other Vamana integration tests) plus a
// freshly PQ-compressed copy of the same vectors. This is the main intended use: build
// once on uncompressed data, rerank/search cheaply on PQ codes afterward.
template <typename Distance> void test_assemble(const Distance& distance) {
    size_t num_threads = 2;
    const size_t subspace_width = 8;
    const size_t num_centroids = 256;

    auto float_data = svs::data::SimpleData<float>::load(test_dataset::data_svs_file());
    auto encode_threadpool = svs::threads::DefaultThreadPool(num_threads);
    auto pq_data = pq::PQDataset<>::compress(
        float_data, subspace_width, num_centroids, encode_threadpool
    );

    auto index = svs::Vamana::assemble<float>(
        test_dataset::vamana_config_file(),
        svs::GraphLoader(test_dataset::graph_file()),
        std::move(pq_data),
        distance,
        num_threads
    );
    CATCH_REQUIRE(index.get_num_threads() == num_threads);
    CATCH_REQUIRE(index.size() == test_dataset::VECTORS_IN_DATA_SET);
    CATCH_REQUIRE(index.dimensions() == test_dataset::NUM_DIMENSIONS);

    auto queries = svs::data::SimpleData<float>::load(test_dataset::query_file());
    auto groundtruth = test_dataset::load_groundtruth(svs::distance_type_v<Distance>);

    index.set_search_window_size(100);
    auto results = index.search(queries, 10);
    double recall = svs::k_recall_at_n(groundtruth, results, 10, 10);
    CATCH_REQUIRE(recall > 0.15);

    // Save and reload through the normal directory format.
    svs_test::prepare_temp_directory();
    auto dir = svs_test::temp_directory();
    auto config_dir = dir / "config";
    auto graph_dir = dir / "graph";
    auto data_dir = dir / "data";
    index.save(config_dir, graph_dir, data_dir);

    auto reloaded_data =
        svs::lib::load_from_disk<std::decay_t<decltype(pq_data)>>(data_dir);
    auto reloaded = svs::Vamana::assemble<float>(
        config_dir,
        svs::GraphLoader(graph_dir),
        std::move(reloaded_data),
        distance,
        num_threads
    );
    CATCH_REQUIRE(reloaded.size() == test_dataset::VECTORS_IN_DATA_SET);
    reloaded.set_search_window_size(100);
    auto reloaded_results = reloaded.search(queries, 10);
    double reloaded_recall = svs::k_recall_at_n(groundtruth, reloaded_results, 10, 10);
    CATCH_REQUIRE(reloaded_recall == recall);
}

} // namespace

CATCH_TEST_CASE("PQ Vamana Assemble and Search", "[integration][search][vamana][pq]") {
    test_assemble(svs::DistanceL2());
    test_assemble(svs::DistanceIP());
}
