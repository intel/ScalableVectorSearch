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
#include "svs/extensions/flat/pq.h"
#include "svs/orchestrators/exhaustive.h"
#include "svs/quantization/pq/pq.h"

// tests
#include "tests/utils/test_dataset.h"
#include "tests/utils/utils.h"

// catch2
#include "catch2/catch_test_macros.hpp"

namespace pq = svs::quantization::pq;

namespace {

// Exhaustive PQ scan: every candidate's table-lookup distance against every query, no
// graph involved. The shared test dataset is uncorrelated random data, which is the
// worst case for PQ, so this is a loose sanity bound, not a quality target: see the
// comment in pq_build.cpp.
template <typename Distance> void test_flat_pq(const Distance& distance) {
    size_t num_threads = 2;
    const size_t subspace_width = 8;
    const size_t num_centroids = 256;

    auto float_data = svs::data::SimpleData<float>::load(test_dataset::data_svs_file());
    auto encode_threadpool = svs::threads::DefaultThreadPool(num_threads);
    auto pq_data = pq::PQDataset<>::compress(
        float_data, subspace_width, num_centroids, encode_threadpool
    );

    auto index = svs::Flat::assemble<float>(std::move(pq_data), distance, num_threads);

    auto queries = svs::data::SimpleData<float>::load(test_dataset::query_file());
    auto groundtruth = test_dataset::load_groundtruth(svs::distance_type_v<Distance>);

    auto results = index.search(queries, 10);
    double recall = svs::k_recall_at_n(groundtruth, results, 10, 10);
    CATCH_REQUIRE(recall > 0.15);
}

} // namespace

CATCH_TEST_CASE("PQ Flat Exhaustive Search", "[integration][search][flat][pq]") {
    test_flat_pq(svs::DistanceL2());
    test_flat_pq(svs::DistanceIP());
}
