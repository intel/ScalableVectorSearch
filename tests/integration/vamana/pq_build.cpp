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
#include "svs/lib/timing.h"
#include "svs/orchestrators/vamana.h"
#include "svs/quantization/pq/pq.h"

// fmt
#include "fmt/core.h"

// catch2
#include "catch2/catch_test_macros.hpp"

// tests
#include "tests/utils/test_dataset.h"
#include "tests/utils/utils.h"

namespace pq = svs::quantization::pq;

namespace {

template <typename Distance> void test_build(const Distance& distance) {
    size_t num_threads = 2;
    const size_t subspace_width = 8;
    const size_t num_centroids = 64;

    auto parameters =
        svs::index::vamana::VamanaBuildParameters(1.2F, 32, 40, 200, 32, true);

    auto index = svs::Vamana::build<float>(
        parameters,
        svs::lib::Lazy([&]() {
            auto data = svs::data::SimpleData<float>::load(test_dataset::data_svs_file());
            auto threadpool = svs::threads::DefaultThreadPool(num_threads);
            return pq::PQDataset<>::compress(
                data, subspace_width, num_centroids, threadpool
            );
        }),
        distance,
        num_threads
    );
    CATCH_REQUIRE(index.get_num_threads() == num_threads);

    auto queries = svs::data::SimpleData<float>::load(test_dataset::query_file());
    auto groundtruth = test_dataset::load_groundtruth(svs::distance_type_v<Distance>);

    index.set_search_window_size(100);
    auto results = index.search(queries, 10);
    double recall = svs::k_recall_at_n(groundtruth, results, 10, 10);
    fmt::print("PQ Vamana build recall@10: {}\n", recall);
    // Sanity bound only: PQ at 32x-ish compression is lossy, unlike the near-lossless
    // scalar quantization tests this mirrors, so there is no tight expected value to
    // compare against.
    CATCH_REQUIRE(recall > 0.3);
}

} // namespace

CATCH_TEST_CASE("PQ Vamana Build", "[integration][build][vamana][pq]") {
    test_build(svs::DistanceL2());
    test_build(svs::DistanceIP());
}
