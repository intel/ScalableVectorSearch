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
    const size_t num_centroids = 256;

    // alpha must be <= 1.0 for MIP/Cosine and > 1.0 for L2.
    float alpha = std::is_same_v<Distance, svs::DistanceL2> ? 1.2F : 0.95F;
    auto parameters =
        svs::index::vamana::VamanaBuildParameters(alpha, 32, 40, 200, 32, true);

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
    // Sanity bound only, well below the ~0.22-0.25 this configuration measures: the
    // shared test dataset is uncorrelated random data (see tests/data/test_dataset), so
    // 32x PQ compression loses much more than it would on real, correlated embeddings.
    // Random-chance recall@10 against 10000 candidates is ~0.01, so this still confirms
    // the quantizer is doing real work, unlike the near-lossless scalar quantization
    // tests this mirrors, where there is a tight expected value to compare against.
    CATCH_REQUIRE(recall > 0.15);
}

} // namespace

CATCH_TEST_CASE("PQ Vamana Build", "[integration][build][vamana][pq]") {
    test_build(svs::DistanceL2());
    test_build(svs::DistanceIP());
}
