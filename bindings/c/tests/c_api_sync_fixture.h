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

#pragma once

#include "c_api_test_utils.h"

#include <cstddef>
#include <vector>

namespace svs_test {

constexpr size_t DIMENSION = 32;
constexpr size_t NUM_VECTORS = 200;
constexpr size_t NUM_QUERIES = 4;
constexpr size_t K = 5;

// Base of the ID range used by writer threads; disjoint from the initial IDs.
constexpr size_t WRITER_ID_BASE = 100'000;

// Small blocks keep the tests fast; the default block size is 1 GiB.
constexpr size_t BLOCK_SIZE = 1 << 20;

struct SyncFixture {
    svs_error_h error = svs_error_create();
    svs_algorithm_h algorithm = nullptr;
    svs_index_builder_h builder = nullptr;
    std::vector<float> data;
    std::vector<float> queries;
    std::vector<size_t> ids;

    SyncFixture() {
        generate_test_data(data, NUM_VECTORS, DIMENSION);
        generate_test_data(queries, NUM_QUERIES, DIMENSION);
        ids.resize(NUM_VECTORS);
        for (size_t i = 0; i < NUM_VECTORS; ++i) {
            ids[i] = i;
        }
        algorithm = svs_algorithm_create_vamana(16, 32, 50, error);
        builder = svs_index_builder_create(
            SVS_DISTANCE_METRIC_EUCLIDEAN, DIMENSION, algorithm, error
        );
        svs_index_builder_set_threadpool(builder, SVS_THREADPOOL_KIND_NATIVE, 2, error);
    }

    ~SyncFixture() {
        svs_index_builder_free(builder);
        svs_algorithm_free(algorithm);
        svs_error_free(error);
    }

    SyncFixture(const SyncFixture&) = delete;
    SyncFixture& operator=(const SyncFixture&) = delete;

    svs_index_h build(svs_sync_kind_t sync_kind) {
        svs_dynamic_index_params_t params = SVS_INIT_DYNAMIC_INDEX_PARAMS();
        params.blocksize_bytes = BLOCK_SIZE;
        params.sync_kind = sync_kind;
        return svs_index_build_dynamic_ex(
            builder, data.data(), ids.data(), NUM_VECTORS, &params, error
        );
    }
};

} // namespace svs_test
