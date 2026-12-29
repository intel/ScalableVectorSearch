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

#include "svs/c/svs_c.h"
#include <stdio.h>
#include <stdlib.h>

#define NUM_VECTORS 10000
#define NUM_QUERIES 5
#define DIMENSION 128
#define K 10

static void generate_random_data(float* data, size_t count, size_t dim) {
    for (size_t i = 0; i < count * dim; i++) {
        data[i] = (float)rand() / RAND_MAX;
    }
}

int main(void) {
    int ret = 0;
    srand(42);
    svs_error_h error = svs_error_create();

    float* data = NULL;
    float* queries = NULL;
    svs_algorithm_h algorithm = NULL;
    svs_index_builder_h builder = NULL;
    svs_index_h index = NULL;
    svs_search_params_h search_params = NULL;
    svs_search_results_t results = SVS_INIT_SEARCH_RESULTS();

    data = (float*)malloc(NUM_VECTORS * DIMENSION * sizeof(float));
    queries = (float*)malloc(NUM_QUERIES * DIMENSION * sizeof(float));
    if (!data || !queries) {
        fprintf(stderr, "Failed to allocate memory\n");
        ret = 1;
        goto cleanup;
    }
    generate_random_data(data, NUM_VECTORS, DIMENSION);
    generate_random_data(queries, NUM_QUERIES, DIMENSION);

    // A Flat index compares each query with every stored vector, so there is nothing to
    // tune for accuracy. (0, 0) leaves the search batch sizes to the library.
    algorithm = svs_algorithm_create_flat(0, 0, error);
    if (!algorithm) {
        fprintf(stderr, "Failed to create algorithm: %s\n", svs_error_get_message(error));
        ret = 1;
        goto cleanup;
    }

    // The builder is the same as for any other algorithm; storage defaults to float32.
    builder = svs_index_builder_create(
        SVS_DISTANCE_METRIC_EUCLIDEAN, DIMENSION, algorithm, error
    );
    if (!builder) {
        fprintf(
            stderr, "Failed to create index builder: %s\n", svs_error_get_message(error)
        );
        ret = 1;
        goto cleanup;
    }

    printf("Building index with %d vectors of dimension %d...\n", NUM_VECTORS, DIMENSION);
    index = svs_index_build(builder, data, NUM_VECTORS, error);
    if (!index) {
        fprintf(stderr, "Failed to build index: %s\n", svs_error_get_message(error));
        ret = 1;
        goto cleanup;
    }

    // Search with the index defaults (search_params = NULL).
    printf("Searching %d queries for top-%d neighbors...\n", NUM_QUERIES, K);
    if (!svs_index_search_topk(
            index, queries, NUM_QUERIES, K, &results, NULL, NULL, error
        )) {
        fprintf(stderr, "Failed to search index: %s\n", svs_error_get_message(error));
        ret = 1;
        goto cleanup;
    }

    for (size_t q = 0; q < results.num_queries; q++) {
        const size_t* ids;
        const float* dists;
        size_t count;
        svs_search_results_row(&results, q, &ids, &dists, &count);
        printf("Query %zu results:\n", q);
        for (size_t i = 0; i < count; i++) {
            printf("  [%zu] id=%zu, distance=%.4f\n", i, ids[i], dists[i]);
        }
    }

    // Batch sizes change how the scan is split among threads, not what it returns:
    // here 1024 stored vectors at a time, one query per thread at a time.
    search_params = svs_search_params_create_flat(1024, 1, error);
    if (!search_params) {
        fprintf(
            stderr, "Failed to create search params: %s\n", svs_error_get_message(error)
        );
        ret = 1;
        goto cleanup;
    }
    if (!svs_index_search_topk(
            index, queries, NUM_QUERIES, K, &results, search_params, NULL, error
        )) {
        fprintf(stderr, "Failed to search index: %s\n", svs_error_get_message(error));
        ret = 1;
        goto cleanup;
    }
    printf(
        "Search with explicit batch sizes returned %zu results.\n", results.total_results
    );

    printf("Done!\n");

cleanup:
    svs_search_results_free(&results);
    svs_search_params_free(search_params);
    svs_index_free(index);
    svs_index_builder_free(builder);
    svs_algorithm_free(algorithm);
    free(data);
    free(queries);
    svs_error_free(error);

    return ret;
}
