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

#include "algorithm.hpp"
#include "allocator.hpp"
#include "error.hpp"
#include "index.hpp"
#include "index_builder.hpp"
#include "leanvec_training_data.hpp"
#include "logger.hpp"
#include "storage.hpp"
#include "stream.hpp"
#include "task.hpp"
#include "threadpool.hpp"
#include "types_support.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <cstddef>
#include <filesystem>
#include <memory>
#include <numeric>
#include <span>
#include <string>
#include <vector>

#include <svs/core/allocator.h>
#include <svs/core/data.h>
#include <svs/core/query_result.h>
#include <svs/lib/memory.h>
#include <svs/orchestrators/vamana.h>

// C API implementation
struct svs_index {
    std::shared_ptr<svs::c_runtime::Index> impl;
};

struct svs_index_builder {
    std::shared_ptr<svs::c_runtime::IndexBuilder> impl;
};

struct svs_algorithm {
    std::shared_ptr<svs::c_runtime::Algorithm> impl;
};

struct svs_search_params {
    std::shared_ptr<svs::c_runtime::Algorithm::SearchParams> impl;
};

struct svs_storage {
    std::shared_ptr<svs::c_runtime::Storage> impl;
};

struct svs_leanvec_training_data {
    std::shared_ptr<const svs::c_runtime::LeanVecTrainingData> impl;
};

struct svs_task {
    std::shared_ptr<svs::c_runtime::Task> impl;
};

extern "C" uint32_t svs_get_version() { return SVS_C_API_VERSION; }

extern "C" const char* svs_get_version_string() { return SVS_C_API_VERSION_STRING; }

extern "C" svs_logger_h svs_logger_create(
    svs_logging_kind_t kind, const char* path, svs_error_h out_err /*=NULL*/
) {
    using namespace svs::c_runtime;
    return wrap_exceptions(
        [&]() { return new svs_logger{make_sink(kind, path)}; }, out_err
    );
}

extern "C" svs_logger_h
svs_logger_create_custom(svs_logging_i user_logger, svs_error_h out_err /*=NULL*/) {
    using namespace svs::c_runtime;
    return wrap_exceptions(
        [&]() { return new svs_logger{make_custom_sink(user_logger)}; }, out_err
    );
}

extern "C" void svs_logger_free(svs_logger_h logger) { delete logger; }

extern "C" bool svs_logger_set_level(
    svs_logger_h logger, svs_log_level_t level, svs_error_h out_err /*=NULL*/
) {
    using namespace svs::c_runtime;
    return wrap_exceptions(
        [&]() {
            INVALID_ARGUMENT_IF(logger == nullptr, "Logger must not be null");
            svs::logging::set_level(logger->impl, to_logging_level(level));
            return true;
        },
        out_err
    );
}

extern "C" bool svs_logger_get_level(
    svs_logger_h logger, svs_log_level_t* out_level, svs_error_h out_err /*=NULL*/
) {
    using namespace svs::c_runtime;
    return wrap_exceptions(
        [&]() {
            INVALID_ARGUMENT_IF(logger == nullptr, "Logger must not be null");
            EXPECT_ARG_NOT_NULL(out_level);
            *out_level = static_cast<svs_log_level_t>(logger->impl->level());
            return true;
        },
        out_err
    );
}

extern "C" bool svs_logger_set_pattern(
    svs_logger_h logger, const char* pattern, svs_error_h out_err /*=NULL*/
) {
    using namespace svs::c_runtime;
    return wrap_exceptions(
        [&]() {
            INVALID_ARGUMENT_IF(logger == nullptr, "Logger must not be null");
            EXPECT_ARG_NOT_NULL(pattern);
            auto new_pattern = std::string(pattern);
            INVALID_ARGUMENT_IF(new_pattern.empty(), "Pattern should not be empty");
            logger->impl->set_pattern(new_pattern);
            logger->pattern = std::move(new_pattern);
            return true;
        },
        out_err
    );
}

extern "C" bool svs_logger_get_pattern(
    svs_logger_h logger, const char** out_pattern, svs_error_h out_err /*=NULL*/
) {
    using namespace svs::c_runtime;
    return wrap_exceptions(
        [&]() {
            INVALID_ARGUMENT_IF(logger == nullptr, "Logger must not be null");
            EXPECT_ARG_NOT_NULL(out_pattern);
            *out_pattern = logger->pattern.c_str();
            return true;
        },
        out_err
    );
}

extern "C" bool svs_set_default_logger(svs_logger_h logger, svs_error_h out_err /*=NULL*/) {
    using namespace svs::c_runtime;
    return wrap_exceptions(
        [&]() {
            if (logger == nullptr) {
                svs::logging::reset_to_default();
            } else {
                svs::logging::set(logger->impl);
            }
            return true;
        },
        out_err
    );
}

extern "C" svs_algorithm_h svs_algorithm_create_vamana(
    size_t graph_degree,
    size_t build_window_size,
    size_t search_window_size,
    svs_error_h out_err
) {
    using namespace svs::c_runtime;
    return wrap_exceptions(
        [&]() {
            EXPECT_ARG_GT_THAN(graph_degree, 0);
            EXPECT_ARG_GT_THAN(build_window_size, 0);
            EXPECT_ARG_GT_THAN(search_window_size, 0);
            auto algorithm = std::make_shared<AlgorithmVamana>(
                graph_degree, build_window_size, search_window_size
            );
            auto result = new svs_algorithm;
            result->impl = algorithm;
            return result;
        },
        out_err
    );
}

extern "C" bool svs_algorithm_get_type(
    svs_algorithm_h algorithm, svs_algorithm_type_t* out_type, svs_error_h out_err
) {
    using namespace svs::c_runtime;
    return wrap_exceptions(
        [&]() {
            EXPECT_ARG_NOT_NULL(algorithm);
            EXPECT_ARG_NOT_NULL(out_type);
            *out_type = algorithm->impl->type;
            return true;
        },
        out_err
    );
}

extern "C" void svs_algorithm_free(svs_algorithm_h algorithm) { delete algorithm; }

#define EXPECT_VAMANA(algorithm)                              \
    EXPECT_ARG_NOT_NULL(algorithm);                           \
    INVALID_ARGUMENT_IF(                                      \
        (algorithm->impl->type != SVS_ALGORITHM_TYPE_VAMANA), \
        "Algorithm type does not support this operation"      \
    )

extern "C" bool svs_algorithm_vamana_get_alpha(
    svs_algorithm_h algorithm, float* out_alpha, svs_error_h out_err
) {
    using namespace svs::c_runtime;
    return wrap_exceptions(
        [&]() {
            EXPECT_VAMANA(algorithm);
            EXPECT_ARG_NOT_NULL(out_alpha);
            auto vamana_algorithm =
                std::static_pointer_cast<AlgorithmVamana>(algorithm->impl);
            *out_alpha = vamana_algorithm->build_parameters().alpha;
            return true;
        },
        out_err
    );
}

extern "C" bool svs_algorithm_vamana_set_alpha(
    svs_algorithm_h algorithm, float alpha, svs_error_h out_err
) {
    using namespace svs::c_runtime;
    return wrap_exceptions(
        [&]() {
            EXPECT_VAMANA(algorithm);
            EXPECT_ARG_GT_THAN(alpha, 0.0f);
            auto vamana_algorithm =
                std::static_pointer_cast<AlgorithmVamana>(algorithm->impl);
            vamana_algorithm->build_parameters().alpha = alpha;
            return true;
        },
        out_err
    );
}

extern "C" bool svs_algorithm_vamana_get_graph_degree(
    svs_algorithm_h algorithm, size_t* out_graph_degree, svs_error_h out_err
) {
    using namespace svs::c_runtime;
    return wrap_exceptions(
        [&]() {
            EXPECT_VAMANA(algorithm);
            EXPECT_ARG_NOT_NULL(out_graph_degree);
            auto vamana_algorithm =
                std::static_pointer_cast<AlgorithmVamana>(algorithm->impl);
            *out_graph_degree = vamana_algorithm->build_parameters().graph_max_degree;
            return true;
        },
        out_err
    );
}

extern "C" bool svs_algorithm_vamana_set_graph_degree(
    svs_algorithm_h algorithm, size_t graph_degree, svs_error_h out_err
) {
    using namespace svs::c_runtime;
    return wrap_exceptions(
        [&]() {
            EXPECT_VAMANA(algorithm);
            EXPECT_ARG_GT_THAN(graph_degree, 0);
            auto vamana_algorithm =
                std::static_pointer_cast<AlgorithmVamana>(algorithm->impl);
            vamana_algorithm->build_parameters().graph_max_degree = graph_degree;
            return true;
        },
        out_err
    );
}

extern "C" bool svs_algorithm_vamana_get_build_window_size(
    svs_algorithm_h algorithm, size_t* out_build_window_size, svs_error_h out_err
) {
    using namespace svs::c_runtime;
    return wrap_exceptions(
        [&]() {
            EXPECT_VAMANA(algorithm);
            EXPECT_ARG_NOT_NULL(out_build_window_size);
            auto vamana_algorithm =
                std::static_pointer_cast<AlgorithmVamana>(algorithm->impl);
            *out_build_window_size = vamana_algorithm->build_parameters().window_size;
            return true;
        },
        out_err
    );
}

extern "C" bool svs_algorithm_vamana_set_build_window_size(
    svs_algorithm_h algorithm, size_t build_window_size, svs_error_h out_err
) {
    using namespace svs::c_runtime;
    return wrap_exceptions(
        [&]() {
            EXPECT_VAMANA(algorithm);
            EXPECT_ARG_GT_THAN(build_window_size, 0);
            auto vamana_algorithm =
                std::static_pointer_cast<AlgorithmVamana>(algorithm->impl);
            vamana_algorithm->build_parameters().window_size = build_window_size;
            return true;
        },
        out_err
    );
}

extern "C" bool svs_algorithm_vamana_get_use_search_history(
    svs_algorithm_h algorithm, bool* out_use_full_search_history, svs_error_h out_err
) {
    using namespace svs::c_runtime;
    return wrap_exceptions(
        [&]() {
            EXPECT_VAMANA(algorithm);
            EXPECT_ARG_NOT_NULL(out_use_full_search_history);
            auto vamana_algorithm =
                std::static_pointer_cast<AlgorithmVamana>(algorithm->impl);
            *out_use_full_search_history =
                vamana_algorithm->build_parameters().use_full_search_history;
            return true;
        },
        out_err
    );
}

extern "C" bool svs_algorithm_vamana_set_use_search_history(
    svs_algorithm_h algorithm, bool use_full_search_history, svs_error_h out_err
) {
    using namespace svs::c_runtime;
    return wrap_exceptions(
        [&]() {
            EXPECT_VAMANA(algorithm);
            auto vamana_algorithm =
                std::static_pointer_cast<AlgorithmVamana>(algorithm->impl);
            vamana_algorithm->build_parameters().use_full_search_history =
                use_full_search_history;
            return true;
        },
        out_err
    );
}

extern "C" svs_search_params_h
svs_search_params_create_vamana(size_t search_window_size, svs_error_h out_err) {
    using namespace svs::c_runtime;
    return wrap_exceptions(
        [&]() {
            EXPECT_ARG_GT_THAN(search_window_size, 0);
            auto params =
                std::make_shared<AlgorithmVamana::SearchParams>(search_window_size);
            auto result = new svs_search_params;
            result->impl = params;
            return result;
        },
        out_err
    );
}

extern "C" void svs_search_params_free(svs_search_params_h params) { delete params; }

#define EXPECT_VAMANA_SEARCH_PARAMS(params)                      \
    EXPECT_ARG_NOT_NULL(params);                                 \
    INVALID_ARGUMENT_IF(                                         \
        (params->impl->type != SVS_ALGORITHM_TYPE_VAMANA),       \
        "Search parameters type does not support this operation" \
    )

extern "C" bool svs_search_params_vamana_get_window_size(
    svs_search_params_h params, size_t* out_window_size, svs_error_h out_err
) {
    using namespace svs::c_runtime;
    return wrap_exceptions(
        [&]() {
            EXPECT_VAMANA_SEARCH_PARAMS(params);
            EXPECT_ARG_NOT_NULL(out_window_size);
            auto vamana_params =
                std::static_pointer_cast<AlgorithmVamana::SearchParams>(params->impl);
            *out_window_size = vamana_params->buffer_config.get_search_window_size();
            return true;
        },
        out_err
    );
}

extern "C" bool svs_search_params_vamana_get_buffer_capacity(
    svs_search_params_h params, size_t* out_buffer_capacity, svs_error_h out_err
) {
    using namespace svs::c_runtime;
    return wrap_exceptions(
        [&]() {
            EXPECT_VAMANA_SEARCH_PARAMS(params);
            EXPECT_ARG_NOT_NULL(out_buffer_capacity);
            auto vamana_params =
                std::static_pointer_cast<AlgorithmVamana::SearchParams>(params->impl);
            *out_buffer_capacity = vamana_params->buffer_config.get_total_capacity();
            return true;
        },
        out_err
    );
}

namespace {
svs::index::vamana::GreedySearchPrefetchParameters
get_search_params_prefetch(svs_search_params_h params) {
    using namespace svs::c_runtime;
    EXPECT_VAMANA_SEARCH_PARAMS(params);
    const auto& prefetch =
        std::static_pointer_cast<AlgorithmVamana::SearchParams>(params->impl)->prefetch;
    INVALID_ARGUMENT_IF(
        !prefetch.has_value(),
        "Search parameters carry no prefetch settings; get them from an index with "
        "svs_index_get_search_params or set them with svs_search_params_set_prefetch"
    );
    return *prefetch;
}
} // namespace

extern "C" bool svs_search_params_get_prefetch_lookahead(
    svs_search_params_h params, size_t* out_prefetch_lookahead, svs_error_h out_err
) {
    using namespace svs::c_runtime;
    return wrap_exceptions(
        [&]() {
            EXPECT_ARG_NOT_NULL(out_prefetch_lookahead);
            *out_prefetch_lookahead = get_search_params_prefetch(params).lookahead;
            return true;
        },
        out_err
    );
}

extern "C" bool svs_search_params_get_prefetch_step(
    svs_search_params_h params, size_t* out_prefetch_step, svs_error_h out_err
) {
    using namespace svs::c_runtime;
    return wrap_exceptions(
        [&]() {
            EXPECT_ARG_NOT_NULL(out_prefetch_step);
            *out_prefetch_step = get_search_params_prefetch(params).step;
            return true;
        },
        out_err
    );
}

extern "C" bool svs_search_params_set_prefetch(
    svs_search_params_h params,
    size_t prefetch_lookahead,
    size_t prefetch_step,
    svs_error_h out_err
) {
    using namespace svs::c_runtime;
    return wrap_exceptions(
        [&]() {
            // Only Vamana search uses a lookahead and step; accepting them for another
            // algorithm would silently ignore them.
            EXPECT_VAMANA_SEARCH_PARAMS(params);
            auto vamana_params =
                std::static_pointer_cast<AlgorithmVamana::SearchParams>(params->impl);
            vamana_params->prefetch = svs::index::vamana::GreedySearchPrefetchParameters{
                prefetch_lookahead, prefetch_step};
            return true;
        },
        out_err
    );
}

extern "C" bool svs_search_params_vamana_set_buffer_capacity(
    svs_search_params_h params, size_t buffer_capacity, svs_error_h out_err
) {
    using namespace svs::c_runtime;
    return wrap_exceptions(
        [&]() {
            EXPECT_VAMANA_SEARCH_PARAMS(params);
            auto vamana_params =
                std::static_pointer_cast<AlgorithmVamana::SearchParams>(params->impl);
            auto window_size = vamana_params->buffer_config.get_search_window_size();
            // Checked here because SearchBufferConfig reports a violated invariant as
            // ANNException, which would surface as a generic error instead of
            // SVS_ERROR_INVALID_ARGUMENT.
            INVALID_ARGUMENT_IF(
                buffer_capacity < window_size,
                fmt::format(
                    "buffer_capacity ({}) should be greater than or equal to the search "
                    "window size ({})",
                    buffer_capacity,
                    window_size
                )
            );
            vamana_params->buffer_config =
                svs::index::vamana::SearchBufferConfig{window_size, buffer_capacity};
            return true;
        },
        out_err
    );
}

extern "C" bool svs_search_params_set_cancel(
    svs_search_params_h params, svs_cancel_i cancel, svs_error_h out_err
) {
    using namespace svs::c_runtime;
    return wrap_exceptions(
        [&]() {
            EXPECT_ARG_NOT_NULL(params);
            if (cancel == nullptr) {
                params->impl->cancel_fn = nullptr;
                params->impl->cancel_self = nullptr;
                return true;
            }
            INVALID_ARGUMENT_IF(
                cancel->ops == nullptr, "Custom cancel interface is not initialized."
            );
            INVALID_ARGUMENT_IF(
                cancel->ops->version > svs_get_version(),
                "Custom cancel interface version is not supported."
            );
            INVALID_ARGUMENT_IF(
                cancel->ops->struct_size < sizeof(svs_cancel_ops_t),
                "Incompatible custom cancel interface struct size."
            );
            INVALID_ARGUMENT_IF(
                cancel->ops->is_cancelled == nullptr,
                "Custom cancel interface is missing the is_cancelled function."
            );
            params->impl->cancel_fn = cancel->ops->is_cancelled;
            params->impl->cancel_self = cancel->self;
            return true;
        },
        out_err
    );
}

extern "C" svs_storage_h
svs_storage_create_simple(svs_data_type_t data_type, svs_error_h out_err) {
    using namespace svs::c_runtime;
    return wrap_exceptions(
        [&]() {
            INVALID_ARGUMENT_IF(
                data_type != SVS_DATA_TYPE_FLOAT32 && data_type != SVS_DATA_TYPE_FLOAT16,
                "Simple storage only supports float32 and float16 data types"
            );
            auto storage = std::make_shared<StorageSimple>(data_type);
            auto result = new svs_storage;
            result->impl = storage;
            return result;
        },
        out_err
    );
}

namespace {
// Shared by both LeanVec storage constructors so their accepted types stay in sync.
void validate_leanvec_data_types(svs_data_type_t primary, svs_data_type_t secondary) {
    NOT_IMPLEMENTED_IF(
        (primary == SVS_DATA_TYPE_FLOAT32 || primary == SVS_DATA_TYPE_FLOAT16 ||
         secondary == SVS_DATA_TYPE_FLOAT32 || secondary == SVS_DATA_TYPE_FLOAT16),
        "Unsupported simple data types for LeanVec primary and secondary"
    );
    INVALID_ARGUMENT_IF(
        (primary != SVS_DATA_TYPE_INT4 && primary != SVS_DATA_TYPE_UINT4 &&
         primary != SVS_DATA_TYPE_INT8 && primary != SVS_DATA_TYPE_UINT8),
        "Unsupported data type for LeanVec primary storage"
    );
    INVALID_ARGUMENT_IF(
        (secondary != SVS_DATA_TYPE_INT4 && secondary != SVS_DATA_TYPE_UINT4 &&
         secondary != SVS_DATA_TYPE_INT8 && secondary != SVS_DATA_TYPE_UINT8),
        "Unsupported data type for LeanVec secondary storage"
    );
}
} // namespace

extern "C" svs_storage_h svs_storage_create_leanvec(
    size_t leanvec_dims,
    svs_data_type_t primary,
    svs_data_type_t secondary,
    svs_error_h out_err
) {
    using namespace svs::c_runtime;
    return wrap_exceptions(
        [&]() {
            EXPECT_ARG_GT_THAN(leanvec_dims, 0);
            validate_leanvec_data_types(primary, secondary);

            auto storage =
                std::make_shared<StorageLeanVec>(leanvec_dims, primary, secondary);
            auto result = new svs_storage;
            result->impl = storage;
            return result;
        },
        out_err
    );
}

extern "C" svs_storage_h svs_storage_create_leanvec_trained(
    svs_leanvec_training_data_h training_data,
    svs_data_type_t primary,
    svs_data_type_t secondary,
    svs_error_h out_err
) {
    using namespace svs::c_runtime;
    return wrap_exceptions(
        [&]() -> svs_storage_h {
            EXPECT_ARG_NOT_NULL(training_data);
            INVALID_ARGUMENT_IF(
                (training_data->impl == nullptr), "training_data holds no trained matrices"
            );
            validate_leanvec_data_types(primary, secondary);

            // The storage shares ownership of the trained matrices, so the caller
            // may free the training data handle as soon as this returns.
            auto storage =
                std::make_shared<StorageLeanVec>(training_data->impl, primary, secondary);
            auto result = new svs_storage;
            result->impl = storage;
            return result;
        },
        out_err
    );
}

extern "C" svs_storage_h svs_storage_create_lvq(
    svs_data_type_t primary, svs_data_type_t residual, svs_error_h out_err
) {
    using namespace svs::c_runtime;
    return wrap_exceptions(
        [&]() {
            INVALID_ARGUMENT_IF(
                (primary != SVS_DATA_TYPE_INT4 && primary != SVS_DATA_TYPE_UINT4 &&
                 primary != SVS_DATA_TYPE_INT8 && primary != SVS_DATA_TYPE_UINT8),
                "Unsupported data type for LeanVec primary storage"
            );
            INVALID_ARGUMENT_IF(
                (residual != SVS_DATA_TYPE_INT4 && residual != SVS_DATA_TYPE_UINT4 &&
                 residual != SVS_DATA_TYPE_INT8 && residual != SVS_DATA_TYPE_UINT8 &&
                 residual != SVS_DATA_TYPE_VOID),
                "Unsupported data type for LeanVec secondary storage"
            );
            auto storage = std::make_shared<StorageLVQ>(primary, residual);
            auto result = new svs_storage;
            result->impl = storage;
            return result;
        },
        out_err
    );
}

extern "C" svs_storage_h
svs_storage_create_sq(svs_data_type_t data_type, svs_error_h out_err) {
    using namespace svs::c_runtime;
    return wrap_exceptions(
        [&]() {
            INVALID_ARGUMENT_IF(
                data_type != SVS_DATA_TYPE_UINT8 && data_type != SVS_DATA_TYPE_INT8,
                "Scalar quantization only supports 8-bit data types"
            );
            auto storage = std::make_shared<StorageSQ>(data_type);
            auto result = new svs_storage;
            result->impl = storage;
            return result;
        },
        out_err
    );
}

extern "C" SVS_API bool svs_storage_get_kind(
    svs_storage_h storage, svs_storage_kind_t* out_kind, svs_error_h out_err
) {
    using namespace svs::c_runtime;
    return wrap_exceptions(
        [&]() {
            EXPECT_ARG_NOT_NULL(storage);
            EXPECT_ARG_NOT_NULL(out_kind);
            *out_kind = storage->impl->kind;
            return true;
        },
        out_err
    );
}

extern "C" void svs_storage_free(svs_storage_h storage) { delete storage; }

extern "C" svs_leanvec_training_data_h svs_leanvec_training_data_build(
    svs_index_builder_h builder,
    size_t leanvec_dims,
    size_t num_vectors,
    const float* x,
    size_t num_queries,
    const float* x_q,
    svs_error_h out_err
) {
    using namespace svs::c_runtime;
    return wrap_exceptions(
        [&]() -> svs_leanvec_training_data_h {
            EXPECT_ARG_NOT_NULL(builder);
            EXPECT_ARG_GT_THAN(num_vectors, 0);
            EXPECT_ARG_NOT_NULL(x);
            EXPECT_ARG_GT_THAN(leanvec_dims, 0);

            const auto dim = builder->impl->dimension;
            EXPECT_ARG_GE_THAN(dim, leanvec_dims);

            auto data = svs::data::ConstSimpleDataView<float>(x, num_vectors, dim);
            // A zero-sized view selects the in-distribution (PCA) path.
            auto queries = svs::data::ConstSimpleDataView<float>(
                x_q, (x_q == nullptr) ? 0 : num_queries, dim
            );

            auto pool = builder->impl->pool_builder.build();
            auto training_data = std::make_shared<const LeanVecTrainingData>(
                data, queries, leanvec_dims, pool
            );

            auto result = new svs_leanvec_training_data;
            result->impl = std::move(training_data);
            return result;
        },
        out_err
    );
}

extern "C" void svs_leanvec_training_data_free(svs_leanvec_training_data_h training_data) {
    delete training_data;
}

extern "C" svs_index_builder_h svs_index_builder_create(
    svs_distance_metric_t metric,
    size_t dimension,
    svs_algorithm_h algorithm,
    svs_error_h out_err
) {
    using namespace svs::c_runtime;
    return wrap_exceptions(
        [&]() {
            INVALID_ARGUMENT_IF(
                metric != SVS_DISTANCE_METRIC_EUCLIDEAN &&
                    metric != SVS_DISTANCE_METRIC_COSINE &&
                    metric != SVS_DISTANCE_METRIC_DOT_PRODUCT,
                "Unsupported distance metric"
            );
            EXPECT_ARG_GT_THAN(dimension, 0);
            EXPECT_ARG_NOT_NULL(algorithm);
            auto builder =
                std::make_shared<IndexBuilder>(metric, dimension, algorithm->impl);
            auto result = new svs_index_builder;
            result->impl = builder;
            return result;
        },
        out_err
    );
}

extern "C" void svs_index_builder_free(svs_index_builder_h builder) { delete builder; }

extern "C" bool svs_index_builder_set_storage(
    svs_index_builder_h builder, svs_storage_h storage, svs_error_h out_err
) {
    using namespace svs::c_runtime;
    return wrap_exceptions(
        [&]() {
            EXPECT_ARG_NOT_NULL(builder);
            EXPECT_ARG_NOT_NULL(storage);
            builder->impl->set_storage(storage->impl);
            return true;
        },
        out_err
    );
}

extern "C" bool svs_index_builder_set_logger(
    svs_index_builder_h builder, svs_logger_h logger, svs_error_h out_err /*=NULL*/
) {
    using namespace svs::c_runtime;
    return wrap_exceptions(
        [&]() {
            EXPECT_ARG_NOT_NULL(builder);
            // NULL clears the builder logger: indexes then use the global default logger.
            // Otherwise share the handle's spdlog logger, so the handle may be freed.
            builder->impl->set_logger(logger == nullptr ? nullptr : logger->impl);
            return true;
        },
        out_err,
        false
    );
}

extern "C" bool svs_index_builder_set_threadpool(
    svs_index_builder_h builder,
    svs_threadpool_kind_t kind,
    size_t num_threads,
    svs_error_h out_err
) {
    using namespace svs::c_runtime;
    return wrap_exceptions(
        [&]() {
            EXPECT_ARG_NOT_NULL(builder);
            if (kind != SVS_THREADPOOL_KIND_SINGLE_THREAD) {
                EXPECT_ARG_GT_THAN(num_threads, 0);
            }
            builder->impl->set_threadpool_builder({kind, num_threads});
            return true;
        },
        out_err
    );
}

extern "C" bool svs_index_builder_set_threadpool_custom(
    svs_index_builder_h builder, svs_threadpool_i pool, svs_error_h out_err /*=NULL*/
) {
    using namespace svs::c_runtime;
    return wrap_exceptions(
        [&]() {
            EXPECT_ARG_NOT_NULL(builder);
            EXPECT_ARG_NOT_NULL(pool);
            builder->impl->set_threadpool_builder({pool});
            return true;
        },
        out_err
    );
}

namespace {

void set_memory_breakdown(
    svs_memory_breakdown_t* out_breakdown,
    const svs::index::vamana::MemoryBreakdown& breakdown
) {
    using namespace svs::c_runtime;
    INVALID_ARGUMENT_IF(
        out_breakdown->version > svs_get_version(),
        "Incompatible svs_memory_breakdown_t version"
    );
    INVALID_ARGUMENT_IF(
        out_breakdown->struct_size > sizeof(svs_memory_breakdown_t),
        "Incompatible svs_memory_breakdown_t struct_size"
    );

    // The concurrent index's reverse edges are reported as part of the graph.
    const size_t graph_bytes = breakdown.graph_bytes + breakdown.reverse_edges_bytes;
    const size_t data_bytes = breakdown.data_bytes;
    const size_t metadata_bytes = breakdown.metadata_bytes;
    if (out_breakdown->struct_size >= offsetof(svs_memory_breakdown_t, graph_bytes) +
                                          sizeof(out_breakdown->graph_bytes)) {
        out_breakdown->graph_bytes = graph_bytes;
    }
    if (out_breakdown->struct_size >=
        offsetof(svs_memory_breakdown_t, data_bytes) + sizeof(out_breakdown->data_bytes)) {
        out_breakdown->data_bytes = data_bytes;
    }
    if (out_breakdown->struct_size >= offsetof(svs_memory_breakdown_t, metadata_bytes) +
                                          sizeof(out_breakdown->metadata_bytes)) {
        out_breakdown->metadata_bytes = metadata_bytes;
    }
}

struct DynamicIndexParams {
    svs::data::BlockingParameters block_params;
    svs_sync_kind_t sync_kind = SVS_SYNC_KIND_NONE;
};

DynamicIndexParams read_dynamic_index_params(const svs_dynamic_index_params_t* params) {
    using namespace svs::c_runtime;
    if (params == nullptr) {
        return {};
    }
    INVALID_ARGUMENT_IF(
        params->version > svs_get_version(),
        "Incompatible svs_dynamic_index_params_t version"
    );
    INVALID_ARGUMENT_IF(
        params->struct_size > sizeof(svs_dynamic_index_params_t),
        "Incompatible svs_dynamic_index_params_t struct_size"
    );

    // Fields not covered by struct_size keep their defaults.
    size_t blocksize_bytes = 0;
    size_t blocksize_elements = 0;
    uint32_t sync_kind = SVS_SYNC_KIND_NONE;
    if (params->struct_size >= offsetof(svs_dynamic_index_params_t, blocksize_bytes) +
                                   sizeof(params->blocksize_bytes)) {
        blocksize_bytes = params->blocksize_bytes;
    }
    if (params->struct_size >= offsetof(svs_dynamic_index_params_t, blocksize_elements) +
                                   sizeof(params->blocksize_elements)) {
        blocksize_elements = params->blocksize_elements;
    }
    if (params->struct_size >=
        offsetof(svs_dynamic_index_params_t, sync_kind) + sizeof(params->sync_kind)) {
        sync_kind = params->sync_kind;
    }

    INVALID_ARGUMENT_IF(
        blocksize_bytes != 0 && !std::has_single_bit(blocksize_bytes),
        "blocksize_bytes should be 0 or a power of two"
    );
    INVALID_ARGUMENT_IF(
        blocksize_elements != 0 && !std::has_single_bit(blocksize_elements),
        "blocksize_elements should be 0 or a power of two"
    );
    EXPECT_ARG_IN_RANGE(sync_kind, SVS_SYNC_KIND_NONE, SVS_SYNC_KIND_FINE_GRAIN);

    return {
        make_blocking_parameters(blocksize_bytes, blocksize_elements),
        static_cast<svs_sync_kind_t>(sync_kind)};
}

} // namespace

extern "C" bool svs_index_builder_estimate_memory(
    svs_index_builder_h builder,
    size_t num_vectors,
    svs_memory_breakdown_t* out_breakdown,
    svs_error_h out_err
) {
    using namespace svs::c_runtime;
    return wrap_exceptions(
        [&]() {
            EXPECT_ARG_NOT_NULL(builder);
            EXPECT_ARG_NOT_NULL(out_breakdown);
            EXPECT_ARG_GT_THAN(num_vectors, 0);
            auto builder_ptr = builder->impl;
            INVALID_ARGUMENT_IF(builder_ptr == nullptr, "Invalid index builder handle");
            auto breakdown = builder_ptr->estimate_memory_breakdown(num_vectors);
            set_memory_breakdown(out_breakdown, breakdown);
            return true;
        },
        out_err,
        false
    );
}

SVS_API bool svs_index_builder_get_default_blocksize_bytes(
    svs_index_builder_h builder, size_t* out_blocksize_bytes, svs_error_h out_err
) {
    using namespace svs::c_runtime;
    return wrap_exceptions(
        [&]() {
            EXPECT_ARG_NOT_NULL(builder);
            EXPECT_ARG_NOT_NULL(out_blocksize_bytes);
            // For now, default blocksize is hardcoded in svs::data::BlockingParameters, so
            // we can just return that value.
            *out_blocksize_bytes =
                svs::data::BlockingParameters::default_blocksize_bytes.value();
            return true;
        },
        out_err,
        false
    );
}

extern "C" bool svs_index_builder_estimate_memory_dynamic(
    svs_index_builder_h builder,
    size_t num_vectors,
    size_t blocksize_bytes,
    svs_memory_breakdown_t* out_breakdown,
    svs_error_h out_err
) {
    using namespace svs::c_runtime;
    return wrap_exceptions(
        [&]() {
            EXPECT_ARG_NOT_NULL(builder);
            EXPECT_ARG_NOT_NULL(out_breakdown);
            EXPECT_ARG_GT_THAN(num_vectors, 0);
            auto builder_ptr = builder->impl;
            INVALID_ARGUMENT_IF(builder_ptr == nullptr, "Invalid index builder handle");
            auto breakdown = builder_ptr->estimate_memory_breakdown_dynamic(
                num_vectors, make_blocking_parameters(blocksize_bytes)
            );
            set_memory_breakdown(out_breakdown, breakdown);
            return true;
        },
        out_err,
        false
    );
}

extern "C" bool svs_index_builder_estimate_memory_dynamic_ex(
    svs_index_builder_h builder,
    size_t num_vectors,
    const svs_dynamic_index_params_t* params,
    svs_memory_breakdown_t* out_breakdown,
    svs_error_h out_err
) {
    using namespace svs::c_runtime;
    return wrap_exceptions(
        [&]() {
            EXPECT_ARG_NOT_NULL(builder);
            EXPECT_ARG_NOT_NULL(out_breakdown);
            EXPECT_ARG_GT_THAN(num_vectors, 0);
            auto builder_ptr = builder->impl;
            INVALID_ARGUMENT_IF(builder_ptr == nullptr, "Invalid index builder handle");
            auto dynamic_params = read_dynamic_index_params(params);
            auto breakdown = builder_ptr->estimate_memory_breakdown_dynamic(
                num_vectors, dynamic_params.block_params, dynamic_params.sync_kind
            );
            set_memory_breakdown(out_breakdown, breakdown);
            return true;
        },
        out_err,
        false
    );
}

SVS_API bool svs_index_builder_estimate_search_memory(
    svs_index_builder_h builder,
    size_t num_queries,
    size_t num_neighbors,
    svs_search_params_h search_params,
    svs_id_filter_i id_filter,
    size_t* out_size,
    svs_error_h out_err
) {
    using namespace svs::c_runtime;
    return wrap_exceptions(
        [&]() {
            EXPECT_ARG_NOT_NULL(builder);
            EXPECT_ARG_NOT_NULL(out_size);
            EXPECT_ARG_GT_THAN(num_queries, 0);
            EXPECT_ARG_GT_THAN(num_neighbors, 0);
            const IDFilterAdapter filter(id_filter);
            auto size = builder->impl->estimate_search_memory(
                num_queries,
                num_neighbors,
                search_params ? search_params->impl : nullptr,
                id_filter == nullptr ? nullptr : &filter
            );
            *out_size = size;
            return true;
        },
        out_err,
        false
    );
}

SVS_API bool svs_index_builder_estimate_search_memory_dynamic(
    svs_index_builder_h builder,
    size_t num_queries,
    size_t num_neighbors,
    svs_search_params_h search_params,
    svs_id_filter_i id_filter,
    size_t blocksize_bytes,
    size_t* out_size,
    svs_error_h out_err
) {
    using namespace svs::c_runtime;
    return wrap_exceptions(
        [&]() {
            EXPECT_ARG_NOT_NULL(builder);
            EXPECT_ARG_NOT_NULL(out_size);
            EXPECT_ARG_GT_THAN(num_queries, 0);
            EXPECT_ARG_GT_THAN(num_neighbors, 0);
            const IDFilterAdapter filter(id_filter);
            auto size = builder->impl->estimate_search_memory_dynamic(
                num_queries,
                num_neighbors,
                search_params ? search_params->impl : nullptr,
                id_filter == nullptr ? nullptr : &filter,
                make_blocking_parameters(blocksize_bytes)
            );
            *out_size = size;
            return true;
        },
        out_err,
        false
    );
}

SVS_API bool svs_index_builder_estimate_search_memory_dynamic_ex(
    svs_index_builder_h builder,
    size_t num_queries,
    size_t num_neighbors,
    svs_search_params_h search_params,
    svs_id_filter_i id_filter,
    const svs_dynamic_index_params_t* params,
    size_t* out_size,
    svs_error_h out_err
) {
    using namespace svs::c_runtime;
    return wrap_exceptions(
        [&]() {
            EXPECT_ARG_NOT_NULL(builder);
            EXPECT_ARG_NOT_NULL(out_size);
            EXPECT_ARG_GT_THAN(num_queries, 0);
            EXPECT_ARG_GT_THAN(num_neighbors, 0);
            auto dynamic_params = read_dynamic_index_params(params);
            const IDFilterAdapter filter(id_filter);
            auto size = builder->impl->estimate_search_memory_dynamic(
                num_queries,
                num_neighbors,
                search_params ? search_params->impl : nullptr,
                id_filter == nullptr ? nullptr : &filter,
                dynamic_params.block_params
            );
            *out_size = size;
            return true;
        },
        out_err,
        false
    );
}

extern "C" bool svs_index_builder_set_allocator(
    svs_index_builder_h builder, svs_allocator_kind_t kind, svs_error_h out_err
) {
    using namespace svs::c_runtime;
    return wrap_exceptions(
        [&]() {
            EXPECT_ARG_NOT_NULL(builder);
            builder->impl->set_allocator_builder(AllocatorBuilder{kind});
            return true;
        },
        out_err,
        false
    );
}

extern "C" bool svs_index_builder_set_allocator_custom(
    svs_index_builder_h builder, svs_allocator_i allocator, svs_error_h out_err
) {
    using namespace svs::c_runtime;
    return wrap_exceptions(
        [&]() {
            EXPECT_ARG_NOT_NULL(builder);
            EXPECT_ARG_NOT_NULL(allocator);
            builder->impl->set_allocator_builder(AllocatorBuilder{allocator});
            return true;
        },
        out_err,
        false
    );
}

extern "C" svs_index_h svs_index_build(
    svs_index_builder_h builder, const float* data, size_t num_vectors, svs_error_h out_err
) {
    using namespace svs::c_runtime;
    return wrap_exceptions(
        [&]() {
            EXPECT_ARG_NOT_NULL(builder);
            EXPECT_ARG_GT_THAN(num_vectors, 0);
            EXPECT_ARG_NOT_NULL(data);
            NOT_IMPLEMENTED_IF(
                (builder->impl->algorithm->type != SVS_ALGORITHM_TYPE_VAMANA),
                "Only Vamana algorithm is currently supported for index building"
            );
            auto src_data = svs::data::ConstSimpleDataView<float>(
                data, num_vectors, builder->impl->dimension
            );

            auto index = builder->impl->build(src_data);
            if (index == nullptr) {
                SET_ERROR(out_err, SVS_ERROR_RUNTIME, "Index build failed");
                return svs_index_h{nullptr};
            }

            auto result = new svs_index;
            result->impl = index;
            return result;
        },
        out_err
    );
}

extern "C" svs_index_h svs_index_build_dynamic(
    svs_index_builder_h builder,
    const float* data,
    const size_t* ids,
    size_t num_vectors,
    size_t blocksize_bytes,
    svs_error_h out_err
) {
    using namespace svs::c_runtime;
    return wrap_exceptions(
        [&]() {
            EXPECT_ARG_NOT_NULL(builder);
            EXPECT_ARG_GT_THAN(num_vectors, 0);
            EXPECT_ARG_NOT_NULL(data);
            NOT_IMPLEMENTED_IF(
                (builder->impl->algorithm->type != SVS_ALGORITHM_TYPE_VAMANA),
                "Only Vamana algorithm is currently supported for dynamic index building"
            );
            auto src_data = svs::data::ConstSimpleDataView<float>(
                data, num_vectors, builder->impl->dimension
            );

            std::vector<size_t> generated_ids;
            if (ids == nullptr) {
                // If IDs are not provided, generate them as a sequence from 0 to
                // num_vectors-1
                generated_ids.resize(num_vectors);
                std::iota(generated_ids.begin(), generated_ids.end(), 0);
                ids = generated_ids.data();
            }

            auto index = builder->impl->build_dynamic(
                src_data,
                std::span(ids, num_vectors),
                make_blocking_parameters(blocksize_bytes)
            );
            if (index == nullptr) {
                SET_ERROR(out_err, SVS_ERROR_RUNTIME, "Dynamic index build failed");
                return svs_index_h{nullptr};
            }

            auto result = new svs_index;
            result->impl = index;
            return result;
        },
        out_err
    );
}

extern "C" svs_index_h svs_index_build_dynamic_ex(
    svs_index_builder_h builder,
    const float* data,
    const size_t* ids,
    size_t num_vectors,
    const svs_dynamic_index_params_t* params,
    svs_error_h out_err
) {
    using namespace svs::c_runtime;
    return wrap_exceptions(
        [&]() {
            EXPECT_ARG_NOT_NULL(builder);
            EXPECT_ARG_GT_THAN(num_vectors, 0);
            EXPECT_ARG_NOT_NULL(data);
            NOT_IMPLEMENTED_IF(
                (builder->impl->algorithm->type != SVS_ALGORITHM_TYPE_VAMANA),
                "Only Vamana algorithm is currently supported for dynamic index building"
            );
            auto dynamic_params = read_dynamic_index_params(params);
            auto src_data = svs::data::ConstSimpleDataView<float>(
                data, num_vectors, builder->impl->dimension
            );

            std::vector<size_t> generated_ids;
            if (ids == nullptr) {
                generated_ids.resize(num_vectors);
                std::iota(generated_ids.begin(), generated_ids.end(), 0);
                ids = generated_ids.data();
            }

            auto index = builder->impl->build_dynamic(
                src_data,
                std::span(ids, num_vectors),
                dynamic_params.block_params,
                dynamic_params.sync_kind
            );
            if (index == nullptr) {
                SET_ERROR(out_err, SVS_ERROR_RUNTIME, "Dynamic index build failed");
                return svs_index_h{nullptr};
            }

            auto result = new svs_index;
            result->impl = index;
            return result;
        },
        out_err
    );
}

extern "C" svs_index_h svs_index_load_dynamic(
    svs_index_builder_h builder,
    const char* directory,
    size_t blocksize_bytes,
    svs_error_h out_err
) {
    using namespace svs::c_runtime;
    return wrap_exceptions(
        [&]() {
            EXPECT_ARG_NOT_NULL(builder);
            EXPECT_ARG_NOT_NULL(directory);
            NOT_IMPLEMENTED_IF(
                (builder->impl->algorithm->type != SVS_ALGORITHM_TYPE_VAMANA),
                "Only Vamana algorithm is currently supported for dynamic index loading"
            );
            auto index = builder->impl->load_dynamic(
                std::filesystem::path{directory}, make_blocking_parameters(blocksize_bytes)
            );
            if (index == nullptr) {
                SET_ERROR(out_err, SVS_ERROR_RUNTIME, "Dynamic index load failed");
                return svs_index_h{nullptr};
            }
            auto result = new svs_index;
            result->impl = index;
            return result;
        },
        out_err
    );
}

extern "C" svs_index_h svs_index_load_dynamic_ex(
    svs_index_builder_h builder,
    const char* directory,
    const svs_dynamic_index_params_t* params,
    svs_error_h out_err
) {
    using namespace svs::c_runtime;
    return wrap_exceptions(
        [&]() {
            EXPECT_ARG_NOT_NULL(builder);
            EXPECT_ARG_NOT_NULL(directory);
            NOT_IMPLEMENTED_IF(
                (builder->impl->algorithm->type != SVS_ALGORITHM_TYPE_VAMANA),
                "Only Vamana algorithm is currently supported for dynamic index loading"
            );
            auto dynamic_params = read_dynamic_index_params(params);
            auto index = builder->impl->load_dynamic(
                std::filesystem::path{directory},
                dynamic_params.block_params,
                dynamic_params.sync_kind
            );
            if (index == nullptr) {
                SET_ERROR(out_err, SVS_ERROR_RUNTIME, "Dynamic index load failed");
                return svs_index_h{nullptr};
            }
            auto result = new svs_index;
            result->impl = index;
            return result;
        },
        out_err
    );
}

extern "C" svs_index_h
svs_index_load(svs_index_builder_h builder, const char* directory, svs_error_h out_err) {
    using namespace svs::c_runtime;
    return wrap_exceptions(
        [&]() {
            EXPECT_ARG_NOT_NULL(builder);
            EXPECT_ARG_NOT_NULL(directory);
            NOT_IMPLEMENTED_IF(
                (builder->impl->algorithm->type != SVS_ALGORITHM_TYPE_VAMANA),
                "Only Vamana algorithm is currently supported for index loading"
            );
            auto index = builder->impl->load(std::filesystem::path{directory});
            if (index == nullptr) {
                SET_ERROR(out_err, SVS_ERROR_RUNTIME, "Index load failed");
                return svs_index_h{nullptr};
            }
            auto result = new svs_index;
            result->impl = index;
            return result;
        },
        out_err
    );
}

extern "C" svs_index_h svs_index_load_stream(
    svs_index_builder_h builder, svs_stream_i stream, svs_error_h out_err
) {
    using namespace svs::c_runtime;
    return wrap_exceptions(
        [&]() {
            EXPECT_ARG_NOT_NULL(builder);
            EXPECT_ARG_NOT_NULL(stream);
            NOT_IMPLEMENTED_IF(
                (builder->impl->algorithm->type != SVS_ALGORITHM_TYPE_VAMANA),
                "Only Vamana algorithm is currently supported for index loading"
            );
            StreamBuf::validate(stream, /*need_write=*/false);
            auto index = builder->impl->load_stream(
                std::make_unique<InputStream>(*stream->ops, stream->self)
            );
            if (index == nullptr) {
                SET_ERROR(out_err, SVS_ERROR_RUNTIME, "Index load failed");
                return svs_index_h{nullptr};
            }
            auto result = new svs_index;
            result->impl = index;
            return result;
        },
        out_err
    );
}

extern "C" svs_index_h svs_index_load_stream_dynamic(
    svs_index_builder_h builder,
    svs_stream_i stream,
    size_t blocksize_bytes,
    svs_error_h out_err
) {
    using namespace svs::c_runtime;
    return wrap_exceptions(
        [&]() {
            EXPECT_ARG_NOT_NULL(builder);
            EXPECT_ARG_NOT_NULL(stream);
            NOT_IMPLEMENTED_IF(
                (builder->impl->algorithm->type != SVS_ALGORITHM_TYPE_VAMANA),
                "Only Vamana algorithm is currently supported for dynamic index loading"
            );
            StreamBuf::validate(stream, /*need_write=*/false);
            auto index = builder->impl->load_stream_dynamic(
                std::make_unique<InputStream>(*stream->ops, stream->self),
                make_blocking_parameters(blocksize_bytes)
            );
            if (index == nullptr) {
                SET_ERROR(out_err, SVS_ERROR_RUNTIME, "Dynamic index load failed");
                return svs_index_h{nullptr};
            }
            auto result = new svs_index;
            result->impl = index;
            return result;
        },
        out_err
    );
}

extern "C" svs_index_h svs_index_load_stream_dynamic_ex(
    svs_index_builder_h builder,
    svs_stream_i stream,
    const svs_dynamic_index_params_t* params,
    svs_error_h out_err
) {
    using namespace svs::c_runtime;
    return wrap_exceptions(
        [&]() {
            EXPECT_ARG_NOT_NULL(builder);
            EXPECT_ARG_NOT_NULL(stream);
            NOT_IMPLEMENTED_IF(
                (builder->impl->algorithm->type != SVS_ALGORITHM_TYPE_VAMANA),
                "Only Vamana algorithm is currently supported for dynamic index loading"
            );
            StreamBuf::validate(stream, /*need_write=*/false);
            auto dynamic_params = read_dynamic_index_params(params);
            auto index = builder->impl->load_stream_dynamic(
                std::make_unique<InputStream>(*stream->ops, stream->self),
                dynamic_params.block_params,
                dynamic_params.sync_kind
            );
            if (index == nullptr) {
                SET_ERROR(out_err, SVS_ERROR_RUNTIME, "Dynamic index load failed");
                return svs_index_h{nullptr};
            }
            auto result = new svs_index;
            result->impl = index;
            return result;
        },
        out_err
    );
}

extern "C" svs_index_h
svs_index_convert(svs_index_builder_h builder, svs_index_h src_index, svs_error_h out_err) {
    using namespace svs::c_runtime;
    return wrap_exceptions(
        [&]() {
            EXPECT_ARG_NOT_NULL(builder);
            EXPECT_ARG_NOT_NULL(src_index);
            NOT_IMPLEMENTED_IF(
                (builder->impl->algorithm->type != SVS_ALGORITHM_TYPE_VAMANA),
                "Only Vamana algorithm is currently supported for index conversion"
            );
            auto index = builder->impl->copy(src_index->impl);
            if (index == nullptr) {
                SET_ERROR(out_err, SVS_ERROR_RUNTIME, "Index conversion failed");
                return svs_index_h{nullptr};
            }
            auto result = new svs_index;
            result->impl = index;
            return result;
        },
        out_err
    );
}

extern "C" svs_index_h svs_index_convert_dynamic(
    svs_index_builder_h builder,
    svs_index_h src_index,
    size_t blocksize_bytes /*=0*/,
    svs_error_h out_err /*=NULL*/
) {
    using namespace svs::c_runtime;
    return wrap_exceptions(
        [&]() {
            EXPECT_ARG_NOT_NULL(builder);
            EXPECT_ARG_NOT_NULL(src_index);
            NOT_IMPLEMENTED_IF(
                (builder->impl->algorithm->type != SVS_ALGORITHM_TYPE_VAMANA),
                "Only Vamana algorithm is currently supported for dynamic index conversion"
            );
            INVALID_ARGUMENT_IF(
                std::dynamic_pointer_cast<DynamicIndex>(src_index->impl) == nullptr,
                "Source index is not a dynamic index"
            );
            auto index = builder->impl->copy_dynamic(
                src_index->impl, make_blocking_parameters(blocksize_bytes)
            );
            if (index == nullptr) {
                SET_ERROR(out_err, SVS_ERROR_RUNTIME, "Dynamic index conversion failed");
                return svs_index_h{nullptr};
            }
            auto result = new svs_index;
            result->impl = index;
            return result;
        },
        out_err
    );
}

extern "C" svs_index_h svs_index_convert_dynamic_ex(
    svs_index_builder_h builder,
    svs_index_h src_index,
    const svs_dynamic_index_params_t* params,
    svs_error_h out_err /*=NULL*/
) {
    using namespace svs::c_runtime;
    return wrap_exceptions(
        [&]() {
            EXPECT_ARG_NOT_NULL(builder);
            EXPECT_ARG_NOT_NULL(src_index);
            NOT_IMPLEMENTED_IF(
                (builder->impl->algorithm->type != SVS_ALGORITHM_TYPE_VAMANA),
                "Only Vamana algorithm is currently supported for dynamic index conversion"
            );
            INVALID_ARGUMENT_IF(
                std::dynamic_pointer_cast<DynamicIndex>(src_index->impl) == nullptr,
                "Source index is not a dynamic index"
            );
            auto dynamic_params = read_dynamic_index_params(params);
            auto index = builder->impl->copy_dynamic(
                src_index->impl, dynamic_params.block_params, dynamic_params.sync_kind
            );
            if (index == nullptr) {
                SET_ERROR(out_err, SVS_ERROR_RUNTIME, "Dynamic index conversion failed");
                return svs_index_h{nullptr};
            }
            auto result = new svs_index;
            result->impl = index;
            return result;
        },
        out_err
    );
}

extern "C" void svs_index_free(svs_index_h index) { delete index; }

extern "C" bool svs_index_get_size(
    svs_index_h index, size_t* out_size, svs_error_h out_err /*=NULL*/
) {
    using namespace svs::c_runtime;
    return wrap_exceptions(
        [&]() {
            EXPECT_ARG_NOT_NULL(index);
            EXPECT_ARG_NOT_NULL(out_size);
            *out_size = index->impl->size();
            return true;
        },
        out_err
    );
}

namespace {

// Ensures out_results has at least `min_capacity` results and
// `min_offsets_capacity` offset entries; grows library-owned buffers as needed.
// For caller-owned buffers, insufficient capacity is a hard error.
inline void ensure_search_results_capacity(
    svs_search_results_t* r, size_t min_offsets_capacity, size_t min_results_capacity
) {
    if (r->owns_buffers) {
        if (r->offsets_capacity < min_offsets_capacity) {
            delete[] r->offsets;
            r->offsets = nullptr;
            r->offsets_capacity = 0;
            r->offsets = new size_t[min_offsets_capacity];
            r->offsets_capacity = min_offsets_capacity;
        }
        if (r->results_capacity < min_results_capacity) {
            delete[] r->indices;
            delete[] r->distances;
            r->indices = nullptr;
            r->distances = nullptr;
            r->results_capacity = 0;
            // Use temporary unique_ptr to ensure exception safety during allocation.
            auto indices = std::make_unique_for_overwrite<size_t[]>(min_results_capacity);
            auto distances = std::make_unique_for_overwrite<float[]>(min_results_capacity);
            r->indices = indices.release();
            r->distances = distances.release();
            r->results_capacity = min_results_capacity;
        }
    } else if (r->offsets == nullptr && r->indices == nullptr && r->distances == nullptr) {
        // Descriptor was zero-initialized: take ownership and allocate.
        // Use temporary unique_ptr to ensure exception safety during allocation.
        auto offsets = std::make_unique_for_overwrite<size_t[]>(min_offsets_capacity);
        auto indices = std::make_unique_for_overwrite<size_t[]>(min_results_capacity);
        auto distances = std::make_unique_for_overwrite<float[]>(min_results_capacity);
        r->offsets = offsets.release();
        r->offsets_capacity = min_offsets_capacity;
        r->indices = indices.release();
        r->distances = distances.release();
        r->results_capacity = min_results_capacity;
        r->owns_buffers = true;
    } else {
        INVALID_ARGUMENT_IF(
            r->offsets_capacity < min_offsets_capacity ||
                r->results_capacity < min_results_capacity,
            "Caller-provided svs_search_results buffers are too small"
        );
    }
}

} // namespace

extern "C" bool svs_index_search_topk(
    svs_index_h index,
    const float* queries,
    size_t num_queries,
    size_t k,
    svs_search_results_t* out_results,
    svs_search_params_h search_params,
    svs_id_filter_i id_filter,
    svs_error_h out_err
) {
    using namespace svs::c_runtime;
    return wrap_exceptions(
        [&]() {
            EXPECT_ARG_NOT_NULL(index);
            EXPECT_ARG_NOT_NULL(queries);
            EXPECT_ARG_GT_THAN(num_queries, 0);
            EXPECT_ARG_GT_THAN(k, 0);
            EXPECT_ARG_NOT_NULL(out_results);
            auto& index_ptr = index->impl;
            INVALID_ARGUMENT_IF(index_ptr == nullptr, "Invalid index handle");
            INVALID_ARGUMENT_IF(
                out_results->version > svs_get_version(),
                "Incompatible svs_search_results_t version"
            );
            INVALID_ARGUMENT_IF(
                out_results->struct_size > sizeof(svs_search_results_t),
                "Incompatible svs_search_results_t struct_size"
            );
            // Early fail if no enough capacity in caller-owned buffers.
            ensure_search_results_capacity(out_results, num_queries + 1, num_queries * k);

            auto queries_view = svs::data::ConstSimpleDataView<float>(
                queries, num_queries, index_ptr->dimensions()
            );

            IDFilterAdapter id_filter_adapter(id_filter);

            // Latch the first `true` so every thread stops and we can report it below.
            std::atomic<bool> fired{false};
            svs::lib::DefaultPredicate cancel = svs::lib::Returns(svs::lib::Const<false>());
            if (search_params != nullptr && search_params->impl->cancel_fn != nullptr) {
                cancel = [&,
                          fn = search_params->impl->cancel_fn,
                          self = search_params->impl->cancel_self]() {
                    if (fired.load(std::memory_order_relaxed)) {
                        return true;
                    }
                    if (fn(self)) {
                        fired.store(true, std::memory_order_relaxed);
                        return true;
                    }
                    return false;
                };
            }

            // Set when a filtered search stops because the hit rate fell below filter_rate.
            std::atomic<bool> hit_rate_stopped{false};
            auto [search_results, found_neighbors_per_query] = index_ptr->search(
                queries_view,
                k,
                search_params == nullptr ? nullptr : search_params->impl,
                id_filter == nullptr ? nullptr : &id_filter_adapter,
                cancel,
                &hit_rate_stopped
            );

            out_results->num_queries = num_queries;
            out_results->total_results = std::accumulate(
                found_neighbors_per_query.begin(),
                found_neighbors_per_query.end(),
                size_t{0}
            );

            size_t result_index = 0;
            for (size_t i = 0; i < num_queries; ++i) {
                out_results->offsets[i] = result_index;
                for (size_t j = 0; j < found_neighbors_per_query[i]; ++j) {
                    out_results->indices[result_index] = search_results.index(i, j);
                    out_results->distances[result_index] = search_results.distance(i, j);
                    ++result_index;
                }
            }
            out_results->offsets[num_queries] = result_index; // sentinel

            if (fired.load(std::memory_order_relaxed)) {
                SET_ERROR(out_err, SVS_ERROR_CANCELLED, "Search cancelled by callback");
                return false;
            }
            if (hit_rate_stopped.load(std::memory_order_relaxed)) {
                SET_ERROR(
                    out_err,
                    SVS_ERROR_CANCELLED,
                    "Search stopped: filter hit rate below filter_rate"
                );
                return false;
            }
            return true;
        },
        out_err
    );
}

extern "C" void svs_search_results_free(svs_search_results_t* results) {
    if (results == nullptr) {
        return;
    }
    results->num_queries = 0;
    results->total_results = 0;
    if (!results->owns_buffers) {
        return; // caller-owned: leave pointers/capacities intact.
    }
    delete[] results->offsets;
    delete[] results->indices;
    delete[] results->distances;
    results->offsets = nullptr;
    results->indices = nullptr;
    results->distances = nullptr;
    results->offsets_capacity = 0;
    results->results_capacity = 0;
    results->owns_buffers = false;
}

extern "C" bool
svs_index_save(svs_index_h index, const char* directory, svs_error_h out_err) {
    using namespace svs::c_runtime;
    return wrap_exceptions(
        [&]() {
            EXPECT_ARG_NOT_NULL(index);
            EXPECT_ARG_NOT_NULL(directory);
            index->impl->save(std::filesystem::path{directory});
            return true;
        },
        out_err
    );
}

extern "C" bool
svs_index_save_stream(svs_index_h index, svs_stream_i stream, svs_error_h out_err) {
    using namespace svs::c_runtime;
    return wrap_exceptions(
        [&]() {
            EXPECT_ARG_NOT_NULL(index);
            EXPECT_ARG_NOT_NULL(stream);
            StreamBuf::validate(stream, /*need_write=*/true);
            OutputStream os(*stream->ops, stream->self);
            index->impl->save(os);
            // The core never flushes and ~StreamBuf drops unflushed bytes, so without this
            // the final partial buffer would be lost while the save reports success.
            os.flush();
            return true;
        },
        out_err
    );
}

extern "C" bool svs_index_dynamic_add_points(
    svs_index_h index,
    const float* new_points,
    const size_t* ids,
    size_t num_vectors,
    size_t* out_added_count,
    svs_error_h out_err
) {
    using namespace svs::c_runtime;
    return wrap_exceptions(
        [&]() {
            EXPECT_ARG_NOT_NULL(index);
            EXPECT_ARG_NOT_NULL(new_points);
            EXPECT_ARG_NOT_NULL(ids);
            EXPECT_ARG_GT_THAN(num_vectors, 0);
            auto dynamic_index_ptr = std::dynamic_pointer_cast<DynamicIndex>(index->impl);
            INVALID_ARGUMENT_IF(
                dynamic_index_ptr == nullptr, "Index does not support dynamic updates"
            );
            auto src_data = svs::data::ConstSimpleDataView<float>(
                new_points, num_vectors, dynamic_index_ptr->dimensions()
            );
            auto added_count =
                dynamic_index_ptr->add_points(src_data, std::span(ids, num_vectors));
            if (out_added_count) {
                *out_added_count = added_count;
            }
            return true;
        },
        out_err
    );
}

extern "C" bool svs_index_dynamic_delete_points(
    svs_index_h index,
    const size_t* ids,
    size_t num_ids,
    size_t* out_deleted_count,
    svs_error_h out_err
) {
    using namespace svs::c_runtime;
    return wrap_exceptions(
        [&]() {
            EXPECT_ARG_NOT_NULL(index);
            EXPECT_ARG_NOT_NULL(ids);
            EXPECT_ARG_GT_THAN(num_ids, 0);
            auto dynamic_index_ptr = std::dynamic_pointer_cast<DynamicIndex>(index->impl);
            INVALID_ARGUMENT_IF(
                dynamic_index_ptr == nullptr, "Index does not support dynamic updates"
            );
            auto deleted_count = dynamic_index_ptr->delete_points(std::span(ids, num_ids));
            if (out_deleted_count) {
                *out_deleted_count = deleted_count;
            }
            return true;
        },
        out_err
    );
}

extern "C" svs_task_h svs_task_create_points_deletion(
    svs_index_h index,
    const size_t* ids,
    size_t num_ids,
    size_t* out_deleted_count,
    svs_error_h out_err
) {
    using namespace svs::c_runtime;
    return wrap_exceptions(
        [&]() {
            EXPECT_ARG_NOT_NULL(index);
            EXPECT_ARG_NOT_NULL(ids);
            EXPECT_ARG_GT_THAN(num_ids, 0);
            auto dynamic_index_ptr = std::dynamic_pointer_cast<DynamicIndex>(index->impl);
            INVALID_ARGUMENT_IF(
                dynamic_index_ptr == nullptr, "Index does not support dynamic updates"
            );
            auto task = std::make_unique<ConsolidateTask>(dynamic_index_ptr);
            auto& response = task->get_response();
            auto output = std::make_unique<svs_task>(svs_task{std::move(task)});

            auto deleted_count =
                dynamic_index_ptr->delete_points(std::span(ids, num_ids), response);
            if (out_deleted_count) {
                *out_deleted_count = deleted_count;
            }

            return output.release();
        },
        out_err
    );
}

extern "C" bool svs_task_complete(svs_task_h task, svs_error_h out_err) {
    using namespace svs::c_runtime;
    return wrap_exceptions(
        [&]() {
            EXPECT_ARG_NOT_NULL(task);
            while (!task->impl->is_empty()) {
                task->impl = task->impl->execute();
            }
            delete task;
            return true;
        },
        out_err
    );
}

extern "C" void svs_task_drop(svs_task_h task) { delete task; }

extern "C" bool svs_index_dynamic_has_id(
    svs_index_h index, size_t id, bool* out_has_id, svs_error_h out_err
) {
    using namespace svs::c_runtime;
    return wrap_exceptions(
        [&]() {
            EXPECT_ARG_NOT_NULL(index);
            EXPECT_ARG_NOT_NULL(out_has_id);
            auto dynamic_index_ptr = std::dynamic_pointer_cast<DynamicIndex>(index->impl);
            INVALID_ARGUMENT_IF(
                dynamic_index_ptr == nullptr, "Index does not support dynamic updates"
            );
            *out_has_id = dynamic_index_ptr->has_id(id);
            return true;
        },
        out_err,
        false
    );
}

extern "C" bool svs_index_dynamic_get_sync_kind(
    svs_index_h index, svs_sync_kind_t* out_sync_kind, svs_error_h out_err
) {
    using namespace svs::c_runtime;
    return wrap_exceptions(
        [&]() {
            EXPECT_ARG_NOT_NULL(index);
            EXPECT_ARG_NOT_NULL(out_sync_kind);
            auto dynamic_index_ptr = std::dynamic_pointer_cast<DynamicIndex>(index->impl);
            INVALID_ARGUMENT_IF(
                dynamic_index_ptr == nullptr, "Index does not support dynamic updates"
            );
            *out_sync_kind = dynamic_index_ptr->sync_kind;
            return true;
        },
        out_err,
        false
    );
}

extern "C" bool svs_index_get_distance(
    svs_index_h index,
    size_t id,
    const float* query,
    float* out_distance,
    svs_error_h out_err
) {
    using namespace svs::c_runtime;
    return wrap_exceptions(
        [&]() {
            EXPECT_ARG_NOT_NULL(index);
            EXPECT_ARG_NOT_NULL(query);
            EXPECT_ARG_NOT_NULL(out_distance);
            auto& index_ptr = index->impl;
            INVALID_ARGUMENT_IF(index_ptr == nullptr, "Invalid index handle");
            *out_distance =
                index_ptr->get_distance(id, std::span{query, index_ptr->dimensions()});
            return true;
        },
        out_err,
        false
    );
}

extern "C" bool svs_index_reconstruct(
    svs_index_h index,
    const size_t* ids,
    size_t num_ids,
    float* out_data,
    size_t data_dim,
    svs_error_h out_err
) {
    using namespace svs::c_runtime;
    return wrap_exceptions(
        [&]() {
            EXPECT_ARG_NOT_NULL(index);
            EXPECT_ARG_NOT_NULL(ids);
            EXPECT_ARG_NOT_NULL(out_data);
            EXPECT_ARG_GT_THAN(num_ids, 0);
            auto index_ptr = index->impl;
            INVALID_ARGUMENT_IF(index_ptr == nullptr, "Invalid index handle");
            INVALID_ARGUMENT_IF(
                data_dim != index_ptr->dimensions(),
                "Output data dimensionality does not match index dimensionality"
            );
            index_ptr->reconstruct_at(
                svs::data::SimpleDataView<float>(out_data, num_ids, data_dim),
                std::span(ids, num_ids)
            );
            return true;
        },
        out_err,
        false
    );
}

extern "C" bool svs_index_dynamic_consolidate(svs_index_h index, svs_error_h out_err) {
    using namespace svs::c_runtime;
    return wrap_exceptions(
        [&]() {
            EXPECT_ARG_NOT_NULL(index);
            auto dynamic_index_ptr = std::dynamic_pointer_cast<DynamicIndex>(index->impl);
            INVALID_ARGUMENT_IF(
                dynamic_index_ptr == nullptr, "Index does not support dynamic updates"
            );
            dynamic_index_ptr->consolidate();
            return true;
        },
        out_err,
        false
    );
}

extern "C" bool
svs_index_dynamic_compact(svs_index_h index, size_t batchsize, svs_error_h out_err) {
    using namespace svs::c_runtime;
    return wrap_exceptions(
        [&]() {
            EXPECT_ARG_NOT_NULL(index);
            auto dynamic_index_ptr = std::dynamic_pointer_cast<DynamicIndex>(index->impl);
            INVALID_ARGUMENT_IF(
                dynamic_index_ptr == nullptr, "Index does not support dynamic updates"
            );
            dynamic_index_ptr->compact(batchsize);
            return true;
        },
        out_err,
        false
    );
}

extern "C" bool
svs_index_get_num_threads(svs_index_h index, size_t* out_num_threads, svs_error_h out_err) {
    using namespace svs::c_runtime;
    return wrap_exceptions(
        [&]() {
            EXPECT_ARG_NOT_NULL(index);
            EXPECT_ARG_NOT_NULL(out_num_threads);
            auto& index_ptr = index->impl;
            INVALID_ARGUMENT_IF(index_ptr == nullptr, "Invalid index handle");
            *out_num_threads = index_ptr->get_num_threads();
            return true;
        },
        out_err,
        false
    );
}

extern "C" bool
svs_index_set_num_threads(svs_index_h index, size_t num_threads, svs_error_h out_err) {
    using namespace svs::c_runtime;
    return wrap_exceptions(
        [&]() {
            EXPECT_ARG_NOT_NULL(index);
            EXPECT_ARG_GT_THAN(num_threads, 0);
            auto& index_ptr = index->impl;
            INVALID_ARGUMENT_IF(index_ptr == nullptr, "Invalid index handle");
            index_ptr->set_num_threads(num_threads);
            return true;
        },
        out_err,
        false
    );
}

extern "C" svs_search_params_h
svs_index_get_search_params(svs_index_h index, svs_error_h out_err) {
    using namespace svs::c_runtime;
    return wrap_exceptions(
        [&]() {
            EXPECT_ARG_NOT_NULL(index);
            auto& index_ptr = index->impl;
            INVALID_ARGUMENT_IF(index_ptr == nullptr, "Invalid index handle");
            auto params = std::make_shared<AlgorithmVamana::SearchParams>(
                index_ptr->get_search_parameters()
            );
            auto result = new svs_search_params;
            result->impl = std::move(params);
            return result;
        },
        out_err
    );
}

extern "C" bool
svs_index_get_memory_usage(svs_index_h index, size_t* out_bytes, svs_error_h out_err) {
    using namespace svs::c_runtime;
    return wrap_exceptions(
        [&]() {
            EXPECT_ARG_NOT_NULL(index);
            EXPECT_ARG_NOT_NULL(out_bytes);
            auto& index_ptr = index->impl;
            INVALID_ARGUMENT_IF(index_ptr == nullptr, "Invalid index handle");
            auto breakdown = index_ptr->get_memory_breakdown();
            *out_bytes = breakdown.total();
            return true;
        },
        out_err,
        false
    );
}

extern "C" bool svs_index_get_memory_breakdown(
    svs_index_h index, svs_memory_breakdown_t* out_breakdown, svs_error_h out_err
) {
    using namespace svs::c_runtime;
    return wrap_exceptions(
        [&]() {
            EXPECT_ARG_NOT_NULL(index);
            EXPECT_ARG_NOT_NULL(out_breakdown);
            auto& index_ptr = index->impl;
            INVALID_ARGUMENT_IF(index_ptr == nullptr, "Invalid index handle");
            auto breakdown = index_ptr->get_memory_breakdown();
            set_memory_breakdown(out_breakdown, breakdown);
            return true;
        },
        out_err,
        false
    );
}
