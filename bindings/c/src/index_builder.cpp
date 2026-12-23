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
#include "index_builder.hpp"

#include "algorithm.hpp"
#include "error.hpp"
#include "index.hpp"
#include "types_support.hpp"

#include <svs/core/data/simple.h>
#include <svs/index/vamana/index.h>

#include <filesystem>
#include <istream>
#include <memory>
#include <span>
#include <utility>

namespace svs::c_runtime {

namespace {
// Helper function to validate that two IndexBuilder instances are compatible
void validate_builder_compatibility(
    const IndexBuilder& src_builder, const IndexBuilder& dst_builder
) {
    if (src_builder.distance_metric != dst_builder.distance_metric) {
        throw not_implemented(
            "Distance metric mismatch between source and destination builders"
        );
    }
    if (src_builder.dimension != dst_builder.dimension) {
        throw invalid_operation(
            "Dimensions mismatch between source and destination builders"
        );
    }
    if (src_builder.algorithm->type != dst_builder.algorithm->type) {
        throw not_implemented(
            "Algorithm type mismatch between source and destination builders"
        );
    }
}
} // namespace

std::shared_ptr<Index> IndexBuilder::build(const svs::data::ConstSimpleDataView<float>& data
) {
    return algorithm->create(*this, IndexSource{data});
}

std::shared_ptr<Index> IndexBuilder::load(const std::filesystem::path& directory) {
    return algorithm->create(*this, IndexSource{directory});
}

std::shared_ptr<Index> IndexBuilder::load_stream(std::unique_ptr<std::istream>&& stream) {
    return algorithm->create(*this, IndexSource{std::move(stream)});
}

std::shared_ptr<Index> IndexBuilder::copy(const std::shared_ptr<Index>& src_index) {
    validate_builder_compatibility(src_index->get_builder(), *this);
    return algorithm->copy(*this, src_index);
}

std::shared_ptr<DynamicIndex> IndexBuilder::copy_dynamic(
    const std::shared_ptr<Index>& src_index,
    const svs::data::BlockingParameters& block_params,
    svs_sync_kind_t sync_kind
) {
    validate_builder_compatibility(src_index->get_builder(), *this);
    return algorithm->copy_dynamic(
        *this, src_index, DynamicIndexParams{block_params, sync_kind}
    );
}

std::shared_ptr<DynamicIndex> IndexBuilder::build_dynamic(
    const svs::data::ConstSimpleDataView<float>& data,
    std::span<const size_t> ids,
    const svs::data::BlockingParameters& block_params,
    svs_sync_kind_t sync_kind
) {
    return algorithm->create_dynamic(
        *this,
        DynamicIndexSource{std::make_pair(data, ids)},
        DynamicIndexParams{block_params, sync_kind}
    );
}

std::shared_ptr<DynamicIndex> IndexBuilder::load_dynamic(
    const std::filesystem::path& directory,
    const svs::data::BlockingParameters& block_params,
    svs_sync_kind_t sync_kind
) {
    return algorithm->create_dynamic(
        *this, DynamicIndexSource{directory}, DynamicIndexParams{block_params, sync_kind}
    );
}

std::shared_ptr<DynamicIndex> IndexBuilder::load_stream_dynamic(
    std::unique_ptr<std::istream>&& stream,
    const svs::data::BlockingParameters& block_params,
    svs_sync_kind_t sync_kind
) {
    return algorithm->create_dynamic(
        *this,
        DynamicIndexSource{std::move(stream)},
        DynamicIndexParams{block_params, sync_kind}
    );
}

svs::index::vamana::MemoryBreakdown
IndexBuilder::estimate_memory_breakdown(size_t num_vectors) const {
    return algorithm->estimate_memory(*this, num_vectors, nullptr);
}

svs::index::vamana::MemoryBreakdown IndexBuilder::estimate_memory_breakdown_dynamic(
    size_t num_vectors,
    const svs::data::BlockingParameters& block_params,
    svs_sync_kind_t sync_kind
) const {
    const auto dynamic = DynamicIndexParams{block_params, sync_kind};
    return algorithm->estimate_memory(*this, num_vectors, &dynamic);
}

size_t IndexBuilder::estimate_search_memory(
    size_t num_queries,
    size_t num_neighbors,
    const std::shared_ptr<Algorithm::SearchParams>& search_params,
    const IDFilterInterface* id_filter
) const {
    return algorithm->estimate_search_memory(
        *this, num_queries, num_neighbors, search_params, id_filter, nullptr
    );
}

size_t IndexBuilder::estimate_search_memory_dynamic(
    size_t num_queries,
    size_t num_neighbors,
    const std::shared_ptr<Algorithm::SearchParams>& search_params,
    const IDFilterInterface* id_filter,
    const svs::data::BlockingParameters& block_params
) const {
    const auto dynamic = DynamicIndexParams{block_params};
    return algorithm->estimate_search_memory(
        *this, num_queries, num_neighbors, search_params, id_filter, &dynamic
    );
}

} // namespace svs::c_runtime
