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

#include "svs/c/svs_c.h"

#include "algorithm.hpp"
#include "types_support.hpp"

#include <svs/index/vamana/build_params.h>
#include <svs/index/vamana/greedy_search.h>
#include <svs/index/vamana/index.h>
#include <svs/index/vamana/search_params.h>
#include <svs/orchestrators/vamana.h>

#include <memory>
#include <optional>

namespace svs::c_runtime {

struct AlgorithmVamana : public Algorithm {
    struct SearchParams : public Algorithm::SearchParams {
        svs::index::vamana::SearchBufferConfig buffer_config;
        // Unset unless read from an index or set by the caller. When unset, apply_to()
        // leaves the searched index's own settings in place.
        std::optional<svs::index::vamana::GreedySearchPrefetchParameters> prefetch;

        SearchParams(size_t search_window_size)
            : Algorithm::SearchParams{SVS_ALGORITHM_TYPE_VAMANA}
            , buffer_config(search_window_size) {}

        explicit SearchParams(const svs::index::vamana::VamanaSearchParameters& params)
            : Algorithm::SearchParams{SVS_ALGORITHM_TYPE_VAMANA}
            , buffer_config(params.buffer_config_)
            , prefetch(svs::index::vamana::GreedySearchPrefetchParameters{
                  params.prefetch_lookahead_, params.prefetch_step_}) {}

        svs::index::vamana::VamanaSearchParameters get_search_parameters() const {
            svs::index::vamana::VamanaSearchParameters params;
            params.buffer_config_ = buffer_config;
            return params;
        }

        void apply_to(svs::index::vamana::VamanaSearchParameters& params) const {
            params.buffer_config_ = buffer_config;
            if (prefetch) {
                params.prefetch_lookahead_ = prefetch->lookahead;
                params.prefetch_step_ = prefetch->step;
            }
        }
    };

    svs::index::vamana::VamanaBuildParameters build_params;
    SearchParams default_search_params;

    AlgorithmVamana(
        size_t graph_degree, size_t build_window_size, size_t search_window_size
    )
        : Algorithm{SVS_ALGORITHM_TYPE_VAMANA}
        , build_params()
        , default_search_params(search_window_size) {
        build_params.graph_max_degree = graph_degree;
        build_params.window_size = build_window_size;
    }

    svs::index::vamana::VamanaBuildParameters& build_parameters() { return build_params; }

    const svs::index::vamana::VamanaBuildParameters& build_parameters() const {
        return build_params;
    }

    std::shared_ptr<Algorithm::SearchParams> get_default_search_params() const override {
        return std::make_shared<SearchParams>(default_search_params);
    }

    void set_default_search_params(const std::shared_ptr<Algorithm::SearchParams>& params
    ) override {
        default_search_params = *std::static_pointer_cast<SearchParams>(params);
    }

    std::unique_ptr<Algorithm> clone() const override {
        return std::make_unique<AlgorithmVamana>(*this);
    }

    const char* name() const override { return "Vamana"; }

    std::shared_ptr<Index>
    create(const IndexBuilder& builder, IndexSource source) const override;

    std::shared_ptr<DynamicIndex> create_dynamic(
        const IndexBuilder& builder,
        DynamicIndexSource source,
        const DynamicIndexParams& params
    ) const override;

    std::shared_ptr<Index> copy(
        const IndexBuilder& builder, const std::shared_ptr<Index>& src_index
    ) const override;

    std::shared_ptr<DynamicIndex> copy_dynamic(
        const IndexBuilder& builder,
        const std::shared_ptr<Index>& src_index,
        const DynamicIndexParams& params
    ) const override;

    svs::index::vamana::MemoryBreakdown estimate_memory(
        const IndexBuilder& builder, size_t num_vectors, const DynamicIndexParams* dynamic
    ) const override;

    size_t estimate_search_memory(
        const IndexBuilder& builder,
        size_t num_queries,
        size_t num_neighbors,
        const std::shared_ptr<Algorithm::SearchParams>& search_params,
        const IDFilterInterface* id_filter,
        const DynamicIndexParams* dynamic
    ) const override;
};

} // namespace svs::c_runtime
