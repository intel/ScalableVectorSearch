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

#include "index.hpp"

#include <svs/core/data/simple.h>
#include <svs/orchestrators/exhaustive.h>

#include <filesystem>
#include <memory>
#include <ostream>
#include <span>
#include <vector>

namespace svs::c_runtime {

struct IndexFlat : public Index {
    svs::Flat index;
    IndexFlat(const IndexBuilder& builder, svs::Flat&& index);
    ~IndexFlat() = default;

    svs_error_code_t search(
        SearchResults& out_results,
        svs::data::ConstSimpleDataView<float> queries,
        size_t num_neighbors,
        const std::shared_ptr<Algorithm::SearchParams>& search_params,
        const IDFilterInterface* id_filter,
        const lib::DefaultPredicate& cancel
    ) override;

    svs_error_code_t search_range(
        SearchResults& out_results,
        svs::data::ConstSimpleDataView<float> queries,
        float radius,
        size_t max_results,
        const std::shared_ptr<Algorithm::SearchParams>& search_params,
        const IDFilterInterface* id_filter,
        const lib::DefaultPredicate& cancel
    ) override;

    // The vectors go to `<directory>/data`, where a Vamana index keeps them.
    void save(const std::filesystem::path& directory) override {
        index.save(directory / "data");
    }

    void save(std::ostream& stream) override { index.save(stream); }

    size_t dimensions() const override { return index.dimensions(); }

    float get_distance(size_t id, std::span<const float> query) const override {
        return static_cast<float>(index.get_distance(id, query));
    }

    void reconstruct_at(svs::data::SimpleDataView<float> dst, std::span<const size_t> ids)
        override;

    size_t get_num_threads() const override { return index.get_num_threads(); }

    void set_num_threads(size_t num_threads) override;

    svs::index::vamana::MemoryBreakdown get_memory_breakdown() const override;

    std::shared_ptr<Algorithm::SearchParams> get_search_params() const override;

    size_t size() const override { return index.size(); }

    std::vector<size_t> get_all_ids() const override;
};

} // namespace svs::c_runtime
