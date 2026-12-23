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

#include <svs/index/flat/flat.h>

#include <cstddef>
#include <memory>

namespace svs::c_runtime {

struct AlgorithmFlat : public Algorithm {
    struct SearchParams : public Algorithm::SearchParams {
        svs::index::flat::FlatParameters params;

        SearchParams(size_t data_batch_size, size_t query_batch_size)
            : Algorithm::SearchParams{SVS_ALGORITHM_TYPE_FLAT}
            , params(data_batch_size, query_batch_size) {}

        explicit SearchParams(const svs::index::flat::FlatParameters& params)
            : Algorithm::SearchParams{SVS_ALGORITHM_TYPE_FLAT}
            , params(params) {}
    };

    SearchParams default_search_params;

    AlgorithmFlat(size_t data_batch_size, size_t query_batch_size)
        : Algorithm{SVS_ALGORITHM_TYPE_FLAT}
        , default_search_params(data_batch_size, query_batch_size) {}

    std::shared_ptr<Algorithm::SearchParams> get_default_search_params() const override {
        return std::make_shared<SearchParams>(default_search_params);
    }

    void set_default_search_params(const std::shared_ptr<Algorithm::SearchParams>& params
    ) override {
        default_search_params = *std::static_pointer_cast<SearchParams>(params);
    }

    std::unique_ptr<Algorithm> clone() const override {
        return std::make_unique<AlgorithmFlat>(*this);
    }

    const char* name() const override { return "Flat"; }

    std::shared_ptr<Index>
    create(const IndexBuilder& builder, IndexSource source) const override;
};

} // namespace svs::c_runtime
