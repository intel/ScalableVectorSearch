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

#include "svs/runtime/vamana_index.h"

namespace svs {
namespace runtime {

// Implemented by every Vamana index the library creates. VamanaIndex's grouped
// overloads reach it with dynamic_cast: as virtuals on VamanaIndex they would shift
// the vtable slots DynamicVamanaIndex declares after them, breaking existing binaries.
struct GroupedSearch {
    virtual Status grouped_search(
        size_t n,
        const float* x,
        size_t k,
        float* distances,
        size_t* labels,
        const VamanaIndex::SearchParams* params,
        IDFilter* filter,
        IDGrouper* grouper
    ) const noexcept = 0;

    virtual Status grouped_range_search(
        size_t n,
        const float* x,
        float radius,
        const ResultsAllocator& results,
        const VamanaIndex::SearchParams* params,
        IDFilter* filter,
        IDGrouper* grouper
    ) const noexcept = 0;

  protected:
    ~GroupedSearch() = default;
};

} // namespace runtime
} // namespace svs
