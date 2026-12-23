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
#include "algorithm.hpp"

#include "error.hpp"
#include "types_support.hpp"

#include <svs/index/vamana/index.h>

#include <cstddef>
#include <memory>
#include <string>
#include <string_view>

namespace svs::c_runtime {

void Algorithm::throw_not_supported(std::string_view what) const {
    throw not_implemented(
        std::string{what} + " is not supported by the " + name() + " algorithm"
    );
}

std::shared_ptr<Index>
Algorithm::create(const IndexBuilder& /*builder*/, IndexSource /*source*/) const {
    throw_not_supported("Index creation");
}

std::shared_ptr<DynamicIndex> Algorithm::create_dynamic(
    const IndexBuilder& /*builder*/,
    DynamicIndexSource /*source*/,
    const DynamicIndexParams& /*params*/
) const {
    throw_not_supported("Dynamic index creation");
}

std::shared_ptr<Index> Algorithm::copy(
    const IndexBuilder& /*builder*/, const std::shared_ptr<Index>& /*src_index*/
) const {
    throw_not_supported("Index conversion");
}

std::shared_ptr<DynamicIndex> Algorithm::copy_dynamic(
    const IndexBuilder& /*builder*/,
    const std::shared_ptr<Index>& /*src_index*/,
    const DynamicIndexParams& /*params*/
) const {
    throw_not_supported("Dynamic index conversion");
}

svs::index::vamana::MemoryBreakdown Algorithm::estimate_memory(
    const IndexBuilder& /*builder*/,
    size_t /*num_vectors*/,
    const DynamicIndexParams* /*dynamic*/
) const {
    throw_not_supported("Memory estimation");
}

size_t Algorithm::estimate_search_memory(
    const IndexBuilder& /*builder*/,
    size_t /*num_queries*/,
    size_t /*num_neighbors*/,
    const std::shared_ptr<SearchParams>& /*search_params*/,
    const IDFilterInterface* /*id_filter*/,
    const DynamicIndexParams* /*dynamic*/
) const {
    throw_not_supported("Search memory estimation");
}

} // namespace svs::c_runtime
