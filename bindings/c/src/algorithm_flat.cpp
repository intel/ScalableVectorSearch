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
#include "algorithm_flat.hpp"

#include "dispatcher_flat.hpp"
#include "error.hpp"
#include "index.hpp"
#include "index_builder.hpp"
#include "index_flat.hpp"
#include "types_support.hpp"

#include <memory>
#include <utility>

namespace svs::c_runtime {

std::shared_ptr<Index>
AlgorithmFlat::create(const IndexBuilder& builder, IndexSource source) const {
    // The core Flat index searches LeanVec data with queries it has not reduced.
    if (builder.storage->kind == SVS_STORAGE_KIND_LEANVEC) {
        throw not_implemented("LeanVec storage is not supported by the Flat algorithm");
    }
    return std::make_shared<IndexFlat>(
        builder,
        dispatch_flat_index_create(
            std::move(source),
            builder.storage.get(),
            to_distance_type(builder.distance_metric),
            builder.pool_builder.build(),
            builder.allocator_builder
        )
    );
}

} // namespace svs::c_runtime
