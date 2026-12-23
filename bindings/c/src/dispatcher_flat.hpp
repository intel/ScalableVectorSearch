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

#include "allocator.hpp"
#include "storage.hpp"
#include "types_support.hpp"

#include <svs/core/distance.h>
#include <svs/lib/threads/threadpool.h>
#include <svs/orchestrators/exhaustive.h>

namespace svs::c_runtime {

svs::Flat dispatch_flat_index_create(
    IndexSource source,
    const Storage* storage,
    svs::DistanceType distance_type,
    svs::threads::ThreadPoolHandle pool,
    const AllocatorBuilder& allocator_builder
);

} // namespace svs::c_runtime
