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

// Compile-only: the build succeeding is the test.

#include "svs/core/distance/distance_core.h"
#include "svs/lib/meta.h"

using svs::distance::is_dim_supported;

static_assert(
    SVS_SUPPORTED_DIM_COUNT == 3, "the dispatch surface override did not reach the C++ code"
);
static_assert(
    is_dim_supported<32>(), "the dispatch surface override did not reach the C++ code"
);
static_assert(
    is_dim_supported<384>(), "the dispatch surface override did not reach the C++ code"
);
static_assert(
    is_dim_supported<svs::Dynamic>(),
    "the dispatch surface override did not reach the C++ code"
);
static_assert(
    !is_dim_supported<160>(), "the dispatch surface override did not reach the C++ code"
);
static_assert(
    !is_dim_supported<128>(), "the dispatch surface override did not reach the C++ code"
);
