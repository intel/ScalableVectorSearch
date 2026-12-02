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

// Compile-only: the build succeeding is the test. The distance headers expand their
// extern template declarations over the reduced surface.

#include "svs/core/distance/cosine.h"
#include "svs/core/distance/distance_core.h"
#include "svs/core/distance/euclidean.h"
#include "svs/core/distance/inner_product.h"
#include "svs/lib/meta.h"

using svs::distance::is_dim_supported;

static_assert(
    SVS_SUPPORTED_DIM_COUNT == 3,
    "valid-reduced.cmake declares 32, 384 and svs::Dynamic, but the generated header "
    "has a different extent count"
);
static_assert(is_dim_supported<32>(), "32 is declared in valid-reduced.cmake");
static_assert(is_dim_supported<384>(), "384 is declared in valid-reduced.cmake");
static_assert(is_dim_supported<svs::Dynamic>(), "svs::Dynamic is always supported");
static_assert(
    !is_dim_supported<160>(),
    "160 is absent from valid-reduced.cmake but still reported as supported"
);
static_assert(
    !is_dim_supported<128>(),
    "128 is absent from valid-reduced.cmake but still reported as supported"
);

#define SVS_PROBE_COUNT_TARGET(DIM, LEVEL) +1
static_assert(
    (0 SVS_FOR_EACH_DISPATCH_TARGET(SVS_PROBE_COUNT_TARGET)) == 6,
    "valid-reduced.cmake declares 3 extents x 2 ISA levels, so 6 dispatch targets"
);
#undef SVS_PROBE_COUNT_TARGET

#if !defined(SVS_ISA_LEVEL_AVX2) || !defined(SVS_ISA_LEVEL_AVX512)
#error "valid-reduced.cmake declares the AVX2 and AVX512 ISA levels"
#endif
