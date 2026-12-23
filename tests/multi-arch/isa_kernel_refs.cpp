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

// Compile-only: takes the address of every kernel the dispatch surface declares extern,
// so this object's undefined symbols are exactly the dispatched kernels' mangled names.

#include "svs/core/distance/cosine_kernels.h"
#include "svs/core/distance/dispatch_surface.h"
#include "svs/core/distance/euclidean_kernels.h"
#include "svs/core/distance/inner_product_kernels.h"
#include "svs/multi-arch/x86/preprocessor.h"

namespace svs::distance {
namespace {
using KernelRef = void (*)();
}

#define SVS_KERNEL_REFS(Ea, Eb, N, LEVEL)                                                  \
    reinterpret_cast<KernelRef>(&L2Impl<N, Ea, Eb, AVX_AVAILABILITY::LEVEL>::compute),     \
        reinterpret_cast<KernelRef>(&IPImpl<N, Ea, Eb, AVX_AVAILABILITY::LEVEL>::compute), \
        reinterpret_cast<KernelRef>(                                                       \
            &CosineSimilarityImpl<N, Ea, Eb, AVX_AVAILABILITY::LEVEL>::compute             \
        ),
#define SVS_KERNEL_REFS_FOR_TARGET(N, LEVEL) \
    SVS_TYPE_PAIRS_FOR(LEVEL, SVS_KERNEL_REFS, N, LEVEL)

// External linkage keeps the table, and with it the references, in the object.
extern const KernelRef isa_kernel_refs[];
const KernelRef isa_kernel_refs[] = {
    SVS_FOR_EACH_DISPATCH_TARGET(SVS_KERNEL_REFS_FOR_TARGET) nullptr};

#undef SVS_KERNEL_REFS_FOR_TARGET
#undef SVS_KERNEL_REFS
} // namespace svs::distance
