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

#include "data_builder/leanvec.hpp"
#include "data_builder/lvq.hpp"
#include "data_builder/simple.hpp"
#include "data_builder/sq.hpp"
#include "storage.hpp"

#include <svs/index/vamana/extensions.h>

namespace svs::c_runtime {

template <BlockKind Kind, typename F> void for_all_specializations(F&& f) {
    for_simple_specializations<Kind>(std::forward<F>(f));
    for_leanvec_specializations<Kind>(std::forward<F>(f));
    for_lvq_specializations<Kind>(std::forward<F>(f));
    for_sq_specializations<Kind>(std::forward<F>(f));
}

size_t estimate_data_size(const Storage* storage, size_t num_vectors, size_t dimension);
size_t estimate_data_size_blocked(
    const Storage* storage,
    size_t num_vectors,
    size_t dimension,
    const svs::data::BlockingParameters& block_params
);

// Conversion keeps the source's prefetch settings, which may have been calibrated,
// unless the estimate for the destination data differs from the source's: then the
// settings were chosen for a different layout and must be re-estimated.
template <typename SrcData, typename DstData>
bool prefetch_estimate_differs(const SrcData& src, const DstData& dst) {
    auto src_prefetch = svs::index::vamana::extensions::estimate_prefetch_parameters(src);
    auto dst_prefetch = svs::index::vamana::extensions::estimate_prefetch_parameters(dst);
    return src_prefetch.lookahead != dst_prefetch.lookahead ||
           src_prefetch.step != dst_prefetch.step;
}
} // namespace svs::c_runtime
