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

#include <svs/runtime/api_defs.h>

#include <cstddef>
#include <iosfwd>

namespace svs {
namespace runtime {
SVS_DECLARE_NAMESPACE_VERSION(0) {

/// Exact MaxSim rerank of a host-supplied candidate list over a token store owned by the
/// runtime, at bf16 or int8 precision. Serves first stages that search a single-vector
/// encoding of each document (MUVERA FDE, pooled vectors) and need the multi-vector score
/// only for their candidates.
struct SVS_RUNTIME_API MaxSimReranker {
    /// `tokens`: fp32, row-major, `offsets[n_docs]` tokens of `dim` floats; `offsets` has
    /// `n_docs + 1` entries, `offsets[0] == 0`. The tokens are quantized to `precision`
    /// into an owned store; neither array is retained past this call.
    static Status build(
        MaxSimReranker** reranker,
        size_t dim,
        size_t n_docs,
        const float* tokens,
        const size_t* offsets,
        TokenPrecision precision = TokenPrecision::BF16
    ) noexcept;

    static Status destroy(MaxSimReranker* reranker) noexcept;

    /// Query `q` rescores the doc ordinals `candidates[q * n_candidates, (q + 1) *
    /// n_candidates)`; `size_t(-1)` entries and documents without tokens are skipped, any
    /// other ordinal at or past size() fails with INVALID_ARGUMENT. Writes the best `k` per
    /// query as MaxSim scores, larger is closer, in descending order; padding is `label =
    /// size_t(-1)`, `score = -inf`. Single-threaded per call: the host parallelises across
    /// calls.
    virtual Status rerank(
        size_t n_queries,
        const float* query_tokens,
        const size_t* query_offsets,
        size_t n_candidates,
        const size_t* candidates,
        size_t k,
        float* scores,
        size_t* labels
    ) const noexcept = 0;

    virtual Status save(std::ostream& out) const noexcept = 0;
    static Status load(MaxSimReranker** reranker, std::istream& in) noexcept;

    virtual size_t size() const noexcept = 0; // docs
    virtual size_t dimensions() const noexcept = 0;
    virtual size_t get_memory_usage() const noexcept = 0;

    virtual ~MaxSimReranker();
};

} // SVS_DECLARE_NAMESPACE_VERSION(0)
} // namespace runtime
} // namespace svs
