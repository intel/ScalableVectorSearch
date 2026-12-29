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

#include "types_support.hpp"

#include <svs/index/vamana/index.h>

#include <cstddef>
#include <memory>
#include <string_view>

namespace svs::c_runtime {

struct IndexBuilder;
struct Index;
struct DynamicIndex;

struct Algorithm {
    struct SearchParams {
        svs_algorithm_type type;
        // Set by svs_search_params_set_cancel(); polled by searches. The operations table
        // is copied, `cancel_self` is owned by the caller.
        bool (*cancel_fn)(void*) = nullptr;
        void* cancel_self = nullptr;
        SearchParams(svs_algorithm_type type)
            : type(type) {}
        virtual ~SearchParams() = default;
    };

    svs_algorithm_type type;
    Algorithm(svs_algorithm_type type)
        : type(type) {}
    virtual ~Algorithm() = default;

    virtual std::shared_ptr<SearchParams> get_default_search_params() const = 0;
    virtual void set_default_search_params(const std::shared_ptr<SearchParams>& params) = 0;
    virtual std::unique_ptr<Algorithm> clone() const = 0;
    virtual const char* name() const = 0;

    // Each operation below throws `not_implemented` unless the algorithm overrides it.
    virtual std::shared_ptr<Index>
    create(const IndexBuilder& builder, IndexSource source) const;

    virtual std::shared_ptr<DynamicIndex> create_dynamic(
        const IndexBuilder& builder,
        DynamicIndexSource source,
        const DynamicIndexParams& params
    ) const;

    virtual std::shared_ptr<Index>
    copy(const IndexBuilder& builder, const std::shared_ptr<Index>& src_index) const;

    virtual std::shared_ptr<DynamicIndex> copy_dynamic(
        const IndexBuilder& builder,
        const std::shared_ptr<Index>& src_index,
        const DynamicIndexParams& params
    ) const;

    // `dynamic == nullptr` estimates the static index.
    virtual svs::index::vamana::MemoryBreakdown estimate_memory(
        const IndexBuilder& builder, size_t num_vectors, const DynamicIndexParams* dynamic
    ) const;

    virtual size_t estimate_search_memory(
        const IndexBuilder& builder,
        size_t num_queries,
        size_t num_neighbors,
        const std::shared_ptr<SearchParams>& search_params,
        const IDFilterInterface* id_filter,
        const DynamicIndexParams* dynamic
    ) const;

  protected:
    // Throws `not_implemented`: "<what> is not supported by the <name> algorithm".
    [[noreturn]] void throw_not_supported(std::string_view what) const;
};

} // namespace svs::c_runtime
