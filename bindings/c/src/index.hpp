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

#include "algorithm.hpp"
#include "search_results.hpp"
#include "threadpool.hpp"
#include "types_support.hpp"

#include <svs/core/data/simple.h>
#include <svs/core/query_result.h>
#include <svs/index/vamana/dynamic_index.h>
#include <svs/index/vamana/index.h>
#include <svs/lib/misc.h>

#include <atomic>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <ostream>
#include <shared_mutex>
#include <span>
#include <utility>
#include <vector>

namespace svs::c_runtime {

struct IndexBuilder;
struct Index {
    std::unique_ptr<IndexBuilder> builder;
    explicit Index(std::unique_ptr<IndexBuilder> builder)
        : builder(std::move(builder)) {}
    virtual ~Index() = default;
    const IndexBuilder& get_builder() const { return *builder; }
    // Both searches return SVS_ERROR_FILTER_TOO_STRICT if the filter hit rate ended them,
    // else SVS_OK, also when `cancel` did. `out_results` holds the neighbors found so far.
    virtual svs_error_code_t search(
        SearchResults& out_results,
        svs::data::ConstSimpleDataView<float> queries,
        size_t num_neighbors,
        const std::shared_ptr<Algorithm::SearchParams>& search_params,
        const IDFilterInterface* id_filter,
        const lib::DefaultPredicate& cancel
    ) = 0;
    virtual svs_error_code_t search_range(
        SearchResults& out_results,
        svs::data::ConstSimpleDataView<float> queries,
        float radius,
        size_t max_results,
        const std::shared_ptr<Algorithm::SearchParams>& search_params,
        const IDFilterInterface* id_filter,
        const lib::DefaultPredicate& cancel
    ) = 0;
    virtual void save(const std::filesystem::path& directory) = 0;
    virtual void save(std::ostream& stream) = 0;
    virtual size_t dimensions() const = 0;
    virtual float get_distance(size_t id, std::span<const float> query) const = 0;
    virtual void
    reconstruct_at(svs::data::SimpleDataView<float> dst, std::span<const size_t> ids) = 0;
    virtual size_t get_num_threads() const = 0;
    virtual void set_num_threads(size_t num_threads) = 0;
    virtual svs::index::vamana::MemoryBreakdown get_memory_breakdown() const = 0;
    virtual svs::index::vamana::VamanaSearchParameters get_search_parameters() const = 0;
    virtual size_t size() const = 0;
    // Every ID a search can return, in no particular order.
    virtual std::vector<size_t> get_all_ids() const = 0;
};

using DeleteResponse = svs::index::vamana::DeleteResponse;

struct DynamicIndex : public Index {
  private:
    // Readers hold the gate only while acquiring access. An exclusive caller can
    // then close the gate while earlier readers finish, even when their calls overlap.
    struct Mutexes {
        std::shared_mutex gatekeeper;
        std::shared_mutex access;
    };
    mutable std::optional<Mutexes> mutexes;

  public:
    svs_sync_kind_t sync_kind;

    struct WriteLock {
        std::unique_lock<std::shared_mutex> gatekeeper;
        std::unique_lock<std::shared_mutex> access;
    };

    explicit DynamicIndex(
        std::unique_ptr<IndexBuilder> builder,
        svs_sync_kind_t sync_kind = SVS_SYNC_KIND_NONE
    )
        : Index(std::move(builder))
        , sync_kind(sync_kind) {
        if (sync_kind != SVS_SYNC_KIND_NONE) {
            mutexes.emplace();
        }
    }
    ~DynamicIndex() = default;

    // An empty lock (no mutex) is returned when synchronization is disabled.
    [[nodiscard]] std::shared_lock<std::shared_mutex> read_lock() const {
        if (!mutexes) {
            return {};
        }
        std::shared_lock gate{mutexes->gatekeeper};
        return std::shared_lock{mutexes->access};
    }

    [[nodiscard]] WriteLock write_lock() const {
        if (!mutexes) {
            return {};
        }
        return {std::unique_lock{mutexes->gatekeeper}, std::unique_lock{mutexes->access}};
    }

    virtual size_t add_points(
        svs::data::ConstSimpleDataView<float> new_points, std::span<const size_t> ids
    ) = 0;
    virtual size_t delete_points(std::span<const size_t> ids) = 0;
    virtual size_t delete_points(std::span<const size_t> ids, DeleteResponse& response) = 0;
    virtual bool has_id(size_t id) const = 0;
    virtual void consolidate() = 0;
    virtual size_t consolidate_edges_of(const DeleteResponse& response) = 0;
    virtual void compact(size_t batchsize) = 0;
};
} // namespace svs::c_runtime
