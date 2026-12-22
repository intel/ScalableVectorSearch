/*
 * Copyright 2025 Intel Corporation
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

#include "svs/runtime/vamana_index.h"

#include "grouped_search.h"
#include "svs_runtime_utils.h"
#include "vamana_index_impl.h"
#ifdef SVS_RUNTIME_ENABLE_PQ
#include "vamana_pq_index_impl.h"
#include <fmt/format.h>
#include <span>
#endif

namespace svs {
namespace runtime {

namespace {
template <typename Impl = VamanaIndexImpl>
struct VamanaIndexManagerBase : public VamanaIndex, public GroupedSearch {
    std::unique_ptr<Impl> impl_;

    VamanaIndexManagerBase(std::unique_ptr<Impl> impl)
        : impl_{std::move(impl)} {
        assert(impl_ != nullptr);
    }

    VamanaIndexManagerBase(const VamanaIndexManagerBase&) = delete;
    VamanaIndexManagerBase& operator=(const VamanaIndexManagerBase&) = delete;
    VamanaIndexManagerBase(VamanaIndexManagerBase&&) = default;
    VamanaIndexManagerBase& operator=(VamanaIndexManagerBase&&) = default;
    ~VamanaIndexManagerBase() override = default;

    Status add(size_t n, const float* x) noexcept override {
        return runtime_error_wrapper([&] {
            svs::data::ConstSimpleDataView<float> data{x, n, impl_->dimensions()};
            impl_->add(data);
            return Status_Ok;
        });
    }

    Status reset() noexcept override {
        return runtime_error_wrapper([&] {
            impl_->reset();
            return Status_Ok;
        });
    }

    Status search(
        size_t n,
        const float* x,
        size_t k,
        float* distances,
        size_t* labels,
        const SearchParams* params = nullptr,
        IDFilter* filter = nullptr
    ) const noexcept override {
        return grouped_search(n, x, k, distances, labels, params, filter, nullptr);
    }

    Status grouped_search(
        size_t n,
        const float* x,
        size_t k,
        float* distances,
        size_t* labels,
        const SearchParams* params,
        IDFilter* filter,
        IDGrouper* grouper
    ) const noexcept override {
        return runtime_error_wrapper([&] {
            auto result = svs::QueryResultView<size_t>{
                svs::MatrixView<size_t>{svs::make_dims(n, k), labels},
                svs::MatrixView<float>{svs::make_dims(n, k), distances}};
            auto queries = svs::data::ConstSimpleDataView<float>(x, n, impl_->dimensions());
            impl_->search(result, queries, params, filter, grouper);
        });
    }

    Status range_search(
        size_t n,
        const float* x,
        float radius,
        const ResultsAllocator& results,
        const SearchParams* params = nullptr,
        IDFilter* filter = nullptr
    ) const noexcept override {
        return grouped_range_search(n, x, radius, results, params, filter, nullptr);
    }

    Status grouped_range_search(
        size_t n,
        const float* x,
        float radius,
        const ResultsAllocator& results,
        const SearchParams* params,
        IDFilter* filter,
        IDGrouper* grouper
    ) const noexcept override {
        return runtime_error_wrapper([&] {
            auto queries = svs::data::ConstSimpleDataView<float>(x, n, impl_->dimensions());
            impl_->range_search(queries, radius, results, params, filter, grouper);
        });
    }

    Status save(std::ostream& out) const noexcept override {
        return runtime_error_wrapper([&] { impl_->save(out); });
    }

    Status
    get_distance(size_t id, const float* query, float* distance) const noexcept override {
        return runtime_error_wrapper([&] {
            std::span<const float> q{query, impl_->dimensions()};
            *distance = static_cast<float>(impl_->get_distance(id, q));
        });
    }

    Status reconstruct_at(size_t n, const size_t* ids, float* output) noexcept override {
        return runtime_error_wrapper([&] {
            svs::data::SimpleDataView<float> dst{output, n, impl_->dimensions()};
            std::span<const size_t> id_span{ids, n};
            impl_->reconstruct_at(dst, id_span);
        });
    }

    size_t get_memory_usage() const noexcept override { return impl_->get_memory_usage(); }

    Status get_memory_breakdown(MemoryBreakdown* out) const noexcept override {
        if (out == nullptr) {
            return Status(
                ErrorCode::INVALID_ARGUMENT, "memory breakdown output must not be null"
            );
        }
        return runtime_error_wrapper([&] { impl_->get_memory_breakdown(*out); });
    }
};
} // namespace

// VamanaIndex interface implementation
VamanaIndex::~VamanaIndex() = default;

Status VamanaIndex::search(
    size_t n,
    const float* x,
    size_t k,
    float* distances,
    size_t* labels,
    const SearchParams* params,
    IDFilter* filter,
    IDGrouper* grouper
) const noexcept {
    if (grouper == nullptr) {
        return search(n, x, k, distances, labels, params, filter);
    }
    const auto* impl = dynamic_cast<const GroupedSearch*>(this);
    if (impl == nullptr) {
        return Status{
            ErrorCode::NOT_IMPLEMENTED,
            "Grouped search requires a VamanaIndex created by the SVS runtime"};
    }
    return impl->grouped_search(n, x, k, distances, labels, params, filter, grouper);
}

Status VamanaIndex::range_search(
    size_t n,
    const float* x,
    float radius,
    const ResultsAllocator& results,
    const SearchParams* params,
    IDFilter* filter,
    IDGrouper* grouper
) const noexcept {
    if (grouper == nullptr) {
        return range_search(n, x, radius, results, params, filter);
    }
    const auto* impl = dynamic_cast<const GroupedSearch*>(this);
    if (impl == nullptr) {
        return Status{
            ErrorCode::NOT_IMPLEMENTED,
            "Grouped range search requires a VamanaIndex created by the SVS runtime"};
    }
    return impl->grouped_range_search(n, x, radius, results, params, filter, grouper);
}

Status VamanaIndex::check_storage_kind(StorageKind storage_kind) noexcept {
    bool supported = false;
    auto status = runtime_error_wrapper([&] {
#ifdef SVS_RUNTIME_ENABLE_PQ
        constexpr bool pq_enabled = true;
#else
        constexpr bool pq_enabled = false;
#endif
        supported = storage::is_pq_storage(storage_kind)
                        ? pq_enabled
                        : storage::is_supported_storage_kind(storage_kind);
    });
    if (!status.ok()) {
        return status;
    }
    return supported
               ? Status_Ok
               : Status(
                     ErrorCode::INVALID_ARGUMENT,
                     "The specified storage kind is not compatible with the VamanaIndex"
                 );
}

Status VamanaIndex::build(
    VamanaIndex** index,
    size_t dim,
    MetricType metric,
    StorageKind storage_kind,
    const VamanaIndex::BuildParams& params,
    const VamanaIndex::SearchParams& default_search_params
) noexcept {
    using Impl = VamanaIndexImpl;
    *index = nullptr;

    return runtime_error_wrapper([&] {
        auto impl = std::make_unique<Impl>(
            dim, metric, storage_kind, params, default_search_params
        );
        *index = new VamanaIndexManagerBase<Impl>{std::move(impl)};
    });
}

Status VamanaIndex::build(
    VamanaIndex** index,
    size_t dim,
    MetricType metric,
    StorageKind storage_kind,
    ThreadPoolInterface& pool,
    const VamanaIndex::BuildParams& params,
    const VamanaIndex::SearchParams& default_search_params
) noexcept {
    using Impl = VamanaIndexImpl;
    *index = nullptr;

    return runtime_error_wrapper([&] {
        auto impl = std::make_unique<Impl>(
            dim, metric, storage_kind, params, default_search_params, pool
        );
        *index = new VamanaIndexManagerBase<Impl>{std::move(impl)};
    });
}

Status VamanaIndex::destroy(VamanaIndex* index) noexcept {
    return runtime_error_wrapper([&] { delete index; });
}

Status VamanaIndex::load(
    VamanaIndex** index, std::istream& in, MetricType metric, StorageKind storage_kind
) noexcept {
    using Impl = VamanaIndexImpl;
    *index = nullptr;
    return runtime_error_wrapper([&] {
        std::unique_ptr<Impl> impl{Impl::load(in, metric, storage_kind)};
        *index = new VamanaIndexManagerBase<Impl>{std::move(impl)};
    });
}

Status VamanaIndex::map_to_file(
    VamanaIndex** index, const char* path, MetricType metric, StorageKind storage_kind
) noexcept {
    using Impl = VamanaIndexImpl;
    *index = nullptr;
    return runtime_error_wrapper([&] {
        std::filesystem::path fs_path(path);
        auto is = std::make_unique<svs::io::mmstream>(fs_path);
        std::unique_ptr<Impl> impl{
            Impl::map_to_stream(std::move(is), metric, storage_kind)};
        *index = new VamanaIndexManagerBase<Impl>{std::move(impl)};
    });
}

Status VamanaIndex::map_to_memory(
    VamanaIndex** index,
    void* data,
    size_t size,
    MetricType metric,
    StorageKind storage_kind,
    size_t* read_bytes
) noexcept {
    using Impl = VamanaIndexImpl;
    *index = nullptr;
    return runtime_error_wrapper([&] {
        auto sp = std::span(reinterpret_cast<char*>(data), size);
        auto is = std::make_unique<svs::io::ispanstream>(sp);
        std::unique_ptr<Impl> impl{
            Impl::map_to_stream(std::move(is), metric, storage_kind)};
        if (read_bytes) {
            auto pos = impl->get_mapped_stream()->tellg();
            *read_bytes = static_cast<size_t>(pos);
        }
        *index = new VamanaIndexManagerBase<Impl>{std::move(impl)};
    });
}

#ifdef SVS_RUNTIME_HAVE_LVQ_LEANVEC
// Specialization to build LeanVec-based Vamana index with specified leanvec dims
Status VamanaIndexLeanVec::build(
    VamanaIndex** index,
    size_t dim,
    MetricType metric,
    StorageKind storage_kind,
    size_t leanvec_dims,
    const VamanaIndex::BuildParams& params,
    const VamanaIndex::SearchParams& default_search_params
) noexcept {
    using Impl = VamanaIndexLeanVecImpl;
    *index = nullptr;

    return runtime_error_wrapper([&] {
        auto impl = std::make_unique<Impl>(
            dim, metric, storage_kind, leanvec_dims, params, default_search_params
        );
        *index = new VamanaIndexManagerBase<Impl>{std::move(impl)};
    });
}

// Specialization to build LeanVec-based Vamana index with provided training data
Status VamanaIndexLeanVec::build(
    VamanaIndex** index,
    size_t dim,
    MetricType metric,
    StorageKind storage_kind,
    const LeanVecTrainingData* training_data,
    const VamanaIndex::BuildParams& params,
    const VamanaIndex::SearchParams& default_search_params
) noexcept {
    using Impl = VamanaIndexLeanVecImpl;
    *index = nullptr;

    return runtime_error_wrapper([&] {
        if (training_data == nullptr) {
            throw StatusException{
                ErrorCode::INVALID_ARGUMENT, "Training data must not be null"};
        }
        auto training_data_impl =
            static_cast<const LeanVecTrainingDataManager*>(training_data)->impl_;
        auto impl = std::make_unique<Impl>(
            dim, metric, storage_kind, training_data_impl, params, default_search_params
        );
        *index = new VamanaIndexManagerBase<Impl>{std::move(impl)};
    });
}

#else  // SVS_RUNTIME_HAVE_LVQ_LEANVEC
// LeanVec storage kind is not supported in this build configuration
Status VamanaIndexLeanVec::
    build(VamanaIndex**, size_t, MetricType, StorageKind, size_t, const VamanaIndex::BuildParams&, const VamanaIndex::SearchParams&) noexcept {
    return Status(
        ErrorCode::NOT_IMPLEMENTED,
        "VamanaIndexLeanVec is not supported in this build configuration."
    );
}

Status VamanaIndexLeanVec::
    build(VamanaIndex**, size_t, MetricType, StorageKind, const LeanVecTrainingData*, const VamanaIndex::BuildParams&, const VamanaIndex::SearchParams&) noexcept {
    return Status(
        ErrorCode::NOT_IMPLEMENTED,
        "VamanaIndexLeanVec is not supported in this build configuration."
    );
}
#endif // SVS_RUNTIME_HAVE_LVQ_LEANVEC
#ifdef SVS_RUNTIME_ENABLE_PQ
Status VamanaIndexPQ::build(
    VamanaIndex** index,
    size_t dim,
    MetricType metric,
    const PQParameters& pq_params,
    const VamanaIndex::BuildParams& params,
    const VamanaIndex::SearchParams& default_search_params
) noexcept {
    using Impl = VamanaIndexPQImpl;
    *index = nullptr;
    return runtime_error_wrapper([&] {
        auto impl =
            std::make_unique<Impl>(dim, metric, pq_params, params, default_search_params);
        *index = new VamanaIndexManagerBase<Impl>{std::move(impl)};
    });
}

Status VamanaIndexPQ::build(
    VamanaIndex** index,
    size_t dim,
    MetricType metric,
    const PQParameters& pq_params,
    ThreadPoolInterface& pool,
    const VamanaIndex::BuildParams& params,
    const VamanaIndex::SearchParams& default_search_params
) noexcept {
    using Impl = VamanaIndexPQImpl;
    *index = nullptr;
    return runtime_error_wrapper([&] {
        auto impl = std::make_unique<Impl>(
            dim, metric, pq_params, params, default_search_params, pool
        );
        *index = new VamanaIndexManagerBase<Impl>{std::move(impl)};
    });
}

Status VamanaIndexPQ::load(
    VamanaIndex** index, std::istream& in, MetricType metric, PQTableType table_type
) noexcept {
    using Impl = VamanaIndexPQImpl;
    *index = nullptr;
    return runtime_error_wrapper([&] {
        *index = new VamanaIndexManagerBase<Impl>{Impl::load(in, metric, table_type)};
    });
}

Status VamanaIndexPQ::map_to_memory(
    VamanaIndex** index,
    void* data,
    size_t size,
    MetricType metric,
    PQTableType table_type,
    size_t* read_bytes
) noexcept {
    using Impl = VamanaIndexPQImpl;
    *index = nullptr;
    return runtime_error_wrapper([&] {
        auto sp = std::span(reinterpret_cast<char*>(data), size);
        auto impl = Impl::map_to_stream(
            std::make_unique<svs::io::ispanstream>(sp), metric, table_type
        );
        if (read_bytes) {
            *read_bytes = static_cast<size_t>(impl->get_mapped_stream()->tellg());
        }
        *index = new VamanaIndexManagerBase<Impl>{std::move(impl)};
    });
}

namespace {
// `runtime_error_wrapper` discards whatever its callable returns and reports success
// unless the callable throws; every validation below must throw `StatusException`
// instead of returning a `Status`, or a caller's invalid argument would be reported as
// `Status_Ok`.
template <typename Impl = VamanaIndexPQImpl>
VamanaIndexManagerBase<Impl>& as_pq_manager(VamanaIndex* index) {
    auto* mgr = dynamic_cast<VamanaIndexManagerBase<Impl>*>(index);
    if (mgr == nullptr) {
        throw StatusException{
            ErrorCode::INVALID_ARGUMENT, "index was not built by VamanaIndexPQ"};
    }
    return *mgr;
}
} // namespace

Status VamanaIndexPQ::get_codebook_id(VamanaIndex* index, uint64_t* id) noexcept {
    return runtime_error_wrapper([&] { *id = as_pq_manager(index).impl_->codebook_id(); });
}

Status VamanaIndexPQ::build_table(
    VamanaIndex* index,
    const float* query,
    size_t query_dim,
    uint64_t expected_codebook_id,
    std::vector<float>* table
) noexcept {
    return runtime_error_wrapper([&] {
        const auto& codebooks = as_pq_manager(index).impl_->codebooks();
        if (query_dim != codebooks.dimensions()) {
            throw StatusException{
                ErrorCode::INVALID_ARGUMENT,
                fmt::format(
                    "query_dim {} does not match the index dimensionality {}",
                    query_dim,
                    codebooks.dimensions()
                )};
        }
        svs::quantization::pq::check_codebook_id(codebooks, expected_codebook_id);
        pq_storage::dispatch_distance(
            as_pq_manager(index).impl_->metric_type(),
            [&](auto distance) {
                codebooks.build_table(
                    distance, std::span<const float>(query, query_dim), *table
                );
            }
        );
    });
}
#else  // SVS_RUNTIME_ENABLE_PQ
Status VamanaIndexPQ::
    build(VamanaIndex**, size_t, MetricType, const PQParameters&, const VamanaIndex::BuildParams&, const VamanaIndex::SearchParams&) noexcept {
    return Status(
        ErrorCode::NOT_IMPLEMENTED,
        "VamanaIndexPQ is not supported in this build configuration."
    );
}

Status VamanaIndexPQ::
    build(VamanaIndex**, size_t, MetricType, const PQParameters&, ThreadPoolInterface&, const VamanaIndex::BuildParams&, const VamanaIndex::SearchParams&) noexcept {
    return Status(
        ErrorCode::NOT_IMPLEMENTED,
        "VamanaIndexPQ is not supported in this build configuration."
    );
}

Status VamanaIndexPQ::load(VamanaIndex**, std::istream&, MetricType, PQTableType) noexcept {
    return Status(
        ErrorCode::NOT_IMPLEMENTED,
        "VamanaIndexPQ is not supported in this build configuration."
    );
}

Status VamanaIndexPQ::
    map_to_memory(VamanaIndex**, void*, size_t, MetricType, PQTableType, size_t*) noexcept {
    return Status(
        ErrorCode::NOT_IMPLEMENTED,
        "VamanaIndexPQ is not supported in this build configuration."
    );
}

Status VamanaIndexPQ::get_codebook_id(VamanaIndex*, uint64_t*) noexcept {
    return Status(
        ErrorCode::NOT_IMPLEMENTED,
        "VamanaIndexPQ is not supported in this build configuration."
    );
}

Status VamanaIndexPQ::
    build_table(VamanaIndex*, const float*, size_t, uint64_t, std::vector<float>*) noexcept {
    return Status(
        ErrorCode::NOT_IMPLEMENTED,
        "VamanaIndexPQ is not supported in this build configuration."
    );
}
#endif // SVS_RUNTIME_ENABLE_PQ
} // namespace runtime
} // namespace svs
