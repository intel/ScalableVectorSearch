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

#pragma once

#include "svs/runtime/vamana_index.h"

#include "svs_runtime_utils.h"

#ifdef SVS_RUNTIME_HAVE_LVQ_LEANVEC
#include "training_impl.h"
#endif

#include <svs/core/data.h>
#include <svs/core/distance.h>
#include <svs/core/graph.h>
#include <svs/core/io/memstream.h>
#include <svs/core/query_result.h>
#include <svs/extensions/vamana/scalar.h>
#include <svs/lib/file.h>
#include <svs/lib/float16.h>
#include <svs/lib/memory.h>
#include <svs/lib/scopeguard.h>
#include <svs/orchestrators/vamana.h>
#include <svs/quantization/scalar/scalar.h>

#include <algorithm>
#include <memory>
#include <variant>
#include <vector>

namespace svs {
namespace runtime {

// Vamana index implementation
class VamanaIndexImpl {
    using allocator_type = svs::lib::Allocator<float>;

  public:
    VamanaIndexImpl(
        size_t dim,
        MetricType metric,
        StorageKind storage_kind,
        const VamanaIndex::BuildParams& build_params,
        const VamanaIndex::SearchParams& default_search_params
    )
        : dim_{dim}
        , metric_type_{metric}
        , storage_kind_{storage_kind}
        , build_params_{build_params}
        , default_search_params_{default_search_params} {
        if (!storage::is_supported_storage_kind(storage_kind)) {
            throw StatusException{
                ErrorCode::INVALID_ARGUMENT,
                "The specified storage kind is not compatible with the "
                "VamanaIndex"};
        }
    }

    // As above, but the graph build that the first `add()` triggers runs on `pool`. `pool`
    // is borrowed until that `add()` returns; searches run on a runtime-owned pool.
    VamanaIndexImpl(
        size_t dim,
        MetricType metric,
        StorageKind storage_kind,
        const VamanaIndex::BuildParams& build_params,
        const VamanaIndex::SearchParams& default_search_params,
        ThreadPoolInterface& pool
    )
        : VamanaIndexImpl{dim, metric, storage_kind, build_params, default_search_params} {
        injected_pool_ = &pool;
    }

    virtual ~VamanaIndexImpl() = default;

    size_t size() const { return impl_ ? get_impl()->size() : 0; }

    size_t get_memory_usage() const {
        return impl_ ? get_impl()->get_memory_breakdown().total() : 0;
    }

    void get_memory_breakdown(MemoryBreakdown& out) const {
        if (!impl_) {
            out = MemoryBreakdown{};
            return;
        }

        auto breakdown = get_impl()->get_memory_breakdown();
        out.graph_bytes = breakdown.graph_bytes;
        out.data_bytes = breakdown.data_bytes;
        out.metadata_bytes = breakdown.metadata_bytes;
        out.reverse_edges_bytes = breakdown.reverse_edges_bytes;
    }

    size_t dimensions() const { return dim_; }

    MetricType metric_type() const { return metric_type_; }

    StorageKind get_storage_kind() const { return storage_kind_; }

    void add(const data::ConstSimpleDataView<float>& data) {
        if (!impl_) {
            // A failed build must drop the borrowed pool too: a retried add() would
            // otherwise run on it after the caller destroyed it.
            auto drop_pool =
                svs::lib::make_scope_guard([this]() noexcept { injected_pool_ = nullptr; });
            return init_impl(data);
        }

        throw StatusException{
            ErrorCode::INVALID_ARGUMENT,
            "Vamana index does not support adding points after initialization"};
    }

    void search(
        svs::QueryResultView<size_t> result,
        svs::data::ConstSimpleDataView<float> queries,
        const VamanaIndex::SearchParams* params = nullptr,
        IDFilter* filter = nullptr,
        IDGrouper* grouper = nullptr
    ) const {
        if (!impl_) {
            auto& dists = result.distances();
            std::fill(dists.begin(), dists.end(), Unspecify<float>());
            auto& inds = result.indices();
            std::fill(inds.begin(), inds.end(), Unspecify<size_t>());
            throw StatusException{ErrorCode::NOT_INITIALIZED, "Index not initialized"};
        }

        if (queries.size() == 0) {
            return;
        }

        const size_t k = result.n_neighbors();
        if (k == 0) {
            throw StatusException{ErrorCode::INVALID_ARGUMENT, "k must be greater than 0"};
        }

        auto sp = make_search_parameters(params);

        // Simple search
        if (filter == nullptr && grouper == nullptr) {
            get_impl()->search(result, queries, sp);
            return;
        }

        float filter_stop = 0.0f;
        bool filter_estimate_batch = true;
        if (params) {
            set_if_specified(filter_stop, params->filter_stop);
            set_if_specified(filter_estimate_batch, params->filter_estimate_batch);
        }

        // Filter applied inside the graph search; grouped search keeps the batch iterator.
        if (grouper == nullptr) {
            filtered_topk_search(
                *get_impl(),
                result,
                queries,
                sp,
                *filter,
                filter_stop,
                filter_estimate_batch,
                [](size_t) { return true; }
            );
            return;
        }

        auto old_sp = get_impl()->get_search_parameters();
        auto sp_restore = svs::lib::make_scope_guard([&]() noexcept {
            get_impl()->set_search_parameters(old_sp);
        });
        get_impl()->set_search_parameters(sp);
        const auto max_batch_size = get_impl()->size();

        // Pre-search filter sampling: estimate hit rate before graph traversal.
        size_t sampled = 0;
        size_t sample_hits = 0;
        const auto sws = sp.buffer_config_.get_search_window_size();
        const auto initial_batch_hint = std::max(k, sws);
        auto initial_batch_size = initial_batch_hint;
        if (filter != nullptr && filter_estimate_batch) {
            std::tie(sampled, sample_hits) = sample_filter_hits(
                *filter,
                max_batch_size,
                [](size_t) { return true; },
                sample_size_for_filter_stop(filter_stop)
            );
            if (should_stop_filtered_search(sampled, sample_hits, filter_stop)) {
                pad_empty_results(result, queries.size(), k);
                return;
            }
            initial_batch_size = predict_further_processing(
                sampled, sample_hits, k, initial_batch_hint, max_batch_size
            );
        }

        // Grouped search (optionally filtered)
        grouped_search(
            *get_impl(),
            result,
            queries,
            k,
            filter,
            filter_stop,
            *grouper,
            distance_closer(metric_type_),
            initial_batch_size,
            max_batch_size
        );
    }

    void range_search(
        svs::data::ConstSimpleDataView<float> queries,
        float radius,
        const ResultsAllocator& results,
        const VamanaIndex::SearchParams* params = nullptr,
        IDFilter* filter = nullptr,
        IDGrouper* grouper = nullptr
    ) const {
        // Primary-only LeanVec has no secondary data to correct the reduced-dimension
        // distances, so they cannot be compared against the radius.
        if (storage::is_leanvec_primary_only_storage(storage_kind_)) {
            throw StatusException{
                ErrorCode::NOT_IMPLEMENTED,
                "Range search is not supported for primary-only LeanVec storage"};
        }
        if (radius <= 0) {
            throw StatusException{
                ErrorCode::INVALID_ARGUMENT, "radius must be greater than 0"};
        }

        const size_t n = queries.size();
        if (n == 0) {
            return;
        }

        auto sp = make_search_parameters(params);
        auto old_sp = get_impl()->get_search_parameters();
        auto sp_restore = svs::lib::make_scope_guard([&]() noexcept {
            get_impl()->set_search_parameters(old_sp);
        });
        get_impl()->set_search_parameters(sp);

        // Using ResultHandler makes no sense due to it's complexity, overhead and
        // missed features; e.g. add_result() does not indicate whether result added
        // or not - we have to manually manage threshold comparison and id
        // selection.

        // Prepare output buffers
        std::vector<std::vector<svs::Neighbor<size_t>>> all_results(n);
        // Reserve space for allocation to avoid multiple reallocations
        // Use search_buffer_capacity as a heuristic
        const auto result_capacity = sp.buffer_config_.get_total_capacity();
        for (auto& res : all_results) {
            res.reserve(result_capacity);
        }

        auto compare = distance_closer(metric_type_);

        std::function<bool(size_t)> select = [](size_t) { return true; };
        if (filter != nullptr) {
            select = [&](size_t id) { return filter->is_member(id); };
        }

        // Set iterator batch size to search window size
        auto batch_size = sp.buffer_config_.get_search_window_size();
        // Ensure batch size is at least 10 to avoid excessive overhead of small batches
        batch_size = std::max(batch_size, size_t(10));

        auto range_search_closure = [&](const auto& range, uint64_t SVS_UNUSED(tid)) {
            for (auto i : range) {
                // For every query
                auto query = queries.get_datum(i);

                auto iterator = get_impl()->batch_iterator(query);
                GroupedBest<svs::Neighbor<size_t>> grouped(
                    grouper != nullptr ? result_capacity : 0
                );
                bool in_range = true;

                do {
                    iterator.next(batch_size);
                    for (auto& neighbor : iterator.results()) {
                        // SVS comparator functor returns true if the first distance
                        // is 'closer' than the second one
                        in_range = compare(neighbor.distance(), radius);
                        if (in_range) {
                            // Selective search with IDSelector
                            if (select(neighbor.id())) {
                                if (grouper != nullptr) {
                                    grouped.offer(
                                        neighbor, grouper->get_group(neighbor.id()), compare
                                    );
                                } else {
                                    all_results[i].push_back(neighbor);
                                }
                            }
                        } else {
                            // Since iterator.results() are ordered by distance, we
                            // can stop processing
                            break;
                        }
                    }
                } while (in_range && !iterator.done());

                if (grouper != nullptr) {
                    all_results[i] = grouped.take();
                }
            }
        };

        auto threadpool = default_threadpool();

        parallel_for_rethrow(
            threadpool, svs::threads::StaticPartition{n}, range_search_closure
        );

        // Allocate output
        std::vector<size_t> result_counts(n);
        std::transform(
            all_results.begin(),
            all_results.end(),
            result_counts.begin(),
            [](const auto& res) { return res.size(); }
        );
        auto results_storage = results(result_counts);

        // Fill in results
        for (size_t q = 0, ofs = 0; q < n; ++q) {
            for (const auto& [id, distance] : all_results[q]) {
                results_storage.labels[ofs] = id;
                results_storage.distances[ofs] = distance;
                ofs++;
            }
        }
    }

    double get_distance(size_t id, std::span<const float> query) const {
        if (!impl_) {
            throw StatusException{ErrorCode::NOT_INITIALIZED, "Index not initialized"};
        }
        return get_impl()->get_distance(id, query);
    }

    void reconstruct_at(svs::data::SimpleDataView<float> dst, std::span<const size_t> ids) {
        if (!impl_) {
            throw StatusException{ErrorCode::NOT_INITIALIZED, "Index not initialized"};
        }
        std::vector<uint64_t> id_vec(ids.begin(), ids.end());
        get_impl()->reconstruct_at(dst, std::span<const uint64_t>{id_vec});
    }

    void reset() { impl_.reset(); }

    void save(std::ostream& out) const { get_impl()->save(out); }

  protected:
    // Utility functions
    svs::Vamana* get_impl() const {
        if (!impl_) {
            throw StatusException{ErrorCode::NOT_INITIALIZED, "Index not initialized"};
        }
        return impl_.get();
    }

    svs::index::vamana::VamanaBuildParameters vamana_build_parameters() const {
        svs::index::vamana::VamanaBuildParameters result;
        set_if_specified(result.alpha, build_params_.alpha);
        set_if_specified(result.graph_max_degree, build_params_.graph_max_degree);
        set_if_specified(result.window_size, build_params_.construction_window_size);
        set_if_specified(
            result.max_candidate_pool_size, build_params_.max_candidate_pool_size
        );
        set_if_specified(result.prune_to, build_params_.prune_to);
        if (is_specified(build_params_.use_full_search_history)) {
            result.use_full_search_history =
                build_params_.use_full_search_history.is_enabled();
        }
        return result;
    }

    svs::index::vamana::VamanaSearchParameters
    make_search_parameters(const VamanaIndex::SearchParams* params) const {
        if (!impl_) {
            throw StatusException{ErrorCode::NOT_INITIALIZED, "Index not initialized"};
        }

        // Copy default search parameters
        auto search_params = default_search_params_;
        // Update with user-specified parameters
        if (params) {
            set_if_specified(search_params.search_window_size, params->search_window_size);
            set_if_specified(
                search_params.search_buffer_capacity, params->search_buffer_capacity
            );
            set_if_specified(search_params.prefetch_lookahead, params->prefetch_lookahead);
            set_if_specified(search_params.prefetch_step, params->prefetch_step);
        }

        // Get current search parameters from the index
        auto result = impl_->get_search_parameters();
        // Update with specified parameters
        if (is_specified(search_params.search_window_size)) {
            if (is_specified(search_params.search_buffer_capacity)) {
                result.buffer_config(
                    {search_params.search_window_size, search_params.search_buffer_capacity}
                );
            } else {
                result.buffer_config(search_params.search_window_size);
            }
        } else if (is_specified(search_params.search_buffer_capacity)) {
            result.buffer_config(search_params.search_buffer_capacity);
        }

        set_if_specified(result.prefetch_lookahead_, search_params.prefetch_lookahead);
        set_if_specified(result.prefetch_step_, search_params.prefetch_step);

        return result;
    }

    template <typename Tag, typename... StorageArgs>
    static svs::Vamana* build_impl(
        Tag&& tag,
        MetricType metric,
        const index::vamana::VamanaBuildParameters& parameters,
        const svs::data::ConstSimpleDataView<float>& data,
        svs::threads::ThreadPoolHandle threadpool,
        StorageArgs&&... storage_args
    ) {
        using storage_alloc_t = typename Tag::allocator_type;
        auto allocator = storage::make_allocator<storage_alloc_t>();

        auto storage = make_storage(
            std::forward<Tag>(tag),
            data,
            threadpool,
            allocator,
            std::forward<StorageArgs>(storage_args)...
        );

        svs::DistanceDispatcher distance_dispatcher(to_svs_distance(metric));
        return distance_dispatcher([&](auto&& distance) {
            return new svs::Vamana(svs::Vamana::build<float>(
                parameters,
                std::move(storage),
                std::forward<decltype(distance)>(distance),
                std::move(threadpool)
            ));
        });
    }

    virtual void init_impl(const data::ConstSimpleDataView<float>& data) {
        impl_.reset(storage::dispatch_storage_kind<allocator_type>(
            get_storage_kind(),
            [&](auto&& tag, const data::ConstSimpleDataView<float>& data) {
                using Tag = std::decay_t<decltype(tag)>;
                return build_impl(
                    std::forward<Tag>(tag),
                    this->metric_type_,
                    this->vamana_build_parameters(),
                    data,
                    this->make_build_threadpool()
                );
            },
            data
        ));
        release_build_threadpool();
        get_impl()->set_search_parameters(make_search_parameters(&default_search_params_));
    }

    // Constructor used during loading
    VamanaIndexImpl(
        std::unique_ptr<svs::Vamana>&& impl,
        MetricType metric,
        StorageKind storage_kind,
        std::unique_ptr<std::istream> mapped_stream = nullptr
    )
        : dim_{0}
        , metric_type_{metric}
        , storage_kind_{storage_kind}
        , build_params_{}
        , default_search_params_{}
        , impl_{std::move(impl)}
        , mapped_stream_{std::move(mapped_stream)} {
        if (impl_) {
            dim_ = impl_->dimensions();
            const auto& buffer_config = impl_->get_search_parameters().buffer_config_;
            default_search_params_ = {
                buffer_config.get_search_window_size(), buffer_config.get_total_capacity()};
            build_params_ = VamanaIndex::BuildParams{
                impl_->get_graph_max_degree(),
                impl_->get_prune_to(),
                impl_->get_alpha(),
                impl_->get_construction_window_size(),
                impl_->get_max_candidates(),
                impl_->get_full_search_history()};
        }
    }

    template <StorageKind Kind, typename Alloc, typename... Args>
    static svs::Vamana* load_impl_t(
        storage::StorageType<Kind, Alloc>&& SVS_UNUSED(tag),
        std::istream& stream,
        MetricType metric,
        Args&&... args
    ) {
        if constexpr (!storage::is_supported_storage_kind_v<Kind>) {
            throw StatusException(
                ErrorCode::NOT_IMPLEMENTED, "Requested storage kind is not supported"
            );
        } else {
            using storage_type = storage::StorageType_t<Kind, Alloc>;
            auto threadpool = default_threadpool();

            return new svs::Vamana(svs::Vamana::assemble<float>(
                stream,
                svs::StreamLoader<svs::Vamana::default_graph_type<storage_type>>{},
                svs::make_stream_loader<storage_type>(std::forward<Args>(args)...),
                to_svs_distance(metric),
                std::move(threadpool)
            ));
        }
    }

  public:
    static VamanaIndexImpl*
    load(std::istream& stream, MetricType metric, StorageKind storage_kind) {
        return storage::dispatch_storage_kind<allocator_type>(
            storage_kind,
            [&](auto&& tag, std::istream& stream, MetricType metric) {
                using Tag = std::decay_t<decltype(tag)>;
                std::unique_ptr<svs::Vamana> impl{
                    load_impl_t(std::forward<Tag>(tag), stream, metric)};

                return new VamanaIndexImpl(std::move(impl), metric, storage_kind);
            },
            stream,
            metric
        );
    }

    static VamanaIndexImpl* map_to_stream(
        std::unique_ptr<std::istream>&& in, MetricType metric, StorageKind storage_kind
    ) {
        using map_allocator_type = svs::io::MemoryStreamAllocator<float>;
        if (!svs::io::is_memory_stream(*in)) {
            throw StatusException{
                ErrorCode::INVALID_ARGUMENT, "Provided stream is not a memory stream"};
        }
        return storage::dispatch_storage_kind<map_allocator_type>(
            storage_kind,
            [&](auto&& tag, std::unique_ptr<std::istream>&& in, MetricType metric) {
                using Tag = std::decay_t<decltype(tag)>;
                auto impl = load_impl_t(
                    std::forward<Tag>(tag), *in, metric, map_allocator_type{*in}
                );
                return new VamanaIndexImpl(
                    std::unique_ptr<svs::Vamana>{impl}, metric, storage_kind, std::move(in)
                );
            },
            std::move(in),
            metric
        );
    }

    std::istream* get_mapped_stream() const { return mapped_stream_.get(); }

    // Data members
  protected:
    size_t dim_;
    MetricType metric_type_;
    StorageKind storage_kind_;
    VamanaIndex::BuildParams build_params_;
    VamanaIndex::SearchParams default_search_params_;
    std::unique_ptr<svs::Vamana> impl_;
    std::unique_ptr<std::istream> mapped_stream_;
    // Borrowed from the caller; non-null only until the graph build that uses it is done.
    ThreadPoolInterface* injected_pool_ = nullptr;

    svs::threads::ThreadPoolHandle make_build_threadpool() const {
        if (injected_pool_ != nullptr) {
            return svs::threads::ThreadPoolHandle(InjectedThreadPool(*injected_pool_));
        }
        return default_threadpool();
    }

    // `Vamana::build` keeps its build pool for searches; left on the borrowed pool, every
    // later search would run on the caller's pool, a use-after-free once it is destroyed.
    void release_build_threadpool() {
        if (injected_pool_ != nullptr) {
            get_impl()->set_threadpool(default_threadpool());
            injected_pool_ = nullptr;
        }
    }
};

#ifdef SVS_RUNTIME_HAVE_LVQ_LEANVEC
struct VamanaIndexLeanVecImpl : public VamanaIndexImpl {
    using LeanVecMatricesType = LeanVecTrainingDataImpl::LeanVecMatricesType;
    using allocator_type = svs::lib::Allocator<std::byte>;

    VamanaIndexLeanVecImpl(
        std::unique_ptr<svs::Vamana>&& impl, MetricType metric, StorageKind storage_kind
    )
        : VamanaIndexImpl{std::move(impl), metric, storage_kind}
        , leanvec_dims_{0}
        , leanvec_matrices_{std::nullopt} {
        check_storage_kind(storage_kind);
    }

    VamanaIndexLeanVecImpl(
        size_t dim,
        MetricType metric,
        StorageKind storage_kind,
        const LeanVecTrainingDataImpl& training_data,
        const VamanaIndex::BuildParams& params,
        const VamanaIndex::SearchParams& default_search_params
    )
        : VamanaIndexImpl{dim, metric, storage_kind, params, default_search_params}
        , leanvec_dims_{training_data.get_leanvec_dims()}
        , leanvec_matrices_{training_data.get_leanvec_matrices()} {
        check_storage_kind(storage_kind);
    }

    VamanaIndexLeanVecImpl(
        size_t dim,
        MetricType metric,
        StorageKind storage_kind,
        size_t leanvec_dims,
        const VamanaIndex::BuildParams& params,
        const VamanaIndex::SearchParams& default_search_params
    )
        : VamanaIndexImpl{dim, metric, storage_kind, params, default_search_params}
        , leanvec_dims_{leanvec_dims}
        , leanvec_matrices_{std::nullopt} {
        check_storage_kind(storage_kind);
    }

    template <typename F, typename... Args>
    static auto dispatch_leanvec_storage_kind(StorageKind kind, F&& f, Args&&... args) {
        switch (kind) {
            case StorageKind::LeanVec4x4:
                return f(
                    storage::StorageType<StorageKind::LeanVec4x4, allocator_type>{},
                    std::forward<Args>(args)...
                );
            case StorageKind::LeanVec4x8:
                return f(
                    storage::StorageType<StorageKind::LeanVec4x8, allocator_type>{},
                    std::forward<Args>(args)...
                );
            case StorageKind::LeanVec8x8:
                return f(
                    storage::StorageType<StorageKind::LeanVec8x8, allocator_type>{},
                    std::forward<Args>(args)...
                );
            case StorageKind::LeanVecLVQ4PrimaryOnly:
                return f(
                    storage::
                        StorageType<StorageKind::LeanVecLVQ4PrimaryOnly, allocator_type>{},
                    std::forward<Args>(args)...
                );
            case StorageKind::LeanVecLVQ8PrimaryOnly:
                return f(
                    storage::
                        StorageType<StorageKind::LeanVecLVQ8PrimaryOnly, allocator_type>{},
                    std::forward<Args>(args)...
                );
            default:
                throw StatusException{
                    ErrorCode::INVALID_ARGUMENT, "SVS LeanVec storage kind required"};
        }
    }

    void init_impl(const data::ConstSimpleDataView<float>& data) override {
        assert(storage::is_leanvec_storage(this->storage_kind_));
        impl_.reset(dispatch_leanvec_storage_kind(
            this->storage_kind_,
            [&](auto&& tag, const data::ConstSimpleDataView<float>& data) {
                using Tag = std::decay_t<decltype(tag)>;
                return VamanaIndexImpl::build_impl(
                    std::forward<Tag>(tag),
                    this->metric_type_,
                    this->vamana_build_parameters(),
                    data,
                    this->make_build_threadpool(),
                    leanvec_dims_,
                    leanvec_matrices_
                );
            },
            data
        ));
        release_build_threadpool();
        impl_->set_search_parameters(make_search_parameters(&default_search_params_));
    }

  protected:
    size_t leanvec_dims_;
    std::optional<LeanVecMatricesType> leanvec_matrices_;

    StorageKind check_storage_kind(StorageKind kind) {
        if (!storage::is_leanvec_storage(kind)) {
            throw StatusException(
                ErrorCode::INVALID_ARGUMENT, "SVS LeanVec storage kind required"
            );
        }
        if (!svs::detail::lvq_leanvec_enabled()) {
            throw StatusException(
                ErrorCode::NOT_IMPLEMENTED,
                "LeanVec storage kind requested but not supported by CPU"
            );
        }
        return kind;
    }
};
#endif // SVS_RUNTIME_HAVE_LVQ_LEANVEC

} // namespace runtime
} // namespace svs
