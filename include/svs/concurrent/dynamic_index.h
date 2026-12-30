/*
 * Copyright 2023 Intel Corporation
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

// stdlib
#include <algorithm>
#include <atomic>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <ranges>
#include <set>
#include <shared_mutex>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

// Include the flat index to spin-up exhaustive searches on demand.
#include "svs/index/flat/flat.h"

// svs
#include "svs/concepts/distance.h"
#include "svs/concurrent/consolidate.h"
#include "svs/concurrent/dynamic_search_buffer.h"
#include "svs/concurrent/graph.h"
#include "svs/concurrent/greedy_search.h"
#include "svs/concurrent/vamana_build.h"
#include "svs/core/data.h"
#include "svs/core/distance.h"
#include "svs/core/loading.h"
#include "svs/core/logging.h"
#include "svs/core/medioid.h"
#include "svs/core/query_result.h"
#include "svs/core/recall.h"
#include "svs/core/translation.h"
#include "svs/index/vamana/dynamic_index.h"
#include "svs/index/vamana/index.h"
#include "svs/lib/algorithms.h"
#include "svs/lib/boundscheck.h"
#include "svs/lib/misc.h"
#include "svs/lib/neighbor.h"
#include "svs/lib/preprocessor.h"
#include "svs/lib/scopeguard.h"
#include "svs/lib/segmented_vector.h"
#include "svs/lib/threads.h"

#include "tsl/robin_set.h"

namespace svs::index::vamana::concurrent {

namespace detail {
// Monotonically pull an atomic down to `value` if it is currently larger.
inline void atomic_min(std::atomic<size_t>& target, size_t value) {
    size_t prev = target.load(std::memory_order_relaxed);
    while (value < prev &&
           !target.compare_exchange_weak(
               prev, value, std::memory_order_acq_rel, std::memory_order_relaxed
           )) {
        // prev reloaded by compare_exchange_weak on failure.
    }
}

// Monotonically push an atomic up to `value` if it is currently smaller.
inline void atomic_max(std::atomic<size_t>& target, size_t value) {
    size_t prev = target.load(std::memory_order_relaxed);
    while (value > prev &&
           !target.compare_exchange_weak(
               prev, value, std::memory_order_acq_rel, std::memory_order_relaxed
           )) {
        // prev reloaded by compare_exchange_weak on failure.
    }
}
} // namespace detail

// Forward declaration
template <typename Index, typename QueryType> class BatchIterator;
template <graphs::MemoryGraph Graph, typename Data, typename Dist>
class MultiMutableVamanaIndex;

/////
///// MutableVamanaIndex
/////

///
/// Metadata tracking the state of a particular data index.
/// The following states have the given meaning for their corresponding slot:
///
/// * Valid: Valid and present in the associated dataset.
/// * Deleted: Exists in the associated dataset, but should be considered as "deleted"
/// and not returned from any search algorithms.
/// * Empty: Non-existent and unreachable from standard entry points.
///
/// Only used for `MutableVamanaIndex`.
///
enum class SlotMetadata : uint8_t {
    Empty = 0x00,
    Valid = 0x01,
    Deleted = 0x02,
    // Reserved by an in-flight add_points
    Pending = 0x04,
    // A repair has claimed the slot and is removing its incoming edges.
    Consolidating = 0x05,
    // Keep the row intact until its owner has restored its outgoing route.
    RollingBack = 0x06,
};

template <SlotMetadata Metadata> inline constexpr std::string_view name();
template <> inline constexpr std::string_view name<SlotMetadata::Empty>() {
    return "Empty";
}
template <> inline constexpr std::string_view name<SlotMetadata::Valid>() {
    return "Valid";
}
template <> inline constexpr std::string_view name<SlotMetadata::Deleted>() {
    return "Deleted";
}
template <> inline constexpr std::string_view name<SlotMetadata::Pending>() {
    return "Pending";
}
template <> inline constexpr std::string_view name<SlotMetadata::Consolidating>() {
    return "Consolidating";
}
template <> inline constexpr std::string_view name<SlotMetadata::RollingBack>() {
    return "RollingBack";
}

// clang-format off
inline constexpr std::string_view name(SlotMetadata metadata) {
    #define SVS_SWITCH_RETURN(x) case x: { return name<x>(); }
    switch (metadata) {
        SVS_SWITCH_RETURN(SlotMetadata::Empty)
        SVS_SWITCH_RETURN(SlotMetadata::Valid)
        SVS_SWITCH_RETURN(SlotMetadata::Deleted)
        SVS_SWITCH_RETURN(SlotMetadata::Pending)
        SVS_SWITCH_RETURN(SlotMetadata::Consolidating)
        SVS_SWITCH_RETURN(SlotMetadata::RollingBack)
    }
    #undef SVS_SWITCH_RETURN
    throw ANNEXCEPTION("Unreachable!");
}
// clang-format on

/// Outcome of `replace_external_id`.
enum class ReplaceExternalIdResult : uint8_t {
    Ok,
    OldIdMissing,
    NewIdExists,
};

inline constexpr size_t no_external_id =
    type_traits::sentinel_v<Neighbor<size_t>, std::less<>>.id();

class ValidBuilder {
  public:
    ValidBuilder(const lib::SegmentedVector<SlotMetadata>& status)
        : status_{status} {}

    template <typename I>
    constexpr PredicatedSearchNeighbor<I> operator()(I i, float distance) const {
        // A neighbor is returnable only if its slot is Valid. Deleted slots
        // must be skipped; Pending slots are reserved by an in-flight add and
        // their vectors/edges are not yet fully published. Empty slots should
        // never be reached via a valid edge, but we defend anyway.
        bool invalid =
            std::atomic_ref<SlotMetadata>(const_cast<SlotMetadata&>(getindex(status_, i)))
                .load(std::memory_order_acquire) != SlotMetadata::Valid;
        // This neighbor should be skipped if the metadata corresponding to the given index
        // marks this slot as deleted.
        return PredicatedSearchNeighbor<I>(i, distance, !invalid);
    }

  private:
    const lib::SegmentedVector<SlotMetadata>& status_;
};

// The index whose user filter runs on this thread, so re-entering it fails fast.
inline thread_local const void* filtering_index = nullptr;

struct FilterScope {
    explicit FilterScope(const void* index)
        : previous_{filtering_index} {
        filtering_index = index;
    }
    ~FilterScope() { filtering_index = previous_; }
    const void* previous_;
};

inline void check_not_in_filter(const void* index) {
    if (filtering_index == index) {
        throw ANNEXCEPTION("filter must not call into the same index");
    }
}

// Separate template so the regular search compiles without any filter check.
template <typename Filter> class FilteredValidBuilder {
  public:
    FilteredValidBuilder(
        const lib::SegmentedVector<SlotMetadata>& status,
        const ConcurrentIDTranslator& translator,
        const Filter& filter,
        const void* owner
    )
        : status_{status}
        , translator_{translator}
        , filter_{filter}
        , owner_{owner} {}

    template <typename I>
    PredicatedSearchNeighbor<I> operator()(I i, float distance) const {
        bool valid =
            std::atomic_ref<SlotMetadata>(const_cast<SlotMetadata&>(getindex(status_, i)))
                .load(std::memory_order_acquire) == SlotMetadata::Valid;
        if (valid) {
            // No lock: ConcurrentIDTranslator reads internal->external against one writer.
            const size_t external = translator_.get_external_or(i, no_external_id);
            // An erased slot has no external id and fails.
            FilterScope scope{owner_};
            valid = external != no_external_id && filter_(external);
        }
        return PredicatedSearchNeighbor<I>(i, distance, valid);
    }

  private:
    const lib::SegmentedVector<SlotMetadata>& status_;
    const ConcurrentIDTranslator& translator_;
    const Filter& filter_;
    const void* owner_;
};

template <graphs::MemoryGraph Graph, typename Data, typename Dist>
class MutableVamanaIndex {
    friend class MultiMutableVamanaIndex<Graph, Data, Dist>;
    template <typename, typename> friend class BatchIterator;

  public:
    // Traits
    static constexpr bool supports_insertions = true;
    static constexpr bool supports_deletions = true;
    static constexpr bool supports_saving = true;
    static constexpr bool needs_id_translation = true;
    static constexpr bool saves_slot_status = true;

    // Type Aliases
    using Idx = typename Graph::index_type;
    using internal_id_type = Idx;
    using external_id_type = size_t;
    using value_type = typename Data::value_type;
    using const_value_type = typename Data::const_value_type;
    static constexpr size_t extent = Data::extent;

    // No routing anchor exists.
    static constexpr Idx NO_ENTRY = std::numeric_limits<Idx>::max();

    using distance_type = Dist;
    using search_buffer_type = MutableBuffer<Idx, distance::compare_t<Dist>>;

    using graph_type = Graph;
    using data_type = Data;
    using entry_point_type = std::vector<Idx>;
    /// The type of the configurable search parameters.
    using search_parameters_type = VamanaSearchParameters;
    using inner_scratch_type =
        svs::tag_t<extensions::single_search_setup>::result_t<Data, Dist>;
    using scratchspace_type = SearchScratchspace<search_buffer_type, inner_scratch_type>;

    // Members
  private:
    // Invariants:
    // * The ID translator should track only valid IDs.
    // TODO:
    // * Maybe merge some of the `status` metadata tracker with the IDTranslator to reduce
    //   memory requirements. There are probably some bits we can reclaim there to
    //   facilitate that.

    graph_type graph_;
    data_type data_;
    entry_point_type entry_point_;
    // Grow-stable per-slot metadata: search reads status_[i] lock-free via ValidBuilder
    // while a concurrent add_points grows it. See svs/lib/segmented_vector.h.
    lib::SegmentedVector<SlotMetadata> status_;
    // a lower bound such that the append path scans for Empty slots starting here.
    std::unique_ptr<std::atomic<size_t>> first_empty_{
        std::make_unique<std::atomic<size_t>>(0)};
    ConcurrentIDTranslator translator_;
    // Count of Valid slots. Maintained atomically in add_points/delete_entry.
    // Wrapped in unique_ptr because std::atomic is not movable.
    std::unique_ptr<std::atomic<size_t>> num_valid_{
        std::make_unique<std::atomic<size_t>>(0)};
    // Sum of the Valid vectors plus the vectors of deleted_ids_, as reconstruct_accessor
    // returns them, so a deleted anchor's successor needs no pass over the data.
    // valid_sum_mutex_ is a leaf lock.
    std::vector<double> valid_sum_;
    std::unique_ptr<std::mutex> valid_sum_mutex_{std::make_unique<std::mutex>()};
    // Every Deleted or Empty slot belongs to one log. Compaction subtracts only
    // deleted_ids_ because valid_sum_ already excludes the slots in empty_ids_.
    std::vector<Idx> deleted_ids_;
    std::vector<Idx> empty_ids_;
    // Slots of in-flight adds. empty_ids_ has room to log them all if the adds fail.
    size_t reserved_ids_ = 0;
    // Leaf lock for the logs and reserved_ids_.
    std::unique_ptr<std::mutex> changed_ids_mutex_{std::make_unique<std::mutex>()};
    // A rollback needs a stable set of reclaimed rows while it follows reverse edges.
    std::unique_ptr<std::mutex> rollback_mutex_{std::make_unique<std::mutex>()};
    // Protects translator access: exclusive for writes (add/consolidate/compact), shared
    // for external->internal reads and traversals. Internal->external reads take no lock.
    // Wrapped in unique_ptr for movability.
    std::unique_ptr<std::shared_mutex> translator_mutex_{
        std::make_unique<std::shared_mutex>()};
    // Initialized single-vector insertions that may not yet have an incoming edge.
    tsl::robin_set<Idx> pending_insertions_;
    std::unique_ptr<std::shared_mutex> pending_insertions_mutex_{
        std::make_unique<std::shared_mutex>()};
    // Reserves slot ownership against compact(). Search and the other readers
    // (get_distance/reconstruct_at/batch-iterator) hold this shared so that
    // compact()'s shrink — which frees trailing segments of the grow-stable
    // containers — drains in-flight readers before destroying storage.
    // Writers (add_points, delete_entries, consolidate) also hold it shared;
    // compact() holds it exclusive.
    //
    // Lock acquisition order across the codebase:
    //   save_gatekeeper_ -> save_mutex_ -> compact_gatekeeper_ -> compact_mutex_
    //   (never reversed)
    //   compact_mutex_ -> slot_alloc_mutex_   (never reversed)
    //   compact_mutex_ -> translator_mutex_   (never reversed)
    //   compact_mutex_ -> rollback_mutex_ -> translator_mutex_ (commit only)
    // slot_alloc_mutex_ and translator_mutex_ are never held simultaneously
    // (add_points takes them sequentially), so they have no relative order.
    std::unique_ptr<std::shared_mutex> compact_mutex_{
        std::make_unique<std::shared_mutex>()};
    // Once compaction owns this gate, new shared users cannot delay its
    // storage lock. Readers hold the gate only while acquiring compact_mutex_.
    std::unique_ptr<std::shared_mutex> compact_gatekeeper_{
        std::make_unique<std::shared_mutex>()};
    // Iterators check this under compact_mutex_ before reusing cached internal IDs.
    size_t compaction_epoch_ = 0;
    // Outermost lock. Writers (add_points, delete_entries, consolidate, compact,
    // replace_external_id) hold it shared; save() holds it exclusive. Searches never take
    // it.
    std::unique_ptr<std::shared_mutex> save_mutex_{std::make_unique<std::shared_mutex>()};
    // Once save() owns this gate, new writers cannot keep it waiting on save_mutex_.
    std::unique_ptr<std::shared_mutex> save_gatekeeper_{
        std::make_unique<std::shared_mutex>()};
    // Writer-only mutex serializing slot allocation in add_points
    std::unique_ptr<std::mutex> slot_alloc_mutex_{std::make_unique<std::mutex>()};

    // Thread local data structures.
    distance_type distance_;
    threads::ThreadPoolHandle threadpool_;
    lib::ReadWriteProtected<VamanaSearchParameters> search_parameters_;

    // Configurations
    size_t construction_window_size_;
    size_t max_candidates_;
    size_t prune_to_;
    float alpha_ = 1.2;
    bool use_full_search_history_ = true;

    // Construction parameters
    VamanaBuildParameters build_parameters_{};

    // SVS logger for per index logging
    svs::logging::logger_ptr logger_;

    // Methods
    // Constructors
    struct DeferReverseEdgesTag {};
    // Private constructor which defers the reverse edges building in the graph.
    template <typename ExternalIds, typename ThreadPoolProto>
    MutableVamanaIndex(
        DeferReverseEdgesTag,
        Graph graph,
        Data data,
        Idx entry_point,
        Dist distance_function,
        const ExternalIds& external_ids,
        ThreadPoolProto threadpool_proto,
        // Optional logger parameter
        svs::logging::logger_ptr logger = svs::logging::get()
    )
        : graph_{std::move(graph)}
        , data_{std::move(data)}
        , entry_point_{data_.size() == 0 ? NO_ENTRY : entry_point}
        , status_(data_.size(), SlotMetadata::Valid)
        , first_empty_{std::make_unique<std::atomic<size_t>>(data_.size())}
        , translator_()
        , num_valid_{std::make_unique<std::atomic<size_t>>(data_.size())}
        , distance_{std::move(distance_function)}
        , threadpool_{threads::as_threadpool(std::move(threadpool_proto))}
        , search_parameters_{vamana::construct_default_search_parameters(data_)}
        , construction_window_size_{2 * graph_.max_degree()}
        // Ctor accept logger in parameter
        , logger_{std::move(logger)} {
        if (graph_.n_nodes() != data_.size()) {
            throw ANNEXCEPTION("Graph node count does not match data size");
        }
        if (graph_.n_nodes() != external_ids.size()) {
            throw ANNEXCEPTION("Graph node count does not match external IDs size");
        }
        translator_.insert(external_ids, threads::UnitRange<Idx>(0, external_ids.size()));
        init_valid_sum();
    }

  public:
    template <typename ExternalIds, typename ThreadPoolProto>
    MutableVamanaIndex(
        Graph graph,
        Data data,
        Idx entry_point,
        Dist distance_function,
        const ExternalIds& external_ids,
        ThreadPoolProto threadpool_proto,
        // Optional logger parameter
        svs::logging::logger_ptr logger = svs::logging::get()
    )
        : MutableVamanaIndex{
              DeferReverseEdgesTag{},
              std::move(graph),
              std::move(data),
              entry_point,
              std::move(distance_function),
              external_ids,
              std::move(threadpool_proto),
              std::move(logger)} {
        graph_.enable_reverse_edges();
        graph_.rebuild_reverse_edges(threadpool_);
    }

    ///
    /// Build the graph into ``graph`` starting from ``entry_point``.
    ///
    template <typename ExternalIds, typename ThreadPoolProto>
    MutableVamanaIndex(
        const VamanaBuildParameters& parameters,
        Graph graph,
        Data data,
        Dist distance_function,
        const ExternalIds& external_ids,
        ThreadPoolProto threadpool_proto,
        // Optional logger parameter
        svs::logging::logger_ptr logger = svs::logging::get()
    )
        : MutableVamanaIndex{
              DeferReverseEdgesTag{},
              std::move(graph),
              std::move(data),
              NO_ENTRY,
              std::move(distance_function),
              external_ids,
              std::move(threadpool_proto),
              std::move(logger)} {
        if (graph_.n_nodes() != data_.size()) {
            throw ANNEXCEPTION("Wrong sizes!");
        }
        build_parameters_ = parameters;
        // Verify and set defaults before using the parameters to set other member
        // variables.
        verify_and_set_default_index_parameters(build_parameters_, distance_);

        if (build_parameters_.graph_max_degree != graph_.max_degree()) {
            throw ANNEXCEPTION(
                "Graph max degree does not match the build parameters' max degree!"
            );
        }
        alpha_ = build_parameters_.alpha;
        construction_window_size_ = build_parameters_.window_size;
        max_candidates_ = build_parameters_.max_candidate_pool_size;
        prune_to_ = build_parameters_.prune_to;
        use_full_search_history_ = build_parameters_.use_full_search_history;

        // An empty index has no medoid and no graph-construction work.
        if (data_.size() == 0) {
            graph_.enable_reverse_edges();
            return;
        }
        entry_point_[0] =
            lib::narrow_cast<Idx>(extensions::compute_entry_point(data_, threadpool_));

        // Perform graph construction.
        auto sp = get_search_parameters();
        auto prefetch_parameters =
            GreedySearchPrefetchParameters{sp.prefetch_lookahead_, sp.prefetch_step_};
        auto builder = VamanaBuilder(
            graph_,
            data_,
            distance_,
            build_parameters_,
            threadpool_,
            prefetch_parameters,
            logger_
        );
        builder.construct(1.0f, entry_point_[0], logging::Level::Trace, logger_);
        builder.construct(
            build_parameters_.alpha, entry_point_[0], logging::Level::Trace, logger_
        );

        graph_.enable_reverse_edges();
        graph_.rebuild_reverse_edges(threadpool_);
    }

    ///
    /// Build a graph from scratch.
    ///
    template <typename ExternalIds, typename ThreadPoolProto>
    MutableVamanaIndex(
        const VamanaBuildParameters& parameters,
        Data data,
        const ExternalIds& external_ids,
        Dist distance_function,
        ThreadPoolProto threadpool_proto,
        svs::logging::logger_ptr logger = svs::logging::get()
    )
        : MutableVamanaIndex{
              parameters,
              Graph{data.size(), parameters.graph_max_degree},
              std::move(data),
              std::move(distance_function),
              external_ids,
              std::move(threadpool_proto),
              std::move(logger)} {}

    /// @brief Post re-load / copy constructor; the state may contain holes.
    ///
    /// Preconditions
    ///
    /// * data.size() == graph.n_nodes() == status.size().
    /// * ``status`` contains only ``Valid``, ``Deleted`` and ``Empty`` slots.
    /// * ``translator`` maps every ``Valid`` slot and no ``Empty`` slot of ``status``.
    template <threads::ThreadPool Pool>
    MutableVamanaIndex(
        const VamanaIndexParameters& config,
        data_type data,
        graph_type graph,
        const Dist& distance_function,
        const std::vector<SlotMetadata>& status,
        IDTranslator translator,
        Pool threadpool,
        svs::logging::logger_ptr logger = svs::logging::get()
    )
        : graph_{std::move(graph)}
        , data_{std::move(data)}
        , entry_point_{data_.size() == 0 ? NO_ENTRY : lib::narrow<Idx>(config.entry_point)}
        , status_{data_.size(), SlotMetadata::Empty} // filled later in the body
        , first_empty_{std::make_unique<std::atomic<size_t>>(data_.size())}
        , translator_{std::move(translator)}
        , num_valid_{std::make_unique<std::atomic<size_t>>(0)}
        , distance_{distance_function}
        , threadpool_{std::move(threadpool)}
        , search_parameters_{config.search_parameters}
        , construction_window_size_{config.build_parameters.window_size}
        , max_candidates_{config.build_parameters.max_candidate_pool_size}
        // Clamped as in set_prune_to().
        , prune_to_{std::min(config.build_parameters.prune_to, graph_.max_degree())}
        , alpha_{config.build_parameters.alpha}
        , use_full_search_history_{config.build_parameters.use_full_search_history}
        , logger_{std::move(logger)} {
        const size_t n = data_.size();
        if (graph_.n_nodes() != n) {
            throw ANNEXCEPTION("Graph node count does not match data size");
        }
        if (status.size() != n) {
            throw ANNEXCEPTION("Status size does not match data size");
        }

        size_t num_valid = 0;
        for (size_t i = 0; i < n; ++i) {
            const auto s = status[i];
            const auto id = lib::narrow_cast<Idx>(i);
            switch (s) {
                case SlotMetadata::Valid: {
                    ++num_valid;
                    if (!translator_.has_internal(i)) {
                        throw ANNEXCEPTION("Translator is missing internal id {}", i);
                    }
                    break;
                }
                case SlotMetadata::Deleted:
                case SlotMetadata::Empty: {
                    // Deleted slots can still route searches. Only Empty slots
                    // have stale edges that must stay out of the reverse index.
                    if (s == SlotMetadata::Empty) {
                        graph_.clear_node(id);
                    }
                    // init_valid_sum() excludes both, so compact() must not subtract them.
                    empty_ids_.push_back(id);
                    break;
                }
                case SlotMetadata::Pending:
                case SlotMetadata::RollingBack:
                case SlotMetadata::Consolidating: {
                    throw ANNEXCEPTION(
                        "Cannot assemble an index with slot {} in a transient state {}",
                        i,
                        concurrent::name(s)
                    );
                }
                default: {
                    throw ANNEXCEPTION(
                        "Unknown state {} for slot {}. Expected Empty, Valid or Deleted",
                        static_cast<unsigned>(s),
                        i
                    );
                }
            }
            status_[i] = s;
        }

        for (auto pair : translator_) {
            if (pair.second >= n || (status[pair.second] != SlotMetadata::Valid &&
                                     status[pair.second] != SlotMetadata::Deleted)) {
                throw ANNEXCEPTION(
                    "Translator maps external id {} to slot {} that is not valid or "
                    "deleted",
                    pair.first,
                    pair.second
                );
            }
        }

        num_valid_->store(num_valid);
        if (n != 0) {
            const auto ep = entry_point_[0];
            // A failed add or compaction can leave no Valid slot and no entry point.
            const bool no_live_entry = ep == NO_ENTRY && num_valid == 0;
            if (!no_live_entry && (ep >= n || status[ep] == SlotMetadata::Empty)) {
                throw ANNEXCEPTION("Entry point {} is not an occupied slot", ep);
            }
        }

        init_valid_sum();
        graph_.enable_reverse_edges();
        graph_.rebuild_reverse_edges(threadpool_);
    }

    /// @brief Post-reload backward compatible .ctor
    /// @remarks just calls the main post-reload constructor with full-valid status.
    template <threads::ThreadPool Pool>
    MutableVamanaIndex(
        const VamanaIndexParameters& config,
        data_type data,
        graph_type graph,
        const Dist& distance_function,
        IDTranslator translator,
        Pool threadpool,
        svs::logging::logger_ptr logger = svs::logging::get()
    )
        : MutableVamanaIndex{
              config,
              std::move(data),
              std::move(graph),
              distance_function,
              // braced initializer is left-to-right - translator is not yet moved.
              std::vector<SlotMetadata>(translator.size(), SlotMetadata::Valid),
              std::move(translator),
              std::move(threadpool),
              std::move(logger)} {}

    ///// Scratchspace
    scratchspace_type scratchspace(const search_parameters_type& sp) const {
        return scratchspace_type{
            search_buffer_type(
                sp.buffer_config_,
                distance::comparator(distance_),
                sp.search_buffer_visited_set_
            ),
            extensions::single_search_setup(data_, distance_),
            {sp.prefetch_lookahead_, sp.prefetch_step_}};
    }

    scratchspace_type scratchspace() const { return scratchspace(get_search_parameters()); }

    ///// Accessors
    /// @brief Getter method for logger
    svs::logging::logger_ptr get_logger() const { return logger_; }

    /// @brief Get the alpha value used for pruning while mutating the graph.
    float get_alpha() const { return alpha_; }
    /// @brief Set the alpha value used for pruning while mutating the graph.
    void set_alpha(float alpha) { alpha_ = alpha; }

    /// @brief Get the ``graph_max_degree`` used while mutating the graph.
    size_t get_graph_max_degree() const { return graph_.max_degree(); }

    /// @brief Return the bytes allocated by each index component.
    ///
    /// Reports the capacity-based bytes reserved by the graph adjacency lists, the vector
    /// data, and the dynamic metadata (per-slot status, vector sum and its change logs,
    /// entry-point list, and the external/internal ID translation tables). Capacity-based
    /// accounting includes the block over-allocation so integrators can report the true
    /// memory footprint. Waits for a running `compact()`.
    MemoryBreakdown get_memory_breakdown() const {
        auto compact_lock = lock_storage_shared();
        MemoryBreakdown usage{};
        usage.graph_bytes = svs::data::dataset_allocated_bytes(graph_.get_data());
        usage.data_bytes = svs::data::dataset_allocated_bytes(data_);

        size_t metadata_bytes = status_.capacity() * sizeof(SlotMetadata);
        metadata_bytes += valid_sum_.capacity() * sizeof(double);
        {
            std::lock_guard lock{*changed_ids_mutex_};
            const size_t log_capacity = deleted_ids_.capacity() + empty_ids_.capacity();
            metadata_bytes += log_capacity * sizeof(Idx);
        }
        metadata_bytes +=
            entry_point_.capacity() * sizeof(typename entry_point_type::value_type);
        metadata_bytes += translator_.get_memory_usage();
        usage.metadata_bytes = metadata_bytes;
        if (const auto* reverse_edges = graph_.reverse_edges()) {
            usage.reverse_edges_bytes = reverse_edges->memory_bytes();
        }
        return usage;
    }

    /// @brief Get the max candidate pool size used while mutating the graph.
    size_t get_max_candidates() const { return max_candidates_; }
    /// @brief Set the max candidate pool size to be used while mutating the graph.
    void set_max_candidates(size_t max_candidates) { max_candidates_ = max_candidates; }
    /// @brief Return the effective prune_to value, capped at the graph's maximum degree.
    size_t get_prune_to() const { return prune_to_; }
    /// @brief Set the prune_to value to be used while mutating the graph.
    /// A value above the graph max degree is stored as the max degree: the pruned lists
    /// stay the same, and a huge value would make every prune throw.
    void set_prune_to(size_t prune_to) {
        prune_to_ = std::min(prune_to, graph_.max_degree());
    }

    /// @brief Get the window size used while mutating the graph.
    size_t get_construction_window_size() const { return construction_window_size_; }
    /// @brief Set the window size to be used while mutating the graph.
    void set_construction_window_size(size_t window_size) {
        construction_window_size_ = window_size;
    }

    /// @brief Return whether the full search history is being used while mutating
    /// the graph.
    bool get_full_search_history() const { return use_full_search_history_; }
    /// @brief Enable using the full search history for candidate generation while
    /// mutating the graph.
    void set_full_search_history(bool enable) { use_full_search_history_ = enable; }

    ///// Index translation.
    //
    // `add_points`, `consolidate`, and `compact` mutate the translator under the exclusive
    // lock. Its external-to-internal hash map can rehash, so reads also require the shared
    // lock. This ensures each batch sees a consistent state.
    //
    // Locking accessors (`foo`) acquire the shared lock; `unsafe_foo` accessors require
    // the caller to hold `lock_for_translation()`. Use the latter for batches or when
    // already holding the lock: `std::shared_mutex` is non-recursive, so reacquiring it
    // can deadlock.
    //
    // A single internal-to-external read takes no lock: `ConcurrentIDTranslator` allows it
    // against one writer, and every writer holds the exclusive lock. A batch that must not
    // give one label to two entries (a result row) still holds the shared lock: a remap
    // between two unlocked reads can move a label from one entry to the other.

    ///
    /// @brief Get the internal ID mapped to be `e`.
    ///
    /// @param e The external ID to translate to an internal ID.
    ///
    /// Requires that mapping for `e` exists. Otherwise, all bets are off.
    ///
    /// @see has_id, translate_internal_id
    ///
    Idx translate_external_id(size_t e) const {
        std::shared_lock lock{*translator_mutex_};
        return unsafe_translate_external_id(e);
    }

    /// @copydoc translate_external_id
    /// Requires the caller to hold `lock_for_translation()`.
    Idx unsafe_translate_external_id(size_t e) const { return translator_.get_internal(e); }

    /// @brief Translate external ID, returning `default_val` if not mapped.
    ///
    /// Unlike `translate_external_id`, this does not throw on a missing key.
    /// Intended for best-effort readers (e.g. search buffer top-up) that may
    /// race with `consolidate()` erasing translator entries.
    Idx translate_external_id_or(size_t e, Idx default_val) const {
        std::shared_lock lock{*translator_mutex_};
        return unsafe_translate_external_id_or(e, default_val);
    }

    /// @copydoc translate_external_id_or
    /// Requires the caller to hold `lock_for_translation()`.
    Idx unsafe_translate_external_id_or(size_t e, Idx default_val) const {
        return translator_.get_internal_or(e, default_val);
    }

    ///
    /// @brief Check whether the external ID `e` exists in the index.
    ///
    bool has_id(size_t e) const {
        std::shared_lock lock{*translator_mutex_};
        return unsafe_has_id(e);
    }

    /// @copydoc has_id
    /// Requires the caller to hold `lock_for_translation()`.
    bool unsafe_has_id(size_t e) const {
        if (!translator_.has_external(e)) {
            return false;
        }
        // Check slot is not Deleted (deferred translator cleanup).
        auto internal = translator_.get_internal(e);
        return std::atomic_ref<SlotMetadata>(const_cast<SlotMetadata&>(status_[internal]))
                   .load(std::memory_order_acquire) == SlotMetadata::Valid;
    }

    ///
    /// @brief Get the external ID mapped to be `i`.
    ///
    /// @param i The internal ID to translate to an external ID.
    ///
    /// Returns `no_external_id` if `i` has no mapping (a concurrent consolidation erased
    /// it). Takes no lock: a concurrent writer's update of `i` is seen either before or
    /// after.
    ///
    size_t translate_internal_id(Idx i) const { return unsafe_translate_internal_id(i); }

    /// @copydoc translate_internal_id
    /// Same as `translate_internal_id`, kept for callers holding `lock_for_translation()`.
    size_t unsafe_translate_internal_id(Idx i) const {
        // Not `i` itself: an internal ID is no label, and a caller would report it as one.
        return translator_.get_external_or(i, no_external_id);
    }

    ///
    /// @brief Call the functor with all external IDs in the index.
    ///
    /// @param f A functor with an overloaded ``operator()(size_t)`` method. Called on
    ///     each external ID in the index.
    ///
    /// The translator lock is held for the whole traversal, so `f` must not call back into
    /// a translation method that takes the lock itself, and must not mutate the index.
    ///
    template <typename F> void on_ids(F&& f) const {
        std::shared_lock lock{*translator_mutex_};
        unsafe_on_ids(SVS_FWD(f));
    }

    /// @copydoc on_ids
    /// Requires the caller to hold `lock_for_translation()`.
    template <typename F> void unsafe_on_ids(F&& f) const {
        // Skip entries whose slot is Deleted (deferred translator cleanup).
        for (auto pair : translator_) {
            auto internal = pair.second;
            if (std::atomic_ref<SlotMetadata>(const_cast<SlotMetadata&>(status_[internal]))
                    .load(std::memory_order_acquire) == SlotMetadata::Valid) {
                f(pair.first);
            }
        }
    }

    ///
    /// @brief Return a vector of all valid external IDs present in the index.
    ///
    std::vector<size_t> external_ids() const {
        std::vector<size_t> ids{};
        on_ids([&ids](size_t id) { ids.push_back(id); });
        return ids;
    }

    /// @brief Return the number of **valid** (non-deleted) entries in the index.
    size_t size() const { return num_valid_->load(std::memory_order_acquire); }

    ///
    /// @brief Translate in-place a collection of internal IDs to external IDs.
    ///
    /// @param ids The internal IDs to modify.
    ///
    /// @returns The number of entries left without a translation.
    ///
    /// Modifies each entry in `ids` in place, assumes that entry is an internal ID and
    /// remaps it to its external ID.
    ///
    /// This is used as a post-processing step following search to return the correct
    /// external neighbors to the caller, allowing inner search routines to simply return
    /// local IDs.
    ///
    /// Several implementation notes:
    /// (1) This is definitely not safe to call multiple times on the same array for obvious
    ///     reasons.
    ///
    /// (2) An entry without a translation becomes `no_external_id`; callers skip it. An
    ///     entry that is `no_external_id` already is left as it is and not counted.
    ///
    /// (3) Exclude compaction from the production of these internal IDs through this call.
    ///
    size_t translate_to_external(std::span<size_t> ids) {
        // One translator state for all rows, so that no row gets the same label twice.
        std::shared_lock lock{*translator_mutex_};
        // Waiting for the pool here can deadlock if all consolidation workers
        // need this lock exclusively to finish.
        size_t untranslated = 0;
        for (auto& id : ids) {
            // Skip the invalid-neighbor marker padding a short row.
            if (id == no_external_id) {
                continue;
            }
            id = unsafe_translate_internal_id(lib::narrow_cast<Idx>(id));
            if (id == no_external_id) {
                ++untranslated;
            }
        }
        return untranslated;
    }

    ///
    /// @brief Rename external ID `old_id` to `new_id`, keeping the same stored vector
    /// data and adjacency list.
    ///
    /// @param old_id The existing external ID to rename. Must be live (``has_id``).
    /// @param new_id The external ID to assign. Must not be mapped at all.
    ///
    ReplaceExternalIdResult replace_external_id(size_t old_id, size_t new_id) {
        auto save_lock = lock_save_shared();
        auto compact_lock = lock_storage_shared();
        std::lock_guard lock{*translator_mutex_};

        // The translator's own check only asks whether a mapping exists. A soft-deleted or
        // Pending slot still has one, so screen the source against the slot status here.
        if (!unsafe_has_id(old_id)) {
            return ReplaceExternalIdResult::OldIdMissing;
        }
        try {
            translator_.remap_external_id(old_id, new_id);
        } catch (const ANNException&) { return ReplaceExternalIdResult::NewIdExists; }
        return ReplaceExternalIdResult::Ok;
    }

    ///
    /// @brief Get the raw data for external id `e`.
    ///
    auto get_datum(size_t e) const {
        // Lock order: compact_mutex_ then translator_mutex_ (global order).
        auto compact_lock = lock_storage_shared();
        std::shared_lock lock{*translator_mutex_};
        if (!translator_.has_external(e)) {
            throw ANNEXCEPTION("External ID {} not found in index!", e);
        }
        return data_.get_datum(translator_.get_internal(e));
    }

    ///
    /// @brief Call `f` with the raw data of external id `e` while it is locked.
    ///
    /// @returns Whether `e` was live
    ///
    template <typename F>
        requires std::invocable<F&, typename Data::const_value_type> bool
    on_datum(size_t e, F&& f) const {
        auto compact_lock = lock_storage_shared();
        std::shared_lock lock{*translator_mutex_};
        if (!unsafe_has_id(e)) {
            return false;
        }
        f(data_.get_datum(translator_.get_internal(e)));
        return true;
    }

    ///
    /// @brief Return the dimensionality of the stored dataset.
    ///
    /// TODO (MH): This somewhat limits us to using only R^n type datasets. I'd like to see
    /// this generalized somewhat.
    ///
    size_t dimensions() const { return data_.dimensions(); }

    // Return a `greedy_search` compatible builder for this index.
    // This is an internal method, mostly used to help implement the batch iterator.
    ValidBuilder internal_search_builder(const AcceptAll& SVS_UNUSED(filter) = {}) const {
        return ValidBuilder{status_};
    }

    template <typename Filter>
    FilteredValidBuilder<Filter> internal_search_builder(const Filter& filter) const {
        return FilteredValidBuilder<Filter>{status_, translator_, filter, this};
    }

    /// @brief Shared lock taken first by every writer; waits behind a pending save().
    [[nodiscard]] std::shared_lock<std::shared_mutex> lock_save_shared() const {
        std::shared_lock gatekeeper_lock{*save_gatekeeper_};
        return std::shared_lock<std::shared_mutex>(*save_mutex_);
    }

    /// @brief RAII shared lock guarding data_/graph_ against compact()'s shrink
    /// (which frees segments). Used by searches, iterators and mutations that
    /// may overlap each other but must exclude compaction.
    ///
    /// Hold this through internal-to-external ID translation. Acquire the translation
    /// lock inside this guard, preserving the compact -> translator lock order.
    [[nodiscard]] std::shared_lock<std::shared_mutex> lock_storage_shared() const {
        check_not_in_filter(this);
        std::shared_lock gatekeeper_lock{*compact_gatekeeper_};
        return std::shared_lock<std::shared_mutex>(*compact_mutex_);
    }

    /// @brief RAII reader lock guarding translator_ against erase/remap by
    /// consolidate/compact. Needed by external->internal lookups and traversals of the
    /// translator, and by batch internal->external translation.
    [[nodiscard]] std::shared_lock<std::shared_mutex> lock_for_translation() const {
        return std::shared_lock<std::shared_mutex>(*translator_mutex_);
    }

    // A concurrent remap may have changed what the filter says about a result: ask again,
    // set the IDs it now rejects to `no_external_id` and return how many there were.
    // Outside of the translation lock, so that a slow filter cannot stall writers.
    template <typename Filter>
    size_t reject_filtered(std::span<size_t> ids, const Filter& filter) {
        if constexpr (std::is_same_v<Filter, AcceptAll>) {
            return 0;
        } else {
            std::atomic<size_t> rejected{0};
            threads::parallel_for(
                threadpool_,
                threads::StaticPartition{ids.size()},
                [&](const auto is, uint64_t SVS_UNUSED(tid)) {
                    FilterScope scope{this};
                    size_t count = 0;
                    for (auto i : is) {
                        if (ids[i] != no_external_id && !filter(ids[i])) {
                            ids[i] = no_external_id;
                            ++count;
                        }
                    }
                    rejected.fetch_add(count, std::memory_order_relaxed);
                }
            );
            return rejected.load(std::memory_order_relaxed);
        }
    }

    // The search of a query ends when `done` is satisfied, or early when `early` asks for
    // it: it then keeps the results it found, so a query starting after that has none.
    // `completed` is cleared if it ended early.
    template <
        typename Builder,
        typename Early = lib::ReturnsFalseType,
        typename Done = DefaultStop>
    auto greedy_search_closure(
        const Builder& builder,
        GreedySearchPrefetchParameters prefetch_parameters,
        bool& completed,
        const Early& early = Early{},
        const Done& done = Done{}
    ) const {
        return [&,
                prefetch_parameters,
                builder](const auto& query, auto& accessor, auto& distance, auto& buffer) {
            if (early()) {
                buffer.clear();
                completed = false;
                return;
            }
            const Idx seed = entry_point();
            if (seed == NO_ENTRY) {
                buffer.clear();
                return;
            }
            // Perform the greedy search using the provided resources.
            concurrent::greedy_search(
                graph_,
                data_,
                accessor,
                query,
                distance,
                buffer,
                vamana::EntryPointInitializer<Idx>{std::span<const Idx>{&seed, 1}},
                builder,
                prefetch_parameters,
                EarlyStop{done, early}
            );
            completed &= done(buffer);
            // Take a pass over the search buffer to remove any deleted elements that
            // might remain.
            buffer.cleanup();
        };
    }

    // The scratch buffer contains internal IDs. Consuming them after this call requires
    // external exclusion of compaction; use the result-view overload for external IDs.
    /// See ``VamanaIndex::search`` for the returned value.
    template <typename Query, typename Cancel = lib::ReturnsFalseType>
    bool search(
        const Query& query, scratchspace_type& scratch, const Cancel& cancel = Cancel{}
    ) const {
        // Hold compact_mutex_ shared so compact()'s shrink can't free segments
        // mid-traversal. add_points growth is lock-free (grow-stable storage).
        auto compact_lock = lock_storage_shared();
        bool completed = true;
        extensions::single_search(
            data_,
            scratch.buffer,
            scratch.scratch,
            query,
            greedy_search_closure(
                internal_search_builder(), scratch.prefetch_parameters, completed, cancel
            )
        );
        return completed;
    }

    // On cancel, see ``VamanaIndex::search``. A search reaching fewer points than requested
    // pads its row the same way. Here a marker can also appear mid-row (an ID consolidated
    // concurrently translates to the marker ID).
    /// See ``VamanaIndex::search`` for the returned value.
    template <
        typename I,
        data::ImmutableMemoryDataset Queries,
        typename Cancel = lib::ReturnsFalseType,
        typename Filter = AcceptAll>
    bool search(
        QueryResultView<I> results,
        const Queries& queries,
        const search_parameters_type& sp,
        const Cancel& cancel = Cancel{},
        const Filter& filter = AcceptAll{}
    ) {
        std::atomic<bool> completed{true};
        // Internal IDs must retain their meaning until translation has completed.
        auto compact_lock = lock_storage_shared();
        {
            threads::parallel_for(
                threadpool_,
                threads::StaticPartition{queries.size()},
                [&](const auto is, uint64_t SVS_UNUSED(tid)) {
                    size_t num_neighbors = results.n_neighbors();
                    auto buffer = search_buffer_type{
                        sp.buffer_config_,
                        distance::comparator(distance_),
                        sp.search_buffer_visited_set_};

                    auto prefetch_parameters = GreedySearchPrefetchParameters{
                        sp.prefetch_lookahead_, sp.prefetch_step_};

                    // Legalize search buffer for this search.
                    if (buffer.target_capacity() < num_neighbors) {
                        buffer.change_maxsize(num_neighbors);
                    }
                    auto scratch =
                        extensions::per_thread_batch_search_setup(data_, distance_);

                    bool thread_completed = true;
                    extensions::per_thread_batch_search(
                        data_,
                        buffer,
                        scratch,
                        queries,
                        results,
                        threads::UnitRange{is},
                        greedy_search_closure(
                            internal_search_builder(filter),
                            prefetch_parameters,
                            thread_completed,
                            cancel
                        )
                    );
                    if (!thread_completed) {
                        completed = false;
                    }
                }
            );
        }

        // After the search procedure, the indices in `results` are internal.
        // Perform one more pass to convert these to external ids.
        // This also runs when the search was cancelled so that the partial results are
        // external; slots holding the invalid-neighbor marker are left untouched.
        auto ids = std::span<size_t>{results.indices().begin(), results.indices().size()};
        size_t dropped = translate_to_external(ids);
        dropped += reject_filtered(ids, filter);
        if (dropped != 0) {
            // A dropped neighbor must read as the invalid-neighbor marker padding a row.
            constexpr auto sentinel_distance =
                type_traits::sentinel_v<Neighbor<I>, distance::compare_t<Dist>>.distance();
            auto* distances = results.distances().begin();
            for (size_t i = 0, imax = ids.size(); i < imax; ++i) {
                if (ids[i] == no_external_id) {
                    distances[i] = sentinel_distance;
                }
            }
        }
        return completed;
    }

    /// See ``VamanaIndex::range_search``. Deleted points are never returned, and a
    /// neighbor consolidated while the search ran is dropped.
    template <
        data::ImmutableMemoryDataset Queries,
        typename Cancel = lib::ReturnsFalseType,
        typename Filter = AcceptAll>
    bool range_search(
        RangeQueryResult<size_t>& results,
        const Queries& queries,
        float radius,
        size_t max_results,
        const search_parameters_type& sp,
        const Cancel& cancel = Cancel{},
        const Filter& filter = AcceptAll{}
    ) {
        const size_t search_window_size = sp.buffer_config_.get_search_window_size();
        check_range_search_config(search_window_size, max_results);
        auto rows = std::vector<RangeQueryRow<size_t>>(queries.size());
        std::atomic<bool> completed{true};
        // Internal IDs must retain their meaning until translation has completed.
        auto compact_lock = lock_storage_shared();
        threads::parallel_for(
            threadpool_,
            threads::StaticPartition{queries.size()},
            [&](const auto is, uint64_t SVS_UNUSED(tid)) {
                auto buffer = RangeBuffer<Idx, distance::compare_t<Dist>>{
                    search_window_size,
                    max_results,
                    radius,
                    distance::comparator(distance_),
                    sp.search_buffer_visited_set_};

                auto prefetch_parameters = GreedySearchPrefetchParameters{
                    sp.prefetch_lookahead_, sp.prefetch_step_};

                auto scratch = extensions::per_thread_batch_search_setup(data_, distance_);

                const auto thread_indices = threads::UnitRange{is};
                // `per_thread_range_search` collects the queries of `thread_indices` in
                // order.
                size_t next_query = thread_indices.start();

                bool thread_completed = true;
                extensions::per_thread_range_search(
                    data_,
                    buffer,
                    scratch,
                    queries,
                    thread_indices,
                    greedy_search_closure(
                        internal_search_builder(filter),
                        prefetch_parameters,
                        thread_completed,
                        cancel
                    ),
                    [&]() { buffer.append_results(rows[next_query++], std::identity{}); }
                );
                if (!thread_completed) {
                    completed = false;
                }
            }
        );
        results.assign(rows);
        auto ids = results.indices();
        size_t dropped = translate_to_external(ids);
        dropped += reject_filtered(ids, filter);
        if (dropped != 0) {
            results.erase_if([](size_t id) { return id == no_external_id; });
        }
        return completed;
    }

    ///
    /// @brief Return a unique instance of the distance function.
    ///
    Dist distance_function() const { return threads::shallow_copy(distance_); }

    ///
    /// Perform an exhaustive search on the current state of the index.
    /// Useful to understand how well the graph search is doing after index mutation.
    ///
    template <typename QueryType, typename I>
    void exhaustive_search(
        const data::ConstSimpleDataView<QueryType>& queries,
        size_t num_neighbors,
        QueryResultView<I> result
    ) {
        auto temp_index = temporary_flat_index(
            data_, distance_, threads::ThreadPoolReferenceWrapper(threadpool_)
        );
        temp_index.search(queries, num_neighbors, result, [&](size_t i) {
            return getindex(status_, i) == SlotMetadata::Valid;
        });

        // After the search procedure, the indices in `results` are internal.
        // Perform one more pass to convert these to external ids.
        translate_to_external({result.indices().begin(), result.indices().size()});
    }

    ///
    /// Descriptive Name
    ///
    // TODO (Mark): Make descriptions better.
    constexpr std::string_view name() const { return "dynamic vamana index"; }

    ///// Mutable Interface

  private:
    // Whether an insertion may link to `id`.
    auto linkable(Idx anchor) {
        return [this, anchor](Idx id) {
            if (id == anchor) {
                return true; // routing anchor is retained until exclusive compact()
            }
            auto state =
                std::atomic_ref<SlotMetadata>(status_[id]).load(std::memory_order_acquire);
            return state == SlotMetadata::Valid || state == SlotMetadata::Pending;
        };
    }

    // Search still starts at a Pending or Deleted anchor. Pruning it can leave
    // a new point reachable only through an insertion that later fails.
    auto settled(Idx anchor) {
        return [this, anchor](Idx id) {
            if (id == anchor) {
                return true;
            }
            auto state =
                std::atomic_ref<SlotMetadata>(status_[id]).load(std::memory_order_acquire);
            return state == SlotMetadata::Valid;
        };
    }

  public:
    template <data::ImmutableMemoryDataset Points>
    void copy_points(const Points& points, const std::vector<size_t>& slots) {
        assert(points.size() == slots.size());
        threads::parallel_for(
            threadpool_,
            threads::StaticPartition{slots.size()},
            [&](auto is, auto SVS_UNUSED(tid)) {
                for (auto i : is) {
                    data_.set_datum(slots[i], points.get_datum(i));
                }
            }
        );
    }

    ///
    /// @brief Clear the adjacency lists for the given local ids.
    ///
    /// This ensures that during the rebuild-phase, we don't get any zombie (previously
    /// deleted nodes) occurring in the new adjacency lists.
    ///
    template <std::integral I> void clear_lists(const std::vector<I>& local_ids) {
        threads::parallel_for(
            threadpool_,
            threads::StaticPartition(local_ids),
            [&](const auto& thread_local_ids, uint64_t /*tid*/) {
                for (auto id : thread_local_ids) {
                    graph_.clear_node(id);
                }
            }
        );
    }

    ///
    /// @brief Add the points with the given external IDs to the dataset.
    //
    /// When `delete_entries` is called, a soft deletion is performed, marking the entries
    /// as `deleted`. When `consolidate` is called, the state of these deleted entries
    /// becomes `empty`, except for the routing anchor retained until `compact()`.
    /// Empty entries are reused only by `compact()`.
    ///
    /// If this call throws, none of the points is added. Its slots may stay Deleted until
    /// a full consolidation or a compaction; a slot that became the entry point stays
    /// until `compact()`.
    /// If one of the IDs was soft-deleted, the call may remove the mapping to its old
    /// slot. Then `consolidate(ids)` no longer reaches that slot, but a full
    /// consolidation or a compaction does.
    ///
    /// @param points Dataset of points to add.
    /// @param external_ids The external IDs of the corresponding points. Must be a
    ///     container implementing forward iteration.
    /// @param reuse_empty Ignored. Deprecated: do not use it.
    ///
    template <data::ImmutableMemoryDataset Points, class ExternalIds>
    std::vector<size_t> add_points(
        const Points& points,
        const ExternalIds& external_ids,
        [[maybe_unused]] bool reuse_empty = false
    ) {
        const size_t num_points = points.size();
        const size_t num_ids = external_ids.size();
        if (num_points != num_ids) {
            throw ANNEXCEPTION(
                "Number of points ({}) not equal to the number of external ids ({})!",
                num_points,
                num_ids
            );
        }
        if (num_points == 0) {
            return {};
        }
        if (num_points > 1 && !lib::ranges::all_unique(external_ids)) {
            throw ANNEXCEPTION("External IDs contain repeat elements!");
        }

        auto save_lock = lock_save_shared();

        // Reserve slot ownership against compact(). Held for the entire call,
        // including the lock-free Phase 2-4 below; compact() takes this
        // exclusive and so will block until every in-flight add finishes.
        auto compact_lock = lock_storage_shared();

        // Reject live IDs before any slot is reserved: a rolled-back slot stays Empty
        // until compaction.
        {
            std::shared_lock lock{*translator_mutex_};
            for (auto e : external_ids) {
                if (translator_.has_external(e) &&
                    !is_deleted(translator_.get_internal(e))) {
                    throw ANNEXCEPTION("Index already contains external ID {}!", e);
                }
            }
        }

        // Allocated before any slot is reserved, so a throw here leaves no Pending slot.
        auto first = std::pair{
            extensions::reconstruct_accessor(data_),
            svs::utils::CountSum(data_.dimensions())};
        // Keep one accumulator inline so a single insert needs no worker array.
        const size_t workers = std::min(num_points, threadpool_.size());
        std::vector<decltype(first)> others(workers - 1, first);

        // Phase 1: reserve slots (Empty->Pending). Pending means
        // "reserved by an in-flight add"
        std::vector<size_t> slots{};
        slots.reserve(num_points);

        // Room in empty_ids_ for these slots, so the guards below log them without
        // allocating.
        {
            std::lock_guard lock{*changed_ids_mutex_};
            empty_ids_.reserve(empty_ids_.size() + reserved_ids_ + num_points);
            reserved_ids_ += num_points;
        }
        auto unreserve = lib::make_scope_guard([&]() noexcept {
            std::lock_guard lock{*changed_ids_mutex_};
            reserved_ids_ -= num_points;
        });
        // valid_sum_ never counted these slots; compact() reclaims them.
        auto log_slots = [&]() noexcept {
            std::lock_guard lock{*changed_ids_mutex_};
            empty_ids_.insert(empty_ids_.end(), slots.begin(), slots.end());
        };

        bool mapped = false;
        auto release_slots = lib::make_dismissable_scope_guard([&]() noexcept {
            // A row whose copy did not finish goes back to Empty with stale bytes, and a
            // save writes those bytes as they are.
            for (auto s : slots) {
                std::atomic_ref<SlotMetadata>(status_[s])
                    .store(SlotMetadata::Empty, std::memory_order_release);
            }
            if (mapped) {
                // Leave Pending before taking the lock. A delete can hold it shared
                // while waiting for this insertion to finish.
                std::lock_guard lock{*translator_mutex_};
                translator_.delete_internal(slots, false);
            }
            log_slots();
        });

        {
            std::lock_guard lock{*slot_alloc_mutex_};

            size_t s = first_empty_->load(std::memory_order_relaxed);
            size_t smax = status_.size();
            for (; s < smax && slots.size() < num_points; ++s) {
                if (status_[s] == SlotMetadata::Empty) {
                    std::atomic_ref<SlotMetadata>(status_[s])
                        .store(SlotMetadata::Pending, std::memory_order_release);
                    slots.push_back(s);
                }
            }

            if (slots.size() < num_points) {
                size_t needed = num_points - slots.size();
                size_t current_size = data_.size();
                size_t new_size = current_size + needed;
                try {
                    data_.resize(new_size);
                    graph_.unsafe_resize(new_size);
                    status_.resize(new_size, SlotMetadata::Empty);
                } catch (...) {
                    // Shrink what grew: the new rows have no edges and no readers yet.
                    graph_.unsafe_resize(current_size);
                    data_.resize(current_size);
                    throw;
                }
                for (size_t i = current_size; i < new_size; ++i) {
                    std::atomic_ref<SlotMetadata>(status_[i])
                        .store(SlotMetadata::Pending, std::memory_order_release);
                    slots.push_back(i);
                }
                s = new_size;
            }

            detail::atomic_max(*first_empty_, s);
        }
        assert(slots.size() == num_points);

        // Phase 2: Publish the id translation under translator_mutex_ exclusive
        // A Pending slot belongs to an in-flight adder and must
        // not be treated as stale — that would clobber the other adder's mapping.
        //
        // replace_stale_and_insert throws if any external id already
        // maps to a live slot.
        {
            std::lock_guard lock{*translator_mutex_};
            translator_.replace_stale_and_insert(
                external_ids, slots, [this](auto internal) { return is_deleted(internal); }
            );
        }
        mapped = true;

        // Phase 3: Lock-free data copy and adjacency clearing.
        // Slots are Pending: invisible to search (ValidBuilder filters),
        // reserved against other writers (Empty-slot scan skips Pending).
        threads::parallel_for(
            threadpool_,
            threads::StaticPartition{num_points},
            [&](auto is, size_t tid) {
                auto& [accessor, sum] = tid == 0 ? first : others[tid - 1];
                for (auto i : is) {
                    const auto slot = slots[i];
                    data_.set_datum(slot, points.get_datum(i));
                    sum.add(accessor(data_, slot));
                }
            }
        );
        clear_lists(slots);
        auto& added = first.second;
        for (const auto& worker : others) {
            added += worker.second;
        }

        // After publication another insertion may link to these slots, so a failed
        // insertion must keep them traversable until consolidation.
        release_slots.dismiss();
        auto fail_slots = lib::make_dismissable_scope_guard([&]() noexcept {
            for (auto s : slots) {
                auto node_lock = graph_.lock_node(lib::narrow_cast<Idx>(s));
                std::atomic_ref<SlotMetadata>(status_[s])
                    .store(SlotMetadata::Deleted, std::memory_order_release);
            }
            log_slots();
        });

        // Publish only initialized slots: another insertion may immediately use one
        // as a candidate or backlink parent. Batch insertions do not use this registry.
        const bool single_insert = num_points == 1;
        const Idx pending_id = lib::narrow_cast<Idx>(slots.front());
        if (single_insert) {
            std::unique_lock lock{*pending_insertions_mutex_};
            pending_insertions_.insert(pending_id);
        }
        auto unregister = lib::make_scope_guard([&]() noexcept {
            if (single_insert) {
                std::unique_lock lock{*pending_insertions_mutex_};
                pending_insertions_.erase(pending_id);
            }
        });

        Idx seed = entry_point();
        auto build_slots = lib::as_const_span(slots);
        if (seed == NO_ENTRY) {
            const Idx candidate = lib::narrow_cast<Idx>(slots.front());
            // Data and the empty adjacency list are initialized before release.
            // Losing adders acquire the winner's ready-to-traverse Pending slot;
            // they do not wait for its build or Pending -> Valid publication.
            if (std::atomic_ref<Idx>(entry_point_[0])
                    .compare_exchange_strong(
                        seed,
                        candidate,
                        std::memory_order_acq_rel,
                        std::memory_order_acquire
                    )) {
                seed = candidate;
                build_slots = build_slots.subspan(1);
            }
        }
        if (!build_slots.empty()) {
            // Phase 4: construction uses the existing per-node graph synchronization.
            // A singleton seed needs neither builder scratch allocation nor a build.
            auto parameters = VamanaBuildParameters{
                alpha_,
                graph_.max_degree(),
                construction_window_size_,
                max_candidates_,
                prune_to_,
                use_full_search_history_};
            auto sp = get_search_parameters();
            auto prefetch_parameters =
                GreedySearchPrefetchParameters{sp.prefetch_lookahead_, sp.prefetch_step_};
            auto eligible = linkable(seed);
            std::vector<Idx> pending_candidates;
            if (single_insert) {
                // Snapshot BEFORE graph search. An insertion that already left the
                // registry has finished publishing its graph links.
                std::shared_lock lock{*pending_insertions_mutex_};
                pending_candidates.assign(
                    pending_insertions_.begin(), pending_insertions_.end()
                );
            }
            VamanaBuilder builder{
                graph_,
                data_,
                distance_,
                parameters,
                threadpool_,
                prefetch_parameters,
                logger_,
                logging::Level::Trace,
                eligible,
                lib::as_const_span(pending_candidates),
                settled(seed)};
            builder.construct(alpha_, seed, build_slots, logging::Level::Trace, logger_);
        }
        fail_slots.dismiss();

        // Mark added entries as valid.
        for (const auto& i : slots) {
            std::atomic_ref<SlotMetadata>(status_[i])
                .store(SlotMetadata::Valid, std::memory_order_release);
        }
        num_valid_->fetch_add(slots.size(), std::memory_order_acq_rel);
        {
            std::lock_guard lock{*valid_sum_mutex_};
            for (size_t j = 0, jmax = valid_sum_.size(); j < jmax; ++j) {
                valid_sum_[j] += added.sums[j];
            }
        }

        return slots;
    }

    ///
    /// Delete all IDs stored in the random-access container `ids`.
    ///
    /// Pre-conditions:
    /// * All indices present in `ids` belong to valid slots.
    ///
    /// Post-conditions:
    /// * Deleted slots will not be returned in future calls `search`.
    ///
    /// Implementation Nodes:
    /// * The deletion that happens is a "soft" deletion. This means that the corresponding
    ///   entries are still present in both the dataset and the graph, and will be navigated
    ///   through during searched.
    ///
    ///   However, entries marked as `deleted` will not be returned from searches.
    ///
    /// * Delete consolidation should happen once a large enough percentage of slots have
    ///   been soft deleted.
    ///
    ///   Delete consolidation performs the actual removal of deleted entries from the
    ///   graph.
    ///
    /// @param ids External IDs to delete. Missing or already deleted IDs are skipped.
    /// @param response If not null, it is overwritten with the internal ID of each entry
    ///     deleted by this call and the current compaction epoch.
    ///
    template <typename T>
    size_t delete_entries(const T& ids, DeleteResponse* response = nullptr) {
        auto save_lock = lock_save_shared();
        auto compact_lock = lock_storage_shared();
        std::shared_lock lock{*translator_mutex_};

        if (response != nullptr) {
            response->internal_ids.clear();
            response->epoch = compaction_epoch_;
        }

        size_t deleted = 0;
        for (auto i : ids) {
            if (!translator_.has_external(i)) {
                continue; // Already deleted + consolidated, or never existed.
            }
            auto internal = translator_.get_internal(i);
            if (is_deleted(internal)) {
                continue; // Already soft-deleted, translator entry not yet consolidated.
            }
            if (!delete_entry(internal)) {
                continue; // Its add failed, or a concurrent delete won.
            }
            ++deleted;
            if (response != nullptr) {
                response->internal_ids.push_back(internal);
            }
        }
        // Don't erase translator entries here — concurrent search may still
        // need them for translate_to_external(). Cleanup happens in
        // consolidate()/compact() when deleted slots become empty.
        return deleted;
    }

    // On Valid -> Deleted, logs the slot and returns true.
    bool delete_entry(size_t i) {
        auto& meta = getindex(status_, i);
        auto ref = std::atomic_ref<SlotMetadata>(meta);
        // Wait without the node lock: the Pending insertion needs it to finish.
        while (ref.load(std::memory_order_acquire) == SlotMetadata::Pending) {
            svs::detail::pause();
        }
        const auto id = lib::narrow_cast<Idx>(i);
        // For non-anchor parents, a backlink commits before this transition or
        // observes Deleted under the same lock and retries its Pending insertion.
        auto node_lock = graph_.lock_node(id);
        // Only delete_entry leaves Valid, under this lock.
        if (ref.load(std::memory_order_acquire) != SlotMetadata::Valid) {
            return false;
        }
        {
            // Recorded first: a throwing push leaves the slot Valid.
            std::lock_guard lock{*changed_ids_mutex_};
            deleted_ids_.push_back(id);
        }
        ref.store(SlotMetadata::Deleted, std::memory_order_release);
        num_valid_->fetch_sub(1, std::memory_order_acq_rel);
        return true;
    }

    bool is_deleted(size_t i) const {
        // Both transient states still belong to the deletion that claimed the slot.
        auto state = std::atomic_ref<SlotMetadata>(const_cast<SlotMetadata&>(status_[i]))
                         .load(std::memory_order_acquire);
        return state == SlotMetadata::Deleted || state == SlotMetadata::Consolidating ||
               state == SlotMetadata::RollingBack;
    }

    Idx entry_point() const {
        assert(entry_point_.size() == 1);
        return std::atomic_ref<Idx>(const_cast<Idx&>(entry_point_[0]))
            .load(std::memory_order_acquire);
    }

    ///
    /// @brief Return all internal IDs whose slot is Valid (live).
    ///
    /// Used by compact() to pick the surviving set. Pending slots (in-flight
    /// adds) are excluded — compact is only safe to run when the caller has
    /// ensured no Pending slots exist (compact holds translator_mutex_
    /// exclusive, which prevents a new add from entering phase 1, but an add
    /// that reached phase 2 before compact grabbed the lock may still be
    /// publishing status Pending → Valid; the compact caller must quiesce
    /// these adds first).
    std::vector<Idx> nonmissing_indices() const {
        auto indices = std::vector<Idx>();
        indices.reserve(size());
        for (size_t i = 0, imax = status_.size(); i < imax; ++i) {
            if (std::atomic_ref<SlotMetadata>(const_cast<SlotMetadata&>(status_[i]))
                    .load(std::memory_order_acquire) == SlotMetadata::Valid) {
                indices.push_back(i);
            }
        }
        return indices;
    }

  private:
    // Constructors only. The load constructor logs Deleted slots in empty_ids_, which
    // compact() does not subtract, so they must stay out of the sum.
    void init_valid_sum() {
        valid_sum_ =
            sum_vectors(threads::UnitRange<size_t>{0, status_.size()}, [&](size_t id) {
                return status_[id] == SlotMetadata::Valid;
            });
    }

    // Online repair can turn a logged deletion into an Empty slot. Its vector still
    // contributes to valid_sum_ until compact() subtracts it.
    template <std::ranges::random_access_range Ids, typename Include = lib::ReturnsTrueType>
    std::vector<double> sum_vectors(const Ids& ids, Include include = {}) {
        const size_t dimensions = data_.dimensions();
        threads::SequentialTLS<svs::utils::CountSum> partials{
            svs::utils::CountSum(dimensions), threadpool_.size()};
        threads::parallel_for(
            threadpool_,
            threads::StaticPartition{ids},
            [&](const auto& part, uint64_t tid) {
                auto accessor = extensions::reconstruct_accessor(data_);
                auto& partial = partials.at(tid);
                for (auto id : part) {
                    if (include(id)) {
                        partial.add(accessor(data_, id));
                    }
                }
            }
        );
        auto total = std::vector<double>(dimensions, 0.0);
        partials.visit([&](const auto& partial) {
            for (size_t j = 0; j < dimensions; ++j) {
                total[j] += partial.sums[j];
            }
        });
        return total;
    }

    // The caller holds compact_mutex_ exclusive.
    void retire_deleted_anchor() {
        // All users of the old anchor have drained, and it is still traversable: one search
        // from it finds a Valid slot near the mean, with no candidate-lifetime race.
        const Idx anchor = entry_point();
        if (anchor != NO_ENTRY && is_deleted(anchor)) {
            Idx successor = NO_ENTRY;
            if (size() != 0) {
                const auto count = static_cast<double>(size());
                auto mean = std::vector<float>(valid_sum_.size());
                for (size_t j = 0, jmax = mean.size(); j < jmax; ++j) {
                    mean[j] = static_cast<float>(valid_sum_[j] / count);
                }
                // Not search(): it takes the storage lock that the caller holds exclusive.
                auto scratch = scratchspace();
                // The default capacity is 0; sort() would then drop the deleted seed.
                if (scratch.buffer.target_capacity() < 1) {
                    scratch.buffer.change_maxsize(1);
                }
                bool completed = true;
                extensions::single_search(
                    data_,
                    scratch.buffer,
                    scratch.scratch,
                    std::span<const float>(mean),
                    greedy_search_closure(
                        internal_search_builder(), scratch.prefetch_parameters, completed
                    )
                );
                if (scratch.buffer.size() != 0) {
                    successor = scratch.buffer[0].id();
                } else {
                    std::function<bool(size_t)> valid = [&](size_t i) {
                        return status_[i] == SlotMetadata::Valid;
                    };
                    successor = lib::narrow_cast<Idx>(
                        extensions::compute_entry_point(data_, threadpool_, valid)
                    );
                }
            }
            std::atomic_ref<Idx>(entry_point_[0])
                .store(successor, std::memory_order_release);
        }
    }

  public:
    ///
    /// @brief Compact the data and the graph.
    ///
    /// If this call throws, no slot has moved, and a later call can compact again.
    ///
    /// @param batch_size Not used. Kept so that existing calls still compile.
    ///
    void compact([[maybe_unused]] Idx batch_size = 1'000) {
        check_not_in_filter(this);
        auto save_lock = lock_save_shared();
        std::lock_guard gatekeeper_lock{*compact_gatekeeper_};
        std::lock_guard compact_lock{*compact_mutex_};

        // Under the exclusive lock the two logs cover every Deleted and Empty slot.
        const auto deleted_sum = sum_vectors(deleted_ids_);
        auto ids_empty = deleted_ids_;
        ids_empty.insert(ids_empty.end(), empty_ids_.begin(), empty_ids_.end());
        std::ranges::sort(ids_empty);

        // The sum without the deleted vectors, swapped back if the consolidation throws.
        auto valid_sum = valid_sum_;
        for (size_t j = 0, jmax = valid_sum.size(); j < jmax; ++j) {
            valid_sum[j] -= deleted_sum[j];
        }
        valid_sum_.swap(valid_sum);
        auto restore_sum = lib::make_dismissable_scope_guard([&]() noexcept {
            valid_sum_.swap(valid_sum);
        });
        retire_deleted_anchor();

        std::vector<Idx> ids_deleted;
        for (auto id : ids_empty) {
            if (status_[id] == SlotMetadata::Deleted) {
                ids_deleted.push_back(id);
            }
        }

        consolidate_locked(ids_deleted);

        restore_sum.dismiss();
        // Every listed slot is Empty now and out of the sum. They stay in empty_ids_ until
        // compact_locked() succeeds, so a later call can retry.
        deleted_ids_.clear();
        empty_ids_.swap(ids_empty);
        compact_locked(empty_ids_);
        empty_ids_.clear();
        // No Empty slots are left.
        first_empty_->store(status_.size(), std::memory_order_release);
    }

    /// @brief Check if the index has been consolidated.
    /// @remarks compact() always call consolidate_locked(), this query always returns true.
    bool is_consolidated() const noexcept { return true; }

  private:
    // The caller must hold compact_mutex_ exclusive and call retire_deleted_anchor()
    // first. `ids_empty` holds Empty slots in increasing order. The lowest ones are
    // filled with slots from the end, then the index shrinks.
    template <std::ranges::forward_range Ids> void compact_locked(Ids&& ids_empty) {
        assert(std::ranges::is_sorted(ids_empty));
        // Slots below new_size keep their ID. A slot at or above it moves into a hole
        // or is dropped. new_ids maps each moved slot to its hole.
        auto moves = std::vector<std::pair<Idx, Idx>>{};
        auto new_ids = tsl::robin_map<Idx, Idx>{};
        size_t new_size = status_.size();
        auto id_empty = std::ranges::begin(ids_empty);
        const auto ids_end = std::ranges::end(ids_empty);
        while (id_empty != ids_end && new_size > *id_empty) {
            if (status_[new_size - 1] != SlotMetadata::Empty) {
                const auto old_id = lib::narrow_cast<Idx>(new_size - 1);
                moves.emplace_back(old_id, *id_empty);
                new_ids.insert({old_id, *id_empty});
                ++id_empty;
            }
            --new_size;
        }
        // No list points at an Empty slot, so a dropped slot is never looked up.
        auto new_id_of = [&](Idx src, Idx id) {
            if (id < new_size) {
                return id;
            }
            auto it = new_ids.find(id);
            if (it == new_ids.end()) {
                throw ANNEXCEPTION(
                    "Slot {} points at slot {} ({}), which compaction drops.",
                    src,
                    id,
                    svs::index::vamana::concurrent::name(status_[id])
                );
            }
            return it->second;
        };

        threads::parallel_for(
            threadpool_,
            threads::StaticPartition{ids_empty.size()},
            [&](const auto& is, uint64_t /*tid*/) {
                for (auto i : is) {
                    graph_.clear_node(ids_empty[i]);
                }
            }
        );

        // Graph writes below must not change R: this pass updates R for the moves itself.
        auto* reverse_edges = graph_.reverse_edges();
        assert(reverse_edges != nullptr);
        reverse_edges->set_recording(false);
        // An in-neighbor at or above new_size is moved: a dropped slot is Empty and has no
        // edges.
        auto new_in_id = [&](Idx m) { return m < new_size ? m : new_ids.at(m); };

        // A throw before the finishing steps undoes the moves.
        auto undo = lib::make_dismissable_scope_guard([&]() noexcept {
            undo_moves(moves, new_size);
        });

        // Compact the data.
        data_.compact(lib::as_const_span(moves), threadpool_);

        // Remap connections.
        threads::SequentialTLS<tsl::robin_set<Idx>> targets(threadpool_.size());
        threads::parallel_for(
            threadpool_,
            threads::StaticPartition{moves.size()},
            [&](const auto& is, uint64_t tid) {
                std::vector<Idx> buffer{};
                auto in_neighbors = tsl::robin_set<size_t>{};
                auto& thread_targets = targets.at(tid);
                for (auto i : is) {
                    // Not a structured binding: clang 15 cannot capture one in a lambda.
                    const Idx old_id = moves[i].first;
                    const Idx new_id = moves[i].second;

                    buffer.clear();
                    for (auto dst : graph_.get_node(old_id)) {
                        buffer.push_back(new_id_of(old_id, dst));
                    }
                    graph_.replace_node(new_id, buffer);

                    // Only this move reads R(old_id) and writes R(new_id). A target that
                    // is still Empty is another move's hole, whose copy fills its list.
                    // The other targets are mapped after this loop.
                    reverse_edges->copy_mapped(old_id, new_id, new_in_id);
                    for (auto dst : buffer) {
                        if (status_[dst] != SlotMetadata::Empty) {
                            thread_targets.insert(dst);
                        }
                    }

                    // Every entry of R(old_id) points at it. A moved in-neighbor maps its
                    // own list when it is copied.
                    in_neighbors.clear();
                    reverse_edges->collect(old_id, in_neighbors, [&](size_t j) {
                        return j >= new_size;
                    });
                    for (auto j : in_neighbors) {
                        buffer.clear();
                        const auto src = lib::narrow_cast<Idx>(j);

                        auto lock = graph_.lock_node(src);
                        // Map every moved neighbor at once. A later move then finds no
                        // edge to its old ID here, and skips this list.
                        bool changed = false;
                        for (auto dst : graph_.get_node(src)) {
                            changed = changed || dst >= new_size;
                            buffer.push_back(new_id_of(src, dst));
                        }
                        if (changed) {
                            graph_.replace_node(src, lib::as_const_span(buffer), lock);
                        }
                    }
                }
            }
        );

        // Many moved nodes can point at one target, so each target's list is mapped once.
        auto all_targets = tsl::robin_set<Idx>{};
        targets.visit([&](const auto& ids) { all_targets.insert(ids.begin(), ids.end()); });
        const auto target_ids = std::vector<Idx>(all_targets.begin(), all_targets.end());
        threads::parallel_for(
            threadpool_,
            threads::StaticPartition{target_ids.size()},
            [&](const auto& is, uint64_t /*tid*/) {
                for (auto i : is) {
                    reverse_edges->remap(target_ids[i], new_in_id);
                }
            }
        );
        undo.dismiss();

        ///// Finishing steps.
        {
            std::lock_guard lock{*translator_mutex_};
            // Shrink the graph and data. compact_mutex_ is held exclusive for the
            // whole compact(), so all in-flight readers have drained — freeing
            // trailing segments here cannot dangle a concurrent search.
            graph_.unsafe_resize(new_size);
            data_.resize(new_size);
            // Empty slots that are not filled stay.
            detail::atomic_min(*first_empty_, new_size);

            // Compact metadata and ID remapping.
            for (const auto& [old_id, new_id] : moves) {
                status_[new_id] = status_[old_id];
                // A Deleted slot may have no mapping.
                if (translator_.has_internal(old_id)) {
                    translator_.remap_internal_id(old_id, new_id);
                }
            }
            status_.resize(new_size);

            // The entry point is Valid or NO_ENTRY here, so it moves or stays.
            const Idx anchor = entry_point();
            if (anchor != NO_ENTRY && anchor >= new_size) {
                std::atomic_ref<Idx>(entry_point_[0])
                    .store(new_ids.at(anchor), std::memory_order_release);
            }
        }

        reverse_edges->set_recording(true);
        ++compaction_epoch_;
    }

    // Undoes the graph and R writes of compact_locked() before its finishing steps, with no
    // allocation and no pool. Nothing pointed at a hole before, so every hole ID found was
    // written there. `moves` is sorted by hole.
    void undo_moves(std::span<const std::pair<Idx, Idx>> moves, size_t new_size) noexcept {
        auto* reverse_edges = graph_.reverse_edges();
        auto old_id_of = [&](Idx id) noexcept {
            auto it = std::lower_bound(
                moves.begin(),
                moves.end(),
                id,
                [](const auto& move, Idx hole) { return move.second < hole; }
            );
            return it != moves.end() && it->second == id ? it->first : id;
        };
        for (const auto& move : moves) {
            graph_.clear_node(move.second);
            reverse_edges->reset_node(move.second);
        }
        for (size_t i = 0; i < new_size; ++i) {
            graph_.remap_node(lib::narrow_cast<Idx>(i), old_id_of);
        }
        for (size_t i = 0, imax = graph_.n_nodes(); i < imax; ++i) {
            reverse_edges->remap(lib::narrow_cast<Idx>(i), old_id_of);
        }
        reverse_edges->set_recording(true);
    }

  public:
    ///// Threading Interface

    /// @brief Return the current number of threads used for search.
    ///
    /// @sa set_num_threads
    size_t get_num_threads() const { return threadpool_.size(); }

    void set_threadpool(threads::ThreadPoolHandle threadpool) {
        threadpool_ = std::move(threadpool);
    }

    ///
    /// @brief Destroy the original thread pool and set to the provided one.
    ///
    /// @param threadpool An acceptable thread pool.
    ///
    /// @copydoc threadpool_requirements
    ///
    template <threads::ThreadPool Pool>
    void set_threadpool(Pool threadpool)
        requires(!std::is_same_v<Pool, threads::ThreadPoolHandle>)
    {
        set_threadpool(threads::ThreadPoolHandle(std::move(threadpool)));
    }

    ///
    /// @brief Return the current thread pool handle.
    ///
    threads::ThreadPoolHandle& get_threadpool_handle() { return threadpool_; }

    ///// Window Interface
    VamanaSearchParameters get_search_parameters() const {
        return search_parameters_.get();
    }

    void populate_search_parameters(VamanaSearchParameters& parameters) const {
        parameters = get_search_parameters();
    }

    void set_search_parameters(const VamanaSearchParameters& parameters) {
        search_parameters_.set(parameters);
    }

    ///
    /// @brief Reset performance parameters to their default values for this index.
    ///
    /// Parameters affected are only those that modify throughput on a given architecture.
    /// Accuracy results should not change as a side-effect of calling this function.
    ///
    void reset_performance_parameters() {
        auto sp = get_search_parameters();
        auto prefetch_parameters = extensions::estimate_prefetch_parameters(data_);
        sp.prefetch_lookahead_ = prefetch_parameters.lookahead;
        sp.prefetch_step_ = prefetch_parameters.step;
        set_search_parameters(sp);
    }

    ///// Mutation
    void consolidate() {
        auto save_lock = lock_save_shared();
        auto compact_lock = lock_storage_shared();
        consolidate_locked();
    }

    // Full consolidation: gather the Deleted set (one cheap byte scan of status_) then
    // delegate. Concurrent deletes arriving after the scan are picked up next round.
    void consolidate_locked() {
        std::vector<Idx> deleted{};
        for (size_t i = 0, imax = status_.size(); i < imax; ++i) {
            if (std::atomic_ref<SlotMetadata>(status_[i]).load(std::memory_order_acquire) ==
                SlotMetadata::Deleted) {
                deleted.push_back(lib::narrow_cast<Idx>(i));
            }
        }
        consolidate_locked(deleted);
    }

    size_t consolidate_locked(const std::vector<Idx>& deleted) {
        if (deleted.size() == 0)
            return 0;

        size_t n_threads = std::min(deleted.size(), threadpool_.size());
        std::vector<size_t> result(n_threads, 0);
        // Claim one deletion per worker so walks can stop at queued deletions.
        threads::SequentialTLS<ConsolidateThreadLocal<Idx>> scratch{n_threads};
        threads::parallel_for(
            threadpool_,
            threads::DynamicPartition{deleted, 1},
            [&](const auto& ids, uint64_t tid) {
                result[tid] += consolidate_locked(ids, &scratch.at(tid));
            }
        );
        for (size_t tid = 1; tid < n_threads; ++tid) {
            result[0] += result[tid];
        }
        return result[0];
    }

  private:
    void rollback_consolidation(Idx root) noexcept {
        // No other worker can commit a new Empty slot or start a second
        // rollback while the reverse edges hold the path back to root.
        std::lock_guard lock{*rollback_mutex_};
        auto& reverse = *graph_.reverse_edges();
        std::atomic_ref(status_[root])
            .store(SlotMetadata::RollingBack, std::memory_order_release);
        Idx src = root;
        for (;;) {
            auto src_lock = graph_.lock_node(src);
            const auto neighbors = graph_.get_node(src);
            // Descend only into rows whose owners have finished. Marking each
            // row breaks cycles and freezes the edge used to get back here.
            const auto child =
                std::find_if(neighbors.begin(), neighbors.end(), [&](Idx dst) {
                    return std::atomic_ref(status_[dst]).load(std::memory_order_acquire) ==
                           SlotMetadata::Empty;
                });
            if (child != neighbors.end()) {
                const Idx dst = *child;
                reverse.set_rollback_parent(dst, src);
                std::atomic_ref(status_[dst])
                    .store(SlotMetadata::RollingBack, std::memory_order_release);
                src = dst;
                continue;
            }

            // A new claim must see src as Deleted or be cancelled here. Hold
            // src's lock until all its edges are safe from earlier claims.
            std::atomic_ref(status_[src])
                .store(SlotMetadata::Deleted, std::memory_order_release);
            for (Idx dst : neighbors) {
                if (dst == src) {
                    continue;
                }
                auto dst_lock = graph_.lock_node(dst);
                auto state = std::atomic_ref(status_[dst]);
                if (state.load(std::memory_order_acquire) == SlotMetadata::Consolidating) {
                    // Only the active worker can release its claim.
                    state.store(SlotMetadata::RollingBack, std::memory_order_release);
                }
            }
            if (src == root) {
                return;
            }
            src = reverse.rollback_parent(src);
        }
    }

    // Body of consolidate()/consolidate(ids) with no compact_mutex_ locking. The caller
    // holds compact_mutex_. `deleted` holds the internal slots to prune out of the graph
    // and reclaim; those slots must currently be SlotMetadata::Deleted. Consolidation and
    // cleanup only process the slots claimed by this call and the retained anchor.
    size_t consolidate_locked(const auto& deleted, ConsolidateThreadLocal<Idx>* scratch) {
        // Online operations never hand off or reclaim the routing anchor.
        // If this snapshot is NO_ENTRY, an overlapping election can only
        // publish a new Pending slot, which cannot belong to `deleted`.
        const Idx anchor = entry_point();
        std::vector<Idx> claimed;
        claimed.reserve(deleted.size());
        auto rollback = lib::make_dismissable_scope_guard([&]() noexcept {
            for (auto i : claimed) {
                if (i != anchor) {
                    rollback_consolidation(i);
                }
            }
        });
        for (auto i : deleted) {
            // Finish any repair of this row before other repairs walk through it.
            auto node_lock = graph_.lock_node(i);
            auto state = std::atomic_ref<SlotMetadata>(status_[i]);
            if (state.load(std::memory_order_acquire) != SlotMetadata::Deleted) {
                continue;
            }
            if (i != anchor) {
                state.store(SlotMetadata::Consolidating, std::memory_order_release);
            }
            claimed.push_back(i);
        }
        if (claimed.empty()) {
            return 0;
        }

        // A freed slot keeps a stale list: never repair it, and drop edges to it.
        auto should_remove = [&](size_t i) {
            const auto state =
                std::atomic_ref<SlotMetadata>(status_[i]).load(std::memory_order_acquire);
            if (state == SlotMetadata::RollingBack) {
                // Skip our cancelled claims. Other workers' rollback paths must
                // stay frozen so each child retains its edge from its parent.
                return std::ranges::find(claimed, i) == claimed.end();
            }
            return state == SlotMetadata::Empty || state == SlotMetadata::Consolidating;
        };

        // Repair can link to unclaimed Deleted slots so walks stop at queued
        // deletions. Insertion allows a Deleted target only if it is the anchor.
        concurrent::consolidate(
            graph_,
            data_,
            threadpool_,
            prune_to_,
            max_candidates_,
            alpha_,
            distance_,
            claimed,
            should_remove,
            [&](Idx i) { return !should_remove(i); },
            scratch,
            settled(anchor)
        );

        // After consolidation - clean up the removed slots under lock. O(|deleted|).
        {
            std::lock_guard commit_lock{*rollback_mutex_};
            std::lock_guard lock{*translator_mutex_};
            // Erase translator entries for removed slots (deferred from delete_entries).
            // Skip entries already absent — add_points with replace_stale_and_insert
            // may have reassigned the external ID and erased the stale reverse entry.
            std::vector<size_t> deleted_internal_ids;
            for (auto i : claimed) {
                if (std::atomic_ref(status_[i]).load(std::memory_order_acquire) ==
                    SlotMetadata::RollingBack) {
                    // Leave every mapping intact. The guard restores the claims
                    // after both locks are released.
                    return 0;
                }
                if (translator_.has_internal(i)) {
                    deleted_internal_ids.push_back(i);
                }
            }
            if (!deleted_internal_ids.empty()) {
                translator_.delete_internal(deleted_internal_ids, false);
            }
            // The anchor's external mapping is removed above like any deletion,
            // but its data/edges remain routing-only until exclusive compaction.
            for (auto i : claimed) {
                if (i != anchor) {
                    // Keep the list for concurrent walks; compaction clears it.
                    std::atomic_ref<SlotMetadata>(status_[i])
                        .store(SlotMetadata::Empty, std::memory_order_release);
                }
            }
        }
        rollback.dismiss();
        return claimed.size();
    }

  public:
    ///
    /// @brief Consolidate only the soft-deleted entries listed in `ids`.
    ///
    /// * Listed IDs to be removed must have been previously soft-deleted via
    ///   `delete_entries`. IDs that are not currently soft-deleted (never existed,
    ///   already consolidated, or still Valid/Pending) are skipped.
    ///
    /// * Each consolidated ID loses its translator entry. Its graph slot is
    ///   unlinked and set to `Empty`, except for the routing anchor: that single
    ///   Deleted slot remains traversable, but never returnable, until `compact()`.
    ///
    /// * If another consolidation fails, its rollback can cancel work in this call.
    ///   This call then skips the cancelled slots and can return a smaller count
    ///   without throwing. A rollback can also return a previously counted slot to
    ///   `Deleted` without restoring its ID mapping. Retrying by external ID cannot
    ///   reach that slot. Pass the original `DeleteResponse` to `consolidate_edges_of`
    ///   or call `consolidate()` or `compact()`.
    ///
    /// @param ids External IDs to consolidate.
    ///
    /// @returns The number of listed IDs that were consolidated.
    ///
    template <typename T> size_t consolidate(const T& ids) {
        auto save_lock = lock_save_shared();
        auto compact_lock = lock_storage_shared();

        // Collect the internal slots of the listed, already-soft-deleted IDs.
        tsl::robin_set<Idx> targets;
        {
            std::shared_lock lock{*translator_mutex_};
            for (auto i : ids) {
                if (!translator_.has_external(i)) {
                    continue; // Already consolidated, or never existed.
                }
                auto internal = translator_.get_internal(i);
                if (!is_deleted(internal)) {
                    continue; // Not soft-deleted — nothing to consolidate.
                }
                targets.insert(lib::narrow_cast<Idx>(internal));
            }
        }

        return consolidate_locked({targets.begin(), targets.end()});
    }

    ///
    /// @brief Consolidate only the soft-deleted slots listed in `response`.
    ///
    /// * Same effect as `consolidate(ids)`, addressed by internal ID, so it also reaches
    ///   a Deleted slot whose external ID was reassigned by a later `add_points`.
    ///
    /// * Does nothing if the index was compacted after `delete_entries()` filled
    ///   `response`: its internal IDs may now name other slots.
    ///
    /// * Listed slots that are not currently Deleted, or are outside the index, are
    ///   skipped.
    ///
    /// * The rollback rules for `consolidate(ids)` apply here too. This call can
    ///   return a partial count without throwing. Even a slot counted as consolidated
    ///   can revert to `Deleted`. Keep `response` if you want to retry those slots
    ///   before the next compaction.
    ///
    /// @param response What `delete_entries()` reported.
    ///
    /// @returns The number of listed slots that were consolidated
    ///
    size_t consolidate_edges_of(const DeleteResponse& response) {
        auto save_lock = lock_save_shared();
        auto compact_lock = lock_storage_shared();
        if (response.epoch != compaction_epoch_) {
            // compaction was launched between delete and consolidate calls
            return 0;
        }

        tsl::robin_set<Idx> targets;
        for (auto i : response.internal_ids) {
            const auto id = static_cast<size_t>(i);
            if (id < status_.size() && is_deleted(id)) {
                targets.insert(lib::narrow_cast<Idx>(id));
            }
        }

        return consolidate_locked({targets.begin(), targets.end()});
    }

    ///// Saving

    VamanaIndexParameters parameters() const {
        return {
            entry_point(),
            {alpha_,
             graph_.max_degree(),
             get_construction_window_size(),
             get_max_candidates(),
             prune_to_,
             get_full_search_history()},
            get_search_parameters()};
    }

    static constexpr lib::Version save_version = lib::Version(0, 0, 1);
    void save(
        const std::filesystem::path& config_directory,
        const std::filesystem::path& graph_directory,
        const std::filesystem::path& data_directory
    ) {
        std::lock_guard gatekeeper_lock{*save_gatekeeper_};
        std::lock_guard save_lock{*save_mutex_};
        vamana::detail::save_dynamic_index(
            *this, config_directory, graph_directory, data_directory
        );
    }

    void save(std::ostream& os) {
        std::lock_guard gatekeeper_lock{*save_gatekeeper_};
        std::lock_guard save_lock{*save_mutex_};
        vamana::detail::save_dynamic_index(*this, os);
    }

    /////
    ///// Calibrate
    /////

    // Return the maximum degree of the graph.
    size_t max_degree() const { return graph_.max_degree(); }

    // Experimental algorithm.
    //
    // Optimize search_window_size and capacity.
    // See calibrate.h for more details.
    template <
        data::ImmutableMemoryDataset Queries,
        data::ImmutableMemoryDataset GroundTruth>
    VamanaSearchParameters calibrate(
        const Queries& queries,
        const GroundTruth& groundtruth,
        size_t num_neighbors,
        double target_recall,
        const CalibrationParameters& calibration_parameters = {}
    ) {
        return vamana::detail::calibrate_dynamic_index(
            *this,
            queries,
            groundtruth,
            num_neighbors,
            target_recall,
            calibration_parameters
        );
    }

    /// @brief Reconstruct vectors.
    ///
    /// Reconstruct each vector indexed by an external ID and store the results into
    /// ``dst``.
    ///
    /// Preconditions:
    /// - ``ids.size() == svs::getsize<0>(dst)``: Each ID has a corresponding entry in the
    ///     destination array.
    /// - All indices are valid external IDs for this index.
    /// - ``svs::getsize<1>(dst) == dimensions()``: The space allocated for each vector in
    ///     ``dst`` is correct.
    ///
    /// An exception will be thrown if any of these pre-conditions does not hold.
    /// If such an exception is thrown, the argument ``dst`` will be left unmodified.
    template <std::unsigned_integral I, svs::Arithmetic T>
    void reconstruct_at(data::SimpleDataView<T> dst, std::span<const I> ids) {
        const size_t ids_size = ids.size();
        const size_t dst_size = dst.size();
        const size_t dst_dims = dst.dimensions();

        if (ids_size != dst_size) {
            throw ANNEXCEPTION(
                "IDs span has size {} but destination has {} vectors!", ids_size, dst_size
            );
        }

        if (dst_dims != dimensions()) {
            throw ANNEXCEPTION(
                "Destination has dimensions {} but index is {}!", dst_dims, dimensions()
            );
        }

        // Lock order: compact_mutex_ then translator_mutex_ (global order).
        // compact_mutex_ shared guards data_/graph_ against compact()'s shrink;
        // translator_mutex_ shared guards the ID translation reads below.
        auto compact_lock = lock_storage_shared();
        std::shared_lock lock{*translator_mutex_};

        // Bounds checking.
        for (size_t i = 0; i < ids_size; ++i) {
            I id = ids[i]; // inbounds by loop bounds.
            if (!unsafe_has_id(id)) {
                throw ANNEXCEPTION("ID {} with value {} is out of bounds!", i, id);
            }
        }

        // Prerequisites checked - proceed with the operation.
        // TODO: Communicate the requested decompression type to the backend dataset to
        // allow more fine-grained specialization?
        auto threaded_function = [&](auto is, uint64_t SVS_UNUSED(tid)) {
            auto accessor = extensions::reconstruct_accessor(data_);
            for (auto i : is) {
                auto id = unsafe_translate_external_id(ids[i]);
                dst.set_datum(i, accessor(data_, id));
            }
        };
        threads::parallel_for(
            threadpool_, threads::StaticPartition{ids_size}, threaded_function
        );
    }

    /// Invoke the provided callable with constant references to the contained graph, data,
    /// and entry points.
    ///
    /// This function is meant to provide a means for implementing experimental algorithms
    /// on the contained data structures. The entry-point span is a snapshot valid
    /// only during the callback; it is empty when no routing anchor exists.
    template <typename F> void experimental_escape_hatch(F&& f) const {
        const Idx seed = entry_point();
        std::invoke(
            SVS_FWD(f),
            graph_,
            data_,
            distance_,
            std::span<const Idx>{&seed, seed == NO_ENTRY ? size_t{0} : size_t{1}}
        );
    }

    /////
    ///// Debug
    /////

    const Data& view_data() const { return data_; }
    const Graph& view_graph() const { return graph_; }

    // Not synchronized: callers must exclude concurrent mutation.
    const ConcurrentIDTranslator& view_translator() const { return translator_; }

    // Not synchronized: callers must exclude concurrent mutation.
    std::vector<SlotMetadata> status_snapshot() const {
        auto result = std::vector<SlotMetadata>(status_.size());
        for (size_t i = 0, imax = result.size(); i < imax; ++i) {
            result[i] = status_[i];
        }
        return result;
    }

    ///
    /// @brief Verify the invariants of this data structure.
    ///
    /// @param allow_deleted Enable or disable deleted entries.
    ///
    void debug_check_invariants(bool allow_deleted) const {
        debug_check_size();
        debug_check_graph_consistency(allow_deleted);
    }

    ///
    /// Make sure that the capacities of the main data structures (graph, data, metadata)
    /// agree.
    ///
    void debug_check_size() const {
        size_t data_size = data_.size();
        auto throw_size_error = [=](const std::string& name, size_t other_size) {
            throw ANNEXCEPTION(
                "SIZE INVARIANT: Data size is {} but {} is {}.", data_size, name, other_size
            );
        };

        size_t graph_size = graph_.n_nodes();
        if (data_size != graph_size) {
            throw_size_error("graph", graph_size);
        }

        size_t status_size = status_.size();
        if (data_size != status_size) {
            throw_size_error("metadata", status_size);
        }
    }

    ///
    /// @brief Ensure the graph is in a consistent state.
    ///
    /// @param allow_deleted Flag to indicate if nodes marked as `Deleted` are okay
    ///    for consideration. Following a consolidation, this should be ``false``.
    ///    Otherwise, this should be ``true``.
    ///
    /// The retained routing anchor is allowed even when Deleted; its outgoing
    /// adjacency is checked as well. Other Deleted slots require allow_deleted.
    ///
    /// This operation should be run after ``debug_check_size()`` to ensure that
    /// the sizes of the underlying data structures are consistent.
    ///
    void debug_check_graph_consistency(bool allow_deleted = false) const {
        const Idx anchor = entry_point();
        auto is_valid = [&, allow_deleted = allow_deleted](size_t i) {
            const auto& metadata = status_[i];
            // Use a switch to get a compiler error is we add states to `SlotMetadata`.
            switch (metadata) {
                case SlotMetadata::Valid: {
                    return true;
                }
                case SlotMetadata::Consolidating:
                case SlotMetadata::RollingBack:
                case SlotMetadata::Deleted: {
                    return allow_deleted || i == anchor;
                }
                case SlotMetadata::Empty: {
                    return false;
                }
                case SlotMetadata::Pending: {
                    // In-flight add: edges may be only partially published.
                    // Treat as not-yet-live for consistency checking.
                    return false;
                }
            }
            // Make GCC happy.
            return false;
        };

        for (size_t i = 0, imax = graph_.n_nodes(); i < imax; ++i) {
            if (!is_valid(i)) {
                continue;
            }

            size_t count = 0;
            for (auto j : graph_.get_node(i)) {
                if (!is_valid(j)) {
                    const auto& metadata = status_[j];
                    throw ANNEXCEPTION(
                        "Node number {} has an invalid ({}) neighbor ({}) at position {}!",
                        i,
                        concurrent::name(metadata),
                        j,
                        count
                    );
                }
                count++;
            }
        }
    }

    ///// Distance

    /// @brief Compute the distance between an external vector and a vector in the index.
    template <typename ExternalId, typename Query>
    double get_distance(const ExternalId& external_id, const Query& query) const {
        // Lock order: compact_mutex_ then translator_mutex_ (global order).
        // compact_mutex_ shared guards data_ against compact()'s shrink;
        // translator_mutex_ shared guards the ID translation read.
        auto compact_lock = lock_storage_shared();
        std::shared_lock lock{*translator_mutex_};

        // Check if the external ID exists
        if (!unsafe_has_id(external_id)) {
            throw ANNEXCEPTION(
                "ID {} is out of bounds for index of size {}!", external_id, size()
            );
        }
        // Verify dimensions match
        const size_t query_size = query.size();
        const size_t index_vector_size = dimensions();
        if (query_size != index_vector_size) {
            throw ANNEXCEPTION(
                "Incompatible dimensions. Query has {} while the index expects {}.",
                query_size,
                index_vector_size
            );
        }

        // Translate external ID to internal ID
        auto internal_id = unsafe_translate_external_id(external_id);

        // Call extension for distance computation
        return extensions::get_distance_ext(data_, distance_, internal_id, query);
    }

    ///
    /// @brief Top up an under-filled search buffer with a linear scan.
    ///
    /// The search of the batch iterator continues from the candidates kept by the previous
    /// batch and may return fewer than ``target_window()`` valid neighbors. This
    /// supplements the buffer by scanning the ID translation.
    ///
    /// **Precondition:** the caller holds ``compact_mutex_`` shared (the batch iterator
    /// does). This is why the generic ``extensions::check_and_supplement_search_buffer`` is
    /// not used here: it reaches back through ``index.get_distance()``, which takes
    /// ``compact_mutex_`` shared a *second* time on the same thread. Recursive shared
    /// acquisition of a ``std::shared_mutex`` is undefined behavior and deadlocks against
    /// a queued writer. It also iterates a snapshot from ``external_ids()``, which reads
    /// ``translator_`` unlocked. Both are avoided by doing the scan here, under
    /// ``translator_mutex_`` shared (preserving the global compact -> translator order)
    /// and skipping slots that are no longer ``Valid``.
    ///
    /// Called through ``extensions::check_and_supplement_search_buffer``.
    ///
    template <typename SearchBuffer, typename Query>
    void supplement_search_buffer(SearchBuffer& search_buffer, const Query& query) const {
        if (search_buffer.valid() >= search_buffer.target_window() ||
            search_buffer.valid() >= size()) {
            return;
        }
        search_buffer.sort();

        // translator_mutex_ shared: guards both the traversal of ``translator_`` and the
        // internal IDs it yields against erasure by consolidate()/compact().
        std::shared_lock translator_lock{*translator_mutex_};
        auto builder = internal_search_builder();
        for (auto pair : translator_) {
            auto internal_id = pair.second;
            // Skip slots pending deferred translator cleanup, reserved by an in-flight
            // add_points, or otherwise not live.
            if (std::atomic_ref<SlotMetadata>(const_cast<SlotMetadata&>(status_[internal_id]
                                              ))
                    .load(std::memory_order_acquire) != SlotMetadata::Valid) {
                continue;
            }
            auto dist = extensions::get_distance_ext(data_, distance_, internal_id, query);
            search_buffer.insert(builder(internal_id, dist));
            if (search_buffer.valid() >= search_buffer.target_window()) {
                break;
            }
        }
    }

    template <typename QueryType>
    auto make_batch_iterator(
        std::span<const QueryType> query,
        size_t extra_search_buffer_capacity = svs::UNSIGNED_INTEGER_PLACEHOLDER
    ) const {
        return BatchIterator(*this, query, extra_search_buffer_capacity);
    }
};

///// Deduction Guides.
// Guide for building.
template <typename Data, typename Dist, typename ExternalIds>
MutableVamanaIndex(const VamanaBuildParameters&, Data, const ExternalIds&, Dist, size_t)
    -> MutableVamanaIndex<graphs::SimpleBlockedGraph<uint32_t>, Data, Dist>;

template <typename Data, typename Dist, typename ExternalIds, threads::ThreadPool Pool>
MutableVamanaIndex(const VamanaBuildParameters&, Data, const ExternalIds&, Dist, Pool)
    -> MutableVamanaIndex<graphs::SimpleBlockedGraph<uint32_t>, Data, Dist>;

// Guide with logging
template <typename Data, typename Dist, typename ExternalIds, threads::ThreadPool Pool>
MutableVamanaIndex(
    const VamanaBuildParameters&,
    Data,
    const ExternalIds&,
    Dist,
    Pool,
    svs::logging::logger_ptr
) -> MutableVamanaIndex<graphs::SimpleBlockedGraph<uint32_t>, Data, Dist>;

template <typename Data, typename Dist, typename ExternalIds>
MutableVamanaIndex(
    const VamanaBuildParameters&,
    Data,
    const ExternalIds&,
    Dist,
    size_t,
    svs::logging::logger_ptr
) -> MutableVamanaIndex<graphs::SimpleBlockedGraph<uint32_t>, Data, Dist>;

///
/// @brief Build an index whose data and graph both use grow-stable storage.
///
/// The loaded dataset must use a ``SegmentedBlocked`` allocator, otherwise concurrent
/// ``add_points`` could relocate storage under lock-free readers.
///
template <
    typename DataProto,
    typename Distance,
    typename ExternalIdsProto,
    typename ThreadPoolProto,
    typename GraphAllocator = SegmentedBlocked<HugepageAllocator<uint32_t>>>
auto auto_dynamic_build(
    const VamanaBuildParameters& parameters,
    DataProto&& data_proto,
    ExternalIdsProto&& external_ids_proto,
    Distance distance,
    ThreadPoolProto threadpool_proto,
    const GraphAllocator& graph_allocator = {},
    svs::logging::logger_ptr logger = svs::logging::get()
) {
    static_assert(
        is_segmented_blocked_v<GraphAllocator>,
        "The concurrent index graph requires a SegmentedBlocked allocator."
    );
    auto threadpool = threads::as_threadpool(std::move(threadpool_proto));
    auto data = svs::detail::dispatch_load(SVS_FWD(data_proto), threadpool);
    auto external_ids = svs::detail::dispatch_load(SVS_FWD(external_ids_proto), threadpool);

    using data_type = decltype(data);
    static_assert(
        is_segmented_blocked_v<typename data_type::allocator_type>,
        "The concurrent index requires a dataset with a SegmentedBlocked allocator."
    );
    using graph_type =
        graphs::SimpleBlockedGraph<uint32_t, typename GraphAllocator::allocator_type>;
    using index_type = MutableVamanaIndex<graph_type, data_type, Distance>;

    auto verified_parameters = parameters;
    verify_and_set_default_index_parameters(verified_parameters, distance);

    auto graph =
        graph_type{data.size(), verified_parameters.graph_max_degree, graph_allocator};
    return index_type(
        verified_parameters,
        std::move(graph),
        std::move(data),
        std::move(distance),
        external_ids,
        std::move(threadpool),
        std::move(logger)
    );
}

// Assembly
namespace detail {
template <typename Graph>
void validate_loaded_graph(Graph& graph, std::span<const SlotMetadata> status) {
    const size_t n = graph.n_nodes();
    if (status.size() != n) {
        throw ANNEXCEPTION("Loaded {} slot states for {} nodes", status.size(), n);
    }
    const auto max_degree = graph.max_degree();
    for (size_t src = 0; src < n; ++src) {
        // Assembly clears stale edges in Empty rows before rebuilding reverse edges.
        if (status[src] == SlotMetadata::Empty) {
            continue;
        }
        // get_node() clamps the degree for concurrent readers, hiding malformed rows.
        auto row = graph.get_data().get_datum(src);
        const auto degree = row.front();
        if (degree > max_degree) {
            throw ANNEXCEPTION(
                "Node {} has degree {} above the maximum {}", src, degree, max_degree
            );
        }
        // v0.6.0 could save links to Empty slots. Assembly clears their rows, and
        // compaction assumes no incoming edges when it drops or reuses a slot.
        auto neighbors = row.subspan(1, degree);
        auto removed = std::ranges::remove_if(neighbors, [&](auto dst) {
            if (dst >= n) {
                throw ANNEXCEPTION("Node {} has neighbor {} outside [0, {})", src, dst, n);
            }
            return status[dst] == SlotMetadata::Empty;
        });
        if (!removed.empty()) {
            row.front() -= lib::narrow_cast<typename Graph::index_type>(removed.size());
        }
    }
}
} // namespace detail

template <
    typename ConfigProto,
    typename GraphLoader,
    typename DataLoader,
    typename Distance,
    typename ThreadPoolProto>
// Streams derived from std::istream would otherwise bind here over the stream overload.
    requires(!std::is_base_of_v<std::istream, std::remove_cvref_t<ConfigProto>>)
auto auto_dynamic_assemble(
    ConfigProto&& config_proto,
    GraphLoader&& graph_loader,
    DataLoader&& data_loader,
    Distance distance,
    ThreadPoolProto threadpool_proto,
    // Set this to `true` to use the identity map for ID translation.
    // This allows us to read files generated by the static index construction routines
    // to easily benchmark the static versus dynamic implementation.
    //
    // This is an internal API and should not be considered officially supported nor stable.
    bool debug_load_from_static = false,
    svs::logging::logger_ptr logger = svs::logging::get()
) {
    // Load the dataset
    auto threadpool = threads::as_threadpool(std::move(threadpool_proto));
    auto data = svs::detail::dispatch_load(SVS_FWD(data_loader), threadpool);
    static_assert(
        is_segmented_blocked_v<typename decltype(data)::allocator_type>,
        "The concurrent index requires a dataset with a SegmentedBlocked allocator."
    );

    // Load the graph.
    auto graph = svs::detail::dispatch_load(SVS_FWD(graph_loader), threadpool);
    static_assert(
        is_segmented_blocked_v<typename decltype(graph)::allocator_type>,
        "The concurrent index requires a graph with a SegmentedBlocked allocator."
    );

    // Make sure the data and the graph have the same size.
    auto datasize = data.size();
    auto graphsize = graph.n_nodes();
    if (datasize != graphsize) {
        throw ANNEXCEPTION(
            "Reloaded data has {} nodes while the graph has {} nodes!", datasize, graphsize
        );
    }

    // // Unload the ID translator and config parameters.
    // auto reloader = lib::LoadOverride{[&](const lib::LoadTable& table) {
    //     // If loading from the static index, then the table we receive is itself the
    //     // parameters table.
    //     //
    //     // There will also be no index translation, so we use the identity translation
    //     // since the internal and external IDs for the static index are the samen.
    //     if (debug_load_from_static) {
    //         return std::make_tuple(
    //             // TODO: Provide a better method of loading directly from a load-table
    //             // and correctly handling contexts.
    //             lib::load<VamanaIndexParameters>(table.unwrap(), ctx),
    //             IDTranslator(IDTranslator::Identity(datasize))
    //         );
    //     } else {
    //         return std::make_tuple(
    //             lib::load_at<VamanaIndexParameters>(table, "parameters", ctx),
    //             lib::load_at<IDTranslator>(table, "translation", ctx)
    //         );
    //     }
    // }};
    // auto [parameters, translator] = lib::load_from_disk(reloader, config_path);
    auto [parameters, translator, status] = vamana::detail::auto_load_state<SlotMetadata>(
        std::forward<ConfigProto>(config_proto), debug_load_from_static, datasize
    );
    if constexpr (std::is_convertible_v<ConfigProto, std::filesystem::path>) {
        detail::validate_loaded_graph(graph, status);
    }

    // Copied state may contain holes; the constructor validates status against translator.
    return MutableVamanaIndex{
        parameters,
        std::move(data),
        std::move(graph),
        std::move(distance),
        status,
        std::move(translator),
        std::move(threadpool),
        std::move(logger)};
}

template <
    typename LazyGraphLoader,
    typename LazyDataLoader,
    typename Distance,
    typename ThreadPoolProto>
auto auto_dynamic_assemble(
    std::istream& is,
    LazyGraphLoader graph_loader,
    LazyDataLoader data_loader,
    Distance distance,
    ThreadPoolProto threadpool_proto,
    bool SVS_UNUSED(debug_load_from_static) = false,
    svs::logging::logger_ptr logger = svs::logging::get()
) {
    // Without it, the caller's stream swallows its failures, including a failed allocation.
    auto throwing = lib::ThrowingStreamScope{is};
    // Read the combined TOML (parameters + translation)
    // and the translator binary data.
    auto table = lib::detail::read_metadata(is);
    auto version = table.template cast<toml::table>().version();

    auto parameters = lib::load<VamanaIndexParameters>(
        table.template cast<toml::table>().at("parameters").template cast<toml::table>()
    );

    auto translation =
        table.template cast<toml::table>().at("translation").template cast<toml::table>();

    // Legacy streams have one translation per slot. Newer streams can have holes.
    const bool has_status = version == lib::Version(0, 0, 1);
    const auto num_slots =
        has_status ? lib::load_at<size_t>(table.template cast<toml::table>(), "num_status")
                   : lib::load_at<size_t>(translation, "num_points");
    constexpr auto max_slots = std::numeric_limits<IDTranslator::internal_id_type>::max();
    if (num_slots > max_slots) {
        throw ANNEXCEPTION(
            "Slot count {} exceeds the index limit {}", num_slots, max_slots
        );
    }
    auto translator = IDTranslator::load(translation, is, num_slots);

    auto status = std::vector<SlotMetadata>();
    if (has_status) {
        status.resize(num_slots);
        lib::read_binary(is, status);
    }

    auto data = data_loader();
    auto graph = graph_loader();

    auto datasize = data.size();
    auto graphsize = graph.n_nodes();
    if (datasize != graphsize) {
        throw ANNEXCEPTION(
            "Reloaded data has {} nodes while the graph has {} nodes!", datasize, graphsize
        );
    }

    if (!has_status) {
        status.assign(datasize, SlotMetadata::Valid);
    }
    detail::validate_loaded_graph(graph, status);

    auto threadpool = threads::as_threadpool(std::move(threadpool_proto));
    return MutableVamanaIndex{
        parameters,
        std::move(data),
        std::move(graph),
        std::move(distance),
        std::move(status),
        std::move(translator),
        std::move(threadpool),
        std::move(logger)};
}

} // namespace svs::index::vamana::concurrent
