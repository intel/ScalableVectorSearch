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
#include <memory>
#include <stdexcept>
#include <vector>

// Include the flat index to spin-up exhaustive searches on demand.
#include "svs/index/flat/flat.h"

// svs
#include "svs/concepts/distance.h"
#include "svs/core/data.h"
#include "svs/core/distance.h"
#include "svs/core/graph.h"
#include "svs/core/loading.h"
#include "svs/core/logging.h"
#include "svs/core/medioid.h"
#include "svs/core/query_result.h"
#include "svs/core/recall.h"
#include "svs/core/translation.h"
#include "svs/index/vamana/consolidate.h"
#include "svs/index/vamana/dynamic_search_buffer.h"
#include "svs/index/vamana/greedy_search.h"
#include "svs/index/vamana/index.h"
#include "svs/index/vamana/vamana_build.h"
#include "svs/lib/boundscheck.h"
#include "svs/lib/preprocessor.h"
#include "svs/lib/threads.h"

namespace svs::index::vamana {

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
enum class SlotMetadata : uint8_t { Empty = 0x00, Valid = 0x01, Deleted = 0x02 };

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

// clang-format off
inline constexpr std::string_view name(SlotMetadata metadata) {
    #define SVS_SWITCH_RETURN(x) case x: { return name<x>(); }
    switch (metadata) {
        SVS_SWITCH_RETURN(SlotMetadata::Empty)
        SVS_SWITCH_RETURN(SlotMetadata::Valid)
        SVS_SWITCH_RETURN(SlotMetadata::Deleted)
    }
    #undef SVS_SWITCH_RETURN
    throw ANNEXCEPTION("Unreachable!");
}
// clang-format on

///
/// @brief What the concurrent index's `delete_entries()` reports for a later
/// `consolidate_edges_of()`.
///
/// Internal IDs change only when the index is compacted, so the IDs are valid only
/// while `epoch` matches the index.
///
struct DeleteResponse {
    /// Internal IDs of the entries the call deleted.
    std::vector<size_t> internal_ids;
    /// Compaction epoch of the index when they were deleted.
    size_t epoch = 0;
};

class ValidBuilder {
  public:
    ValidBuilder(const std::vector<SlotMetadata>& status)
        : status_{status} {}

    template <typename I>
    constexpr PredicatedSearchNeighbor<I> operator()(I i, float distance) const {
        bool invalid = getindex(status_, i) == SlotMetadata::Deleted;
        // This neighbor should be skipped if the metadata corresponding to the given index
        // marks this slot as deleted.
        return PredicatedSearchNeighbor<I>(i, distance, !invalid);
    }

  private:
    const std::vector<SlotMetadata>& status_;
};

// Separate template so the regular search compiles without any filter check.
template <typename Filter> class FilteredValidBuilder {
  public:
    FilteredValidBuilder(const IDTranslator& translator, const Filter& filter)
        : translator_{translator}
        , filter_{filter} {}

    template <typename I>
    constexpr PredicatedSearchNeighbor<I> operator()(I i, float distance) const {
        using id_type = typename IDTranslator::external_id_type;
        constexpr id_type invalid_id = std::numeric_limits<id_type>::max();
        // delete_entries clears the translator entry, so a missing id means deleted.
        auto id = translator_.get_external_or(i, invalid_id);
        bool valid = id != invalid_id && filter_(id);
        return PredicatedSearchNeighbor<I>(i, distance, valid);
    }

  private:
    const IDTranslator& translator_;
    const Filter& filter_;
};

namespace detail {

template <typename Index>
void save_dynamic_index(
    Index& index,
    const std::filesystem::path& config_directory,
    const std::filesystem::path& graph_directory,
    const std::filesystem::path& data_directory
) {
    if constexpr (!Index::saves_slot_status) {
        // Post-consolidation, all entries should be "valid".
        // Therefore, we don't need to save the slot metadata.
        index.consolidate();
        index.compact();
    }
    std::vector<uint8_t> status;
    if constexpr (Index::saves_slot_status) {
        for (auto slot : index.status_snapshot()) {
            if (slot == decltype(slot)::Pending) {
                throw ANNEXCEPTION("Cannot save an index with pending slots");
            }
            status.push_back(static_cast<uint8_t>(slot));
        }
    }

    // Save auxiliary data structures.
    lib::save_to_disk(
        lib::SaveOverride([&](const lib::SaveContext& ctx) {
            // Save the construction parameters.
            auto table = lib::SaveTable(
                "vamana_dynamic_auxiliary_parameters",
                Index::save_version,
                {
                    {"name", lib::save(index.name())},
                    {"parameters", lib::save(index.parameters(), ctx)},
                    {"translation", lib::save(index.view_translator(), ctx)},
                }
            );
            if constexpr (Index::saves_slot_status) {
                table.insert("status", lib::save(lib::BinaryBlobSaver(status), ctx));
            }
            return table;
        }),
        config_directory
    );

    // Save the dataset.
    lib::save_to_disk(index.view_data(), data_directory);
    // Save the graph.
    lib::save_to_disk(index.view_graph(), graph_directory);
}

template <typename Index> void save_dynamic_index(Index& index, std::ostream& os) {
    if constexpr (!Index::saves_slot_status) {
        // Post-consolidation, all entries should be "valid".
        // Therefore, we don't need to save the slot metadata.
        index.consolidate();
        index.compact();
    }
    std::vector<uint8_t> status;
    if constexpr (Index::saves_slot_status) {
        for (auto slot : index.status_snapshot()) {
            if (slot == decltype(slot)::Pending) {
                throw ANNEXCEPTION("Cannot save an index with pending slots");
            }
            status.push_back(static_cast<uint8_t>(slot));
        }
    }

    lib::begin_serialization(os);
    auto save_table = lib::SaveTable(
        "vamana_dynamic_auxiliary_parameters",
        Index::save_version,
        {
            {"name", lib::save(index.name())},
            {"parameters", lib::save(index.parameters())},
            {"translation", lib::detail::exit_hook(index.view_translator().metadata())},
        }
    );
    if constexpr (Index::saves_slot_status) {
        save_table.insert("num_status", lib::save(status.size()));
    }
    lib::save_to_stream(save_table, os);
    index.view_translator().save(os);
    if constexpr (Index::saves_slot_status) {
        lib::write_binary(os, status);
    }

    // Save the dataset.
    lib::save_to_stream(index.view_data(), os);
    // Save the graph.
    lib::save_to_stream(index.view_graph(), os);
}

template <
    typename Index,
    data::ImmutableMemoryDataset Queries,
    data::ImmutableMemoryDataset GroundTruth>
VamanaSearchParameters calibrate_dynamic_index(
    Index& index,
    const Queries& queries,
    const GroundTruth& groundtruth,
    size_t num_neighbors,
    double target_recall,
    const CalibrationParameters& calibration_parameters
) {
    // Preallocate the destination for search.
    // Further, reference the search lambda in the recall lambda.
    auto results = svs::QueryResult<size_t>{queries.size(), num_neighbors};

    auto do_search = [&](const typename Index::search_parameters_type& p) {
        index.search(results.view(), queries, p);
    };

    auto compute_recall = [&](const typename Index::search_parameters_type& p) {
        // Calling `do_search` will mutate `results`.
        do_search(p);
        return svs::k_recall_at_n(results, groundtruth, num_neighbors, num_neighbors);
    };

    auto p = vamana::calibrate(
        calibration_parameters,
        index,
        num_neighbors,
        target_recall,
        compute_recall,
        do_search,
        index.get_logger()
    );

    index.set_search_parameters(p);
    return p;
}

} // namespace detail

template <graphs::MemoryGraph Graph, typename Data, typename Dist>
class MutableVamanaIndex {
    friend class MultiMutableVamanaIndex<Graph, Data, Dist>;

  public:
    // Traits
    static constexpr bool supports_insertions = true;
    static constexpr bool supports_deletions = true;
    static constexpr bool supports_saving = true;
    static constexpr bool needs_id_translation = true;
    static constexpr bool saves_slot_status = false;

    // Type Aliases
    using Idx = typename Graph::index_type;
    using internal_id_type = Idx;
    using external_id_type = size_t;
    using value_type = typename Data::value_type;
    using const_value_type = typename Data::const_value_type;
    static constexpr size_t extent = Data::extent;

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
    std::vector<SlotMetadata> status_;
    size_t first_empty_ = 0;
    IDTranslator translator_;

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
  public:
    // Constructors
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
        : graph_{std::move(graph)}
        , data_{std::move(data)}
        , entry_point_{entry_point}
        , status_(data_.size(), SlotMetadata::Valid)
        , first_empty_{data_.size()}
        , translator_()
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
    }

    template <typename ExternalIds, typename ThreadPoolProto>
    MutableVamanaIndex(
        const VamanaBuildParameters& parameters,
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
              std::move(graph),
              std::move(data),
              entry_point,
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
        if (data_.size() == 0) {
            return;
        }
        // Perform graph construction.
        auto builder = VamanaBuilder(
            graph_,
            data_,
            distance_,
            build_parameters_,
            threadpool_,
            extensions::estimate_prefetch_parameters(data_),
            logger_
        );
        builder.construct(1.0f, entry_point_[0], logging::Level::Trace, logger_);
        builder.construct(
            build_parameters_.alpha, entry_point_[0], logging::Level::Trace, logger_
        );
    }

    ///
    /// Build a graph from scratch. A dataset with known dimensions and zero rows
    /// can be populated later with `add_points`.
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
        : graph_(Graph{data.size(), parameters.graph_max_degree})
        , data_(std::move(data))
        , entry_point_{0}
        , status_(data_.size(), SlotMetadata::Valid)
        , first_empty_{data_.size()}
        , translator_()
        , distance_(std::move(distance_function))
        , threadpool_(threads::as_threadpool(std::move(threadpool_proto)))
        , search_parameters_(vamana::construct_default_search_parameters(data_))
        , build_parameters_(parameters)
        , logger_{std::move(logger)} {
        if (data_.size() != external_ids.size()) {
            throw ANNEXCEPTION("Data size does not match external IDs size");
        }

        // Verify and set defaults directly on the input parameters
        verify_and_set_default_index_parameters(build_parameters_, distance_);

        // Set graph again as verify function might change graph_max_degree parameter
        graph_ = Graph{data_.size(), build_parameters_.graph_max_degree};
        construction_window_size_ = build_parameters_.window_size;
        max_candidates_ = build_parameters_.max_candidate_pool_size;
        prune_to_ = build_parameters_.prune_to;
        alpha_ = build_parameters_.alpha;
        use_full_search_history_ = build_parameters_.use_full_search_history;

        // Setup the initial translation of external to internal ids.
        translator_.insert(external_ids, threads::UnitRange<Idx>(0, external_ids.size()));

        if (data_.size() == 0) {
            return;
        }
        entry_point_[0] =
            lib::narrow<Idx>(extensions::compute_entry_point(data_, threadpool_));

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
    }

    /// @brief Post re-load / copy constructor.
    ///
    /// Preconditions
    ///
    /// * data.size() == graph.n_nodes() == status.size(): The graph, the data, and the
    /// status have the same number of entries.
    /// * The span of internal ID's in translator covers exactly `Valid` entries in the
    /// status vector.
    template <threads::ThreadPool Pool>
    MutableVamanaIndex(
        const VamanaIndexParameters& config,
        data_type data,
        graph_type graph,
        const Dist& distance_function,
        std::vector<SlotMetadata> status,
        IDTranslator translator,
        Pool threadpool,
        svs::logging::logger_ptr logger = svs::logging::get()
    )
        : graph_{std::move(graph)}
        , data_{std::move(data)}
        , entry_point_{lib::narrow<Idx>(config.entry_point)}
        , status_{std::move(status)}
        , first_empty_{status_.size()}
        , translator_{std::move(translator)}
        , distance_{distance_function}
        , threadpool_{std::move(threadpool)}
        , search_parameters_{config.search_parameters}
        , construction_window_size_{config.build_parameters.window_size}
        , max_candidates_{config.build_parameters.max_candidate_pool_size}
        , prune_to_{config.build_parameters.prune_to}
        , alpha_{config.build_parameters.alpha}
        , use_full_search_history_{config.build_parameters.use_full_search_history}
        , logger_{std::move(logger)} {
        if (graph_.n_nodes() != data_.size()) {
            throw ANNEXCEPTION("Graph node count does not match data size");
        }
        if (status_.size() != data_.size()) {
            throw ANNEXCEPTION("Status size does not match data size");
        }
        // TODO: There is the logical error in the add_points() method that needs to be
        // addressed to make the following code correct:
        // first_empty_ = std::find(status_.begin(), status_.end(), SlotMetadata::Empty)
        //                - status_.begin();
    }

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

    /// @brief Return memory breakdown for the index.
    ///
    /// Reports the allocated memory for graph, data, and metadata components. Uses
    /// capacity-based accounting for datasets that expose ``capacity()``, so that block
    /// over-allocation is reflected. Metadata includes status array, entry points, and the
    /// allocated size of the ID translation tables.
    MemoryBreakdown get_memory_breakdown() const {
        using namespace svs::data;
        MemoryBreakdown usage{};
        usage.graph_bytes = dataset_allocated_bytes(graph_.get_data());
        usage.data_bytes = dataset_allocated_bytes(data_);

        size_t metadata_bytes = status_.capacity() * sizeof(SlotMetadata);
        metadata_bytes +=
            entry_point_.capacity() * sizeof(typename entry_point_type::value_type);
        metadata_bytes += translator_.get_memory_usage();
        usage.metadata_bytes = metadata_bytes;
        return usage;
    }

    /// @brief Get the max candidate pool size used while mutating the graph.
    size_t get_max_candidates() const { return max_candidates_; }
    /// @brief Set the max candidate pool size to be used while mutating the graph.
    void set_max_candidates(size_t max_candidates) { max_candidates_ = max_candidates; }
    /// @brief Get the prune_to value used while mutating the graph.
    size_t get_prune_to() const { return prune_to_; }
    /// @brief Set the prune_to value to be used while mutating the graph.
    void set_prune_to(size_t prune_to) { prune_to_ = prune_to; }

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

    ///
    /// @brief Get the internal ID mapped to be `e`.
    ///
    /// @param e The external ID to translate to an internal ID.
    ///
    /// Requires that mapping for `e` exists. Otherwise, all bets are off.
    ///
    /// @see has_id, translate_internal_id
    ///
    Idx translate_external_id(size_t e) const { return translator_.get_internal(e); }

    ///
    /// @brief Check whether the external ID `e` exists in the index.
    ///
    bool has_id(size_t e) const { return translator_.has_external(e); }

    ///
    /// @brief Get the external ID mapped to be `i`.
    ///
    /// @param i The internal ID to translate to an external ID.
    ///
    /// Requires that mapping for `i` exists. Otherwise, all bets are off.
    ///
    size_t translate_internal_id(Idx i) const { return translator_.get_external(i); }

    ///
    /// @brief Call the functor with all external IDs in the index.
    ///
    /// @param f A functor with an overloaded ``operator()(size_t)`` method. Called on
    ///     each external ID in the index.
    ///
    template <typename F> void on_ids(F&& f) const {
        for (auto pair : translator_) {
            f(pair.first);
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
    size_t size() const {
        // NB: Index translation should always be kept in-sync with the number of valid
        // elements.
        return translator_.size();
    }

    ///
    /// @brief Translate in-place a collection of internal IDs to external IDs.
    ///
    /// @param ids The internal IDs to modify.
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
    /// (2) All entries in `ids` should have valid translations. Otherwise, this function's
    ///     behavior is undefined.
    ///
    void translate_to_external(std::span<size_t> ids) {
        // N.B.: lib::narrow_cast should be valid because the origin of the IDs is internal.
        constexpr size_t invalid_id =
            type_traits::sentinel_v<Neighbor<size_t>, std::less<>>.id();
        threads::parallel_for(
            threadpool_,
            threads::StaticPartition{ids.size()},
            [&](const auto is, uint64_t /*tid*/) {
                for (auto i : is) {
                    // Skip the invalid-neighbor marker padding a short row.
                    if (ids[i] == invalid_id) {
                        continue;
                    }
                    ids[i] = translate_internal_id(lib::narrow_cast<Idx>(ids[i]));
                }
            }
        );
    }

    ///
    /// @brief Rename external ID `old_id` to `new_id`, keeping the same stored vector
    /// data and adjacency list.
    ///
    /// @param old_id The existing external ID to rename.
    /// @param new_id The external ID to assign. Must not already exist.
    ///
    /// Requires that `old_id` exists in the index and `new_id` does not; throws
    /// otherwise, leaving the index unmodified. Unlike `delete_entries` followed by
    /// `add_points`, this is a pure bookkeeping operation on the ID translation table --
    /// it does not touch the underlying dataset or graph.
    ///
    /// @see has_id, delete_entries
    ///
    void replace_external_id(size_t old_id, size_t new_id) {
        translator_.remap_external_id(old_id, new_id);
    }

    ///
    /// @brief Get the raw data for external id `e`.
    ///
    auto get_datum(size_t e) const { return data_.get_datum(translate_external_id(e)); }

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
        return FilteredValidBuilder<Filter>{translator_, filter};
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
            // Perform the greedy search using the provided resources.
            greedy_search(
                graph_,
                data_,
                accessor,
                query,
                distance,
                buffer,
                vamana::EntryPointInitializer<Idx>{search_entry_points()},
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

    // Single Search
    /// See ``VamanaIndex::search`` for the returned value.
    template <typename Query, typename Cancel = lib::ReturnsFalseType>
    bool search(
        const Query& query, scratchspace_type& scratch, const Cancel& cancel = Cancel{}
    ) const {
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

    // If ``cancel`` returns ``true``, ``results`` holds the (external) neighbors found so
    // far, followed by the invalid-neighbor marker. See ``VamanaIndex::search``. A search
    // reaching fewer points than requested pads its row the same way.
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
        threads::parallel_for(
            threadpool_,
            threads::StaticPartition{queries.size()},
            [&](const auto is, uint64_t SVS_UNUSED(tid)) {
                size_t num_neighbors = results.n_neighbors();
                auto buffer = search_buffer_type{
                    // Legalize search buffer for this search.
                    sp.buffer_config_.get_total_capacity() < num_neighbors
                        ? SearchBufferConfig{num_neighbors}
                        : sp.buffer_config_,
                    distance::comparator(distance_),
                    sp.search_buffer_visited_set_};

                auto prefetch_parameters = GreedySearchPrefetchParameters{
                    sp.prefetch_lookahead_, sp.prefetch_step_};

                auto scratch = extensions::per_thread_batch_search_setup(data_, distance_);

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

        // After the search procedure, the indices in `results` are internal.
        // Perform one more pass to convert these to external ids.
        // This also runs when the search was cancelled so that the partial results are
        // external; slots holding the invalid-neighbor marker are left untouched.
        translate_to_external({results.indices().begin(), results.indices().size()});
        return completed;
    }

    /// See ``VamanaIndex::range_search``. Deleted points are never returned.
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
        translate_to_external(results.indices());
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
    ///
    /// If the index has no live points, the first added point becomes the entry point.
    ///
    /// When `delete_entries` is called, a soft deletion is performed, marking the entries
    /// as `deleted`. When `consolidate` is called, the state of these deleted entries
    /// becomes `empty`. When `add_points` is called with the `reuse_empty` flag enabled,
    /// the memory is scanned from the beginning to locate and fill these empty entries with
    /// new points.
    ///
    /// @param points Dataset of points to add.
    /// @param external_ids The external IDs of the corresponding points. Must be a
    ///     container implementing forward iteration.
    /// @param reuse_empty A flag that determines whether to reuse empty entries that may
    /// exist after deletion and consolidation. When enabled, scan from the beginning to
    /// find and fill these empty entries when adding new points.
    ///
    template <data::ImmutableMemoryDataset Points, class ExternalIds>
    std::vector<size_t> add_points(
        const Points& points, const ExternalIds& external_ids, bool reuse_empty = false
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
        const bool was_empty = size() == 0;

        // Gather all empty slots.
        std::vector<size_t> slots{};
        slots.reserve(num_points);
        bool have_room = false;

        size_t s = reuse_empty ? 0 : first_empty_;
        size_t smax = status_.size();
        for (; s < smax; ++s) {
            if (status_[s] == SlotMetadata::Empty) {
                slots.push_back(s);
            }
            if (slots.size() == num_points) {
                have_room = true;
                break;
            }
        }

        // Check if we have enough indices. If we don't, we need to resize the data and
        // the graph.
        if (!have_room) {
            size_t needed = num_points - slots.size();
            size_t current_size = data_.size();
            size_t new_size = current_size + needed;
            data_.resize(new_size);

            // Graph resizing marked as un-safe because graph contain internal references
            // and thus it's not a good idea to go around shrinking the graph without care.
            //
            // However, we are only growing here, so resizing will not change any
            // invariants.
            graph_.unsafe_resize(new_size);
            status_.resize(new_size, SlotMetadata::Empty);

            // Append the correct number of extra slots.
            threads::UnitRange<size_t> extra_points{current_size, current_size + needed};
            slots.insert(slots.end(), extra_points.begin(), extra_points.end());
        }
        assert(slots.size() == num_points);

        // Try to update the id translation now that we have internal ids.
        // If this fails, we still haven't mutated the index data structure so we're safe
        // to throw an exception.
        translator_.insert(external_ids, slots);

        // Copy the given points into the data and clear the adjacency lists for the graph.
        copy_points(points, slots);
        clear_lists(slots);

        // The first slot may be nonzero when deleted points still occupy the graph.
        if (was_empty) {
            entry_point_[0] = lib::narrow<Idx>(slots.front());
        }

        // Patch in the new neighbors.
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
        VamanaBuilder builder{
            graph_,
            data_,
            distance_,
            parameters,
            threadpool_,
            prefetch_parameters,
            logger_,
            logging::Level::Trace};
        builder.construct(alpha_, entry_point(), slots, logging::Level::Trace, logger_);
        // Mark all added entries as valid.
        for (const auto& i : slots) {
            status_[i] = SlotMetadata::Valid;
        }

        first_empty_ = std::max(first_empty_, slots.back() + 1);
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
    template <typename T> size_t delete_entries(const T& ids) {
        translator_.check_external_exist(ids.begin(), ids.end());
        for (auto i : ids) {
            delete_entry(translator_.get_internal(i));
        }
        translator_.delete_external(ids);
        return ids.size();
    }

  private:
    // Serialization always stores one entry point. An empty index has none to visit.
    std::span<const Idx> search_entry_points() const {
        return size() == 0 ? std::span<const Idx>{} : lib::as_const_span(entry_point_);
    }

    void delete_entry(size_t i) {
        SlotMetadata& meta = getindex(status_, i);
        assert(meta == SlotMetadata::Valid);
        meta = SlotMetadata::Deleted;
    }

  public:
    bool is_deleted(size_t i) const { return status_[i] != SlotMetadata::Valid; }

    Idx entry_point() const {
        assert(entry_point_.size() == 1);
        return entry_point_[0];
    }

    /// @brief Check if the index has been consolidated - no `Deleted` entries remain.
    bool is_consolidated() const {
        return std::find(status_.begin(), status_.end(), SlotMetadata::Deleted) ==
               status_.end();
    }

    ///
    /// @brief Compact the data and the graph.
    ///
    /// @param batch_size Granularity at which points are shuffled. Setting this higher can
    ///     improve performance but requires more working memory.
    ///
    void compact(Idx batch_size = 1'000) {
        // Step 1: Compute a prefix-sum matching each valid internal index to its new
        // internal index.
        //
        // In the returned data structure, an entry `j` at index `i` means that the
        // data at index `j` is to be moved to index `i`.
        // Collect all the non-missing internal IDs.
        std::vector<Idx> new_to_old_id_map{};
        new_to_old_id_map.reserve(size());
        for (size_t i = 0, imax = status_.size(); i < imax; ++i) {
            if (status_[i] == SlotMetadata::Deleted) {
                // specificly throw logic_error to indicate wrong API usage
                throw std::logic_error("Index have to be consolidated before compaction.");
            }
            if (status_[i] == SlotMetadata::Valid) {
                new_to_old_id_map.push_back(i);
            }
        }

        // Construct an associative data structure to facilitate graph adjacency list
        // remapping.
        auto old_to_new_id_map = tsl::robin_map<Idx, Idx>{};
        for (Idx new_id = 0, imax = new_to_old_id_map.size(); new_id < imax; ++new_id) {
            Idx old_id = new_to_old_id_map.at(new_id);
            old_to_new_id_map.insert({old_id, new_id});
        }

        // Compact the data.
        data_.compact(lib::as_const_span(new_to_old_id_map), threadpool_, batch_size);

        // Manually compact the graph.
        auto temp_graph = graphs::SimpleGraph<Idx>(batch_size, graph_.max_degree());

        // TODO: Write helper classes to do this partitioning.
        Idx start = 0;
        Idx max_index = new_to_old_id_map.size();
        while (start < max_index) {
            Idx stop = std::min(start + batch_size, max_index);
            // Remapping of start index to stop index.
            auto batch_to_new_id_map = threads::UnitRange{start, stop};
            auto this_batch = batch_to_new_id_map.eachindex();

            // Copy the graph into the temporary buffer and remap the IDs.
            threads::parallel_for(
                threadpool_,
                threads::StaticPartition(this_batch),
                [&](const auto& batch_ids, uint64_t /*tid*/) {
                    std::vector<Idx> buffer{};
                    for (auto batch_id : batch_ids) {
                        auto new_id = batch_to_new_id_map[batch_id];
                        auto old_id = new_to_old_id_map[new_id];

                        const auto& list = graph_.get_node(old_id);
                        buffer.resize(list.size());

                        // Transform the adjacency list from old to new.
                        std::transform(
                            list.begin(),
                            list.end(),
                            buffer.begin(),
                            [&old_to_new_id_map](Idx old_id) {
                                return old_to_new_id_map.at(old_id);
                            }
                        );

                        temp_graph.replace_node(batch_id, buffer);
                    }
                }
            );

            // Copy the entries in the temporary graph to the original graph.
            threads::parallel_for(
                threadpool_,
                threads::StaticPartition(this_batch),
                [&](const auto& batch_ids, uint64_t /*tid*/) {
                    for (auto batch_id : batch_ids) {
                        auto new_id = batch_to_new_id_map[batch_id];
                        graph_.replace_node(new_id, temp_graph.get_node(batch_id));
                    }
                }
            );
            start = stop;
        }

        ///// Finishing steps.
        // Resize the graph and data.
        graph_.unsafe_resize(max_index);
        data_.resize(max_index);
        first_empty_ = max_index;

        // Compact metadata and ID remapping.
        for (size_t new_id = 0; new_id < max_index; ++new_id) {
            auto old_id = getindex(new_to_old_id_map, new_id);
            // No work to be done if there was no remapping.
            if (new_id == old_id) {
                continue;
            }

            auto status = getindex(status_, old_id);
            status_[new_id] = status;
            if (status == SlotMetadata::Valid) {
                translator_.remap_internal_id(old_id, new_id);
            }
        }
        status_.resize(max_index);

        // An empty graph has no entry point to remap.
        entry_point_[0] = max_index == 0 ? 0 : old_to_new_id_map.at(entry_point());
    }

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
        if (size() == 0) {
            std::fill(status_.begin(), status_.end(), SlotMetadata::Empty);
            entry_point_[0] = 0;
            return;
        }
        auto check_is_deleted = [&](size_t i) { return this->is_deleted(i); };
        std::function<bool(size_t)> valid = [&](size_t i) {
            return !(this->is_deleted(i));
        };

        // Determine if the entry point is deleted.
        // If so - we need to pick a new one.
        assert(entry_point_.size() == 1);
        auto entry_point = entry_point_[0];
        if (status_.at(entry_point) == SlotMetadata::Deleted) {
            svs::logging::debug(logger_, "Replacing entry point.");
            auto new_entry_point =
                extensions::compute_entry_point(data_, threadpool_, valid);
            svs::logging::debug(logger_, "New point: {}", new_entry_point);
            assert(!is_deleted(new_entry_point));
            entry_point_[0] = new_entry_point;
        }

        // Perform graph consolidation.
        svs::index::vamana::consolidate(
            graph_,
            data_,
            threadpool_,
            prune_to_,
            max_candidates_,
            alpha_,
            distance_,
            check_is_deleted
        );

        // After consolidation - set all `Deleted` slots to `Empty`.
        for (auto& status : status_) {
            if (status == SlotMetadata::Deleted) {
                status = SlotMetadata::Empty;
            }
        }
    }

    ///// Saving

    VamanaIndexParameters parameters() const {
        return {
            entry_point_.front(),
            {alpha_,
             graph_.max_degree(),
             get_construction_window_size(),
             get_max_candidates(),
             prune_to_,
             get_full_search_history()},
            get_search_parameters()};
    }

    static constexpr lib::Version save_version = lib::Version(0, 0, 0);
    void save(
        const std::filesystem::path& config_directory,
        const std::filesystem::path& graph_directory,
        const std::filesystem::path& data_directory
    ) {
        vamana::detail::save_dynamic_index(
            *this, config_directory, graph_directory, data_directory
        );
    }

    void save(std::ostream& os) { vamana::detail::save_dynamic_index(*this, os); }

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

        // Bounds checking.
        for (size_t i = 0; i < ids_size; ++i) {
            I id = ids[i]; // inbounds by loop bounds.
            if (!has_id(id)) {
                throw ANNEXCEPTION("ID {} with value {} is out of bounds!", i, id);
            }
        }

        // Prerequisites checked - proceed with the operation.
        // TODO: Communicate the requested decompression type to the backend dataset to
        // allow more fine-grained specialization?
        auto threaded_function = [&](auto is, uint64_t SVS_UNUSED(tid)) {
            auto accessor = extensions::reconstruct_accessor(data_);
            for (auto i : is) {
                auto id = translate_external_id(ids[i]);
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
    /// on the contained data structures.
    template <typename F> void experimental_escape_hatch(F&& f) const {
        std::invoke(SVS_FWD(f), graph_, data_, distance_, search_entry_points());
    }

    /////
    ///// Debug
    /////

    const Data& view_data() const { return data_; }
    const Graph& view_graph() const { return graph_; }
    const std::vector<SlotMetadata>& view_status() const { return status_; }
    const IDTranslator& view_translator() const { return translator_; }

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
    /// In this case, consistency means the that the adjacency lists for all non-deleted
    /// vertices contain only non-deleted vertices.
    ///
    /// This operation should be run after ``debug_check_size()`` to ensure that
    /// the sizes of the underlying data structures are consistent.
    ///
    void debug_check_graph_consistency(bool allow_deleted = false) const {
        auto is_valid = [&, allow_deleted = allow_deleted](size_t i) {
            const auto& metadata = status_[i];
            // Use a switch to get a compiler error is we add states to `SlotMetadata`.
            switch (metadata) {
                case SlotMetadata::Valid: {
                    return true;
                }
                case SlotMetadata::Deleted: {
                    return allow_deleted;
                }
                case SlotMetadata::Empty: {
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
                        index::vamana::name(metadata),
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
        // Check if the external ID exists
        if (!has_id(external_id)) {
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
        auto internal_id = translate_external_id(external_id);

        // Call extension for distance computation
        return extensions::get_distance_ext(data_, distance_, internal_id, query);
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
namespace detail {

template <typename Metadata> struct VamanaStateLoader {
    ///// Loading
    static bool
    check_load_compatibility(std::string_view schema, const lib::Version& version) {
        // We provide the option to load from a static index.
        return VamanaIndexParameters::check_load_compatibility(schema, version) ||
               (schema == "vamana_dynamic_auxiliary_parameters" &&
                (version == lib::Version(0, 0, 0) || version == lib::Version(0, 0, 1)));
    }

    // Provide a compatibility path for loading static datasets.
    static VamanaStateLoader
    load(const lib::LoadTable& table, bool debug_load_from_static, size_t assume_datasize) {
        if (debug_load_from_static) {
            return VamanaStateLoader{
                lib::load<VamanaIndexParameters>(table),
                IDTranslator::Identity(assume_datasize),
                std::vector<Metadata>(assume_datasize, Metadata::Valid)};
        }

        auto status = std::vector<Metadata>(assume_datasize, Metadata::Valid);
        if (table.version() == lib::Version(0, 0, 1)) {
            std::vector<uint8_t> raw =
                lib::load_at<lib::BinaryBlobLoader<uint8_t>>(table, "status");
            status.resize(raw.size());
            std::transform(raw.begin(), raw.end(), status.begin(), [](uint8_t s) {
                return static_cast<Metadata>(s);
            });
        }

        return VamanaStateLoader{
            SVS_LOAD_MEMBER_AT_(table, parameters),
            svs::lib::load_at<IDTranslator>(table, "translation"),
            std::move(status),
        };
    }

    ///// Members
    VamanaIndexParameters parameters_;
    IDTranslator translator_;
    std::vector<Metadata> status_;
};

template <typename Metadata, typename ConfigProto>
VamanaStateLoader<Metadata> auto_load_state(
    ConfigProto&& config_proto,
    [[maybe_unused]] bool debug_load_from_static,
    [[maybe_unused]] size_t assume_datasize
) {
    if constexpr (std::is_convertible_v<ConfigProto, std::filesystem::path>) {
        return lib::load_from_disk<VamanaStateLoader<Metadata>>(
            std::filesystem::path(std::forward<ConfigProto>(config_proto)),
            debug_load_from_static,
            assume_datasize
        );
    } else {
        return svs::detail::dispatch_load(std::forward<ConfigProto>(config_proto));
    }
}
} // namespace detail

// Build
template <
    typename DataProto,
    typename Distance,
    typename ExternalIdsProto,
    typename ThreadPoolProto,
    typename GraphAllocator = data::Blocked<HugepageAllocator<uint32_t>>>
auto auto_dynamic_build(
    const VamanaBuildParameters& parameters,
    DataProto&& data_proto,
    ExternalIdsProto&& external_ids_proto,
    Distance distance,
    ThreadPoolProto threadpool_proto,
    const GraphAllocator& graph_allocator = {},
    svs::logging::logger_ptr logger = svs::logging::get()
) {
    auto threadpool = threads::as_threadpool(std::move(threadpool_proto));
    auto data = svs::detail::dispatch_load(SVS_FWD(data_proto), threadpool);
    auto external_ids = svs::detail::dispatch_load(SVS_FWD(external_ids_proto), threadpool);
    auto entry_point =
        data.size() == 0 ? 0 : extensions::compute_entry_point(data, threadpool);

    // Perform graph construction.
    auto verified_parameters = parameters;
    verify_and_set_default_index_parameters(verified_parameters, distance);

    auto graph =
        default_graph(data.size(), verified_parameters.graph_max_degree, graph_allocator);
    using Idx = typename decltype(graph)::index_type;
    return MutableVamanaIndex{
        verified_parameters,
        std::move(graph),
        std::move(data),
        lib::narrow<Idx>(entry_point),
        std::move(distance),
        std::move(external_ids),
        std::move(threadpool),
        std::move(logger)};
}

// Assembly
template <
    typename ConfigProto,
    typename GraphLoader,
    typename DataLoader,
    typename Distance,
    typename ThreadPoolProto>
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

    // Load the graph.
    auto graph = svs::detail::dispatch_load(SVS_FWD(graph_loader), threadpool);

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
    auto [parameters, translator, status] = detail::auto_load_state<SlotMetadata>(
        std::forward<ConfigProto>(config_proto), debug_load_from_static, datasize
    );

    if (status.size() != datasize) {
        throw ANNEXCEPTION(
            "Status has {} entries but should have {}", status.size(), datasize
        );
    }

    // A file saved by the concurrent index can still contain deleted IDs. The dynamic
    // index checks IDs only in the translator (has_id), so remove them.
    auto to_drop = std::vector<size_t>();
    for (auto pair : translator) {
        if (pair.second < datasize && status[pair.second] == SlotMetadata::Deleted) {
            to_drop.push_back(pair.second);
        }
    }
    translator.delete_internal(to_drop, false);

    // The translator must cover exactly the valid slots; copied state may contain
    // deleted or empty slots.
    size_t num_valid = 0;
    for (size_t i = 0; i < datasize; ++i) {
        if (status[i] == SlotMetadata::Valid) {
            ++num_valid;
            if (!translator.has_internal(i)) {
                throw ANNEXCEPTION("Translator is missing internal id {}", i);
            }
        }
    }

    auto translator_size = translator.size();
    if (translator_size != num_valid) {
        throw ANNEXCEPTION(
            "Translator has {} IDs but should have {}", translator_size, num_valid
        );
    }

    // At this point, we should be completely validated.
    // Construct the index!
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
    // Read the combined TOML (parameters + translation)
    // and the translator binary data.
    auto table = lib::detail::read_metadata(is);
    auto version = table.template cast<toml::table>().version();

    auto parameters = lib::load<VamanaIndexParameters>(
        table.template cast<toml::table>().at("parameters").template cast<toml::table>()
    );

    auto translation =
        table.template cast<toml::table>().at("translation").template cast<toml::table>();

    auto translator = IDTranslator::load(translation, is);

    auto status = std::vector<SlotMetadata>();
    if (version == lib::Version(0, 0, 1)) {
        status.resize(lib::load_at<size_t>(table.template cast<toml::table>(), "num_status")
        );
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

    if (version != lib::Version(0, 0, 1)) {
        status.assign(datasize, SlotMetadata::Valid);
    }

    // A file saved by the concurrent index can still contain deleted IDs. The dynamic
    // index checks IDs only in the translator (has_id), so remove them.
    auto to_drop = std::vector<size_t>();
    for (auto pair : translator) {
        if (pair.second < status.size() && status[pair.second] == SlotMetadata::Deleted) {
            to_drop.push_back(pair.second);
        }
    }
    translator.delete_internal(to_drop, false);

    auto num_valid =
        static_cast<size_t>(std::count(status.begin(), status.end(), SlotMetadata::Valid));
    auto translator_size = translator.size();
    if (translator_size != num_valid) {
        throw ANNEXCEPTION(
            "Translator has {} IDs but should have {}", translator_size, num_valid
        );
    }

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

} // namespace svs::index::vamana
