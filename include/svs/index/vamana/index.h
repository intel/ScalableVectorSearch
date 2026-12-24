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

// svs
#include "svs/core/data.h"
#include "svs/core/graph.h"
#include "svs/core/loading.h"
#include "svs/core/medioid.h"
#include "svs/core/query_result.h"
#include "svs/core/recall.h"
#include "svs/index/vamana/calibrate.h"
#include "svs/index/vamana/dynamic_search_buffer.h"
#include "svs/index/vamana/extensions.h"
#include "svs/index/vamana/greedy_search.h"
#include "svs/index/vamana/range_search.h"
#include "svs/index/vamana/search_buffer.h"
#include "svs/index/vamana/search_params.h"
#include "svs/index/vamana/vamana_build.h"
#include "svs/lib/concurrency/readwrite_protected.h"
#include "svs/lib/preprocessor.h"
#include "svs/lib/saveload.h"
#include "svs/lib/threads.h"

// stl
#include <algorithm>
#include <atomic>
#include <concepts>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <string>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <vector>

namespace svs::index::vamana {

template <typename Index, typename QueryType> class BatchIterator;

// The filter of an unfiltered search.
struct AcceptAll {
    constexpr bool operator()(size_t) const { return true; }
};

// Marks candidates failing the filter invalid.
template <typename Filter> class FilteredNeighborBuilder {
  public:
    explicit FilteredNeighborBuilder(const Filter& filter)
        : filter_{filter} {}

    template <typename I>
    constexpr PredicatedSearchNeighbor<I> operator()(I i, float distance) const {
        bool valid = filter_(static_cast<size_t>(i));
        return PredicatedSearchNeighbor<I>(i, distance, valid);
    }

  private:
    const Filter& filter_;
};

struct VamanaIndexParameters {
    // Members
  public:
    // Computed Parameters
    size_t entry_point;
    // Construction Parameters
    VamanaBuildParameters build_parameters;
    // Search Parameters
    VamanaSearchParameters search_parameters;

  public:
    VamanaIndexParameters(
        size_t entry_point_,
        const VamanaBuildParameters& build_parameters_,
        const VamanaSearchParameters& search_parameters_
    )
        : entry_point{entry_point_}
        , build_parameters{build_parameters_}
        , search_parameters{search_parameters_} {}

    static constexpr std::string_view legacy_name = "vamana config parameters";
    static constexpr std::string_view name = "vamana index parameters";
    /// Change notes:
    ///
    /// v0.0.1 - Added the "use_full_search_history" option.
    ///     Loading from older versions default this to "true"
    /// v0.0.2 - Added the "prune_to" parameter option.
    ///     Loading from older versions default this to "graph_max_degree"
    /// v0.0.3 - Refactored to split out build parameters and search parameters into their
    ///     own pieces.
    ///
    ///     Compatible with all previous versions.
    static constexpr lib::Version save_version = lib::Version(0, 0, 3);
    static constexpr std::string_view serialization_schema = "vamana_index_parameters";

    lib::SaveTable metadata() const {
        return lib::SaveTable(
            serialization_schema,
            save_version,
            {SVS_LIST_SAVE(name),
             SVS_LIST_SAVE(entry_point),
             SVS_LIST_SAVE(build_parameters),
             SVS_LIST_SAVE(search_parameters)}
        );
    }

    // Save to Table and Reload.
    lib::SaveTable save() const { return metadata(); }

    static bool check_load_compatibility(std::string_view schema, lib::Version version) {
        return schema == serialization_schema && version <= save_version;
    }

    static VamanaIndexParameters load_legacy(
        const lib::ContextFreeLoadTable& table,
        svs::logging::logger_ptr logger = svs::logging::get()
    ) {
        svs::logging::warn(
            logger,
            "Loading a legacy IndexParameters class. Please consider resaving this "
            "index to update the save version and prevent future breaking!\n"
        );

        if (table.version() > lib::Version{0, 0, 2}) {
            throw ANNEXCEPTION("Incompatible legacy version!");
        }

        auto this_name = lib::load_at<std::string>(table, "name");
        if (this_name != legacy_name) {
            throw ANNEXCEPTION(
                "Name mismatch! Got {}, expected {}!", this_name, legacy_name
            );
        }

        // Default "use_full_search_history" to "true" because v0.0.0 did not implement
        // it.
        bool use_full_search_history = true;
        if (table.contains("use_full_search_history")) {
            use_full_search_history = SVS_LOAD_MEMBER_AT(table, use_full_search_history);
        }

        size_t graph_max_degree = lib::load_at<size_t>(table, "max_out_degree");
        size_t prune_to = graph_max_degree;
        if (table.contains("prune_to")) {
            prune_to = lib::load_at<size_t>(table, "prune_to");
        }

        return VamanaIndexParameters{
            lib::load_at<size_t>(table, "entry_point"),
            VamanaBuildParameters{
                lib::load_at<float>(table, "alpha"),
                graph_max_degree,
                lib::load_at<size_t>(table, "construction_window_size"),
                lib::load_at<size_t>(table, "max_candidates"),
                prune_to,
                use_full_search_history},
            VamanaSearchParameters{
                SearchBufferConfig{
                    lib::load_at<size_t>(table, "default_search_window_size")},
                lib::load_at<bool>(table, "visited_set"),
                4,
                1}};
    }

    static VamanaIndexParameters load(const lib::ContextFreeLoadTable& table) {
        // Legacy load path.
        auto version = table.version();
        if (version <= lib::Version(0, 0, 2)) {
            return load_legacy(table);
        }

        auto this_name = lib::load_at<std::string>(table, "name");
        if (this_name != name) {
            throw ANNEXCEPTION("Name mismatch! Got {}, expected {}!", this_name, name);
        }

        return VamanaIndexParameters{
            SVS_LOAD_MEMBER_AT(table, entry_point),
            SVS_LOAD_MEMBER_AT(table, build_parameters),
            SVS_LOAD_MEMBER_AT(table, search_parameters),
        };
    }

    friend bool
    operator==(const VamanaIndexParameters&, const VamanaIndexParameters&) = default;
};

///
/// @brief Memory breakdown for Vamana index.
///
struct MemoryBreakdown {
    size_t graph_bytes = 0;
    size_t data_bytes = 0;
    size_t metadata_bytes = 0;
    size_t reverse_edges_bytes = 0;

    size_t total() const {
        return graph_bytes + data_bytes + metadata_bytes + reverse_edges_bytes;
    }
};

///
/// @brief Search scratchspace used by the Vamana index.
///
/// These can be pre-allocated and passed to the index when performing externally
/// threaded searches to reduce allocations.
///
/// **NOTE**: The members ``buffer``, ``scratch``, and ``prefetch_parameters`` are part of
/// the public API for this class. Users are free to access and manipulate these objects.
/// However, doing so incorrectly can yield undefined-behavior.
///
/// Acceptable uses are as follows:
/// * Changing the max capacity of the buffer (search window size).
/// * Enabling or disabling the visited set.
/// * After a search is performed, the entries of the buffer can be read, modified, and
///   deleted.
///
template <typename Buffer, typename Scratch> struct SearchScratchspace {
  public:
    // Members
    Buffer buffer;
    Scratch scratch;
    GreedySearchPrefetchParameters prefetch_parameters;

    // Constructors
    SearchScratchspace(
        Buffer buffer_, Scratch scratch_, GreedySearchPrefetchParameters prefetch_parameters
    )
        : buffer{std::move(buffer_)}
        , scratch{std::move(scratch_)}
        , prefetch_parameters{prefetch_parameters} {}

    // Apply the provided search parameters to the existing scratchspace.
    // In particular, the underlying buffer is modified according to the following rules:
    //
    // * If the new buffer capacity ``N`` is *less* than the old capacity ``O``, than the
    //   first ``N`` elements in the buffer will remain unchanged.
    //
    //   Further, the size (in terms of number of contained elements) of the underlying
    //   buffer will be the minimum of the previous size and the new capacity.
    //
    // * If the new buffer caspacity ``N`` is *greater* then the old capacity ``O``, then
    //   the first ``O`` elements in the buffer will remain unchanged with the contents of
    //   the remaining ``N - 0`` elements being undefined.
    //
    //   The size (in terms of number of contained elements) of the underlying buffer will
    //   be the previous size.
    SearchScratchspace& apply(const vamana::VamanaSearchParameters& p) {
        buffer.change_maxsize(p.buffer_config_);
        buffer.configure_visited_set(p.search_buffer_visited_set_);
        prefetch_parameters = {p.prefetch_lookahead_, p.prefetch_step_};
        return *this;
    }
};

// Construct the default search parameters for this index.
template <data::ImmutableMemoryDataset Data>
VamanaSearchParameters construct_default_search_parameters(const Data& data) {
    auto parameters = VamanaSearchParameters();
    auto default_prefetching = extensions::estimate_prefetch_parameters(data);
    parameters.prefetch_lookahead(default_prefetching.lookahead);
    parameters.prefetch_step(default_prefetching.step);
    return parameters;
}

///
/// @brief Implementation of the static Vamana index.
///
/// @tparam Graph The full type of the graph being used to conduct searches.
/// @tparam Data The full type of the dataset being indexed.
/// @tparam Dist The distance functor used to compare queries with elements of the
///     dataset.
/// @tparam PostOp The cleanup operation that is performed after the initial graph
///     search. This may be included to perform operations like reranking for quantized
///     datasets.
///
/// The mid-level implementation of the static Vamana graph-based index.
///
/// We can't enforce any constraints on `Dist` because at construction time, we don't
/// necessarily know what the query type is going to be (since it need not be the same
/// as the dataset elements).
///
/// Checking of the full concept is done when the `VamanaIndex` is embedded inside some
/// kind of searcher (and in the test suite).
///
template <
    graphs::ImmutableMemoryGraph Graph,
    data::ImmutableMemoryDataset Data,
    typename Dist>
class VamanaIndex {
  public:
    static constexpr bool supports_insertions = false;
    static constexpr bool supports_deletions = false;
    static constexpr bool supports_saving = true;
    static constexpr bool needs_id_translation = false;

    ///// Type Aliases

    /// The integer type used to encode entries in the graph.
    using Idx = typename Graph::index_type; // Todo (MH): deprecate?
    /// The integer type used internally for IDs.
    using internal_id_type = Idx;
    /// The integer type used for external IDs.
    using external_id_type = Idx;
    /// The type of entries in the dataset.
    using value_type = typename Data::value_type;
    /// The type of constant entries in the dataset.
    using const_value_type = typename Data::const_value_type;
    /// The static dimensionality of the dataset.
    static constexpr size_t extent = Data::extent;
    /// Type of the distance functor.
    using distance_type = Dist;
    using search_buffer_type = SearchBuffer<Idx, distance::compare_t<Dist>>;
    using filtered_buffer_type = MutableBuffer<Idx, distance::compare_t<Dist>>;
    /// Type of the graph.
    using graph_type = Graph;
    /// Type of the dataset.
    using data_type = Data;
    using entry_point_type = std::vector<Idx>;
    /// The type of the configurable search parameters.
    using search_parameters_type = VamanaSearchParameters;

    // Members
  private:
    graph_type graph_;
    data_type data_;
    entry_point_type entry_point_;
    // Base distance type.
    distance_type distance_;
    // Thread-pool for batch queries.
    threads::ThreadPoolHandle threadpool_;
    // Search Parameters (protected for multiple readers and writers).
    lib::ReadWriteProtected<VamanaSearchParameters> default_search_parameters_{};
    // Construction parameters
    VamanaBuildParameters build_parameters_{};
    // SVS logger for per index logging
    svs::logging::logger_ptr logger_;

  public:
    /// The type of the search resource used for external threading.
    using inner_scratch_type =
        svs::tag_t<extensions::single_search_setup>::result_t<Data, Dist>;
    using scratchspace_type = SearchScratchspace<search_buffer_type, inner_scratch_type>;

    /// @brief Return a copy of the primary distance functor used by the index.
    distance_type get_distance() const { return distance_; }

    ///
    /// @brief Construct a VamanaIndex from constituent parts.
    ///
    /// @param graph An existing graph over ``data`` that has been previously
    /// constructed.
    /// @param data The dataset being indexed.
    /// @param entry_point The entry-point into the graph to begin searches.
    /// @param distance_function The distance function used to compare queries and
    ///     elements of the dataset.
    /// @param threadpool_proto Precursor for the thread pool to use. Can either be an
    /// acceptable thread pool
    ///     instance or an integer specifying the number of threads to use. In the latter
    ///     case, a new default thread pool will be constructed using ``threadpool_proto``
    ///     as the number of threads to create.
    /// @param logger_ Spd logger for per-index logging customization.
    ///
    /// This is a lower-level function that is meant to take a collection of
    /// instantiated components and assemble the final index. For a more "hands-free"
    /// approach, see the factory methods.
    ///
    /// **Preconditions:**
    ///
    /// * `graph.n_nodes() == data.size()`: Graph and data should have the same number
    /// of entries.
    ///
    /// @copydoc threadpool_requirements
    ///
    /// @sa auto_assemble
    ///
    template <typename ThreadPoolProto>
    VamanaIndex(
        Graph graph,
        Data data,
        Idx entry_point,
        Dist distance_function,
        ThreadPoolProto threadpool_proto,
        svs::logging::logger_ptr logger = svs::logging::get()
    )
        : graph_{std::move(graph)}
        , data_{std::move(data)}
        , entry_point_{entry_point}
        , distance_{std::move(distance_function)}
        , threadpool_{threads::as_threadpool(std::move(threadpool_proto))}
        , default_search_parameters_{construct_default_search_parameters(data_)}
        , logger_{std::move(logger)} {}

    ///
    /// @brief Build a VamanaIndex over the given dataset.
    ///
    /// @param parameters The build parameters used to construct the graph.
    /// @param graph An unpopulated graph with the same size as ``data``. This graph
    ///     will be populated as part of the constructor operation.
    /// @param data The dataset to be indexed indexed.
    /// @param entry_point The entry-point into the graph to begin searches.
    /// @param distance_function The distance function used to compare queries and
    ///     elements of the dataset.
    /// @param threadpool The acceptable threadpool to use to conduct searches.
    /// @param logger_ Spd logger for per-index logging customization.
    ///
    /// This is a lower-level function that is meant to take a dataset and construct
    /// the graph-based index over the dataset. For a more "hands-free" approach, see
    /// the factory methods.
    ///
    /// **Preconditions:**
    ///
    /// * `graph.n_nodes() == data.size()`: Graph and data should have the same number of
    ///     entries.
    ///
    /// @sa auto_build
    ///
    template <threads::ThreadPool Pool>
    VamanaIndex(
        const VamanaBuildParameters& parameters,
        Graph graph,
        Data data,
        Idx entry_point,
        Dist distance_function,
        Pool threadpool,
        svs::logging::logger_ptr logger = svs::logging::get()
    )
        : VamanaIndex{
              std::move(graph),
              std::move(data),
              entry_point,
              std::move(distance_function),
              std::move(threadpool),
              logger} {
        if (graph_.n_nodes() != data_.size()) {
            throw ANNEXCEPTION("Wrong sizes!");
        }
        build_parameters_ = parameters;
        // verify the parameters before set local var
        verify_and_set_default_index_parameters(build_parameters_, distance_function);
        auto builder = VamanaBuilder(
            graph_,
            data_,
            distance_,
            build_parameters_,
            threadpool_,
            extensions::estimate_prefetch_parameters(data_),
            logger
        );

        builder.construct(1.0F, entry_point_[0], logging::Level::Trace, logger);
        builder.construct(
            build_parameters_.alpha, entry_point_[0], logging::Level::Trace, logger
        );
    }

    /// @brief Getter method for logger
    svs::logging::logger_ptr get_logger() const { return logger_; }

    /// @brief Apply the given configuration parameters to the index.
    void apply(const VamanaIndexParameters& parameters) {
        entry_point_.clear();
        entry_point_.push_back(parameters.entry_point);

        build_parameters_ = parameters.build_parameters;
        set_search_parameters(parameters.search_parameters);
    }

    /// @brief Return the current configuration parameters for the index.
    VamanaIndexParameters parameters() const {
        return VamanaIndexParameters{
            entry_point_.front(), build_parameters_, get_search_parameters()};
    }

    /// @brief Return scratch space resources for external threading.
    scratchspace_type scratchspace(const VamanaSearchParameters& sp) const {
        return scratchspace_type{
            search_buffer_type(
                sp.buffer_config_,
                distance::comparator(distance_),
                sp.search_buffer_visited_set_
            ),
            extensions::single_search_setup(data_, distance_),
            {sp.prefetch_lookahead_, sp.prefetch_step_}};
    }

    /// @brief Return scratch-space resources for external threading with default parameters
    ///
    /// The default parameters can be accessed using ``get_search_parameters`` and
    /// ``set_search_parameters``.
    scratchspace_type scratchspace() const { return scratchspace(get_search_parameters()); }

    // Return a `greedy_search` compatible builder for this index.
    // This is an internal method, mostly used to help implement the batch iterator.
    static NeighborBuilder
    internal_search_builder(const AcceptAll& SVS_UNUSED(filter) = {}) {
        return NeighborBuilder();
    }

    template <typename Filter>
    static FilteredNeighborBuilder<Filter> internal_search_builder(const Filter& filter) {
        return FilteredNeighborBuilder<Filter>{filter};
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
            greedy_search(
                graph_,
                data_,
                accessor,
                query,
                distance,
                buffer,
                extensions::search_initializer(
                    data_, distance, lib::as_const_span(entry_point_)
                ),
                builder,
                prefetch_parameters,
                EarlyStop{done, early}
            );
            completed &= done(buffer);
            if constexpr (requires { buffer.cleanup(); }) {
                // Remove the invalid entries that remain in the buffer.
                buffer.cleanup();
            }
        };
    }

    ///
    /// @brief Perform a nearest neighbor search for query using the provided scratch
    /// space.
    ///
    /// Operations performed:
    /// * Graph search to obtain k-nearest neighbors.
    /// * Search result reranking (if needed).
    ///
    /// Results will be present in the data structures contained inside ``scratch``.
    /// Extraction should pull out the search buffer for extra post-processing.
    ///
    /// **Note**: It is the caller's responsibility to ensure that the scratch space has
    /// been initialized properly to return the requested number of neighbors.
    ///
    /// @returns ``false`` if the search ended early, that is on ``cancel``, and ``true``
    ///     otherwise. The results found until then are kept.
    ///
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

    ///
    /// @brief Fill the result with the ``num_neighbors`` nearest neighbors for each
    /// query.
    ///
    /// @tparam I The integer type used to encode neighbors in the QueryResult.
    /// @tparam QueryType The element of the queries.
    ///
    /// @param result The result data structure to populate.
    ///     Row `i` in the result corresponds to the neighbors for the `i`th query.
    ///     Neighbors within each row are ordered from nearest to furthest.
    ///     ``num_neighbors`` is computed from the number of columns in ``result``.
    /// @param queries A dense collection of queries in R^n.
    /// @param search_parameters search parameters to use for the search.
    /// @param cancel A predicate called before each query and before each graph hop of a
    ///     query to determine if the search of that query should end early.
    ///     Return ``true`` to end it. This functor must implement ``bool operator()()``.
    ///     Note: This predicate should be thread-safe as it can be called concurrently by
    ///     different threads during the search.
    ///     A row with fewer than ``num_neighbors`` valid neighbors (cancelled or not) holds
    ///     them first (nearest first, final distances, external IDs), padded with the
    ///     invalid-neighbor marker ``type_traits::sentinel_v<Neighbor<I>, Cmp>`` (max ID,
    ///     worst distance). Treat every slot whose ID is the marker as empty: in the
    ///     concurrent index a marker can also appear mid-row.
    /// @param filter Predicate over ids. Only the neighbors it accepts are returned.
    ///
    /// @returns ``false`` if ``cancel`` ended the search of any query early, and ``true``
    ///     otherwise. Such a query keeps the results found so far, so a query starting
    ///     while ``cancel`` holds has none.
    ///
    /// Perform a multi-threaded graph search over the index, overwriting the contents
    /// of ``result`` with the results of search.
    ///
    /// After the initial graph search, a post-operation defined by the ``PostOp`` type
    /// parameter will be conducted which may conduct refinement on the candidates.
    ///
    /// If the current value of ``get_search_window_size()`` is less than
    /// ``num_neighbors``, it will temporarily be set to ``num_neighbors``.
    ///
    /// **Preconditions:**
    ///
    /// The following pre-conditions must hold. Otherwise, the behavior is undefined.
    /// - ``result.n_queries() == queries.size()``
    /// - ``result.n_neighbors() == num_neighbors``.
    /// - The value type of ``queries`` is compatible with the value type of the index
    ///     dataset with respect to the stored distance functor.
    ///
    template <
        typename I,
        data::ImmutableMemoryDataset Queries,
        typename Cancel = lib::ReturnsFalseType,
        typename Filter = AcceptAll>
    bool search(
        QueryResultView<I> result,
        const Queries& queries,
        const search_parameters_type& search_parameters,
        const Cancel& cancel = Cancel{},
        const Filter& filter = AcceptAll{}
    ) {
        std::atomic<bool> completed{true};
        threads::parallel_for(
            threadpool_,
            threads::StaticPartition{queries.size()},
            [&](const auto is, uint64_t SVS_UNUSED(tid)) {
                // The number of neighbors to store in the result.
                size_t num_neighbors = result.n_neighbors();

                using buffer_type = std::conditional_t<
                    std::is_same_v<Filter, AcceptAll>,
                    search_buffer_type,
                    filtered_buffer_type>;

                // Allocate scratchspace according to the provided search parameters.
                auto search_buffer = buffer_type{
                    // Increase the search window size if the defaults are not suitable for
                    // the requested number of neighbors.
                    search_parameters.buffer_config_.get_total_capacity() < num_neighbors
                        ? SearchBufferConfig{num_neighbors}
                        : search_parameters.buffer_config_,
                    distance::comparator(distance_),
                    search_parameters.search_buffer_visited_set_};

                auto prefetch_parameters = GreedySearchPrefetchParameters{
                    search_parameters.prefetch_lookahead_,
                    search_parameters.prefetch_step_};

                // Pre-allocate scratch space needed by the dataset implementation.
                auto scratch = extensions::per_thread_batch_search_setup(data_, distance_);

                // Perform a search over the batch of queries.
                bool thread_completed = true;
                extensions::per_thread_batch_search(
                    data_,
                    search_buffer,
                    scratch,
                    queries,
                    result,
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
        return completed;
    }

    ///
    /// @brief Find the neighbors of each query that are within ``radius`` of it.
    ///
    /// @param results Row `i` receives the neighbors of the `i`th query, ordered from
    ///     nearest to furthest. The previous contents are discarded.
    /// @param queries A dense collection of queries in R^n.
    /// @param radius The bound of the search. A neighbor is within the radius if it is
    ///     strictly closer to the query than ``radius`` under the distance of the index:
    ///     a smaller distance for L2, a larger similarity for inner product and cosine
    ///     similarity.
    /// @param max_results The most neighbors returned for a query, the nearest ones
    ///     found: ``no_result_limit`` returns all of those found. It must be at least 1.
    /// @param search_parameters search parameters to use for the search.
    ///     The search window is the number of candidates the search visits before the
    ///     radius may end it, as in ``search``: the search then goes on for as long as
    ///     unvisited candidates lie within the radius. It must be at least 1.
    ///     The total buffer capacity is not used.
    /// @param cancel A predicate to end the search early. See ``search``.
    /// @param filter Predicate over ids. Only the neighbors it accepts are returned.
    ///
    /// @returns ``false`` if ``cancel`` ended the search of any query early, and ``true``
    ///     otherwise. Such a query keeps the neighbors found so far, so a query starting
    ///     while ``cancel`` holds has none. Reaching ``max_results`` is not ending early.
    ///
    /// The results are approximate, as those of ``search``: a larger search window finds
    /// more of the neighbors within the radius.
    ///
    template <
        data::ImmutableMemoryDataset Queries,
        typename Cancel = lib::ReturnsFalseType,
        typename Filter = AcceptAll>
    bool range_search(
        RangeQueryResult<size_t>& results,
        const Queries& queries,
        float radius,
        size_t max_results,
        const search_parameters_type& search_parameters,
        const Cancel& cancel = Cancel{},
        const Filter& filter = AcceptAll{}
    ) {
        const size_t search_window_size =
            search_parameters.buffer_config_.get_search_window_size();
        check_range_search_config(search_window_size, max_results);
        auto rows = std::vector<RangeQueryRow<size_t>>(queries.size());
        std::atomic<bool> completed{true};
        threads::parallel_for(
            threadpool_,
            threads::StaticPartition{queries.size()},
            [&](const auto is, uint64_t SVS_UNUSED(tid)) {
                auto search_buffer = RangeBuffer<Idx, distance::compare_t<Dist>>{
                    search_window_size,
                    max_results,
                    radius,
                    distance::comparator(distance_),
                    search_parameters.search_buffer_visited_set_};

                auto prefetch_parameters = GreedySearchPrefetchParameters{
                    search_parameters.prefetch_lookahead_,
                    search_parameters.prefetch_step_};

                auto scratch = extensions::per_thread_batch_search_setup(data_, distance_);

                const auto thread_indices = threads::UnitRange{is};
                // `per_thread_range_search` collects the queries of `thread_indices` in
                // order.
                size_t next_query = thread_indices.start();

                bool thread_completed = true;
                extensions::per_thread_range_search(
                    data_,
                    search_buffer,
                    scratch,
                    queries,
                    thread_indices,
                    greedy_search_closure(
                        FilteredNeighborBuilder<Filter>{filter},
                        prefetch_parameters,
                        thread_completed,
                        cancel
                    ),
                    [&]() {
                        search_buffer.append_results(rows[next_query++], std::identity{});
                    }
                );
                if (!thread_completed) {
                    completed = false;
                }
            }
        );
        results.assign(rows);
        return completed;
    }

    // TODO (Mark): Make descriptions better.
    std::string name() const { return "VamanaIndex"; }

    ///// Dataset Interface

    /// @brief Return the number of vectors in the index.
    size_t size() const { return data_.size(); }

    /// @brief Return the logical number aLf dimensions of the indexed vectors.
    size_t dimensions() const { return data_.dimensions(); }

    /// @brief Reconstruct vectors.
    ///
    /// Reconstruct each vector indexed by an external ID and store the results into
    /// ``dst``.
    ///
    /// Preconditions:
    /// - ``ids.size() == svs::getsize<0>(dst)``: Each ID has a corresponding entry in the
    ///     destination array.
    /// - ``0 <= i < size()`` for all ``i`` in ``ids``: Each ID is in-bounds.
    /// - ``svs::getsize<1>(dst) == dimensions()``: The space allocated for each vector in
    ///     ``dst`` is correct.
    ///
    /// An exception will be thrown if any of these pre-conditions does not hold.
    /// If such an exception is thrown, the argument ``dst`` will be left unmodified.
    template <std::unsigned_integral I, svs::Arithmetic T>
    void reconstruct_at(data::SimpleDataView<T> dst, std::span<const I> ids) {
        // Check pre-conditions.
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
        const size_t sz = size();
        for (size_t i = 0; i < ids_size; ++i) {
            I id = ids[i]; // inbounds by loop bounds.
            if (id >= sz) {
                throw ANNEXCEPTION("ID {} with value {} is out of bounds!", i, id);
            }
        }

        // Prerequisites checked - proceed with the operation.
        // TODO: Communicate the requested decompression type to the backend dataset to
        // allow more fine-grained specialization?
        auto threaded_function = [&](auto is, uint64_t SVS_UNUSED(tid)) {
            auto accessor = extensions::reconstruct_accessor(data_);
            for (auto i : is) {
                auto id = ids[i];
                dst.set_datum(i, accessor(data_, id));
            }
        };
        threads::parallel_for(
            threadpool_, threads::StaticPartition{ids_size}, threaded_function
        );
    }

    ///// Threading Interface

    ///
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

    ///// Search Parameter Setting

    ///
    /// @brief Return the current search parameters stored by the index.
    ///
    /// These parameters include
    ///
    VamanaSearchParameters get_search_parameters() const {
        return default_search_parameters_.get();
    }

    void populate_search_parameters(VamanaSearchParameters& parameters) const {
        parameters = get_search_parameters();
    }

    void set_search_parameters(const VamanaSearchParameters& parameters) {
        default_search_parameters_.set(parameters);
    }

    ///
    /// @brief Reset performance parameters to their default values for this index.
    ///
    /// Parameters affected are only those that modify throughput on a given architecture.
    /// Accuracy results should not change as a side-effect of calling this function.
    ///
    void reset_performance_parameters() {
        auto p = get_search_parameters();
        auto prefetch_parameters = extensions::estimate_prefetch_parameters(data_);
        p.prefetch_lookahead(prefetch_parameters.lookahead);
        p.prefetch_step(prefetch_parameters.step);
        set_search_parameters(p);
    }

    ///// Parameter manipulation.

    /// @brief Get the value of ``alpha`` used during graph construction.
    float get_alpha() const { return build_parameters_.alpha; }
    /// @brief Set the value of ``alpha`` to be used during graph construction.
    void set_alpha(float alpha) { build_parameters_.alpha = alpha; }

    /// @brief Get the ``graph_max_degree`` that was used for graph construction.
    size_t get_graph_max_degree() const { return graph_.max_degree(); }

    /// @brief Return memory breakdown for the index.
    ///
    /// Reports the allocated memory for graph, data, and metadata components. Uses
    /// capacity-based accounting for datasets that expose ``capacity()``, so that block
    /// over-allocation is reflected. Metadata includes entry points. Integrators can use
    /// this to report the true memory footprint of the index.
    MemoryBreakdown get_memory_breakdown() const {
        using namespace svs::data;
        MemoryBreakdown usage{};
        usage.graph_bytes = dataset_allocated_bytes(graph_.get_data());
        usage.data_bytes = dataset_allocated_bytes(data_);
        usage.metadata_bytes =
            entry_point_.capacity() * sizeof(typename entry_point_type::value_type);
        return usage;
    }

    /// @brief Get the max candidate pool size that was used for graph construction.
    size_t get_max_candidates() const { return build_parameters_.max_candidate_pool_size; }
    /// @brief Set the max candidate pool size to be used for graph construction.
    void set_max_candidates(size_t max_candidates) {
        build_parameters_.max_candidate_pool_size = max_candidates;
    }

    /// @brief Get the prune_to value that was used for graph construction.
    size_t get_prune_to() const { return build_parameters_.prune_to; }
    /// @brief Set the prune_to value to be used for graph construction.
    void set_prune_to(size_t prune_to) { build_parameters_.prune_to = prune_to; }

    /// @brief Get the search window size that was used for graph construction.
    size_t get_construction_window_size() const { return build_parameters_.window_size; }
    /// @brief Set the search window size to be used for graph construction.
    void set_construction_window_size(size_t construction_window_size) {
        build_parameters_.window_size = construction_window_size;
    }

    /// @brief Return whether the full search history is being used for index
    /// construction.
    bool get_full_search_history() const {
        return build_parameters_.use_full_search_history;
    }
    /// @brief Enable using the full search history for candidate generation while
    /// building.
    void set_full_search_history(bool enable) {
        build_parameters_.use_full_search_history = enable;
    }

    ///// Saving

    ///
    /// @brief Save the whole index to disk to enable reloading in the future.
    ///
    /// @param config_directory Directory where the index metadata will be saved.
    ///     The contents of the metadata include the configured search window size,
    ///     entry point etc.
    /// @param graph_directory Directory where the graph will be saved.
    /// @param data_directory Directory where the vector dataset will be saved.
    ///
    /// In general, the save locations must be directories since each data structure
    /// (config, graph, and data) may require an arbitrary number of auxiliary files in
    /// order to by completely saved to disk. The given directories must be different.
    ///
    /// Each directory may be created as a side-effect of this method call provided that
    /// the parent directory exists. Data in existing directories will be overwritten
    /// without warning.
    ///
    /// The choice to use a multi-directory structure is to enable design-space
    /// exploration with different data quantization techniques or graph
    /// implementations. That is, the save format for the different components is
    /// designed to be orthogonal to allow mixing and matching of different types upon
    /// reloading.
    ///
    void save(
        const std::filesystem::path& config_directory,
        const std::filesystem::path& graph_directory,
        const std::filesystem::path& data_directory
    ) const {
        // Construct and save runtime parameters.
        auto config = parameters();

        // Config
        lib::save_to_disk(config, config_directory);
        // Data
        lib::save_to_disk(data_, data_directory);
        // Graph
        lib::save_to_disk(graph_, graph_directory);
    }

    void save(std::ostream& os) const {
        // Construct and save runtime parameters.
        auto config = parameters();

        lib::begin_serialization(os);
        // Config
        lib::save_to_stream(config, os);
        // Data
        lib::save_to_stream(data_, os);
        // // Graph
        lib::save_to_stream(graph_, os);
    }

    ///// Calibration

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
        // Preallocate the destination for search.
        // Further, reference the search lambda in the recall lambda.
        auto results = svs::QueryResult<size_t>{queries.size(), num_neighbors};

        auto do_search = [&](const search_parameters_type& p) {
            this->search(results.view(), queries, p);
        };

        auto compute_recall = [&](const search_parameters_type& p) {
            // Calling `do_search` will mutate `results`.
            do_search(p);
            return svs::k_recall_at_n(results, groundtruth, num_neighbors, num_neighbors);
        };

        auto p = vamana::calibrate(
            calibration_parameters,
            *this,
            num_neighbors,
            target_recall,
            compute_recall,
            do_search
        );
        set_search_parameters(p);
        return p;
    }

    ///// Experimental Methods

    /// Invoke the provided callable with constant references to the contained graph, data,
    /// and entry points.
    ///
    /// This function is meant to provide a means for implementing experimental algorithms
    /// on the contained data structures.
    template <typename F> void experimental_escape_hatch(F&& f) const {
        std::invoke(SVS_FWD(f), graph_, data_, distance_, lib::as_const_span(entry_point_));
    }

    ///// Distance

    /// @brief Compute the distance between a vector in the index and a query vector
    template <typename Query> double get_distance(size_t id, const Query& query) const {
        // Check if id is valid
        if (id >= size()) {
            throw ANNEXCEPTION("ID {} is out of bounds for index of size {}!", id, size());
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

        // Call extension for distance computation
        return extensions::get_distance_ext(data_, distance_, id, query);
    }

    template <typename QueryType>
    auto make_batch_iterator(
        std::span<const QueryType> query,
        size_t extra_search_buffer_capacity = svs::UNSIGNED_INTEGER_PLACEHOLDER
    ) const {
        return BatchIterator(*this, query, extra_search_buffer_capacity);
    }

    const Data& view_data() const { return data_; }
    const Graph& view_graph() const { return graph_; }
};

// Shared documentation for assembly methods.

///
/// @brief Entry point for loading a Vamana graph-index from disk.
///
/// @param parameters The parameters to use for graph construction.
/// @param data_proto A dispatch loadable class yielding a dataset.
/// @param distance The distance **functor** to use to compare queries with elements of
///     the dataset.
/// @param threadpool_proto Precursor for the thread pool to use. Can either be an
/// acceptable thread pool
///     instance or an integer specifying the number of threads to use. In the latter case,
///     a new default thread pool will be constructed using ``threadpool_proto`` as the
///     number of threads to create.
/// @param graph_allocator The allocator to use for the graph data structure.
/// @param logger_ Spd logger for per-index logging customization.
///
/// @copydoc threadpool_requirements
///
template <
    typename DataProto,
    typename Distance,
    typename ThreadPoolProto,
    typename Allocator = HugepageAllocator<uint32_t>>
auto auto_build(
    const VamanaBuildParameters& parameters,
    DataProto data_proto,
    Distance distance,
    ThreadPoolProto threadpool_proto,
    const Allocator& graph_allocator = {},
    svs::logging::logger_ptr logger = svs::logging::get()
) {
    auto threadpool = threads::as_threadpool(std::move(threadpool_proto));
    auto data = svs::detail::dispatch_load(std::move(data_proto), threadpool);
    auto entry_point = extensions::compute_entry_point(data, threadpool);

    // Default graph.
    auto verified_parameters = parameters;
    verify_and_set_default_index_parameters(verified_parameters, distance);
    auto graph =
        default_graph(data.size(), verified_parameters.graph_max_degree, graph_allocator);
    using I = typename decltype(graph)::index_type;
    return VamanaIndex{
        verified_parameters,
        std::move(graph),
        std::move(data),
        lib::narrow<I>(entry_point),
        std::move(distance),
        std::move(threadpool),
        logger};
}

namespace detail {
template <typename ConfigProto>
VamanaIndexParameters auto_load_config(ConfigProto&& config_proto) {
    if constexpr (std::is_convertible_v<ConfigProto, std::filesystem::path>) {
        return lib::load_from_disk<VamanaIndexParameters>(
            std::filesystem::path(std::forward<ConfigProto>(config_proto))
        );
    } else {
        return svs::detail::dispatch_load(std::forward<ConfigProto>(config_proto));
    }
}
} // namespace detail

///
/// @brief Entry point for loading a Vamana graph-index from disk.
///
/// @param config_proto The configuration proto or the directory where the index
/// configuration file resides.
/// @param graph_loader A ``svs::GraphLoader`` for loading the graph.
/// @param data_proto A dispatch loadable class yielding a dataset.
/// @param distance The distance **functor** to use to compare queries with elements of
///        the dataset.
/// @param threadpool_proto Precursor for the thread pool to use. Can either be an
/// acceptable
///        thread pool instance or an integer specifying the number of threads to use.
///
/// This method provides much of the heavy lifting for instantiating a Vamana index from
/// a collection of files on disk (or perhaps a mix-and-match of existing data in-memory
/// and on disk).
/// @param logger_ Spd logger for per-index logging customization.
///
/// Refer to the examples for use of this interface.
///
/// @copydoc threadpool_requirements
///
template <
    typename ConfigProto,
    typename GraphProto,
    typename DataProto,
    typename Distance,
    typename ThreadPoolProto>
auto auto_assemble(
    ConfigProto&& config_proto,
    GraphProto graph_loader,
    DataProto data_proto,
    Distance distance,
    ThreadPoolProto threadpool_proto,
    svs::logging::logger_ptr logger = svs::logging::get()
) {
    auto threadpool = threads::as_threadpool(std::move(threadpool_proto));
    auto config = detail::auto_load_config(std::forward<ConfigProto>(config_proto));
    auto data = svs::detail::dispatch_load(std::move(data_proto), threadpool);
    auto graph = svs::detail::dispatch_load(std::move(graph_loader), threadpool);

    // Extract the index type of the provided graph.
    using I = typename decltype(graph)::index_type;
    auto index = VamanaIndex{
        std::move(graph),
        std::move(data),
        I{},
        std::move(distance),
        std::move(threadpool),
        std::move(logger)};
    index.apply(config);
    return index;
}

template <
    typename LazyGraphLoader,
    typename LazyDataLoader,
    typename Distance,
    typename ThreadPoolProto>
auto auto_assemble(
    std::istream& is,
    LazyGraphLoader graph_loader,
    LazyDataLoader data_loader,
    Distance distance,
    ThreadPoolProto threadpool_proto,
    svs::logging::logger_ptr logger = svs::logging::get()
) {
    VamanaIndexParameters config = lib::load_from_stream<VamanaIndexParameters>(is);
    auto data = data_loader();
    auto graph = graph_loader();

    auto threadpool = threads::as_threadpool(std::move(threadpool_proto));
    // Extract the index type of the provided graph.
    using I = typename decltype(graph)::index_type;
    auto index = VamanaIndex{
        std::move(graph),
        std::move(data),
        I{},
        std::move(distance),
        std::move(threadpool),
        std::move(logger)};
    index.apply(config);
    return index;
}

/// @brief Verify parameters and set defaults if needed
template <typename Dist>
void verify_and_set_default_index_parameters(
    VamanaBuildParameters& parameters, Dist distance_function
) {
    // Set default values
    if (parameters.max_candidate_pool_size == svs::UNSIGNED_INTEGER_PLACEHOLDER) {
        parameters.max_candidate_pool_size = 3 * parameters.window_size;
    }

    if (parameters.prune_to == svs::UNSIGNED_INTEGER_PLACEHOLDER) {
        if (parameters.graph_max_degree >= 16) {
            parameters.prune_to = parameters.graph_max_degree - 4;
        } else {
            parameters.prune_to = parameters.graph_max_degree;
        }
    }

    // Check supported distance type using std::is_same type trait
    using dist_type = std::decay_t<decltype(distance_function)>;
    // Create type flags for each distance type
    constexpr bool is_L2 = std::is_same_v<dist_type, svs::distance::DistanceL2>;
    constexpr bool is_IP = std::is_same_v<dist_type, svs::distance::DistanceIP>;
    constexpr bool is_Cosine =
        std::is_same_v<dist_type, svs::distance::DistanceCosineSimilarity>;

    // Handle alpha based on distance type
    if constexpr (is_L2) {
        if (parameters.alpha == svs::FLOAT_PLACEHOLDER) {
            parameters.alpha = svs::VAMANA_ALPHA_MINIMIZE_DEFAULT;
        } else if (parameters.alpha < 1.0f) {
            // Check User set values
            throw std::invalid_argument("For L2 distance, alpha must be >= 1.0");
        }
    } else if constexpr (is_IP || is_Cosine) {
        if (parameters.alpha == svs::FLOAT_PLACEHOLDER) {
            parameters.alpha = svs::VAMANA_ALPHA_MAXIMIZE_DEFAULT;
        } else if (parameters.alpha > 1.0f) {
            // Check User set values
            throw std::invalid_argument("For MIP/Cosine distance, alpha must be <= 1.0");
        } else if (parameters.alpha <= 0.0f) {
            throw std::invalid_argument("alpha must be > 0");
        }
    } else {
        throw std::invalid_argument("Unsupported distance type");
    }

    // Check prune_to <= graph_max_degree
    if (parameters.prune_to > parameters.graph_max_degree) {
        throw std::invalid_argument("prune_to must be <= graph_max_degree");
    }
}
} // namespace svs::index::vamana
