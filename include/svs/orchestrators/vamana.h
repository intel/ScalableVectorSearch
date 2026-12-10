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

///
/// @defgroup orchestrator_vamana_entry Main API for the Vamana orchestrator.
/// @brief Main API for the Vamana type-erased orchestrator.
///

#include "svs/core/data.h"
#include "svs/core/distance.h"
#include "svs/core/graph.h"
#include "svs/core/medioid.h"
#include "svs/index/vamana/index.h"
#include "svs/index/vamana/vamana_build.h"
#include "svs/lib/datatype.h"
#include "svs/lib/readwrite.h"
#include "svs/lib/threads.h"
#include "svs/orchestrators/manager.h"
#include "svs/orchestrators/vamana_iterator.h"

// stdlib
#include <filesystem>
#include <functional>
#include <iostream>
#include <string>
#include <string_view>

namespace svs {

class VamanaInterface {
  public:
    using search_parameters_type = svs::index::vamana::VamanaSearchParameters;

    virtual void set_alpha(float alpha) = 0;
    virtual float get_alpha() const = 0;

    virtual size_t get_graph_max_degree() const = 0;

    virtual void set_construction_window_size(size_t window_size) = 0;
    virtual size_t get_construction_window_size() const = 0;

    virtual void set_max_candidates(size_t max_candidates) = 0;
    virtual size_t get_max_candidates() const = 0;

    virtual void set_prune_to(size_t prune_to) = 0;
    virtual size_t get_prune_to() const = 0;

    virtual void set_full_search_history(bool enable) = 0;
    virtual bool get_full_search_history() const = 0;

    ///// Backend Information Interface
    virtual std::string experimental_backend_string() const = 0;

    // Saving
    virtual void save(
        const std::filesystem::path& config_dir,
        const std::filesystem::path& graph_dir,
        const std::filesystem::path& data_dir
    ) = 0;

    virtual void save(std::ostream& stream) = 0;

    ///// Reconstruction
    // TODO: Allow threadpools to be const-invocable.
    virtual void
    reconstruct_at(data::SimpleDataView<float> dst, std::span<const uint64_t> ids) = 0;

    ///// Iterator
    virtual VamanaIterator batch_iterator(
        svs::AnonymousArray<1> query,
        size_t extra_search_buffer_capacity = svs::UNSIGNED_INTEGER_PLACEHOLDER
    ) const = 0;

    ///// Calibrations
    virtual index::vamana::VamanaSearchParameters experimental_calibrate(
        ConstErasedPointer queries,
        size_t query_size_0,
        size_t query_size_1,
        ConstErasedPointer groundtruth,
        size_t groundtruth_size_0,
        size_t groundtruth_size_1,
        size_t num_neighbors,
        double target_recall,
        const index::vamana::CalibrationParameters& calibration_parameters
    ) = 0;
    virtual void reset_performance_parameters() = 0;

    // Non-templated virtual method for distance calculation
    virtual double get_distance(size_t id, const AnonymousArray<1>& query) const = 0;

    ///// Memory accounting
    // New virtuals belong at the end of the interface: inserting one shifts every
    // later vtable slot, and a consumer built against the old header then dispatches
    // through the wrong slot with no link-time diagnostic.
    virtual svs::index::vamana::MemoryBreakdown get_memory_breakdown() const = 0;
    virtual svs::index::vamana::VamanaIndexParameters parameters() const = 0;

    // Filtered search.
    virtual bool filtered_search(
        svs::QueryResultView<size_t> results,
        AnonymousArray<2> queries,
        const index::vamana::VamanaSearchParameters& search_parameters,
        const lib::DefaultPredicate& cancel,
        const std::function<bool(size_t)>& filter
    ) = 0;

    // Range search; keep last (ABI).
    virtual bool range_search(
        RangeQueryResult<size_t>& results,
        AnonymousArray<2> queries,
        float radius,
        size_t max_results,
        const index::vamana::VamanaSearchParameters& search_parameters,
        const lib::DefaultPredicate& cancel,
        const std::function<bool(size_t)>& filter
    ) = 0;
};

template <lib::TypeList QueryTypes, typename Impl, typename IFace = VamanaInterface>
class VamanaImpl : public manager::ManagerImpl<QueryTypes, Impl, IFace> {
  private:
    // Null-terimated array of characters.
    static constexpr auto typename_impl = lib::generate_typename<Impl>();

  public:
    // type aliases
    using base_type = manager::ManagerImpl<QueryTypes, Impl, IFace>;
    using base_type::impl;
    using VamanaSearchParameters = index::vamana::VamanaSearchParameters;

    explicit VamanaImpl(Impl impl)
        : base_type{std::move(impl)} {}

    template <typename... Args>
    explicit VamanaImpl(Args&&... args)
        : base_type{std::forward<Args>(args)...} {}

    void set_alpha(float alpha) override { impl().set_alpha(alpha); }
    float get_alpha() const override { return impl().get_alpha(); }

    size_t get_graph_max_degree() const override { return impl().get_graph_max_degree(); }

    void set_construction_window_size(size_t window_size) override {
        impl().set_construction_window_size(window_size);
    }
    size_t get_construction_window_size() const override {
        return impl().get_construction_window_size();
    }

    void set_max_candidates(size_t max_candidates) override {
        impl().set_max_candidates(max_candidates);
    }
    size_t get_max_candidates() const override { return impl().get_max_candidates(); }

    void set_prune_to(size_t prune_to) override { impl().set_prune_to(prune_to); }
    size_t get_prune_to() const override { return impl().get_prune_to(); }

    void set_full_search_history(bool enable) override {
        impl().set_full_search_history(enable);
    }
    bool get_full_search_history() const override {
        return impl().get_full_search_history();
    }

    ///// Backend Information Interface
    std::string experimental_backend_string() const override {
        return std::string{typename_impl.begin(), typename_impl.end() - 1};
    }

    // Saving.
    void save(
        const std::filesystem::path& config_dir,
        const std::filesystem::path& graph_dir,
        const std::filesystem::path& data_dir
    ) override {
        // TODO (MH): Add a compile-time switch to select whether we want saving failure
        // to be a compile-time or run-time error.
        //
        // For development, we want it to be run-time to allow us to construct indexes
        // that don't fully support saving.
        //
        // However, for deployment, it would be nice to turn it into a compile error to
        // catch any weird corner cases.
        if constexpr (Impl::supports_saving) {
            impl().save(config_dir, graph_dir, data_dir);
        } else {
            throw ANNEXCEPTION("The current Vamana backend doesn't support saving!");
        }
    }

    void save(std::ostream& stream) override {
        if constexpr (Impl::supports_saving) {
            impl().save(stream);
        } else {
            throw ANNEXCEPTION("The current Vamana backend doesn't support saving!");
        }
    }

    ///// Reconstruction
    void reconstruct_at(data::SimpleDataView<float> data, std::span<const uint64_t> ids)
        override {
        impl().reconstruct_at(data, ids);
    }

    ///// Iterator
    VamanaIterator batch_iterator(
        svs::AnonymousArray<1> query,
        size_t extra_search_buffer_capacity = svs::UNSIGNED_INTEGER_PLACEHOLDER
    ) const override {
        // Match the query type.
        return svs::lib::match(
            QueryTypes{},
            query.type(),
            [&]<typename T>(svs::lib::Type<T> SVS_UNUSED(type)) {
                return VamanaIterator{
                    impl(),
                    std::span<const T>(svs::get<T>(query), query.size(0)),
                    extra_search_buffer_capacity};
            }
        );
    }

    ///// Calibration
    VamanaSearchParameters experimental_calibrate(
        ConstErasedPointer queries,
        size_t query_size_0,
        size_t query_size_1,
        ConstErasedPointer groundtruth,
        size_t groundtruth_size_0,
        size_t groundtruth_size_1,
        size_t num_neighbors,
        double target_recall,
        const index::vamana::CalibrationParameters& calibration_parameters
    ) override {
        if (!lib::in(queries.type(), QueryTypes{})) {
            throw ANNEXCEPTION(
                "Unsupported query type! Got {}, expected {}.",
                queries.type(),
                fmt::join(QueryTypes::data_types(), ", ")
            );
        }
        if (groundtruth.type() != DataType::uint32) {
            throw ANNEXCEPTION(
                "Unsupported groundtruth type! Got {}, expected {}.",
                groundtruth.type(),
                DataType::uint32
            );
        }

        // Reassemble and call the real implementation.
        return lib::match(
            QueryTypes{},
            queries.type(),
            [&]<typename Q>(lib::Type<Q> SVS_UNUSED(tag)) {
                return impl().calibrate(
                    data::ConstSimpleDataView<Q>(
                        get<Q>(queries), query_size_0, query_size_1
                    ),
                    data::ConstSimpleDataView<uint32_t>(
                        get<uint32_t>(groundtruth), groundtruth_size_0, groundtruth_size_1
                    ),
                    num_neighbors,
                    target_recall,
                    calibration_parameters
                );
            }
        );
    }

    void reset_performance_parameters() override { impl().reset_performance_parameters(); }

    ///// Distance
    double get_distance(size_t id, const AnonymousArray<1>& query) const override {
        return svs::lib::match(
            QueryTypes{},
            query.type(),
            [&]<typename T>(svs::lib::Type<T>) {
                auto query_span = std::span<const T>(get<T>(query), query.size(0));
                return impl().get_distance(id, query_span);
            }
        );
    }

    ///// Memory accounting
    svs::index::vamana::MemoryBreakdown get_memory_breakdown() const override {
        return impl().get_memory_breakdown();
    }

    svs::index::vamana::VamanaIndexParameters parameters() const override {
        return impl().parameters();
    }

    bool filtered_search(
        svs::QueryResultView<size_t> results,
        AnonymousArray<2> queries,
        const index::vamana::VamanaSearchParameters& search_parameters,
        const lib::DefaultPredicate& cancel,
        const std::function<bool(size_t)>& filter
    ) override {
        bool completed = true;
        this->dispatch_queries(queries, [&](const auto& view) {
            completed = lib::with_predicate(cancel, [&](const auto& maybe_cancel) {
                return impl().search(
                    results, view, search_parameters, maybe_cancel, filter
                );
            });
        });
        return completed;
    }

    bool range_search(
        RangeQueryResult<size_t>& results,
        AnonymousArray<2> queries,
        float radius,
        size_t max_results,
        const index::vamana::VamanaSearchParameters& search_parameters,
        const lib::DefaultPredicate& cancel,
        const std::function<bool(size_t)>& filter
    ) override {
        bool completed = true;
        this->dispatch_queries(queries, [&](const auto& view) {
            completed = lib::with_predicate(cancel, [&](const auto& maybe_cancel) {
                // An empty filter stands for no filter: the search then calls none.
                if (filter) {
                    return impl().range_search(
                        results,
                        view,
                        radius,
                        max_results,
                        search_parameters,
                        maybe_cancel,
                        filter
                    );
                }
                return impl().range_search(
                    results, view, radius, max_results, search_parameters, maybe_cancel
                );
            });
        });
        return completed;
    }
};

///// Forward declarations

// Type-erased wrapper around the VamanaIndex
class Vamana;
// Deducing constructor.
template <lib::TypeList QueryTypes, typename... Args> Vamana make_vamana(Args&&... args);

///
/// Vamana Manager
///

///
/// @ingroup orchestrator_vamana_entry
/// @brief Type erased container for the Vamana index.
///
class Vamana : public manager::IndexManager<VamanaInterface> {
  public:
    using base_type = manager::IndexManager<VamanaInterface>;
    using VamanaSearchParameters = index::vamana::VamanaSearchParameters;

    /// @brief Graph type ``assemble`` uses by default when loading ``Data`` from a stream.
    ///
    /// View-backed data needs a graph viewing the same buffer, so its allocator is rebound
    /// to ``uint32_t``; otherwise the graph uses a ``HugepageAllocator``.
    template <typename Data>
    using default_graph_type = graphs::SimpleGraph<
        uint32_t,
        std::conditional_t<
            is_view_type_v<typename Data::allocator_type>,
            lib::rebind_allocator_t<uint32_t, typename Data::allocator_type>,
            HugepageAllocator<uint32_t>>>;

    /// @private
    struct BuildTag {};
    /// @private
    struct AssembleTag {};

    explicit Vamana(std::unique_ptr<manager::ManagerInterface<VamanaInterface>> impl)
        : base_type{std::move(impl)} {}

    void experimental_reset_performance_parameters() {
        impl_->reset_performance_parameters();
    }

    ///// Vamana Interface.

    ///
    /// @brief Set the search window size used to process queries.
    ///
    /// @param search_window_size The new search window size.
    ///
    /// If the search window size is less than the number of neighbors requested in a
    /// search, it is temporarily set to the number of neighbors for that search. The stored
    /// value is not changed.
    ///
    Vamana& set_search_window_size(size_t search_window_size) {
        auto parameters = get_search_parameters();
        parameters.buffer_config_ = index::vamana::SearchBufferConfig{search_window_size};
        set_search_parameters(parameters);
        return *this;
    }

    size_t get_search_window_size() const {
        return get_search_parameters().buffer_config_.get_search_window_size();
    }

    /// @copydoc svs::index::vamana::VamanaIndex::get_alpha
    float get_alpha() const { return impl_->get_alpha(); }
    void set_alpha(float alpha) { impl_->set_alpha(alpha); }

    /// @copydoc svs::index::vamana::VamanaIndex::get_graph_max_degree
    size_t get_graph_max_degree() const { return impl_->get_graph_max_degree(); }

    /// @copydoc svs::index::vamana::VamanaIndex::get_memory_breakdown
    svs::index::vamana::MemoryBreakdown get_memory_breakdown() const {
        return impl_->get_memory_breakdown();
    }

    /// @copydoc svs::index::vamana::VamanaIndex::set_construction_window_size
    size_t get_construction_window_size() const {
        return impl_->get_construction_window_size();
    }
    void set_construction_window_size(size_t window_size) {
        impl_->set_construction_window_size(window_size);
    }

    /// @copydoc svs::index::vamana::VamanaIndex::get_max_candidates
    size_t get_max_candidates() const { return impl_->get_max_candidates(); }
    void set_max_candidates(size_t max_candidates) {
        impl_->set_max_candidates(max_candidates);
    }

    /// @copydoc svs::index::vamana::VamanaIndex::get_prune_to
    size_t get_prune_to() const { return impl_->get_prune_to(); }
    void set_prune_to(size_t prune_to) { impl_->set_prune_to(prune_to); }

    /// @copydoc svs::index::vamana::VamanaIndex::get_full_search_history
    bool get_full_search_history() const { return impl_->get_full_search_history(); }
    void set_full_search_history(bool enable) { impl_->set_full_search_history(enable); }

    bool visited_set_enabled() const {
        return get_search_parameters().search_buffer_visited_set_;
    }
    void enable_visited_set() {
        auto parameters = get_search_parameters();
        parameters.search_buffer_visited_set_ = true;
        set_search_parameters(parameters);
    }
    void disable_visited_set() {
        auto parameters = get_search_parameters();
        parameters.search_buffer_visited_set_ = false;
        set_search_parameters(parameters);
    }

    std::string experimental_backend_string() const {
        return impl_->experimental_backend_string();
    }

    ///
    /// @copydoc svs::index::vamana::VamanaIndex::save
    ///
    /// @sa assemble, build
    ///
    void save(
        const std::filesystem::path& config_directory,
        const std::filesystem::path& graph_directory,
        const std::filesystem::path& data_directory
    ) {
        impl_->save(config_directory, graph_directory, data_directory);
    }

    void save(std::ostream& stream) const { impl_->save(stream); }

    void reconstruct_at(data::SimpleDataView<float> data, std::span<const uint64_t> ids) {
        impl_->reconstruct_at(data, ids);
    }

    ///
    /// @brief Load a Vamana Index from a previously saved index.
    ///
    /// @tparam QueryType The element type of queries that will be used when requesting
    ///     searches over the index.
    ///
    /// @param config_path Path to the directory where the index configuration was saved.
    ///     This corresponds to the ``config_dir`` argument of ``svs::Vamana::save``.
    /// @param graph_loader The loader for the graph to use. See ``svs::GraphLoader``.
    ///     The file path corresponds to the directory given as the ``graph_dir`` argument
    ///     of ``svs::Vamana::save``.
    /// @param data_loader An acceptable data loader.
    ///     See the documentation below for details.
    /// @param distance The distance functor or ``svs::DistanceType`` enum to use for
    ///     similarity search computations.
    /// @param threadpool_proto Precursor for the thread pool to use. Can either be an
    /// acceptable thread pool
    ///     instance or an integer specifying the number of threads to use. In the latter
    ///     case, a new default thread pool will be constructed using ``threadpool_proto``
    ///     as the number of threads to create.
    /// @param logger The logger to use for this index. Defaults to the global SVS logger
    ///     (``svs::logging::get()``).
    ///
    /// The data loader should be any object loadable via ``svs::detail::dispatch_load``
    /// returning a Vamana compatible dataset. Concrete examples include:
    ///
    /// * An instance of ``VectorDataLoader``.
    /// * An implementation of ``svs::data::ImmutableMemoryDataset`` (passed by value).
    ///
    /// @copydoc threadpool_requirements
    ///
    /// @sa save, build
    ///
    template <
        manager::QueryTypeDefinition QueryTypes,
        typename ConfigLoaderProto,
        typename GraphLoaderType,
        typename DataLoader,
        typename Distance,
        typename ThreadPoolProto>
    static Vamana assemble(
        ConfigLoaderProto&& config_proto,
        const GraphLoaderType& graph_loader,
        DataLoader&& data_loader,
        const Distance& distance,
        ThreadPoolProto threadpool_proto,
        svs::logging::logger_ptr logger = svs::logging::get()
    )
        // Excludes `std::istream` so a `std::stringstream` config prefers the
        // `std::istream&` overload below instead of binding here via `ConfigLoaderProto&&`.
        requires(!std::is_base_of_v<std::istream, std::remove_cvref_t<ConfigLoaderProto>> && !is_stream_loader_v<std::decay_t<GraphLoaderType>> && !is_stream_loader_v<std::decay_t<DataLoader>>)
    {
        // If given an `enum` for the distance type, than we need to dispatch over
        // that enum.
        //
        // Otherwise, we can directly forward the provided distance function.
        auto threadpool = threads::as_threadpool(std::move(threadpool_proto));
        if constexpr (std::is_same_v<Distance, DistanceType>) {
            auto dispatcher = DistanceDispatcher(distance);
            return dispatcher([&](auto distance_function) {
                return make_vamana<manager::as_typelist<QueryTypes>>(
                    AssembleTag(),
                    std::forward<ConfigLoaderProto>(config_proto),
                    graph_loader,
                    std::forward<DataLoader>(data_loader),
                    distance_function,
                    std::move(threadpool),
                    std::move(logger)
                );
            });
        } else {
            return make_vamana<manager::as_typelist<QueryTypes>>(
                AssembleTag(),
                std::forward<ConfigLoaderProto>(config_proto),
                graph_loader,
                std::forward<DataLoader>(data_loader),
                distance,
                std::move(threadpool),
                std::move(logger)
            );
        }
    }

    ///
    /// @brief Assemble a Vamana index from a stream.
    ///
    /// @param stream The stream to load from. See ``svs::Vamana::save``. Accepts either
    ///     the native stream format or a directory archive.
    /// @param graph_loader The ``StreamLoader`` for the graph.
    /// @param data_loader The ``StreamLoader`` for the dataset. If view-backed
    ///     (``Data``'s allocator is a view allocator), loading requires the native
    ///     format, and the returned index views the stream's buffer directly, so the
    ///     stream must outlive the index.
    /// @param distance The distance functor or ``svs::DistanceType`` enum to use for
    ///     similarity search computations.
    /// @param threadpool_proto Precursor for the thread pool to use. Can either be an
    ///     acceptable thread pool instance or an integer specifying the number of
    ///     threads to use.
    /// @param logger The logger to use for this index. Defaults to the global SVS logger
    ///     (``svs::logging::get()``).
    ///
    /// @copydoc threadpool_requirements
    ///
    /// @sa save, build
    ///
    template <
        manager::QueryTypeDefinition QueryTypes,
        typename GraphLoader,
        typename DataLoader,
        typename Distance,
        typename ThreadPoolProto>
    static Vamana assemble(
        std::istream& stream,
        const GraphLoader& graph_loader,
        const DataLoader& data_loader,
        const Distance& distance,
        ThreadPoolProto threadpool_proto,
        svs::logging::logger_ptr logger = svs::logging::get()
    )
        requires(is_stream_loader_v<GraphLoader> && is_stream_loader_v<DataLoader>)
    {
        using Graph = typename GraphLoader::return_type;
        using Data = typename DataLoader::return_type;
        auto deserializer = svs::lib::detail::Deserializer::build(stream);
        if (deserializer.is_native()) {
            auto load_graph = [&]() -> Graph { return graph_loader.load(stream); };
            auto load_data = [&]() -> Data { return data_loader.load(stream); };

            return assemble_native<QueryTypes>(
                stream,
                load_graph,
                load_data,
                distance,
                std::move(threadpool_proto),
                std::move(logger)
            );
        } else if constexpr (is_view_type_v<typename Data::allocator_type>) {
            throw ANNEXCEPTION(
                "Cannot load a view-backed Vamana index from a directory archive. "
                "Directory archives are unpacked to a temporary directory and cannot "
                "back a view; use the native stream format instead."
            );
        } else {
            namespace fs = std::filesystem;
            lib::UniqueTempDirectory tempdir{"svs_vamana_load"};
            lib::DirectoryArchiver::unpack(stream, tempdir, deserializer.magic());

            const auto config_path = tempdir.get() / "config";
            if (!fs::is_directory(config_path)) {
                throw ANNEXCEPTION("Invalid Vamana index archive: missing config directory!"
                );
            }

            const auto graph_path = tempdir.get() / "graph";
            if (!fs::is_directory(graph_path)) {
                throw ANNEXCEPTION("Invalid Vamana index archive: missing graph directory!"
                );
            }

            const auto data_path = tempdir.get() / "data";
            if (!fs::is_directory(data_path)) {
                throw ANNEXCEPTION("Invalid Vamana index archive: missing data directory!");
            }

            return assemble<QueryTypes>(
                config_path,
                SVS_LAZY(graph_loader.load(graph_path)),
                data_loader.load(data_path),
                distance,
                threads::as_threadpool(std::move(threadpool_proto)),
                std::move(logger)
            );
        }
    }

    ///
    /// @brief Assemble a Vamana index from a stream, using default loaders.
    ///
    /// @param stream The stream to load from. See ``svs::Vamana::save``. If view-backed
    ///     (``Data``'s allocator is a view allocator), the returned index views the
    ///     stream's buffer directly, so the stream must outlive the index.
    /// @param distance The distance functor or ``svs::DistanceType`` enum to use for
    ///     similarity search computations.
    /// @param threadpool_proto Precursor for the thread pool to use. Can either be an
    ///     acceptable thread pool instance or an integer specifying the number of
    ///     threads to use.
    /// @param data_args Forwarded to the dataset loader. An allocator passed here must be
    ///     bound to ``stream`` when ``Data``'s allocator is a view allocator.
    ///
    /// @copydoc threadpool_requirements
    ///
    /// @sa save, build
    ///
    template <
        manager::QueryTypeDefinition QueryTypes,
        typename Data,
        typename Distance,
        typename ThreadPoolProto,
        typename... DataLoaderArgs>
    static Vamana assemble(
        std::istream& stream,
        const Distance& distance,
        ThreadPoolProto threadpool_proto,
        DataLoaderArgs&&... data_args
    ) {
        return assemble<QueryTypes>(
            stream,
            StreamLoader<default_graph_type<Data>>{},
            make_stream_loader<Data>(SVS_FWD(data_args)...),
            distance,
            std::move(threadpool_proto)
        );
    }

    ///
    /// @brief Construct the a Vamana Index for the given dataset.
    ///
    /// @tparam QueryType The element type of the queries that will be given to this index.
    ///
    /// @param parameters The build parameters for the search graph constructed over the
    ///     data.
    /// @param data_loader Either a data loader from disk or a dataset by value.
    ///     See detailed notes below.
    /// @param distance The distance functor to use or a ``svs::DistanceType`` enum.
    /// @param threadpool_proto Precursor for the thread pool to use. Can either be an
    /// acceptable thread pool
    ///     instance or an integer specifying the number of threads to use. In the latter
    ///     case, a new default thread pool will be constructed using ``threadpool_proto``
    ///     as the number of threads to create.
    /// @param graph_allocator The allocator to use for the backing graph.
    /// @param logger The logger to use for this index. Defaults to the global SVS logger
    ///     (``svs::logging::get()``).
    ///
    /// The data loader should be any object loadable via ``svs::detail::dispatch_load``
    /// returning a Vamana compatible dataset. Concrete examples include:
    ///
    /// * An instance of ``VectorDataLoader``.
    /// * An implementation of ``svs::data::ImmutableMemoryDataset`` (passed by value).
    ///
    /// @copydoc threadpool_requirements
    ///
    /// @sa assemble, save
    ///
    template <
        manager::QueryTypeDefinition QueryTypes,
        typename DataLoader,
        typename Distance,
        typename ThreadPoolProto = size_t,
        typename Allocator = HugepageAllocator<uint32_t>>
    static Vamana build(
        const index::vamana::VamanaBuildParameters& parameters,
        DataLoader&& data_loader,
        Distance distance,
        ThreadPoolProto threadpool_proto = 1,
        const Allocator& graph_allocator = {},
        svs::logging::logger_ptr logger = svs::logging::get()
    ) {
        auto threadpool = threads::as_threadpool(std::move(threadpool_proto));
        if constexpr (std::is_same_v<std::decay_t<Distance>, DistanceType>) {
            auto dispatcher = DistanceDispatcher(distance);
            return dispatcher([&](auto distance_function) {
                return make_vamana<manager::as_typelist<QueryTypes>>(
                    BuildTag(),
                    parameters,
                    std::forward<DataLoader>(data_loader),
                    std::move(distance_function),
                    std::move(threadpool),
                    graph_allocator,
                    std::move(logger)
                );
            });
        } else {
            return make_vamana<manager::as_typelist<QueryTypes>>(
                BuildTag(),
                parameters,
                std::forward<DataLoader>(data_loader),
                distance,
                std::move(threadpool),
                graph_allocator,
                std::move(logger)
            );
        }
    }

    ///
    /// @brief Return a new iterator (an instance of `svs::VamanaIterator`) for the query.
    ///
    /// @tparam QueryType The element type of the query that will be given to the iterator.
    /// @tparam N The dimension of the query.
    ///
    /// @param query The query to use for the iterator.
    /// @param extra_search_buffer_capacity An optional extra search buffer capacity to
    ///     allow the iterator to search beyond the current batch (when not provided,
    ///     ``svs::ITERATOR_EXTRA_BUFFER_CAPACITY_DEFAULT = 100`` is used).
    ///
    /// The returned iterator will maintain an internal copy of the query.
    ///
    template <typename QueryType, size_t N>
    svs::VamanaIterator batch_iterator(
        std::span<const QueryType, N> query,
        size_t extra_search_buffer_capacity = svs::UNSIGNED_INTEGER_PLACEHOLDER
    ) const {
        return impl_->batch_iterator(
            svs::AnonymousArray<1>(query.data(), query.size()), extra_search_buffer_capacity
        );
    }

    ///// Experimental Calibration
    template <
        data::ImmutableMemoryDataset Queries,
        data::ImmutableMemoryDataset GroundTruth>
    VamanaSearchParameters experimental_calibrate(
        const Queries& queries,
        const GroundTruth& groundtruth,
        size_t num_neighbors,
        double target_recall,
        const index::vamana::CalibrationParameters calibration_parameters = {}
    ) {
        return experimental_calibrate_impl(
            queries.cview(),
            groundtruth.cview(),
            num_neighbors,
            target_recall,
            calibration_parameters
        );
    }

    template <typename QueryType>
    VamanaSearchParameters experimental_calibrate_impl(
        data::ConstSimpleDataView<QueryType> queries,
        data::ConstSimpleDataView<uint32_t> groundtruth,
        size_t num_neighbors,
        double target_recall,
        const index::vamana::CalibrationParameters calibration_parameters
    ) {
        return impl_->experimental_calibrate(
            ConstErasedPointer{queries.data()},
            queries.size(),
            queries.dimensions(),
            ConstErasedPointer{groundtruth.data()},
            groundtruth.size(),
            groundtruth.dimensions(),
            num_neighbors,
            target_recall,
            calibration_parameters
        );
    }

    ///// Distance
    /// @brief Get the distance between a vector in the index and a query vector
    /// @tparam Query The query vector type
    /// @param id The ID of the vector in the index
    /// @param query The query vector
    template <typename Query> double get_distance(size_t id, const Query& query) const {
        // Create AnonymousArray from the query
        AnonymousArray<1> query_array{query.data(), query.size()};
        return impl_->get_distance(id, query_array);
    }

    svs::index::vamana::VamanaIndexParameters parameters() const {
        return impl_->parameters();
    }

    /// @brief Filtered search: only ids for which ``filter(id)`` is true are returned.
    /// Rows with fewer passing entries than requested are padded with id ``size_t(-1)``.
    /// ``filter`` must be thread-safe and must not call into the same index.
    ///
    /// @param cancel Predicate invoked before each query and before each graph hop of a
    ///     query. Returning ``true`` ends the search of that query early, keeping the
    ///     results found so far. It must be thread-safe.
    ///
    /// @returns ``false`` if the search of any query ended early and ``true`` otherwise.
    template <typename QueryType>
    bool filtered_search(
        QueryResultView<size_t> results,
        data::ConstSimpleDataView<QueryType> queries,
        const VamanaSearchParameters& search_parameters,
        const lib::DefaultPredicate& cancel,
        const std::function<bool(size_t)>& filter
    ) {
        return impl_->filtered_search(
            results, AnonymousArray<2>(queries), search_parameters, cancel, filter
        );
    }

    /// @brief Range search: find the neighbors of each query that are strictly closer to
    /// it than ``radius``.
    ///
    /// @param results Row `i` receives the neighbors of the `i`th query, ordered from
    ///     nearest to furthest. The previous contents are discarded.
    /// @param queries The queries.
    /// @param radius The bound of the search: an upper bound on the distance for L2, a
    ///     lower bound on the similarity for inner product and cosine similarity.
    /// @param max_results The most neighbors returned for a query, the nearest ones
    ///     found: ``svs::index::vamana::no_result_limit`` returns all of those found.
    ///     Reaching it is not ending early.
    /// @param search_parameters The search window is the number of candidates the search
    ///     visits before the radius may end it. The total buffer capacity is not used.
    /// @param cancel Predicate invoked before each query and before each graph hop of a
    ///     query. Returning ``true`` ends the search of that query early, keeping the
    ///     neighbors found so far. It must be thread-safe.
    /// @param filter Only the ids for which ``filter(id)`` is true are returned. An empty
    ///     function returns all. It must be thread-safe and must not call into the same
    ///     index.
    ///
    /// @returns ``false`` if the search of any query ended early and ``true`` otherwise.
    template <typename QueryType>
    bool range_search(
        RangeQueryResult<size_t>& results,
        data::ConstSimpleDataView<QueryType> queries,
        float radius,
        size_t max_results,
        const VamanaSearchParameters& search_parameters,
        const lib::DefaultPredicate& cancel = lib::ReturnsFalseType{},
        const std::function<bool(size_t)>& filter = {}
    ) {
        return impl_->range_search(
            results,
            AnonymousArray<2>(queries),
            radius,
            max_results,
            search_parameters,
            cancel,
            filter
        );
    }

  private:
    template <
        manager::QueryTypeDefinition QueryTypes,
        typename GraphLoaderFn,
        typename DataLoaderFn,
        typename Distance,
        typename ThreadPoolProto>
    static Vamana assemble_native(
        std::istream& stream,
        const GraphLoaderFn& load_graph,
        const DataLoaderFn& load_data,
        const Distance& distance,
        ThreadPoolProto threadpool_proto,
        svs::logging::logger_ptr logger
    ) {
        auto threadpool = threads::as_threadpool(std::move(threadpool_proto));
        if constexpr (std::is_same_v<Distance, DistanceType>) {
            auto dispatcher = DistanceDispatcher(distance);
            return dispatcher([&](auto distance_function) {
                return make_vamana<manager::as_typelist<QueryTypes>>(
                    AssembleTag(),
                    stream,
                    load_graph,
                    load_data,
                    distance_function,
                    std::move(threadpool),
                    std::move(logger)
                );
            });
        } else {
            return make_vamana<manager::as_typelist<QueryTypes>>(
                AssembleTag(),
                stream,
                load_graph,
                load_data,
                distance,
                std::move(threadpool),
                std::move(logger)
            );
        }
    }
};

///
/// @ingroup orchestrator_vamana_entry
/// @brief Construct an instance of Vamana using the VamanaIndex constructor.
///
/// @tparam QueryType The element type of queries that will be supported by the
///     underlying implementation.
///
/// Uses the VamanaIndex constructor (both those defined explicitly as well as
/// compiler-generated move constructors) to construct an instance of Vamana.
///
/// Due to the limitations of type-erasure, the query type that will be accepted by
/// the resulting index needs to be declared up-front as the ``QueryType`` type parameter.
///
/// @sa svs::index::vamana::VamanaIndex::VamanaIndex
///
template <lib::TypeList QueryTypes, typename... Args> Vamana make_vamana(Args&&... args) {
    using Impl = decltype(index::vamana::VamanaIndex{std::forward<Args>(args)...});
    return Vamana{
        std::make_unique<VamanaImpl<QueryTypes, Impl>>(std::forward<Args>(args)...)};
}

///
/// @ingroup orchestrator_vamana_entry
/// @brief Construct an instance of Vamana using the factory function.
///
/// @tparam QueryType The element type of queries that will be supported by the
///     underlying implementation.
///
/// Uses ``vamana::auto_build`` to create the type-erased Vamana orchestrator.
/// All arguments after the dispatch tag are forwarded to that overload set.
/// Due to the limitations of type-erasure, the query type that will be accepted by
/// the resulting index needs to be declared up-front as the ``QueryType`` type parameter.
///
/// @sa svs::index::vamana::vamana_index_factory
///
template <lib::TypeList QueryTypes, typename... Args>
Vamana make_vamana(Vamana::BuildTag SVS_UNUSED(tag), Args&&... args) {
    return make_vamana<QueryTypes>(index::vamana::auto_build(std::forward<Args>(args)...));
}

template <lib::TypeList QueryTypes, typename... Args>
Vamana make_vamana(Vamana::AssembleTag SVS_UNUSED(tag), Args&&... args) {
    return make_vamana<QueryTypes>(index::vamana::auto_assemble(std::forward<Args>(args)...)
    );
}

} // namespace svs
