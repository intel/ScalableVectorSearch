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

#include "svs/concurrent/blocked_data.h"
#include "svs/concurrent/dynamic_index.h"
#include "svs/concurrent/graph.h"
#include "svs/concurrent/iterator.h"
#include "svs/lib/stream.h"

#include "svs/orchestrators/dynamic_vamana.h"

// stdlib
#include <filesystem>
#include <istream>
#include <span>
#include <type_traits>

namespace svs {

///
/// @brief Type-erased wrapper for ``svs::index::vamana::concurrent::MutableVamanaIndex``.
///
/// Exposes the same API as ``svs::DynamicVamana``; only the factory functions differ.
/// The wrapped index may be searched and mutated from several threads at once: search,
/// batch iteration, ``add_points``, ``delete_points``, ``consolidate``, ``compact``, ID
/// inspection, ``get_distance`` and ``reconstruct_at`` are safe to call concurrently.
/// ``save`` is safe alongside searches and blocks writers while it runs.
/// ``set_threadpool`` and the build-parameter setters are not safe; call them only when no
/// other thread uses the index. See ``include/svs/concurrent/README.md``.
///
/// The dataset must use a ``svs::index::vamana::concurrent::SegmentedBlocked`` allocator so
/// that growing it never relocates storage under concurrent readers.
///
class ConcurrentDynamicVamana : public DynamicVamana {
  public:
    using base_type = DynamicVamana;
    using default_graph_allocator_type =
        index::vamana::concurrent::SegmentedBlocked<HugepageAllocator<uint32_t>>;

    template <lib::TypeList QueryTypes, typename Impl>
    explicit ConcurrentDynamicVamana(AssembleTag tag, QueryTypes types, Impl impl)
        : base_type{tag, types, std::move(impl)} {}

    ///
    /// @brief Construct a ConcurrentDynamicVamana index from a data loader or dataset.
    ///
    /// @tparam QueryTypes The set of query element types supported by the resulting index.
    ///
    /// @param parameters Build parameters controlling graph construction.
    /// @param data_loader Loader (or dataset) producing ``SegmentedBlocked`` storage.
    /// @param ids External IDs to assign to each row; must be unique.
    /// @param distance Distance functor or ``svs::DistanceType`` enum.
    /// @param threadpool_proto Thread pool or number of threads to use.
    /// @param graph_allocator ``SegmentedBlocked`` allocator used for the graph.
    ///
    template <
        manager::QueryTypeDefinition QueryTypes,
        typename DataLoader,
        typename Distance,
        typename ThreadPoolProto,
        typename GraphAllocator = default_graph_allocator_type>
    static ConcurrentDynamicVamana build(
        const index::vamana::VamanaBuildParameters& parameters,
        DataLoader&& data_loader,
        std::span<const size_t> ids,
        Distance distance,
        ThreadPoolProto threadpool_proto,
        const GraphAllocator& graph_allocator = {},
        svs::logging::logger_ptr logger = svs::logging::get()
    ) {
        auto threadpool = threads::as_threadpool(std::move(threadpool_proto));
        auto data =
            svs::detail::dispatch_load(std::forward<DataLoader>(data_loader), threadpool);
        auto make = [&](auto distance_function) {
            return ConcurrentDynamicVamana(
                AssembleTag{},
                manager::as_typelist<QueryTypes>(),
                index::vamana::concurrent::auto_dynamic_build(
                    parameters,
                    std::move(data),
                    ids,
                    std::move(distance_function),
                    std::move(threadpool),
                    graph_allocator,
                    std::move(logger)
                )
            );
        };
        if constexpr (std::is_same_v<std::decay_t<Distance>, DistanceType>) {
            return DistanceDispatcher(distance)(make);
        } else {
            return make(std::move(distance));
        }
    }

    ///
    /// @brief Reload a ConcurrentDynamicVamana index from separate config, graph and data.
    ///
    /// @param config_proto Directory holding the saved index configuration, or an
    ///     already-loaded ``index::vamana::detail::VamanaStateLoader`` specialized with
    ///     ``index::vamana::concurrent::SlotMetadata``.
    /// @param graph_loader Loader (or graph) producing a concurrent ``SimpleBlockedGraph``.
    /// @param data_loader Loader (or dataset) producing ``SegmentedBlocked`` storage.
    /// @param distance Distance functor or ``svs::DistanceType`` enum.
    /// @param threadpool_proto Thread pool or number of threads to use.
    /// @param debug_load_from_static Load a static index config with identity IDs.
    ///
    template <
        manager::QueryTypeDefinition QueryTypes,
        typename ConfigProto,
        typename GraphLoader,
        typename DataLoader,
        typename Distance,
        typename ThreadPoolProto>
    static ConcurrentDynamicVamana assemble(
        ConfigProto&& config_proto,
        GraphLoader&& graph_loader,
        DataLoader&& data_loader,
        Distance distance,
        ThreadPoolProto threadpool_proto,
        svs::logging::logger_ptr logger = svs::logging::get(),
        bool debug_load_from_static = false
    )
        requires(!std::is_base_of_v<std::istream, std::remove_cvref_t<ConfigProto>> && !is_stream_loader_v<std::remove_cvref_t<GraphLoader>> && !is_stream_loader_v<std::remove_cvref_t<DataLoader>>)
    {
        auto threadpool = threads::as_threadpool(std::move(threadpool_proto));
        auto make = [&](auto distance_function) {
            return ConcurrentDynamicVamana(
                AssembleTag{},
                manager::as_typelist<QueryTypes>(),
                index::vamana::concurrent::auto_dynamic_assemble(
                    std::forward<ConfigProto>(config_proto),
                    std::forward<GraphLoader>(graph_loader),
                    std::forward<DataLoader>(data_loader),
                    std::move(distance_function),
                    std::move(threadpool),
                    debug_load_from_static,
                    std::move(logger)
                )
            );
        };
        if constexpr (std::is_same_v<std::decay_t<Distance>, DistanceType>) {
            return DistanceDispatcher(distance)(make);
        } else {
            return make(std::move(distance));
        }
    }

    ///
    /// @brief Reload a ConcurrentDynamicVamana index saved with ``save(std::ostream&)``.
    ///
    /// Accepts both the native stream format and the directory-archive format.
    ///
    /// @param stream Stream positioned at the start of a saved index.
    /// @param graph_loader ``StreamLoader`` producing a concurrent ``SimpleBlockedGraph``.
    /// @param data_loader ``StreamLoader`` producing ``SegmentedBlocked`` storage.
    /// @param distance Distance functor or ``svs::DistanceType`` enum.
    /// @param threadpool_proto Thread pool or number of threads to use.
    /// @param debug_load_from_static Load a static index config with identity IDs.
    ///
    template <
        manager::QueryTypeDefinition QueryTypes,
        typename GraphLoader,
        typename DataLoader,
        typename Distance,
        typename ThreadPoolProto>
    static ConcurrentDynamicVamana assemble(
        std::istream& stream,
        const GraphLoader& graph_loader,
        const DataLoader& data_loader,
        Distance distance,
        ThreadPoolProto threadpool_proto,
        svs::logging::logger_ptr logger = svs::logging::get(),
        bool debug_load_from_static = false
    )
        requires(is_stream_loader_v<GraphLoader> && is_stream_loader_v<DataLoader>)
    {
        using Graph = typename GraphLoader::return_type;
        using Data = typename DataLoader::return_type;
        static_assert(
            index::vamana::concurrent::is_segmented_blocked_v<
                typename Data::allocator_type>,
            "The concurrent index requires a dataset with a SegmentedBlocked allocator."
        );
        auto threadpool = threads::as_threadpool(std::move(threadpool_proto));
        // The format probe reads the stream before the native loader can
        // enable exceptions. Preserve bad_alloc from the very first read.
        auto throwing = lib::ThrowingStreamScope{stream};
        auto deserializer = svs::lib::detail::Deserializer::build(stream);
        if (deserializer.is_native()) {
            auto make = [&](auto distance_function) {
                return ConcurrentDynamicVamana(
                    AssembleTag{},
                    manager::as_typelist<QueryTypes>(),
                    index::vamana::concurrent::auto_dynamic_assemble(
                        stream,
                        [&]() -> Graph { return graph_loader.load(stream); },
                        [&]() -> Data { return data_loader.load(stream); },
                        std::move(distance_function),
                        std::move(threadpool),
                        debug_load_from_static,
                        std::move(logger)
                    )
                );
            };
            if constexpr (std::is_same_v<std::decay_t<Distance>, DistanceType>) {
                return DistanceDispatcher(distance)(make);
            } else {
                return make(std::move(distance));
            }
        }

        namespace fs = std::filesystem;
        lib::UniqueTempDirectory tempdir{"svs_concurrent_vamana_load"};
        lib::DirectoryArchiver::unpack(stream, tempdir, deserializer.magic());

        const auto config_path = tempdir.get() / "config";
        const auto graph_path = tempdir.get() / "graph";
        const auto data_path = tempdir.get() / "data";
        for (const auto& path : {config_path, graph_path, data_path}) {
            if (!fs::is_directory(path)) {
                throw ANNEXCEPTION(
                    "Invalid Vamana index archive: missing {} directory!",
                    path.filename().string()
                );
            }
        }

        return assemble<QueryTypes>(
            config_path,
            SVS_LAZY(graph_loader.load(graph_path)),
            data_loader.load(data_path),
            std::move(distance),
            std::move(threadpool),
            std::move(logger),
            debug_load_from_static
        );
    }
};

} // namespace svs
