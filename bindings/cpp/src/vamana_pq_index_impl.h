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

#include "svs/runtime/vamana_index.h"

#include "svs_runtime_utils.h"
#include "vamana_index_impl.h"

#include <svs/core/io/memstream.h>
#include <svs/core/logging.h>
#include <svs/extensions/vamana/pq.h>
#include <svs/lib/saveload.h>
#include <svs/orchestrators/vamana.h>
#include <svs/quantization/pq/pq.h>

#include <chrono>
#include <cstdint>
#include <istream>
#include <memory>
#include <optional>
#include <utility>

namespace svs {
namespace runtime {
namespace pq_storage {
namespace pq = svs::quantization::pq;

inline pq::TableType to_pq_table_type(PQTableType type) {
    switch (type) {
        case PQTableType::Auto:
            return pq::TableType::Auto;
        case PQTableType::FP32:
            return pq::TableType::Float32;
        case PQTableType::FP16:
            return pq::TableType::Float16;
        case PQTableType::UInt8:
            return pq::TableType::UInt8;
    }
    throw StatusException{ErrorCode::INVALID_ARGUMENT, "Unknown PQ table type"};
}

// `svs::DistanceDispatcher` would also instantiate cosine, which PQ has no asymmetric
// distance for; the runtime metrics map onto the two PQ supports.
template <typename F> auto dispatch_distance(MetricType metric, F&& f) {
    switch (metric) {
        case MetricType::L2:
            return f(svs::DistanceL2{});
        case MetricType::INNER_PRODUCT:
            return f(svs::DistanceIP{});
    }
    throw StatusException{ErrorCode::INVALID_ARGUMENT, "Unknown metric type"};
}

// `PQDataset` leaves the table type out of its save format on purpose. The type-erased
// `svs::Vamana` hides the dataset after assembly, so the loader is the last place to set
// it.
template <typename Alloc>
class TableTypedPQDataset : public pq::PQDataset<svs::Dynamic, Alloc> {
    using base_type = pq::PQDataset<svs::Dynamic, Alloc>;

  public:
    TableTypedPQDataset(base_type base, pq::TableType table_type)
        : base_type{std::move(base)} {
        this->set_table_type(table_type);
    }

    static TableTypedPQDataset load(
        const lib::LoadTable& table, pq::TableType table_type, const Alloc& allocator = {}
    ) {
        return {base_type::load(table, allocator), table_type};
    }

    static TableTypedPQDataset load(
        const lib::ContextFreeLoadTable& table,
        std::istream& is,
        pq::TableType table_type,
        const Alloc& allocator = {}
    ) {
        return {base_type::load(table, is, allocator), table_type};
    }
};

} // namespace pq_storage

class VamanaIndexPQImpl : public VamanaIndexImpl {
  public:
    VamanaIndexPQImpl(
        size_t dim,
        MetricType metric,
        const PQParameters& pq_params,
        const VamanaIndex::BuildParams& build_params,
        const VamanaIndex::SearchParams& default_search_params
    )
        : VamanaIndexImpl{std::unique_ptr<svs::Vamana>{}, metric, StorageKind::PQ}
        , pq_params_{pq_params} {
        if (!is_specified(pq_params_.subspace_width) || pq_params_.subspace_width == 0 ||
            dim % pq_params_.subspace_width != 0) {
            throw StatusException{
                ErrorCode::INVALID_ARGUMENT,
                "PQ subspace_width must be set and divide the index dimensionality"};
        }
        set_if_specified(num_centroids_, pq_params_.num_centroids);
        if (num_centroids_ == 0 ||
            num_centroids_ > svs::quantization::pq::max_centroids_per_subspace) {
            throw StatusException{
                ErrorCode::INVALID_ARGUMENT, "PQ num_centroids must be in [1, 256]"};
        }
        dim_ = dim;
        build_params_ = build_params;
        default_search_params_ = default_search_params;
    }

    // As above, but the PQ compress and the graph build that the first `add()` triggers run
    // on `pool`. `pool` is borrowed until that `add()` returns.
    VamanaIndexPQImpl(
        size_t dim,
        MetricType metric,
        const PQParameters& pq_params,
        const VamanaIndex::BuildParams& build_params,
        const VamanaIndex::SearchParams& default_search_params,
        ThreadPoolInterface& pool
    )
        : VamanaIndexPQImpl{dim, metric, pq_params, build_params, default_search_params} {
        injected_pool_ = &pool;
    }

    VamanaIndexPQImpl(
        std::unique_ptr<svs::Vamana> impl,
        MetricType metric,
        std::unique_ptr<std::istream> mapped_stream = nullptr
    )
        : VamanaIndexImpl{
              std::move(impl), metric, StorageKind::PQ, std::move(mapped_stream)} {}

    static std::unique_ptr<VamanaIndexPQImpl>
    load(std::istream& stream, MetricType metric, PQTableType table_type) {
        using Alloc = svs::lib::Allocator<svs::quantization::pq::code_type>;
        return std::make_unique<VamanaIndexPQImpl>(
            assemble<Alloc>(stream, metric, table_type), metric
        );
    }

    static std::unique_ptr<VamanaIndexPQImpl> map_to_stream(
        std::unique_ptr<std::istream> in, MetricType metric, PQTableType table_type
    ) {
        using Alloc = svs::io::MemoryStreamAllocator<svs::quantization::pq::code_type>;
        if (!svs::io::is_memory_stream(*in)) {
            throw StatusException{
                ErrorCode::INVALID_ARGUMENT, "Provided stream is not a memory stream"};
        }
        auto impl = assemble<Alloc>(*in, metric, table_type, Alloc{*in});
        return std::make_unique<VamanaIndexPQImpl>(std::move(impl), metric, std::move(in));
    }

  public:
    // Set by `init_impl` on a successful `build()`; 0 until then (see the runtime API
    // doc comment on `VamanaIndexPQ::get_codebook_id`).
    std::uint64_t codebook_id() const { return codebook_id_; }

    // A copy of the codebook `init_impl` built or loaded, kept outside the type-erased
    // `svs::Vamana` so `VamanaIndexPQ::build_table` can build a per-query lookup table
    // without a generic extension point into the hidden dataset. Only set after `build()`
    // (see `codebook_id`); throws if asked for before then.
    const svs::quantization::pq::Codebooks& codebooks() const {
        if (!codebooks_.has_value()) {
            throw StatusException{
                ErrorCode::INVALID_ARGUMENT,
                "PQ codebooks are only available after build() in this process"};
        }
        return *codebooks_;
    }

  protected:
    // The graph is built on the float view, not on PQ codes: a build on codes pays a lookup
    // table per distance (20-30x slower) and loses the quality measured on float graphs.
    void init_impl(const data::ConstSimpleDataView<float>& data) override {
        auto threadpool = make_build_threadpool();
        impl_ = pq_storage::dispatch_distance(metric_type_, [&](auto distance) {
            auto [graph, entry_point, parameters] =
                build_float_graph(data, distance, threadpool);

            auto dataset =
                pq_params_.codebook_path.empty()
                    ? svs::quantization::pq::PQDataset<>::compress(
                          data, pq_params_.subspace_width, num_centroids_, threadpool
                      )
                    : svs::quantization::pq::PQDataset<>::compress_with_codebook(
                          data,
                          svs::quantization::pq::Codebooks::load_raw(
                              pq_params_.codebook_path
                          ),
                          threadpool
                      );
            codebooks_ = dataset.get_codebooks();
            codebook_id_ = codebooks_->codebook_id();
            svs::logging::info(
                "svs-pq-codebook {} id={}",
                pq_params_.codebook_path.empty() ? "trained" : "loaded",
                codebook_id_
            );
            dataset.set_table_type(pq_storage::to_pq_table_type(pq_params_.table_type));

            auto index = svs::index::vamana::VamanaIndex{
                std::move(graph),
                std::move(dataset),
                entry_point,
                distance,
                std::move(threadpool)};
            // Saved with the index config; without it a loaded index reports defaults.
            index.apply(svs::index::vamana::VamanaIndexParameters{
                entry_point, parameters, index.get_search_parameters()});
            return std::make_unique<svs::Vamana>(
                svs::make_vamana<svs::manager::as_typelist<float>>(std::move(index))
            );
        });
        release_build_threadpool();
        get_impl()->set_search_parameters(make_search_parameters(&default_search_params_));
    }

  private:
    using PQGraph = svs::Vamana::default_graph_type<svs::quantization::pq::PQDataset<>>;

    struct FloatGraph {
        PQGraph graph;
        uint32_t entry_point;
        svs::index::vamana::VamanaBuildParameters parameters;
    };

    // The same steps as `svs::index::vamana::auto_build`, minus the index that would own
    // the data: building straight on the view keeps the float data uncopied.
    template <typename Distance>
    FloatGraph build_float_graph(
        const data::ConstSimpleDataView<float>& data,
        const Distance& distance,
        svs::threads::ThreadPoolHandle& threadpool
    ) const {
        namespace vamana = svs::index::vamana;
        const auto start = std::chrono::steady_clock::now();
        auto parameters = vamana_build_parameters();
        vamana::verify_and_set_default_index_parameters(parameters, distance);
        auto entry_point =
            lib::narrow<uint32_t>(vamana::extensions::compute_entry_point(data, threadpool)
            );
        auto graph = svs::default_graph<uint32_t>(data.size(), parameters.graph_max_degree);
        auto builder = vamana::VamanaBuilder(
            graph,
            data,
            distance,
            parameters,
            threadpool,
            vamana::extensions::estimate_prefetch_parameters(data)
        );
        builder.construct(1.0F, entry_point);
        builder.construct(parameters.alpha, entry_point);
        const std::chrono::duration<double> seconds =
            std::chrono::steady_clock::now() - start;
        // The Milvus driver parses this line per segment; a changed format makes its
        // graph-phase gate stop seeing builds.
        svs::logging::info(
            "svs-pq-float-graph docs={} graph_seconds={:.3f}", data.size(), seconds.count()
        );
        return {std::move(graph), entry_point, parameters};
    }

    template <typename Alloc, typename... AllocArgs>
    static std::unique_ptr<svs::Vamana> assemble(
        std::istream& stream,
        MetricType metric,
        PQTableType table_type,
        AllocArgs&&... alloc_args
    ) {
        using Data = pq_storage::TableTypedPQDataset<Alloc>;
        auto data_loader = svs::make_stream_loader<Data>(
            pq_storage::to_pq_table_type(table_type), std::forward<AllocArgs>(alloc_args)...
        );
        return pq_storage::dispatch_distance(metric, [&](auto distance) {
            return std::make_unique<svs::Vamana>(svs::Vamana::assemble<float>(
                stream,
                svs::StreamLoader<svs::Vamana::default_graph_type<Data>>{},
                data_loader,
                distance,
                default_threadpool()
            ));
        });
    }

    PQParameters pq_params_;
    size_t num_centroids_ = svs::quantization::pq::max_centroids_per_subspace;
    std::uint64_t codebook_id_ = 0;
    std::optional<svs::quantization::pq::Codebooks> codebooks_;
};

} // namespace runtime
} // namespace svs
