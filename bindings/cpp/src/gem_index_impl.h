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

#include "svs/runtime/gem_index.h"

#include "gem_stream_magic.h"
#include "gem_token_precision.h"
#include "svs_runtime_utils.h"

#include <svs/core/data/simple.h>
#include <svs/core/data/vector_set.h>
#include <svs/core/data/vector_set_view.h>
#include <svs/core/distance/gem.h>
#include <svs/core/distance/gem_router.h>
#include <svs/core/graph/graph.h>
#include <svs/extensions/vamana/gem.h>
#include <svs/index/vamana/gem_build.h>
#include <svs/index/vamana/index.h>
#include <svs/lib/float16.h>
#include <svs/lib/narrow.h>
#include <svs/lib/peak_rss.h>
#include <svs/lib/saveload.h>
#include <svs/lib/threads.h>
#include <svs/quantization/gem/codebook.h>
#include <svs/quantization/gem/codebook_timed.h>

#include <algorithm>
#include <chrono>
#include <concepts>
#include <cstdint>
#include <cstdio>
#include <istream>
#include <limits>
#include <memory>
#include <optional>
#include <ostream>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace svs {
namespace data {

// VectorSetData has no element_size(); VamanaIndex::get_memory_breakdown() calls
// dataset_allocated_bytes(data_) on the id-set dataset, so this overload (found via ADL,
// preferred over the data.h template) supplies the byte count directly instead.
inline size_t dataset_allocated_bytes(const VectorSetData<uint32_t>& dataset) {
    return dataset.tokens().capacity() * dataset.tokens().element_size() +
           dataset.offsets().size() * sizeof(uint64_t);
}

} // namespace data
} // namespace svs

namespace svs {
namespace runtime {

// On-disk layout: a fixed POD header (not the TOML SaveTable the rest of the library
// uses), matching GemRouter's own header convention (gem_router.h) rather than pulling
// lib::SaveTable machinery in for a handful of scalars. Shared (not a member of the
// templated GemIndexImpl below) because reading it is how a loader picks which
// precision's GemIndexImpl to instantiate, before any template is chosen.
namespace gem_index_detail {

struct ConfigHeader {
    uint64_t magic = detail::kGemIndexStreamMagic;
    uint64_t version = 0;
    uint64_t dim = 0;
    uint64_t num_centroids = 0;
    uint64_t entry_point = 0;
    uint64_t default_search_window = 0;
    uint64_t default_router_nprobe = 0;
    uint8_t has_router = 0;
    // 0: no tokens kept; 1: legacy fp16 (loaded into bf16); 2: bf16
    // (Bf16TokenPrecision::layout); 3: int8 with per-token scale
    // (Int8TokenPrecision::layout).
    uint8_t has_tokens = 0;
};

// Pre-magic layout every stream written before the magic/version header used (every
// existing Knowhere/Milvus SVS_GEM index, including v4): same fields, no magic/version.
// `read_header` falls back to this whenever the leading 8 bytes are not
// `ConfigHeader::magic`.
struct LegacyConfigHeader {
    uint64_t dim = 0;
    uint64_t num_centroids = 0;
    uint64_t entry_point = 0;
    uint64_t default_search_window = 0;
    uint64_t default_router_nprobe = 0;
    uint8_t has_router = 0;
    uint8_t has_tokens = 0;
};

inline constexpr uint64_t kCurrentVersion = 1;

// Consumes the single stream-wide magic `save()` wrote via begin_serialization, then this
// type's own header; every component after this point is its own metadata-table-plus-
// payload unit. Streams may be non-seekable (e.g. Knowhere wraps this call with a
// streambuf that only implements forward reads), so the header is never rewound: the
// leading magic, once classified, is spliced into the matching struct instead of being
// re-read from the start.
inline ConfigHeader read_header(std::istream& in) {
    svs::lib::detail::Deserializer::build(in);

    uint64_t magic = 0;
    in.read(reinterpret_cast<char*>(&magic), sizeof(magic));
    if (!in) {
        throw StatusException{
            ErrorCode::RUNTIME_ERROR, "GemIndex::load: stream too short for a header"};
    }

    ConfigHeader header{};
    if (magic == detail::kGemFlatIndexStreamMagicV1 ||
        magic == detail::kGemFlatIndexStreamMagicV2) {
        // Named specifically because it is the one real stream type this can collide
        // with; a GemFlatIndex header would otherwise be misread as a legacy GemIndex
        // header (no magic field) instead of failing.
        throw StatusException{
            ErrorCode::INVALID_ARGUMENT,
            "GemIndex::load: stream is a GemFlatIndex stream, not a GemIndex stream"};
    }
    if (magic == detail::kGemIndexStreamMagic) {
        header.magic = magic;
        in.read(
            reinterpret_cast<char*>(&header) + sizeof(magic), sizeof(header) - sizeof(magic)
        );
        if (!in) {
            throw StatusException{
                ErrorCode::RUNTIME_ERROR, "GemIndex::load: stream too short for a header"};
        }
        if (header.version != kCurrentVersion) {
            throw StatusException{
                ErrorCode::INVALID_ARGUMENT,
                fmt::format(
                    "GemIndex::load: unsupported GemIndex stream version {} (expected {})",
                    header.version,
                    kCurrentVersion
                )};
        }
    } else {
        // No real GemIndex/GemFlatIndex header ever has `dim` (its leading field, also a
        // uint64_t) equal to the fixed `kGemIndexStreamMagic` bit pattern, so a mismatch
        // here means "stream predates the magic field", not corruption; `magic` is that
        // legacy stream's already-consumed `dim` field.
        LegacyConfigHeader legacy{};
        legacy.dim = magic;
        in.read(
            reinterpret_cast<char*>(&legacy) + sizeof(magic), sizeof(legacy) - sizeof(magic)
        );
        if (!in) {
            throw StatusException{
                ErrorCode::RUNTIME_ERROR, "GemIndex::load: stream too short for a header"};
        }
        header.dim = legacy.dim;
        header.num_centroids = legacy.num_centroids;
        header.entry_point = legacy.entry_point;
        header.default_search_window = legacy.default_search_window;
        header.default_router_nprobe = legacy.default_router_nprobe;
        header.has_router = legacy.has_router;
        header.has_tokens = legacy.has_tokens;
    }
    return header;
}

// Element types GemIndex::build accepts for tokens. Every build step widens fp16 to fp32
// on read, so an fp16 buffer and its fp32 widening build the same index.
template <typename T>
concept GemTokenElement = std::same_as<T, float> || std::same_as<T, svs::Float16>;

template <GemTokenElement T> constexpr const char* token_dtype_name() {
    return std::same_as<T, float> ? "fp32" : "fp16";
}

// Wall clock and peak RSS when a build starts; the caller's tokens are already resident.
struct BuildStart {
    std::chrono::steady_clock::time_point time = std::chrono::steady_clock::now();
    int64_t hwm_kib = svs::lib::peak_rss_kib();
};

inline GemQemdPhaseAccount to_runtime_phase(const svs::distance::QemdPhaseAccount& in) {
    return {in.requests, in.skipped_bound, in.cache_hits, in.solved, in.identity_holds()};
}
inline GemQemdAccount to_runtime_account(const svs::distance::QemdAccount& in) {
    using svs::distance::QemdPhase;
    return {
        to_runtime_phase(in[QemdPhase::search]),
        to_runtime_phase(in[QemdPhase::prune]),
        to_runtime_phase(in[QemdPhase::other])};
}

} // namespace gem_index_detail

// GEM runtime implementation: a Vamana graph over per-document centroid-id sets, served
// with QChamferExactQuery (qCH, raw float query against bf16 fine centroids). Unlike
// VamanaIndexImpl, there is only one Data/Distance instantiation: GEM has no storage-kind
// dispatch for the graph, so this class holds a single `VIndex` directly rather than
// dispatching through a type-erased orchestrator. `Precision` (Bf16TokenPrecision or
// Int8TokenPrecision, see gem_token_precision.h) only selects the kept-tokens store used
// for native_rerank; the graph itself always runs over quantized centroid ids.
template <typename Precision> class GemIndexImpl {
  public:
    using IdSets = svs::data::VectorSetData<uint32_t>;
    // The graph is pointer-chased, so hugepages cut TLB misses.
    using Graph = svs::graphs::SimpleGraph<uint32_t, svs::HugepageAllocator<uint32_t>>;
    using Dist = svs::distance::QChamferExactQuery;
    using VIndex = svs::index::vamana::VamanaIndex<Graph, IdSets, Dist>;
    using TokenStore = typename Precision::TokenStore;

    template <gem_index_detail::GemTokenElement T>
    GemIndexImpl(
        size_t dim,
        size_t n_docs,
        const T* tokens,
        const size_t* offsets,
        svs::threads::ThreadPoolHandle& pool,
        const GemBuildParameters& build_params,
        const GemSearchParameters& default_search
    )
        : dim_{dim}
        , default_search_{default_search}
        , keep_tokens_{build_params.keep_tokens_for_rerank} {
        validate_build_inputs(dim, n_docs, build_params);
        gem_index_detail::BuildStart build_start;

        auto offsets64 = make_offsets64(offsets, n_docs);
        auto token_view = make_token_view(tokens, offsets64, dim);

        svs::quantization::gem::CodebookParameters codebook_params{};
        codebook_params.num_centroids = build_params.num_centroids;
        codebook_params.seed = build_params.seed;

        auto [quantized, quantize_timings] =
            svs::quantization::gem::quantize_timed(token_view, codebook_params, pool);
        finish_build(
            n_docs,
            tokens,
            offsets64,
            std::move(quantized),
            quantize_timings,
            pool,
            build_params,
            build_start
        );
    }

    // As above, but the codebook is already trained, so train_s is 0. A positive
    // codebook_refine_epochs is timed into quantize_timings.refine.
    template <gem_index_detail::GemTokenElement T>
    GemIndexImpl(
        size_t dim,
        size_t n_docs,
        const T* tokens,
        const size_t* offsets,
        svs::threads::ThreadPoolHandle& pool,
        const svs::quantization::gem::PretrainedCodebook& codebook,
        const GemBuildParameters& build_params,
        const GemSearchParameters& default_search
    )
        : dim_{dim}
        , default_search_{default_search}
        , keep_tokens_{build_params.keep_tokens_for_rerank} {
        validate_build_inputs(dim, n_docs, build_params);
        gem_index_detail::BuildStart build_start;

        auto offsets64 = make_offsets64(offsets, n_docs);
        auto token_view = make_token_view(tokens, offsets64, dim);

        // Assign/ground-structure parameters, plus refine_epochs: num_centroids/seed are
        // training knobs, meaningless once a codebook is already trained.
        svs::quantization::gem::CodebookParameters codebook_params{};
        codebook_params.refine_epochs = build_params.codebook_refine_epochs;

        auto [quantized, quantize_timings] = svs::quantization::gem::quantize_timed(
            token_view, codebook, codebook_params, pool
        );
        finish_build(
            n_docs,
            tokens,
            offsets64,
            std::move(quantized),
            quantize_timings,
            pool,
            build_params,
            build_start
        );
    }

    size_t size() const { return index_->size(); }
    size_t dimensions() const { return dim_; }
    size_t num_centroids() const { return num_centroids_; }
    GemQemdAccount qemd_account() const { return qemd_account_; }

    size_t get_memory_usage() const {
        size_t total = index_->get_memory_breakdown().total();
        total += num_centroids_ * dim_ * sizeof(svs::BFloat16);
        if (router_) {
            total += (router_->num_fine() + router_->num_coarse()) * sizeof(uint32_t);
        }
        if (tokens_) {
            total += Precision::token_bytes(*tokens_);
        }
        return total;
    }

    void search(
        size_t n_queries,
        const float* query_tokens,
        const size_t* query_offsets,
        size_t k,
        float* distances,
        size_t* labels,
        const GemSearchParameters* params,
        IDFilter* filter
    ) const {
        if (k == 0) {
            throw StatusException{ErrorCode::INVALID_ARGUMENT, "k must be greater than 0"};
        }
        GemSearchParameters sp = params ? *params : default_search_;
        if (sp.native_rerank && !tokens_) {
            throw StatusException{
                ErrorCode::INVALID_ARGUMENT,
                "native_rerank was requested but the index was not built with "
                "keep_tokens_for_rerank"};
        }
        if (n_queries == 0) {
            return;
        }

        std::vector<uint64_t> offsets64(query_offsets, query_offsets + n_queries + 1);
        size_t total_tokens = static_cast<size_t>(offsets64.back());
        auto query_view = svs::data::ConstVectorSetView<float>(
            std::span<const float>(query_tokens, total_tokens * dim_),
            std::span<const uint64_t>(offsets64),
            dim_
        );

        size_t window = std::max(sp.search_window_size, k);
        auto search_params = index_->get_search_parameters();
        search_params.buffer_config({window, window});
        // `scratch` (and its distance copy, `scratch.scratch`) is local to this call, so
        // setting the override here is per-search state, never shared across concurrent
        // searches on the same index.
        auto scratch = index_->scratchspace(search_params);
        scratch.scratch.set_nprobe_override(sp.router_nprobe);

        for (size_t q = 0; q < n_queries; ++q) {
            auto query = query_view.get_datum(q);
            run_one_query(query, scratch, k, filter, sp, distances + q * k, labels + q * k);
        }
    }

    void save(std::ostream& out) const {
        svs::lib::begin_serialization(out);

        gem_index_detail::ConfigHeader header{};
        header.version = gem_index_detail::kCurrentVersion;
        header.dim = dim_;
        header.num_centroids = num_centroids_;
        header.entry_point = index_->parameters().entry_point;
        header.default_search_window = default_search_.search_window_size;
        header.default_router_nprobe = default_search_.router_nprobe;
        header.has_router = router_ ? 1 : 0;
        header.has_tokens = keep_tokens_ ? Precision::layout : 0;
        out.write(reinterpret_cast<const char*>(&header), sizeof(header));

        const IdSets& ids = index_->view_data();
        svs::lib::save_to_stream(ids.tokens(), out);
        save_offsets(ids.offsets(), out);

        svs::lib::save_to_stream(index_->view_graph(), out);

        svs::lib::save_to_stream(reconstruct_fp32_centroids(), out);

        if (router_) {
            router_->save(out);
        }

        if (keep_tokens_) {
            Precision::save(*tokens_, out);
        }

        if (!out) {
            throw StatusException{ErrorCode::RUNTIME_ERROR, "GemIndex::save: short write"};
        }
    }

    // Loads everything after the header that `gem_index_detail::read_header` already
    // consumed. A caller picks `Precision` from `header.has_tokens` before calling this
    // (see `GemIndex::load` in gem_index.cpp), since that choice is what this template
    // parameter is.
    static std::unique_ptr<GemIndexImpl>
    continue_load(const gem_index_detail::ConfigHeader& header, std::istream& in) {
        auto token_ids = svs::lib::load_from_stream<svs::data::SimpleData<uint32_t>>(in);
        auto id_offsets = load_offsets(in);
        IdSets ids(std::move(token_ids), std::move(id_offsets));

        auto graph = Graph::load(in);

        auto centroids_fp32 = svs::lib::load_from_stream<svs::data::SimpleData<float>>(in);
        auto fine_centroids = std::make_shared<const svs::distance::FineCentroids>(
            centroids_fp32.size(), centroids_fp32.dimensions(), centroids_fp32.data(), 1
        );

        std::shared_ptr<const svs::distance::GemRouter> router;
        if (header.has_router != 0) {
            router = std::make_shared<const svs::distance::GemRouter>(
                svs::distance::GemRouter::load(in)
            );
        }

        std::optional<TokenStore> tokens;
        if (header.has_tokens != 0) {
            tokens.emplace(Precision::load_for_header(header.has_tokens, in));
        }

        auto result = std::make_unique<GemIndexImpl>(PrivateLoadTag{});
        result->dim_ = header.dim;
        result->num_centroids_ = header.num_centroids;
        result->default_search_ = GemSearchParameters{
            header.default_search_window, header.default_router_nprobe, false};
        result->keep_tokens_ = header.has_tokens != 0;
        result->fine_centroids_ = fine_centroids;
        result->router_ = router;
        result->tokens_ = std::move(tokens);

        Dist serve_distance{result->fine_centroids_, result->router_};

        result->index_ = std::make_unique<VIndex>(
            std::move(graph),
            std::move(ids),
            svs::lib::narrow_cast<uint32_t>(header.entry_point),
            std::move(serve_distance),
            serving_pool()
        );
        result->index_->set_search_parameters(
            make_vamana_search_parameters(result->default_search_)
        );
        return result;
    }

  private:
    static void validate_build_inputs(
        size_t dim, size_t n_docs, const GemBuildParameters& build_params
    ) {
        if (dim == 0) {
            throw StatusException{ErrorCode::INVALID_ARGUMENT, "dim must be non-zero"};
        }
        if (n_docs == 0) {
            throw StatusException{ErrorCode::INVALID_ARGUMENT, "n_docs must be non-zero"};
        }
        // The negated range test also rejects NaN.
        if (build_params.qemd_pair_cache &&
            !(build_params.qemd_pair_cache_gib > 0.0 &&
              build_params.qemd_pair_cache_gib <= kMaxPairCacheGib)) {
            throw StatusException{
                ErrorCode::INVALID_ARGUMENT,
                "qemd_pair_cache_gib must be in (0, " + std::to_string(kMaxPairCacheGib) +
                    "], got " + std::to_string(build_params.qemd_pair_cache_gib)};
        }
        // Checked here so a tiny budget is INVALID_ARGUMENT, not the exception
        // for_documents throws.
        if (build_params.qemd_pair_cache &&
            pair_cache_from(build_params).budget_bytes <
                svs::distance::PairDistanceCache::kMinBudgetBytes) {
            throw StatusException{
                ErrorCode::INVALID_ARGUMENT,
                "qemd_pair_cache_gib " + std::to_string(build_params.qemd_pair_cache_gib) +
                    " is below one cache bucket (" +
                    std::to_string(svs::distance::PairDistanceCache::kMinBudgetBytes) +
                    " bytes)"};
        }
    }

    // Far above any host's memory; it only keeps the GiB-to-bytes product in size_t range.
    static constexpr double kMaxPairCacheGib = double(size_t{1} << 20);

    static svs::index::vamana::GemPairCache
    pair_cache_from(const GemBuildParameters& build_params) {
        return {
            build_params.qemd_pair_cache,
            static_cast<size_t>(
                build_params.qemd_pair_cache_gib * static_cast<double>(size_t{1} << 30)
            )};
    }

    static GemPairCacheStatistics
    pair_cache_statistics(const svs::index::vamana::GemBuildReport& report) {
        return {
            report.pair_cache_budget_bytes,
            report.pair_cache_slots,
            report.pair_cache_slots_per_doc,
            report.pair_cache_predicted_hit_rate,
            report.pair_cache_lookups,
            report.pair_cache_hits};
    }

    // The core calls back once sized (no readings yet) and after each new reading.
    static svs::index::vamana::GemBuildOptions
    build_options_from(const GemBuildParameters& build_params) {
        svs::index::vamana::GemBuildOptions options{pair_cache_from(build_params), {}};
        GemBuildObserver* observer = build_params.observer;
        if (observer != nullptr) {
            options.on_pair_cache_progress =
                [observer](const svs::index::vamana::GemBuildReport& report) {
                    if (report.pair_cache_readings.empty()) {
                        observer->pair_cache_sized(pair_cache_statistics(report));
                        return;
                    }
                    const auto& last = report.pair_cache_readings.back();
                    observer->pair_cache_reading(
                        {last.target_fraction,
                         last.inserted_fraction,
                         last.lookups,
                         last.hits}
                    );
                };
        }
        return options;
    }

    static std::vector<uint64_t> make_offsets64(const size_t* offsets, size_t n_docs) {
        return std::vector<uint64_t>(offsets, offsets + n_docs + 1);
    }

    // GemBuildParameters::qemd_skip_s == 0 means the lower-bound skip is off; QEmd's own
    // ctor takes that as nullopt (see QEmd::lower_bound).
    static std::optional<float> qemd_skip_s_from(const GemBuildParameters& build_params) {
        if (build_params.qemd_skip_s == 0.0F) {
            return std::nullopt;
        }
        return build_params.qemd_skip_s;
    }

    template <gem_index_detail::GemTokenElement T>
    static svs::data::ConstVectorSetView<T>
    make_token_view(const T* tokens, const std::vector<uint64_t>& offsets64, size_t dim) {
        size_t total_tokens = static_cast<size_t>(offsets64.back());
        return svs::data::ConstVectorSetView<T>(
            std::span<const T>(tokens, total_tokens * dim),
            std::span<const uint64_t>(offsets64),
            dim
        );
    }

    // Shared tail of both constructors: entry point, router, graph, optional kept
    // tokens, and assembly, driven only by `quantized`/`quantize_timings` so the two
    // constructors differ only in how those are produced (full train vs. a pretrained
    // codebook). `tokens` must stay alive until the kept-token store is built here.
    template <gem_index_detail::GemTokenElement T>
    void finish_build(
        size_t n_docs,
        const T* tokens,
        const std::vector<uint64_t>& offsets64,
        svs::quantization::gem::Quantized quantized,
        const svs::quantization::gem::QuantizeTimings& quantize_timings,
        svs::threads::ThreadPoolHandle& pool,
        const GemBuildParameters& build_params,
        const gem_index_detail::BuildStart& build_start
    ) {
        auto elapsed_s = [](std::chrono::steady_clock::time_point since) {
            return std::chrono::duration<double>(std::chrono::steady_clock::now() - since)
                .count();
        };
        // quantize_timed (called before finish_build) already ran
        // train/refine/assign/ground and returns their durations together, so these four
        // lines print as one batch here, not as each phase ends; a monitor must not read
        // "refine" here as a live phase.
        auto progress = [](const char* phase, double seconds, int64_t hwm_kib) {
            std::fprintf(
                stderr,
                "SVS_GEM_BUILD_PROGRESS phase=%s s=%.3f hwm_kib=%lld\n",
                phase,
                seconds,
                static_cast<long long>(hwm_kib)
            );
            std::fflush(stderr);
        };
        size_t total_tokens = static_cast<size_t>(offsets64.back());

        double train_s =
            quantize_timings.sample + quantize_timings.train + quantize_timings.normalize;
        double refine_s = quantize_timings.refine;
        double assign_s = quantize_timings.assign;
        double ground_s = quantize_timings.ground_table + quantize_timings.coarse;
        num_centroids_ = quantized.K;
        fine_centroids_ = quantized.fine_centroids;
        progress("train", train_s, quantize_timings.train_hwm_kib);
        progress("refine", refine_s, quantize_timings.refine_hwm_kib);
        progress("assign", assign_s, quantize_timings.assign_hwm_kib);
        progress("ground", ground_s, quantize_timings.ground_hwm_kib);

        auto entry_start = std::chrono::steady_clock::now();
        uint32_t entry_point = svs::lib::narrow_cast<uint32_t>(
            svs::index::vamana::extensions::gem_pooled_entry_point(
                quantized.ids.view(), *fine_centroids_, pool
            )
        );
        double entry_s = elapsed_s(entry_start);
        int64_t entry_hwm_kib = svs::lib::peak_rss_kib();
        progress("entry", entry_s, entry_hwm_kib);

        auto router_start = std::chrono::steady_clock::now();
        if (build_params.build_router) {
            auto built = svs::distance::GemRouter::build(
                quantized.coarse_of_fine,
                quantized.num_coarse,
                quantized.ids.view(),
                pool,
                default_search_.router_nprobe
            );
            router_ = std::make_shared<const svs::distance::GemRouter>(std::move(built));
        }
        double router_s = elapsed_s(router_start);
        int64_t router_hwm_kib = svs::lib::peak_rss_kib();
        progress("router", router_s, router_hwm_kib);

        auto start = build_params.start == GemTransportStart::NorthWest
                         ? svs::distance::TransportStart::NorthWest
                         : svs::distance::TransportStart::CheapestRow;
        svs::distance::QEmd build_distance{
            quantized.centroid_table,
            build_params.route_inserts ? router_ : nullptr,
            start,
            qemd_skip_s_from(build_params)};

        size_t prune_to =
            build_params.prune_to != 0
                ? build_params.prune_to
                : (build_params.graph_max_degree > 4 ? build_params.graph_max_degree - 4
                                                     : build_params.graph_max_degree);
        size_t max_pool = build_params.max_candidate_pool_size != 0
                              ? build_params.max_candidate_pool_size
                              : 3 * build_params.construction_window_size;
        svs::index::vamana::VamanaBuildParameters vamana_params{
            build_params.alpha,
            build_params.graph_max_degree,
            build_params.construction_window_size,
            max_pool,
            prune_to,
            false};

        // Explicit allocator argument deduces build_gem_graph's Allocator template
        // parameter to match Graph above.
        auto graph_start = std::chrono::steady_clock::now();
        auto [graph, report] = svs::index::vamana::build_gem_graph(
            quantized.ids,
            build_distance,
            vamana_params,
            pool,
            entry_point,
            build_options_from(build_params),
            svs::HugepageAllocator<uint32_t>()
        );
        double graph_s = elapsed_s(graph_start);
        if (build_params.observer != nullptr && build_params.qemd_pair_cache) {
            build_params.observer->pair_cache_finished(pair_cache_statistics(report));
        }
        int64_t graph_hwm_kib = svs::lib::peak_rss_kib();
        progress("graph", graph_s, graph_hwm_kib);
        qemd_account_ = gem_index_detail::to_runtime_account(report.qemd_account);

#ifdef SVS_GEM_QEMD_COUNT
        // Item 3 step 1 measurement build only; never compiled into a runtime a build
        // config doesn't explicitly request. See gem.h's QemdCounters.
        {
            const auto& qc = svs::distance::gem_detail::qemd_counters;
            uint64_t total = qc.total_solves.load();
            uint64_t search = qc.search_candidates.load();
            uint64_t prune = total > search ? total - search : 0;
            std::fprintf(
                stderr,
                "SVS_GEM_QEMD_COUNT total_solves=%lu search_candidates=%lu "
                "prune_solves=%lu bound_calls=%lu mean_bound_ns=%.1f\n",
                static_cast<unsigned long>(total),
                static_cast<unsigned long>(search),
                static_cast<unsigned long>(prune),
                static_cast<unsigned long>(qc.bound_calls.load()),
                qc.bound_calls.load() == 0 ? 0.0
                                           : static_cast<double>(qc.bound_ns_total.load()) /
                                                 static_cast<double>(qc.bound_calls.load())
            );
            for (size_t i = 0; i < svs::distance::gem_detail::kQemdCountSValues.size();
                 ++i) {
                std::fprintf(
                    stderr,
                    "SVS_GEM_QEMD_COUNT s=%.2f would_skip=%lu share=%.4f\n",
                    static_cast<double>(svs::distance::gem_detail::kQemdCountSValues[i]),
                    static_cast<unsigned long>(qc.skip_at_s[i].load()),
                    qc.bound_calls.load() == 0
                        ? 0.0
                        : static_cast<double>(qc.skip_at_s[i].load()) /
                              static_cast<double>(qc.bound_calls.load())
                );
            }
            // Prune pairs counted separately from search's share above.
            uint64_t prune_pairs = qc.prune_candidates.load();
            std::fprintf(
                stderr,
                "SVS_GEM_QEMD_COUNT prune_pairs=%lu prune_decided=%lu "
                "prune_decided_share=%.4f prune_bound_mean_ns=%.1f "
                "prune_solve_mean_ns=%.1f "
                "prune_nw_decided=%lu prune_nw_decided_share=%.4f prune_nw_mean_ns=%.1f\n",
                static_cast<unsigned long>(prune_pairs),
                static_cast<unsigned long>(qc.prune_decided.load()),
                prune_pairs == 0 ? 0.0
                                 : static_cast<double>(qc.prune_decided.load()) /
                                       static_cast<double>(prune_pairs),
                qc.prune_bound_calls.load() == 0
                    ? 0.0
                    : static_cast<double>(qc.prune_bound_ns_total.load()) /
                          static_cast<double>(qc.prune_bound_calls.load()),
                qc.prune_solve_calls.load() == 0
                    ? 0.0
                    : static_cast<double>(qc.prune_solve_ns_total.load()) /
                          static_cast<double>(qc.prune_solve_calls.load()),
                static_cast<unsigned long>(qc.prune_nw_decided.load()),
                prune_pairs == 0 ? 0.0
                                 : static_cast<double>(qc.prune_nw_decided.load()) /
                                       static_cast<double>(prune_pairs),
                qc.prune_nw_calls.load() == 0
                    ? 0.0
                    : static_cast<double>(qc.prune_nw_ns_total.load()) /
                          static_cast<double>(qc.prune_nw_calls.load())
            );
            uint64_t lookups = qc.pair_cache_lookups.load();
            uint64_t hits = qc.pair_cache_hits.load();
            std::fprintf(
                stderr,
                "SVS_GEM_QEMD_COUNT pair_cache_lookups=%lu pair_cache_hits=%lu "
                "pair_cache_hit_rate=%.4f\n",
                static_cast<unsigned long>(lookups),
                static_cast<unsigned long>(hits),
                lookups == 0 ? 0.0
                             : static_cast<double>(hits) / static_cast<double>(lookups)
            );
            std::fflush(stderr);
        }
#endif

        auto tokens_start = std::chrono::steady_clock::now();
        if (keep_tokens_) {
            tokens_ = Precision::quantize(tokens, offsets64, dim_, pool);
        }
        double tokens_s = elapsed_s(tokens_start);
        int64_t tokens_hwm_kib = svs::lib::peak_rss_kib();
        progress("tokens", tokens_s, tokens_hwm_kib);

        auto assemble_start = std::chrono::steady_clock::now();
        // The K*K centroid_table (build-only) is dropped here: `quantized` and
        // `build_distance` (its last owners) go out of scope at the end of this call.
        Dist serve_distance{fine_centroids_, router_};
        index_ = std::make_unique<VIndex>(
            std::move(graph),
            std::move(quantized.ids),
            entry_point,
            std::move(serve_distance),
            serving_pool()
        );
        index_->set_search_parameters(make_vamana_search_parameters(default_search_));
        double assemble_s = elapsed_s(assemble_start);
        int64_t assemble_hwm_kib = svs::lib::peak_rss_kib();
        double total_s = elapsed_s(build_start.time);

        std::fprintf(
            stderr,
            "SVS_GEM_BUILD_PHASES n_docs=%zu n_tokens=%zu K=%zu threads=%zu "
            "train_s=%.3f refine_s=%.3f assign_s=%.3f ground_s=%.3f entry_s=%.3f "
            "router_s=%.3f graph_s=%.3f tokens_s=%.3f assemble_s=%.3f total_s=%.3f "
            "qemd_skip_s=%.3f refine_epochs=%zu pair_cache=%d pair_cache_gib=%g "
            "pair_cache_hit_rate=%.4f token_dtype=%s hwm_start_kib=%lld "
            "hwm_train_kib=%lld hwm_refine_kib=%lld hwm_assign_kib=%lld "
            "hwm_ground_kib=%lld hwm_entry_kib=%lld hwm_router_kib=%lld "
            "hwm_graph_kib=%lld hwm_tokens_kib=%lld hwm_assemble_kib=%lld\n",
            n_docs,
            total_tokens,
            num_centroids_,
            pool.size(),
            train_s,
            refine_s,
            assign_s,
            ground_s,
            entry_s,
            router_s,
            graph_s,
            tokens_s,
            assemble_s,
            total_s,
            build_params.qemd_skip_s,
            build_params.codebook_refine_epochs,
            build_params.qemd_pair_cache ? 1 : 0,
            build_params.qemd_pair_cache_gib,
            report.pair_cache_hit_rate(),
            gem_index_detail::token_dtype_name<T>(),
            static_cast<long long>(build_start.hwm_kib),
            static_cast<long long>(quantize_timings.train_hwm_kib),
            static_cast<long long>(quantize_timings.refine_hwm_kib),
            static_cast<long long>(quantize_timings.assign_hwm_kib),
            static_cast<long long>(quantize_timings.ground_hwm_kib),
            static_cast<long long>(entry_hwm_kib),
            static_cast<long long>(router_hwm_kib),
            static_cast<long long>(graph_hwm_kib),
            static_cast<long long>(tokens_hwm_kib),
            static_cast<long long>(assemble_hwm_kib)
        );
        std::fflush(stderr);
    }

    // A host such as Knowhere loads one index per segment and searches from its own pool; a
    // per-index pool of omp_get_max_threads() workers exhausted threads and memory maps.
    static svs::threads::DefaultThreadPool serving_pool() {
        return svs::threads::DefaultThreadPool(1);
    }

    // Tag-dispatched constructor `continue_load()` uses to build an otherwise-empty
    // instance before filling in every member from the stream.
    struct PrivateLoadTag {};

  public:
    // Public so make_unique can call it; PrivateLoadTag stays private, so only this
    // class can name the tag and thus construct an empty instance.
    explicit GemIndexImpl(PrivateLoadTag) {}

  private:
    static svs::index::vamana::VamanaSearchParameters
    make_vamana_search_parameters(const GemSearchParameters& sp) {
        size_t window = std::max(sp.search_window_size, size_t{1});
        return svs::index::vamana::VamanaSearchParameters{}.buffer_config({window, window});
    }

    // Upcasts the bf16 fine centroids this index already holds, rather than keeping a
    // second fp32 copy from build time alive just for save(): rounding an already-bf16
    // value to bf16 again on reload is a no-op, so this round-trips exactly.
    svs::data::SimpleData<float> reconstruct_fp32_centroids() const {
        size_t k = fine_centroids_->K;
        size_t dim = fine_centroids_->dim;
        auto out = svs::data::SimpleData<float>(k, dim);
        float* dst = out.data();
        const svs::BFloat16* src = fine_centroids_->data.get();
        for (size_t i = 0, n = k * dim; i < n; ++i) {
            dst[i] = static_cast<float>(src[i]);
        }
        return out;
    }

    // One query's qCH search plus, with a filter, growing the window until `k` filtered
    // matches are found or the whole index has been scanned; with native_rerank, every
    // surviving candidate in the final window is rescored by exact MaxSim over the kept
    // tokens (`Precision::Distance`, AMX for bf16 and AMX/VNNI for int8) and re-sorted,
    // matching the design note's "exact MaxSim over the search buffer". The sign is
    // flipped (-score) to keep this API's "smaller is closer" contract for every search,
    // routed or reranked.
    void run_one_query(
        const svs::data::ConstVectorSet<float>& query,
        VIndex::scratchspace_type& scratch,
        size_t k,
        IDFilter* filter,
        const GemSearchParameters& sp,
        float* out_distances,
        size_t* out_labels
    ) const {
        const size_t max_window = index_->size();
        size_t window = scratch.buffer.config().get_search_window_size();
        auto current_params = index_->get_search_parameters();
        current_params.buffer_config({window, window});

        for (;;) {
            index_->search(query, scratch);
            if (filter == nullptr) {
                break;
            }
            size_t found = 0;
            for (const auto& neighbor : scratch.buffer) {
                if (filter->is_member(neighbor.id())) {
                    ++found;
                }
            }
            if (found >= k || window >= max_window) {
                break;
            }
            window = std::min(window * 2, max_window);
            current_params.buffer_config({window, window});
            scratch.apply(current_params);
        }

        struct Candidate {
            uint32_t id;
            float distance;
        };
        std::vector<Candidate> picked;
        picked.reserve(scratch.buffer.size());
        for (const auto& neighbor : scratch.buffer) {
            if (filter != nullptr && !filter->is_member(neighbor.id())) {
                continue;
            }
            picked.push_back({neighbor.id(), neighbor.distance()});
        }

        if (sp.native_rerank) {
            typename Precision::Distance maxsim{};
            maxsim.fix_argument(query);
            for (auto& candidate : picked) {
                auto doc = tokens_->get_datum(candidate.id);
                candidate.distance = -maxsim.compute(query, doc);
            }
            std::sort(
                picked.begin(),
                picked.end(),
                [](const Candidate& a, const Candidate& b) {
                    return a.distance < b.distance;
                }
            );
        }

        size_t count = std::min(picked.size(), k);
        for (size_t i = 0; i < count; ++i) {
            out_distances[i] = picked[i].distance;
            out_labels[i] = picked[i].id;
        }
        for (size_t i = count; i < k; ++i) {
            out_distances[i] = Unspecify<float>();
            out_labels[i] = Unspecify<size_t>();
        }
    }

    size_t dim_ = 0;
    size_t num_centroids_ = 0;
    GemSearchParameters default_search_{};
    bool keep_tokens_ = false;
    std::shared_ptr<const svs::distance::FineCentroids> fine_centroids_;
    std::shared_ptr<const svs::distance::GemRouter> router_;
    std::optional<TokenStore> tokens_;
    std::unique_ptr<VIndex> index_;
    GemQemdAccount qemd_account_{};
};

// GemTrainingData's implementation: a PretrainedCodebook plus the token dimension it was
// trained on (PretrainedCodebook itself has no dim field; centroids.dimensions() serves,
// but keeping it explicit avoids depending on centroids never becoming empty).
class GemTrainingDataImpl {
  public:
    template <gem_index_detail::GemTokenElement T>
    GemTrainingDataImpl(
        size_t dim,
        size_t n_docs,
        const T* tokens,
        const size_t* offsets,
        const GemTrainingParameters& params,
        svs::threads::ThreadPoolHandle& pool
    )
        : dim_{dim} {
        if (dim == 0) {
            throw StatusException{ErrorCode::INVALID_ARGUMENT, "dim must be non-zero"};
        }
        if (n_docs == 0) {
            throw StatusException{ErrorCode::INVALID_ARGUMENT, "n_docs must be non-zero"};
        }

        std::vector<uint64_t> offsets64(offsets, offsets + n_docs + 1);
        size_t total_tokens = static_cast<size_t>(offsets64.back());
        auto token_view = svs::data::ConstVectorSetView<T>(
            std::span<const T>(tokens, total_tokens * dim),
            std::span<const uint64_t>(offsets64),
            dim
        );

        svs::quantization::gem::CodebookParameters codebook_params{};
        codebook_params.num_centroids = params.num_centroids;
        codebook_params.num_sample_passages = params.num_sample_passages;
        codebook_params.seed = params.seed;

        codebook_ =
            svs::quantization::gem::pretrain_codebook(token_view, codebook_params, pool);
    }

    explicit GemTrainingDataImpl(svs::quantization::gem::PretrainedCodebook codebook)
        : dim_{codebook.centroids.dimensions()}
        , codebook_{std::move(codebook)} {}

    size_t dimensions() const { return dim_; }
    size_t num_centroids() const { return codebook_.centroids.size(); }
    const svs::quantization::gem::PretrainedCodebook& codebook() const { return codebook_; }

    void save(std::ostream& out) const { codebook_.save(out); }

    static GemTrainingDataImpl load(std::istream& in) {
        return GemTrainingDataImpl{svs::quantization::gem::PretrainedCodebook::load(in)};
    }

  private:
    size_t dim_;
    svs::quantization::gem::PretrainedCodebook codebook_;
};

struct GemTrainingDataManager : public svs::runtime::GemTrainingData {
    GemTrainingDataImpl impl_;

    explicit GemTrainingDataManager(GemTrainingDataImpl impl)
        : impl_{std::move(impl)} {}

    Status save(std::ostream& out) const noexcept override {
        return runtime_error_wrapper([&] { impl_.save(out); });
    }

    size_t num_centroids() const noexcept override { return impl_.num_centroids(); }
    size_t dimensions() const noexcept override { return impl_.dimensions(); }
};

} // namespace runtime
} // namespace svs
