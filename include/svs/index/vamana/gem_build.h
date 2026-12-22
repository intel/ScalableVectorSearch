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

// Mirrors index.h's build constructor, which hard-codes an L2/IP/Cosine check QEmd fails.
#include "svs/concepts/distance.h"
#include "svs/core/distance/gem.h"
#include "svs/core/distance/gem_pair_cache.h"
#include "svs/core/distance/gem_router.h"
#include "svs/core/distance/qemd_account.h"
#include "svs/core/graph.h"
#include "svs/extensions/vamana/gem.h"
#include "svs/index/vamana/build_params.h"
#include "svs/index/vamana/connectivity.h"
#include "svs/index/vamana/extensions.h"
#include "svs/index/vamana/prune.h"
#include "svs/index/vamana/vamana_build.h"
#include "svs/lib/threads.h"

// stl
#include <algorithm>
#include <array>
#include <concepts>
#include <cstdint>
#include <functional>
#include <memory>
#include <utility>
#include <vector>

namespace svs::index::vamana {

namespace gem_build_detail {
// Shared with gem_insert_order so the two never disagree on a valid representative.
template <std::integral Idx>
std::vector<Idx> valid_representatives(const svs::distance::GemRouter& router) {
    std::vector<uint32_t> reps = router.representative;
    std::sort(reps.begin(), reps.end());
    reps.erase(std::unique(reps.begin(), reps.end()), reps.end());

    std::vector<Idx> out;
    out.reserve(reps.size());
    for (uint32_t rep : reps) {
        if (rep != svs::distance::GemRouter::no_representative) {
            out.push_back(static_cast<Idx>(rep));
        }
    }
    return out;
}
} // namespace gem_build_detail

/// Insert order for a GEM build: every valid representative of `router` (deduplicated,
/// ascending), then every other document ascending. Every document in
/// `[0, num_documents)` appears exactly once.
template <std::integral Idx = uint32_t>
std::vector<Idx>
gem_insert_order(const svs::distance::GemRouter& router, size_t num_documents) {
    std::vector<Idx> order;
    order.reserve(num_documents);
    std::vector<bool> inserted(num_documents, false);

    for (Idx rep : gem_build_detail::valid_representatives<Idx>(router)) {
        inserted.at(rep) = true;
        order.push_back(rep);
    }
    for (size_t doc = 0; doc < num_documents; ++doc) {
        if (!inserted[doc]) {
            order.push_back(static_cast<Idx>(doc));
        }
    }
    return order;
}

/// Cumulative pair-cache counts read once `inserted_fraction` of the documents had their
/// first-pass insert; `target_fraction` is the `kPairCacheReadingFractions` entry it
/// serves.
struct GemPairCacheReading {
    double target_fraction = 0.0;
    double inserted_fraction = 0.0;
    uint64_t lookups = 0;
    uint64_t hits = 0;

    double hit_rate() const {
        return lookups == 0 ? 0.0
                            : static_cast<double>(hits) / static_cast<double>(lookups);
    }
};

/// Shares of the first construction pass after which `build_gem_graph` takes a reading.
inline constexpr std::array<double, 6> kPairCacheReadingFractions{
    0.01, 0.02, 0.05, 0.10, 0.25, 0.50};

/// Outcome of `build_gem_graph`. `edges_added` is the safe total; `edges_forced_unsafe`
/// and `stalled` pass through from the connectivity report so a caller can see whether
/// the repair orphaned a node, or gave up early after making no more progress.
struct GemBuildReport {
    size_t documents = 0;
    size_t representatives_inserted_first = 0;
    size_t unreachable_before_repair = 0;
    size_t unreachable_after_repair = 0;
    size_t repair_rounds = 0;
    size_t edges_added = 0;
    size_t edges_forced_unsafe = 0;
    bool stalled = false;
    /// qEMD pair-cache lookups and hits over the whole build; both zero with it off.
    uint64_t pair_cache_lookups = 0;
    uint64_t pair_cache_hits = 0;
    /// Pair-cache sizing, known before construction starts; all zero with the cache off.
    size_t pair_cache_budget_bytes = 0;
    size_t pair_cache_slots = 0;
    double pair_cache_slots_per_doc = 0.0;
    double pair_cache_predicted_hit_rate = 0.0;
    /// One entry per `kPairCacheReadingFractions` share the first pass reached.
    std::vector<GemPairCacheReading> pair_cache_readings;

    double pair_cache_hit_rate() const {
        return pair_cache_lookups == 0 ? 0.0
                                       : static_cast<double>(pair_cache_hits) /
                                             static_cast<double>(pair_cache_lookups);
    }

    /// Every qEMD request of the build, per phase: skipped by the lower bound, answered by
    /// the pair cache, or solved. Counts other qEMD work the process does meanwhile too.
    svs::distance::QemdAccount qemd_account{};
};

/// Whether `build_gem_graph` puts a `PairDistanceCache` in front of qEMD, and how much
/// memory it may use. Enabled solves each pair in address order, so its distances differ
/// from Off's by qEMD's asymmetric rounding at most; it trades up to `budget_bytes` (see
/// `PairDistanceCache::for_documents`) for build time.
struct GemPairCache {
    bool enabled = false;
    size_t budget_bytes = svs::distance::PairDistanceCache::kDefaultBudgetBytes;

    static const GemPairCache Off;
    static const GemPairCache On;
};
inline constexpr GemPairCache GemPairCache::Off{false};
inline constexpr GemPairCache GemPairCache::On{true};

/// Options of `build_gem_graph`. With the cache on, `on_pair_cache_progress` receives the
/// report so far once its sizing is set and again after each new reading, on the calling
/// thread. An exception from it aborts the build.
struct GemBuildOptions {
    GemPairCache pair_cache = GemPairCache::Off;
    std::function<void(const GemBuildReport&)> on_pair_cache_progress;
};

namespace gem_build_detail {
// VamanaBuilder and the skips select behaviour from these traits, so a decorator that
// drops one would silently build with a different strategy or without a skip.
template <typename Wrapped, typename Decorated, typename Value>
constexpr void require_same_distance_traits() {
    static_assert(std::same_as<
                  distance::compare_t<Decorated>,
                  distance::compare_t<Wrapped>>);
    static_assert(
        distance::implicitly_broadcastable<Decorated>() ==
        distance::implicitly_broadcastable<Wrapped>()
    );
    static_assert(distance::ShouldFix<Decorated, Value> == distance::ShouldFix<Wrapped, Value>);
    static_assert(distance::HasTwoArgLowerBound<Decorated, Value, Value> == distance::HasTwoArgLowerBound<Wrapped, Value, Value>);
    static_assert(std::same_as<prune_strategy_t<Decorated>, prune_strategy_t<Wrapped>>);
}

template <
    data::ImmutableMemoryDataset IdSets,
    typename Dist,
    threads::ThreadPool Pool,
    typename Allocator>
std::pair<graphs::SimpleGraph<uint32_t, Allocator>, GemBuildReport> build_gem_graph_with(
    const IdSets& data,
    const Dist& distance,
    const VamanaBuildParameters& params,
    Pool& threadpool,
    uint32_t entry_point,
    const Allocator& graph_allocator,
    svs::logging::logger_ptr logger,
    const std::function<void(size_t)>& after_first_pass_batch = {}
) {
    using Idx = uint32_t;
    size_t num_documents = data.size();

    GemBuildReport report{};
    report.documents = num_documents;
    auto account_before = svs::distance::qemd_account_total();

    auto graph =
        default_graph<Idx>(num_documents, params.graph_max_degree, graph_allocator);

    auto router = distance.router();
    std::vector<Idx> roots{entry_point};
    if (router) {
        auto reps = gem_build_detail::valid_representatives<Idx>(*router);
        report.representatives_inserted_first = reps.size();
        roots.insert(roots.end(), reps.begin(), reps.end());
        std::sort(roots.begin(), roots.end());
        roots.erase(std::unique(roots.begin(), roots.end()), roots.end());
    }

    auto builder = VamanaBuilder(
        graph,
        data,
        distance,
        params,
        threadpool,
        extensions::estimate_prefetch_parameters(data),
        logger
    );

    if (router) {
        auto order = gem_insert_order<Idx>(*router, num_documents);
        builder.construct(
            1.0F, entry_point, order, logging::Level::Trace, logger, after_first_pass_batch
        );
        builder.construct(params.alpha, entry_point, order, logging::Level::Trace, logger);
    } else {
        builder.construct(
            1.0F, entry_point, logging::Level::Trace, logger, after_first_pass_batch
        );
        builder.construct(params.alpha, entry_point, logging::Level::Trace, logger);
    }

    auto connectivity = repair_connectivity(
        graph, data, distance, params, lib::as_const_span(roots), threadpool
    );
    report.unreachable_before_repair = connectivity.unreachable_before;
    report.unreachable_after_repair = connectivity.unreachable_after;
    report.repair_rounds = connectivity.rounds;
    report.edges_added = connectivity.edges_appended +
                         connectivity.edges_accepted_through_prune +
                         connectivity.edges_forced;
    report.edges_forced_unsafe = connectivity.edges_forced_unsafe;
    report.stalled = connectivity.stalled;
    report.qemd_account = svs::distance::qemd_account_total() - account_before;

    return {std::move(graph), report};
}
} // namespace gem_build_detail

namespace gem_build_detail {
inline void set_pair_cache_sizing(
    GemBuildReport& report, size_t num_documents, size_t budget_bytes, size_t slots
) {
    using svs::distance::PairDistanceCache;
    report.pair_cache_budget_bytes = budget_bytes;
    report.pair_cache_slots = slots;
    report.pair_cache_slots_per_doc =
        PairDistanceCache::slots_per_document(num_documents, budget_bytes);
    report.pair_cache_predicted_hit_rate = PairDistanceCache::predicted_hit_rate(
        report.pair_cache_slots_per_doc, num_documents
    );
}

// Appends a reading for every fraction `inserted` reached since the last call, and
// notifies after each; a batch can cross several, which then share the same counts.
inline void take_pair_cache_readings(
    GemBuildReport& report,
    const svs::distance::PairDistanceCache& cache,
    size_t inserted,
    const std::function<void(const GemBuildReport&)>& notify
) {
    double inserted_fraction =
        static_cast<double>(inserted) / static_cast<double>(report.documents);
    while (report.pair_cache_readings.size() < kPairCacheReadingFractions.size()) {
        double target = kPairCacheReadingFractions[report.pair_cache_readings.size()];
        if (inserted_fraction < target) {
            return;
        }
        auto usage = cache.usage();
        report.pair_cache_readings.push_back(
            {target, inserted_fraction, usage.lookups, usage.hits}
        );
        if (notify) {
            notify(report);
        }
    }
}
} // namespace gem_build_detail

/// Builds a Vamana graph over `data` (centroid-id sets) with `distance` (QEmd). With a
/// router, `gem_insert_order` picks the insert order; otherwise the ascending full range.
/// Repair roots are `entry_point` plus every valid representative. `options.pair_cache`
/// caches qEMD solves for this call only, which is safe because `data` cannot change
/// during it.
template <
    data::ImmutableMemoryDataset IdSets,
    threads::ThreadPool Pool,
    typename Allocator = HugepageAllocator<uint32_t>>
std::pair<graphs::SimpleGraph<uint32_t, Allocator>, GemBuildReport> build_gem_graph(
    const IdSets& data,
    const svs::distance::QEmd& distance,
    const VamanaBuildParameters& params,
    Pool& threadpool,
    uint32_t entry_point,
    const GemBuildOptions& options,
    const Allocator& graph_allocator = {},
    svs::logging::logger_ptr logger = svs::logging::get()
) {
    const GemPairCache& pair_cache = options.pair_cache;
    if (pair_cache.enabled) {
        gem_build_detail::require_same_distance_traits<
            svs::distance::QEmd,
            svs::distance::PairCachedQEmd,
            typename IdSets::const_value_type>();
        size_t num_documents = data.size();
        auto cache = svs::distance::PairDistanceCache::for_documents(
            num_documents, pair_cache.budget_bytes
        );
        GemBuildReport progress{};
        progress.documents = num_documents;
        gem_build_detail::set_pair_cache_sizing(
            progress, num_documents, pair_cache.budget_bytes, cache->size()
        );
        const auto& notify = options.on_pair_cache_progress;
        if (notify) {
            notify(progress);
        }
        auto after_batch = [&](size_t inserted) {
            gem_build_detail::take_pair_cache_readings(progress, *cache, inserted, notify);
        };
        // The decorator is a temporary so that it and every copy have reported their
        // counts by the time `usage()` is read; a named one would undercount.
        auto result = gem_build_detail::build_gem_graph_with(
            data,
            svs::distance::PairCachedQEmd{distance, cache},
            params,
            threadpool,
            entry_point,
            graph_allocator,
            std::move(logger),
            after_batch
        );
        auto& report = result.second;
        auto usage = cache->usage();
        report.pair_cache_lookups = usage.lookups;
        report.pair_cache_hits = usage.hits;
        gem_build_detail::set_pair_cache_sizing(
            report, num_documents, pair_cache.budget_bytes, cache->size()
        );
        report.pair_cache_readings = std::move(progress.pair_cache_readings);
        return result;
    }
    return gem_build_detail::build_gem_graph_with(
        data, distance, params, threadpool, entry_point, graph_allocator, std::move(logger)
    );
}

/// `build_gem_graph` with the cache setting only and no progress callback.
template <
    data::ImmutableMemoryDataset IdSets,
    threads::ThreadPool Pool,
    typename Allocator = HugepageAllocator<uint32_t>>
std::pair<graphs::SimpleGraph<uint32_t, Allocator>, GemBuildReport> build_gem_graph(
    const IdSets& data,
    const svs::distance::QEmd& distance,
    const VamanaBuildParameters& params,
    Pool& threadpool,
    uint32_t entry_point,
    GemPairCache pair_cache = GemPairCache::Off,
    const Allocator& graph_allocator = {},
    svs::logging::logger_ptr logger = svs::logging::get()
) {
    return build_gem_graph(
        data,
        distance,
        params,
        threadpool,
        entry_point,
        GemBuildOptions{pair_cache, {}},
        graph_allocator,
        std::move(logger)
    );
}

} // namespace svs::index::vamana
