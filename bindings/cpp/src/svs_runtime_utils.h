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

#include "grouped_topk.h"
#include "svs/runtime/api_defs.h"

#include <svs/core/data.h>
#include <svs/core/distance.h>
#include <svs/core/filter.h>
#include <svs/core/query_result.h>
#include <svs/extensions/vamana/scalar.h>
#include <svs/lib/exception.h>
#include <svs/lib/float16.h>
#include <svs/lib/misc.h>
#include <svs/lib/threads.h>
#include <svs/orchestrators/dynamic_vamana.h>
#include <svs/quantization/scalar/scalar.h>

#ifdef SVS_RUNTIME_HAVE_LVQ_LEANVEC
#include <svs/cpuid.h>
#ifdef SVS_LVQ_HEADER
#include SVS_LVQ_HEADER
#else
#ifdef SVS_RUNTIME_ENABLE_IVF
#include <svs/extensions/ivf/lvq.h>
#endif
#include <svs/extensions/vamana/lvq.h>
#endif
#ifdef SVS_LEANVEC_HEADER
#include SVS_LEANVEC_HEADER
#else
#ifdef SVS_RUNTIME_ENABLE_IVF
#include <svs/extensions/ivf/leanvec.h>
#endif
#include <svs/extensions/vamana/leanvec.h>
#endif
#else
namespace svs::detail {
inline bool lvq_leanvec_enabled() { return false; }
} // namespace svs::detail
#endif

#include <algorithm>
#include <concepts>
#include <cstdint>
#include <exception>
#include <functional>
#include <istream>
#include <memory>
#include <mutex>
#include <ostream>
#include <random>
#include <span>
#include <type_traits>
#include <variant>
#include <vector>

#include <omp.h>

namespace svs::runtime {

inline svs::DistanceType to_svs_distance(MetricType metric) {
    switch (metric) {
        case MetricType::L2:
            return svs::DistanceType::L2;
        case MetricType::INNER_PRODUCT:
            return svs::DistanceType::MIP;
    }
    throw ANNEXCEPTION("unreachable reached"); // Make GCC happy
}

class StatusException : public svs::lib::ANNException {
  public:
    StatusException(const svs::runtime::ErrorCode& code, const std::string& message)
        : svs::lib::ANNException(message)
        , errcode_{code} {}

    svs::runtime::ErrorCode code() const { return errcode_; }

  private:
    svs::runtime::ErrorCode errcode_;
};

template <typename Callable>
inline auto runtime_error_wrapper(Callable&& func) noexcept -> Status {
    try {
        func();
        return Status_Ok;
    } catch (const svs::runtime::StatusException& ex) {
        return Status(ex.code(), ex.what());
    } catch (const std::invalid_argument& ex) {
        return Status(ErrorCode::INVALID_ARGUMENT, ex.what());
    } catch (const std::runtime_error& ex) {
        return Status(ErrorCode::RUNTIME_ERROR, ex.what());
    } catch (const std::exception& ex) {
        return Status(ErrorCode::UNKNOWN_ERROR, ex.what());
    } catch (...) {
        return Status(ErrorCode::UNKNOWN_ERROR, "An unknown error has occurred.");
    }
}

namespace storage {

// Consolidated storage kind checks using constexpr functions
inline constexpr bool is_lvq_storage(StorageKind kind) {
    return kind == StorageKind::LVQ4x0 || kind == StorageKind::LVQ8x0 ||
           kind == StorageKind::LVQ4x4 || kind == StorageKind::LVQ4x8;
}

inline constexpr bool is_leanvec_storage(StorageKind kind) {
    return kind == StorageKind::LeanVec4x4 || kind == StorageKind::LeanVec4x8 ||
           kind == StorageKind::LeanVec8x8 || kind == StorageKind::LeanVecLVQ4PrimaryOnly ||
           kind == StorageKind::LeanVecLVQ8PrimaryOnly;
}

inline constexpr bool is_leanvec_primary_only_storage(StorageKind kind) {
    return kind == StorageKind::LeanVecLVQ4PrimaryOnly ||
           kind == StorageKind::LeanVecLVQ8PrimaryOnly;
}

inline constexpr bool is_pq_storage(StorageKind kind) { return kind == StorageKind::PQ; }

// Covers the generic, parameter-free storage factories only. PQ is false here because
// `dispatch_storage_kind` has no PQ case; `VamanaIndexPQ` handles it.
inline bool is_supported_storage_kind(StorageKind kind) {
    if (is_pq_storage(kind)) {
        return false;
    }
    if (is_lvq_storage(kind) || is_leanvec_storage(kind)) {
        return svs::detail::lvq_leanvec_enabled();
    }
    return true;
}

template <typename A> struct AllocatorTypeExtractor {
    using type = A;
};

template <typename A>
concept AllocatorAwareType = requires { typename A::allocator_type; };

template <AllocatorAwareType A> struct AllocatorTypeExtractor<A> {
    using type = typename A::allocator_type;
};

template <typename A> using extract_allocator_t = typename AllocatorTypeExtractor<A>::type;

template <typename T, typename Alloc> struct ExtractedAllocatorRebinder {
    using type = lib::rebind_allocator_t<T, extract_allocator_t<Alloc>>;
};

template <typename T, typename Alloc>
struct ExtractedAllocatorRebinder<T, svs::data::Blocked<Alloc>> {
    using type = svs::data::Blocked<lib::rebind_allocator_t<T, extract_allocator_t<Alloc>>>;
};

template <typename T, typename Alloc>
using rebind_extracted_allocator_t = typename ExtractedAllocatorRebinder<T, Alloc>::type;

template <typename Alloc>
Alloc make_allocator()
    requires(!svs::data::is_blocked_v<Alloc>)
{
    return Alloc{};
}

template <typename Alloc>
Alloc make_allocator(svs::lib::PowerOfTwo blocksize_bytes)
    requires(svs::data::is_blocked_v<Alloc>)
{
    if (blocksize_bytes.raw() == 0) {
        throw StatusException(
            ErrorCode::INVALID_ARGUMENT,
            "Blocked storage types require a non-zero blocksize"
        );
    }
    auto parameters = svs::data::BlockingParameters{.blocksize_bytes = blocksize_bytes};
    return Alloc(parameters);
}

// Storage types
template <typename T, typename Alloc>
using SimpleDatasetType = svs::data::SimpleData<T, svs::Dynamic, Alloc>;

template <typename T, typename Alloc>
using SQDatasetType = svs::quantization::scalar::SQDataset<T, svs::Dynamic, Alloc>;

// Storage type mapping

// Unsupported storage type defined as unique type to cause runtime error if used
template <typename Alloc> struct UnsupportedStorageType {
    using allocator_type = Alloc; // Dummy allocator type to satisfy template requirements
};

template <StorageKind Kind, typename Alloc> struct StorageType {
    using allocator_type = Alloc;
    using type = UnsupportedStorageType<Alloc>;
};
template <StorageKind Kind, typename Alloc>
using StorageType_t = typename StorageType<Kind, Alloc>::type;

template <typename Alloc> struct StorageType<StorageKind::FP32, Alloc> {
    using allocator_type = rebind_extracted_allocator_t<float, Alloc>;
    using type = SimpleDatasetType<float, allocator_type>;
};
template <typename Alloc> struct StorageType<StorageKind::FP16, Alloc> {
    using allocator_type = rebind_extracted_allocator_t<svs::Float16, Alloc>;
    using type = SimpleDatasetType<svs::Float16, allocator_type>;
};
template <typename Alloc> struct StorageType<StorageKind::SQI8, Alloc> {
    using allocator_type = rebind_extracted_allocator_t<std::int8_t, Alloc>;
    using type = SQDatasetType<std::int8_t, allocator_type>;
};

template <StorageKind Kind>
inline constexpr bool is_supported_storage_kind_v = !std::is_same_v<
    typename StorageType<Kind, svs::lib::Allocator<float>>::type,
    UnsupportedStorageType<svs::lib::Allocator<float>>>;

// Storage factory
template <typename T> struct StorageFactory;

// Unsupported storage type factory returning runtime error when attempted to be used.
// Return type defined to simple to allow substitution in templates.
template <typename Alloc> struct StorageFactory<UnsupportedStorageType<Alloc>> {
    using StorageType =
        SimpleDatasetType<float, rebind_extracted_allocator_t<float, Alloc>>;

    template <svs::threads::ThreadPool Pool>
    static StorageType init(
        const svs::data::ConstSimpleDataView<float>& SVS_UNUSED(data),
        Pool& SVS_UNUSED(pool),
        const typename StorageType::allocator_type& SVS_UNUSED(alloc) = {}
    ) {
        throw StatusException(
            ErrorCode::NOT_IMPLEMENTED, "Requested storage kind is not supported"
        );
    }
};

template <typename T, size_t Extent, typename Alloc>
struct StorageFactory<svs::data::SimpleData<T, Extent, Alloc>> {
    using StorageType = svs::data::SimpleData<T, Extent, Alloc>;

    template <svs::threads::ThreadPool Pool>
    static StorageType init(
        const svs::data::ConstSimpleDataView<float>& data,
        Pool& pool,
        const Alloc& alloc = {}
    ) {
        StorageType result(data.size(), data.dimensions(), alloc);
        svs::threads::parallel_for(
            pool,
            svs::threads::StaticPartition(result.size()),
            [&](auto is, auto SVS_UNUSED(tid)) {
                for (auto i : is) {
                    result.set_datum(i, data.get_datum(i));
                }
            }
        );
        return result;
    }
};

// SQ Storage support
template <typename T, size_t Extent, typename Alloc>
struct StorageFactory<svs::quantization::scalar::SQDataset<T, Extent, Alloc>> {
    using StorageType = svs::quantization::scalar::SQDataset<T, Extent, Alloc>;

    template <svs::threads::ThreadPool Pool>
    static StorageType init(
        const svs::data::ConstSimpleDataView<float>& data,
        Pool& pool,
        const Alloc& alloc = {}
    ) {
        return StorageType::compress(data, pool, alloc);
    }
};

// LVQ Storage support
#ifdef SVS_RUNTIME_HAVE_LVQ_LEANVEC
using Sequential = svs::quantization::lvq::Sequential;
using Turbo16x8 = svs::quantization::lvq::Turbo<16, 8>;
template <size_t Primary, size_t Residual>
using AutoStrategy = std::conditional_t<(Primary == 4), Turbo16x8, Sequential>;

template <
    size_t Primary,
    size_t Residual,
    typename Alloc,
    size_t Extent = svs::Dynamic,
    svs::quantization::lvq::LVQPackingStrategy Strategy = AutoStrategy<Primary, Residual>>
using LVQDatasetType =
    svs::quantization::lvq::LVQDataset<Primary, Residual, Extent, Strategy, Alloc>;

template <typename Alloc> struct StorageType<StorageKind::LVQ4x0, Alloc> {
    using allocator_type = rebind_extracted_allocator_t<std::byte, Alloc>;
    using type = LVQDatasetType<4, 0, allocator_type>;
};
template <typename Alloc> struct StorageType<StorageKind::LVQ8x0, Alloc> {
    using allocator_type = rebind_extracted_allocator_t<std::byte, Alloc>;
    using type = LVQDatasetType<8, 0, allocator_type>;
};
template <typename Alloc> struct StorageType<StorageKind::LVQ4x4, Alloc> {
    using allocator_type = rebind_extracted_allocator_t<std::byte, Alloc>;
    using type = LVQDatasetType<4, 4, allocator_type>;
};
template <typename Alloc> struct StorageType<StorageKind::LVQ4x8, Alloc> {
    using allocator_type = rebind_extracted_allocator_t<std::byte, Alloc>;
    using type = LVQDatasetType<4, 8, allocator_type>;
};

template <svs::quantization::lvq::IsLVQDataset LVQStorageType>
struct StorageFactory<LVQStorageType> {
    using StorageType = LVQStorageType;
    using Alloc = typename StorageType::allocator_type;

    template <svs::threads::ThreadPool Pool>
    static StorageType init(
        const svs::data::ConstSimpleDataView<float>& data,
        Pool& pool,
        const Alloc& alloc = {}
    ) {
        return StorageType::compress(data, pool, 0, alloc);
    }
};

// LeanVec Storage support
template <
    size_t I1,
    size_t I2,
    typename Alloc,
    size_t LeanVecDims = svs::Dynamic,
    size_t Extent = svs::Dynamic>
using LeanDatasetType = svs::leanvec::LeanDataset<
    svs::leanvec::UsingLVQ<I1>,
    svs::leanvec::UsingLVQ<I2>,
    LeanVecDims,
    Extent,
    Alloc>;

template <typename Alloc> struct StorageType<StorageKind::LeanVec4x4, Alloc> {
    using allocator_type = rebind_extracted_allocator_t<std::byte, Alloc>;
    using type = LeanDatasetType<4, 4, allocator_type>;
};
template <typename Alloc> struct StorageType<StorageKind::LeanVec4x8, Alloc> {
    using allocator_type = rebind_extracted_allocator_t<std::byte, Alloc>;
    using type = LeanDatasetType<4, 8, allocator_type>;
};
template <typename Alloc> struct StorageType<StorageKind::LeanVec8x8, Alloc> {
    using allocator_type = rebind_extracted_allocator_t<std::byte, Alloc>;
    using type = LeanDatasetType<8, 8, allocator_type>;
};

// Primary-only LeanVec: secondary tier type is `void`.
template <
    size_t I1,
    typename Alloc,
    size_t LeanVecDims = svs::Dynamic,
    size_t Extent = svs::Dynamic>
using LeanDatasetPrimaryOnlyType =
    svs::leanvec::LeanDataset<svs::leanvec::UsingLVQ<I1>, void, LeanVecDims, Extent, Alloc>;

template <typename Alloc> struct StorageType<StorageKind::LeanVecLVQ4PrimaryOnly, Alloc> {
    using allocator_type = rebind_extracted_allocator_t<std::byte, Alloc>;
    using type = LeanDatasetPrimaryOnlyType<4, allocator_type>;
};
template <typename Alloc> struct StorageType<StorageKind::LeanVecLVQ8PrimaryOnly, Alloc> {
    using allocator_type = rebind_extracted_allocator_t<std::byte, Alloc>;
    using type = LeanDatasetPrimaryOnlyType<8, allocator_type>;
};

template <svs::leanvec::IsLeanDataset LeanVecStorageType>
struct StorageFactory<LeanVecStorageType> {
    using StorageType = LeanVecStorageType;
    using Alloc = typename StorageType::allocator_type;

    template <svs::threads::ThreadPool Pool>
    static StorageType init(
        const svs::data::ConstSimpleDataView<float>& data,
        Pool& pool,
        const Alloc& alloc = {},
        size_t leanvec_d = 0,
        std::optional<svs::leanvec::LeanVecMatrices<svs::Dynamic>> matrices = std::nullopt
    ) {
        if (leanvec_d == 0) {
            leanvec_d = (data.dimensions() + 1) / 2;
        }
        return LeanVecStorageType::reduce(
            data, std::move(matrices), pool, 0, svs::lib::MaybeStatic{leanvec_d}, alloc
        );
    }
};
#endif // SVS_RUNTIME_HAVE_LVQ_LEANVEC

template <StorageKind Kind, typename Alloc, typename... Args>
auto make_storage(StorageType<Kind, Alloc> SVS_UNUSED(tag), Args&&... args) {
    return StorageFactory<StorageType_t<Kind, Alloc>>::init(std::forward<Args>(args)...);
}

template <typename Alloc, typename F, typename... Args>
auto dispatch_storage_kind(StorageKind kind, F&& f, Args&&... args) {
    if (!is_supported_storage_kind(kind)) {
        throw StatusException(
            ErrorCode::NOT_IMPLEMENTED, "Requested storage kind is not supported by CPU"
        );
    }
#define SVS_DISPATCH_STORAGE_KIND(Kind) \
    case StorageKind::Kind:             \
        return f(StorageType<StorageKind::Kind, Alloc>{}, std::forward<Args>(args)...)

    switch (kind) {
        SVS_DISPATCH_STORAGE_KIND(FP32);
        SVS_DISPATCH_STORAGE_KIND(FP16);
        SVS_DISPATCH_STORAGE_KIND(SQI8);
        SVS_DISPATCH_STORAGE_KIND(LVQ4x0);
        SVS_DISPATCH_STORAGE_KIND(LVQ8x0);
        SVS_DISPATCH_STORAGE_KIND(LVQ4x4);
        SVS_DISPATCH_STORAGE_KIND(LVQ4x8);
        SVS_DISPATCH_STORAGE_KIND(LeanVec4x4);
        SVS_DISPATCH_STORAGE_KIND(LeanVec4x8);
        SVS_DISPATCH_STORAGE_KIND(LeanVec8x8);
        SVS_DISPATCH_STORAGE_KIND(LeanVecLVQ4PrimaryOnly);
        SVS_DISPATCH_STORAGE_KIND(LeanVecLVQ8PrimaryOnly);
        default:
            throw StatusException(
                ErrorCode::INVALID_ARGUMENT, "Unknown or unsupported SVS storage kind"
            );
    }

#undef SVS_DISPATCH_STORAGE_KIND
}
} // namespace storage

// Default number of IDs to sample when estimating filter hit rate.
constexpr size_t kFilterSampleSize = 200;

// Sample random IDs from [0, total_ids) and count filter hits.
// is_valid(id) is checked first; invalid IDs are skipped (for dynamic indices
// where IDs may be deleted). Keeps sampling until sample_size valid IDs checked
// or max_tries exhausted. Returns (checked, hits) — fed directly to
// predict_further_processing() and should_stop_filtered_search().
template <typename IsValid>
inline std::pair<size_t, size_t> sample_filter_hits(
    const IDFilter& filter,
    size_t total_ids,
    IsValid is_valid,
    size_t sample_size = kFilterSampleSize
) {
    if (total_ids == 0) {
        return {0, 0};
    }
    size_t target = std::min(sample_size, total_ids);
    size_t max_tries = target * 4;
    std::mt19937 rng(42);
    std::uniform_int_distribution<size_t> dist(0, total_ids - 1);
    size_t hits = 0;
    size_t checked = 0;
    for (size_t tries = 0; checked < target && tries < max_tries; ++tries) {
        size_t id = dist(rng);
        if (!is_valid(id)) {
            continue;
        }
        if (filter.is_member(id)) {
            hits++;
        }
        checked++;
    }
    return {checked, hits};
}

// Compute sample size for filter hit rate estimation based on filter_stop.
// Need at least 1/filter_stop samples to reliably distinguish hit rates around
// the threshold (below that, noise dominates — e.g., 0.1% vs 0.2% both look
// like 0 hits at sample_size=200).
inline size_t sample_size_for_filter_stop(float filter_stop) {
    if (filter_stop <= 0) {
        return kFilterSampleSize;
    }
    return std::max(kFilterSampleSize, static_cast<size_t>(1.0f / filter_stop));
}

// Fill all result slots with unspecified values.
// Required when early-exiting before search: the caller-allocated result buffer
// may contain uninitialized data, so we must write valid "no result" markers.
inline void
pad_empty_results(svs::QueryResultView<size_t>& result, size_t num_queries, size_t k) {
    for (size_t i = 0; i < num_queries; ++i) {
        for (size_t j = 0; j < k; ++j) {
            result.set(Neighbor{Unspecify<size_t>(), Unspecify<float>()}, i, j);
        }
    }
}

// Adapts a caller-owned `ThreadPoolInterface` to `svs::threads::ThreadPool`, so a GEM
// build can run on it via `ThreadPoolHandle` instead of a pool the runtime spawns itself.
class InjectedThreadPool {
  public:
    explicit InjectedThreadPool(ThreadPoolInterface& pool)
        : pool_{&pool} {
        if (pool.size() == 0) {
            throw StatusException(
                ErrorCode::INVALID_ARGUMENT, "Injected thread pool must have size() > 0"
            );
        }
    }

    size_t size() const { return pool_->size(); }

    void parallel_for(std::function<void(size_t)> f, size_t n) {
        pool_->parallel_for(n, f);
    }

  private:
    ThreadPoolInterface* pool_;
};

// A vector-set CSR offsets array, written as a length prefix plus the raw uint64_t run,
// shared by every binding that persists that layout to a stream (GemIndex, GemFlatIndex)
// so the two cannot drift into incompatible on-disk layouts.
inline void save_offsets(std::span<const uint64_t> offsets, std::ostream& out) {
    uint64_t count = offsets.size();
    out.write(reinterpret_cast<const char*>(&count), sizeof(count));
    out.write(
        reinterpret_cast<const char*>(offsets.data()),
        static_cast<std::streamsize>(offsets.size() * sizeof(uint64_t))
    );
}

inline std::vector<uint64_t> load_offsets(std::istream& in) {
    uint64_t count = 0;
    in.read(reinterpret_cast<char*>(&count), sizeof(count));
    std::vector<uint64_t> offsets(count);
    in.read(
        reinterpret_cast<char*>(offsets.data()),
        static_cast<std::streamsize>(count * sizeof(uint64_t))
    );
    if (!in) {
        throw StatusException{ErrorCode::RUNTIME_ERROR, "load_offsets: truncated offsets"};
    }
    return offsets;
}

// filtered_search() marks missing neighbors with id SIZE_MAX but a metric-dependent
// "worst" distance (e.g. -FLT_MAX for IP/cosine). Rewrite to the runtime contract
// {SIZE_MAX, +inf} for every metric.
inline void normalize_filtered_padding(
    svs::QueryResultView<size_t>& result, size_t num_queries, size_t k
) {
    for (size_t i = 0; i < num_queries; ++i) {
        for (size_t j = 0; j < k; ++j) {
            if (result.index(i, j) == size_t(-1)) {
                result.set(Neighbor{Unspecify<size_t>(), Unspecify<float>()}, i, j);
            }
        }
    }
}

// Top-k search with the filter applied inside the graph search (no batch iterator).
// When `filter_stop > 0` the search gives up and every row is returned empty if the hit
// rate falls below `filter_stop`: either that of a sample of ids taken before the search
// (when `filter_estimate_batch`), or that of the ids the search checks, over all queries
// of the call and judged once enough ids were checked.
template <typename Index, typename SearchParams, typename IsValid>
void filtered_topk_search(
    Index& index,
    svs::QueryResultView<size_t> result,
    svs::data::ConstSimpleDataView<float> queries,
    SearchParams sp,
    const IDFilter& filter,
    float filter_stop,
    bool filter_estimate_batch,
    IsValid is_valid
) {
    const size_t k = result.n_neighbors();
    // Keep the iterator path's effective window: at least k results are looked for even
    // when the requested window is smaller than k.
    if (sp.buffer_config_.get_search_window_size() < k) {
        sp.buffer_config({k, std::max(k, sp.buffer_config_.get_total_capacity())});
    }
    if (filter_stop <= 0.0f) {
        index.filtered_search(
            result, queries, sp, svs::lib::ReturnsFalseType{}, std::cref(filter)
        );
        normalize_filtered_padding(result, queries.size(), k);
        return;
    }
    if (filter_estimate_batch) {
        const auto [sampled, sample_hits] = sample_filter_hits(
            filter, index.size(), is_valid, sample_size_for_filter_stop(filter_stop)
        );
        if (should_stop_filtered_search(sampled, sample_hits, filter_stop)) {
            pad_empty_results(result, queries.size(), k);
            return;
        }
    }
    // Queries running side by side start around the same entry points: judge the rate
    // only after each of them could bring a sample of its own.
    const auto num_concurrent_queries =
        std::max<size_t>(std::min(queries.size(), index.get_num_threads()), 1);
    const auto hit_rate = svs::HitRateFilter{
        filter,
        filter_stop,
        num_concurrent_queries * std::max(k, sample_size_for_filter_stop(filter_stop))};
    if (!index.filtered_search(result, queries, sp, hit_rate.cancel(), hit_rate.filter())) {
        pad_empty_results(result, queries.size(), k);
        return;
    }
    normalize_filtered_padding(result, queries.size(), k);
}

inline svs::threads::ThreadPoolHandle default_threadpool() {
    return svs::threads::ThreadPoolHandle(svs::threads::OMPThreadPool(omp_get_max_threads())
    );
}

// Rethrows the first exception from `f` after the region; the OpenMP pool has no handler.
template <typename Pool, typename Partition, typename F>
void parallel_for_rethrow(Pool& pool, Partition&& partition, F&& f) {
    std::exception_ptr first;
    std::mutex mutex;
    svs::threads::parallel_for(
        pool,
        std::forward<Partition>(partition),
        [&](const auto& range, uint64_t tid) {
            try {
                f(range, tid);
            } catch (...) {
                std::lock_guard lock{mutex};
                if (!first) {
                    first = std::current_exception();
                }
            }
        }
    );
    if (first) {
        std::rethrow_exception(first);
    }
}

inline std::function<bool(float, float)> distance_closer(MetricType metric) {
    svs::DistanceDispatcher dispatcher(to_svs_distance(metric));
    return dispatcher([](auto&& dist) {
        return std::function<bool(float, float)>{svs::distance::comparator(dist)};
    });
}

// Grouped top-k for every query; rows are padded to `k`.
template <typename Index, typename Compare>
void grouped_search(
    Index& index,
    svs::QueryResultView<size_t>& result,
    const svs::data::ConstSimpleDataView<float>& queries,
    size_t k,
    IDFilter* filter,
    float filter_stop,
    const IDGrouper& grouper,
    const Compare& closer,
    size_t initial_batch_size,
    size_t max_batch_size
) {
    auto closure = [&](const auto& range, uint64_t SVS_UNUSED(tid)) {
        for (auto i : range) {
            auto iterator = index.batch_iterator(queries.get_datum(i));
            auto best = grouped_topk(
                iterator,
                k,
                filter,
                filter_stop,
                grouper,
                closer,
                initial_batch_size,
                max_batch_size
            );
            size_t found = 0;
            for (; found < best.size(); ++found) {
                result.set(best[found], i, found);
            }
            for (size_t j = found; j < k; ++j) {
                result.set(Neighbor{Unspecify<size_t>(), Unspecify<float>()}, i, j);
            }
        }
    };
    auto threadpool = default_threadpool();
    parallel_for_rethrow(
        threadpool, svs::threads::StaticPartition{queries.size()}, closure
    );
}
} // namespace svs::runtime
