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

// Exception safety of ``svs::index::vamana::concurrent::MutableVamanaIndex``.
//
// This file replaces the global ``operator new`` so that a test can fail a chosen heap
// allocation. That is why it is built as its own executable.

// header under test
#include "svs/concurrent/dynamic_index.h"

#include "svs/core/data.h"
#include "svs/core/distance.h"
#include "svs/lib/memory.h"

// catch2
#include "catch2/catch_test_macros.hpp"
#include "catch2/matchers/catch_matchers_string.hpp"

// tests
#include "tests/utils/concurrent_index.h"

// stl
#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <functional>
#include <future>
#include <limits>
#include <memory>
#include <new>
#include <numeric>
#include <random>
#include <span>
#include <sstream>
#include <thread>
#include <utility>
#include <vector>

/////
///// Heap failure injection
/////

namespace {

// Trivial thread-locals need no dynamic initialization, so `operator new` can use them.
thread_local size_t allocations_until_failure = 0;
thread_local bool allocation_failed = false;

// Small blocks are filled with 0xFF, so a row that is read before it is written holds
// out-of-range IDs, not zeros. Large blocks are left alone to stay cheap.
constexpr size_t kPatternBytes = size_t{1} << 16;

void* counted_allocate(size_t size, size_t alignment) {
    if (allocations_until_failure != 0 && --allocations_until_failure == 0) {
        allocation_failed = true;
        throw std::bad_alloc();
    }
    const size_t bytes = std::max<size_t>(size, 1);
    void* ptr = nullptr;
    if (alignment <= alignof(std::max_align_t)) {
        ptr = std::malloc(bytes);
    } else if (posix_memalign(&ptr, alignment, bytes) != 0) {
        ptr = nullptr;
    }
    if (ptr == nullptr) {
        throw std::bad_alloc();
    }
    if (bytes <= kPatternBytes) {
        std::memset(ptr, 0xFF, bytes);
    }
    return ptr;
}

// While it lives, the n-th heap allocation on this thread throws `std::bad_alloc`.
class FailNthAllocation {
  public:
    explicit FailNthAllocation(size_t n) {
        allocation_failed = false;
        allocations_until_failure = n;
    }
    FailNthAllocation(const FailNthAllocation&) = delete;
    FailNthAllocation& operator=(const FailNthAllocation&) = delete;
    ~FailNthAllocation() { allocations_until_failure = 0; }

    bool failed() const { return allocation_failed; }
};

} // namespace

void* operator new(std::size_t size) {
    return counted_allocate(size, alignof(std::max_align_t));
}
void* operator new[](std::size_t size) {
    return counted_allocate(size, alignof(std::max_align_t));
}
void* operator new(std::size_t size, std::align_val_t alignment) {
    return counted_allocate(size, static_cast<size_t>(alignment));
}
void* operator new[](std::size_t size, std::align_val_t alignment) {
    return counted_allocate(size, static_cast<size_t>(alignment));
}
void operator delete(void* ptr) noexcept { std::free(ptr); }
void operator delete[](void* ptr) noexcept { std::free(ptr); }
void operator delete(void* ptr, std::size_t) noexcept { std::free(ptr); }
void operator delete[](void* ptr, std::size_t) noexcept { std::free(ptr); }
void operator delete(void* ptr, std::align_val_t) noexcept { std::free(ptr); }
void operator delete[](void* ptr, std::align_val_t) noexcept { std::free(ptr); }
void operator delete(void* ptr, std::size_t, std::align_val_t) noexcept { std::free(ptr); }
void operator delete[](void* ptr, std::size_t, std::align_val_t) noexcept {
    std::free(ptr);
}

/////
///// Thread pools
/////

namespace {

// Runs every job on the calling thread, then rethrows the first exception, as Valkey's
// pool does. With one thread, every run makes the same allocations in the same order.
class CallingThreadPool {
  public:
    explicit CallingThreadPool(size_t size)
        : size_{size} {}

    size_t size() const { return size_; }

    void parallel_for(std::function<void(size_t)> f, size_t n) {
        std::exception_ptr first{};
        for (size_t i = 0; i < n; ++i) {
            try {
                f(i);
            } catch (...) {
                if (!first) {
                    first = std::current_exception();
                }
            }
        }
        if (first) {
            std::rethrow_exception(first);
        }
    }

  private:
    size_t size_;
};

struct InjectedFailure : std::exception {
    const char* what() const noexcept override { return "injected failure"; }
};

// A `CallingThreadPool` whose chosen call, counted from 1, throws instead of running its
// jobs.
class FailingPool {
  public:
    FailingPool(size_t size, size_t failing_call)
        : pool_{size}
        , calls_left_{failing_call} {}

    size_t size() const { return pool_.size(); }

    void parallel_for(std::function<void(size_t)> f, size_t n) {
        if (calls_left_ != 0 && --calls_left_ == 0) {
            throw InjectedFailure{};
        }
        pool_.parallel_for(std::move(f), n);
    }

  private:
    CallingThreadPool pool_;
    size_t calls_left_;
};

/////
///// Index under test
/////

namespace cc = svs::index::vamana::concurrent;
namespace ccg = svs::index::vamana::concurrent::graphs;

constexpr size_t kDim = 16;
constexpr size_t kMaxDegree = 16;
constexpr size_t kPoolSize = 2;
constexpr size_t kNumNeighbors = 5;
// An add allocates far fewer times. Reaching this means the sweep never ends.
constexpr size_t kMaxAllocations = 100'000;

using Idx = uint32_t;
using Distance = svs::distance::DistanceL2;
// `lib::Allocator` takes the data and graph blocks from `operator new`, so the injected
// failures reach them too.
using Data = cc::SegmentedBlockedData<float, svs::Dynamic, svs::lib::Allocator<float>>;
using Graph = ccg::SimpleBlockedGraph<Idx, svs::lib::Allocator<Idx>>;
using Index = cc::MutableVamanaIndex<Graph, Data, Distance>;
using Points = svs::data::SimpleData<float>;

// 64 rows per block. The `SegmentedVector` buckets end after 1, 3, 7, ..., 63 elements, so
// growing an index of 60 or 63 points allocates.
const auto kBlocking = svs::data::BlockingParameters{
    .blocksize_bytes = svs::data::BlockingParameters::default_blocksize_bytes,
    .blocksize_elements = svs::lib::PowerOfTwo(6)};

Points random_points(size_t n, uint32_t seed) {
    auto rng = std::mt19937{seed};
    auto value = std::normal_distribution<float>{0.0f, 1.0f};
    auto points = Points(n, kDim);
    for (size_t i = 0; i < n; ++i) {
        for (auto& x : points.get_datum(i)) {
            x = value(rng);
        }
    }
    return points;
}

Points slice(const Points& points, size_t first, size_t count) {
    auto out = Points(count, kDim);
    for (size_t i = 0; i < count; ++i) {
        out.set_datum(i, points.get_datum(first + i));
    }
    return out;
}

// An index over `base` with the IDs 0, 1, ...
std::unique_ptr<Index> build(const Points& base) {
    const size_t n = base.size();
    auto data = Data(n, kDim, Data::allocator_type{kBlocking});
    for (size_t i = 0; i < n; ++i) {
        data.set_datum(i, base.get_datum(i));
    }
    auto ids = std::vector<size_t>(n);
    std::iota(ids.begin(), ids.end(), size_t{0});
    auto parameters = svs::index::vamana::VamanaBuildParameters{
        1.2f, kMaxDegree, 2 * kMaxDegree, 64, kMaxDegree, true};
    return std::make_unique<Index>(
        parameters,
        Graph(n, kMaxDegree, Graph::allocator_type{kBlocking}),
        std::move(data),
        Distance{},
        ids,
        CallingThreadPool{kPoolSize}
    );
}

svs::QueryResult<size_t> search(Index& index, const Points& queries) {
    auto sp = index.get_search_parameters();
    sp.buffer_config_ = svs::index::vamana::SearchBufferConfig{2 * kNumNeighbors};
    auto results = svs::QueryResult<size_t>(queries.size(), kNumNeighbors);
    index.search(results.view(), queries, sp);
    return results;
}

bool returns(const svs::QueryResult<size_t>& results, size_t query, size_t id) {
    for (size_t j = 0; j < results.n_neighbors(); ++j) {
        if (results.index(query, j) == id) {
            return true;
        }
    }
    return false;
}

// The index must look as if `add_points(points, ids)` was never called.
void check_unchanged(
    Index& index, const Points& points, std::span<const size_t> ids, size_t size_before
) {
    CATCH_REQUIRE(index.size() == size_before);
    for (auto id : ids) {
        CATCH_REQUIRE_FALSE(index.has_id(id));
    }
    const auto status = index.status_snapshot();
    CATCH_REQUIRE(std::count(status.begin(), status.end(), cc::SlotMetadata::Pending) == 0);
    CATCH_REQUIRE_NOTHROW(index.debug_check_invariants(true));
    svs_test::check_exact_reverse_edges(index.view_graph());

    const auto results = search(index, points);
    for (size_t q = 0; q < ids.size(); ++q) {
        CATCH_REQUIRE_FALSE(returns(results, q, ids[q]));
    }
    // A slot left Pending would make this wait forever.
    CATCH_REQUIRE(index.delete_entries(ids) == 0);
}

// The same IDs can be added again, and the index stays usable.
void check_recovery(
    Index& index, const Points& points, std::span<const size_t> ids, size_t size_before
) {
    index.add_points(points, ids);
    CATCH_REQUIRE(index.size() == size_before + ids.size());
    const auto results = search(index, points);
    for (size_t q = 0; q < ids.size(); ++q) {
        CATCH_REQUIRE(index.has_id(ids[q]));
        CATCH_REQUIRE(returns(results, q, ids[q]));
    }

    index.consolidate();
    index.compact();
    CATCH_REQUIRE_NOTHROW(index.debug_check_invariants(false));
    svs_test::check_exact_reverse_edges(index.view_graph());

    std::stringstream stream;
    index.save(stream);
    auto deserializer = svs::lib::detail::Deserializer::build(stream);
    CATCH_REQUIRE(deserializer.is_native());
    auto loaded = cc::auto_dynamic_assemble(
        stream,
        [&]() -> Graph { return Graph::load(stream, Graph::allocator_type{kBlocking}); },
        [&]() -> Data {
            return svs::lib::load_from_stream<Data>(
                stream, Data::allocator_type{kBlocking}
            );
        },
        Distance{},
        CallingThreadPool{kPoolSize}
    );
    CATCH_REQUIRE(loaded.size() == index.size());
    for (auto id : ids) {
        CATCH_REQUIRE(loaded.has_id(id));
    }
}

// Fails the n-th heap allocation of `add_points(points, ids)` for n = 1, 2, ..., each time
// on a fresh index from `setup`, until the add makes fewer than n allocations.
template <typename Setup>
void sweep_allocation_failures(
    const Setup& setup, const Points& points, const std::vector<size_t>& ids
) {
    for (size_t n = 1; n < kMaxAllocations; ++n) {
        CATCH_INFO("failing heap allocation " << n);
        auto index = setup();
        const size_t size_before = index->size();
        bool threw = false;
        bool failed = false;
        {
            auto failure = FailNthAllocation(n);
            try {
                index->add_points(points, ids);
            } catch (const std::bad_alloc&) { threw = true; }
            failed = failure.failed();
        }
        if (threw) {
            check_unchanged(*index, points, ids, size_before);
            check_recovery(*index, points, ids, size_before);
            continue;
        }
        // Either the add handled the failure itself, or it never reached allocation n.
        CATCH_REQUIRE(index->size() == size_before + ids.size());
        if (!failed) {
            return;
        }
    }
    CATCH_FAIL("add_points did not stop failing");
}

} // namespace

CATCH_TEST_CASE("Concurrent index add_points heap failures", "[concurrent][exceptions]") {
    const auto base = random_points(63, 1);
    const auto extra = random_points(8, 2);

    CATCH_SECTION("One new point") {
        // The graph grows inside its first block, while the `SegmentedVector`s need a new
        // bucket.
        sweep_allocation_failures(
            [&] { return build(base); }, slice(extra, 0, 1), std::vector<size_t>{63}
        );
    }

    CATCH_SECTION("A batch that crosses a block") {
        const auto start = slice(base, 0, 60);
        auto ids = std::vector<size_t>(8);
        std::iota(ids.begin(), ids.end(), size_t{60});
        sweep_allocation_failures([&] { return build(start); }, extra, ids);
    }

    CATCH_SECTION("A batch into an empty index") {
        // The first slot becomes the entry point before the others are built.
        const auto empty = Points(0, kDim);
        const auto ids = std::vector<size_t>{0, 1, 2, 3};
        sweep_allocation_failures([&] { return build(empty); }, slice(extra, 0, 4), ids);
    }

    CATCH_SECTION("A soft-deleted ID") {
        auto setup = [&] {
            auto index = build(base);
            index->delete_entries(std::vector<size_t>{5});
            return index;
        };
        sweep_allocation_failures(setup, slice(base, 5, 1), std::vector<size_t>{5});
    }
}

CATCH_TEST_CASE(
    "Concurrent index add_points repeated ID in a batch", "[concurrent][exceptions]"
) {
    // The repeated ID is rejected before any slot is reserved.
    auto index = build(random_points(63, 1));
    const auto one = random_points(1, 2);
    auto points = Points(2, kDim);
    points.set_datum(0, one.get_datum(0));
    points.set_datum(1, one.get_datum(0));
    const auto ids = std::vector<size_t>{63, 63};

    CATCH_REQUIRE_THROWS_AS(index->add_points(points, ids), svs::ANNException);
    check_unchanged(*index, points, ids, 63);
    check_recovery(*index, one, std::vector<size_t>{63}, 63);
}

CATCH_TEST_CASE("Concurrent index add_points pool failures", "[concurrent][exceptions]") {
    const auto base = random_points(63, 1);
    const auto points = random_points(1, 2);
    const auto ids = std::vector<size_t>{63};
    // Fail each `parallel_for` call of the add in turn, until the add makes fewer calls.
    for (size_t call = 1;; ++call) {
        CATCH_INFO("failing parallel_for call " << call);
        auto index = build(base);
        index->set_threadpool(FailingPool{kPoolSize, call});
        try {
            index->add_points(points, ids);
        } catch (const InjectedFailure&) {
            check_unchanged(*index, points, ids, base.size());
            check_recovery(*index, points, ids, base.size());
            continue;
        }
        break;
    }
}

CATCH_TEST_CASE(
    "Concurrent index add_points failures during other writes", "[concurrent][exceptions]"
) {
    constexpr size_t kInitial = 200;
    constexpr size_t kAdders = 2;
    constexpr size_t kAddsPerAdder = 50;
    const auto base = random_points(kInitial, 1);
    const auto extra = random_points(kAdders * kAddsPerAdder, 2);
    auto index = build(base);

    std::atomic<size_t> adders_running{kAdders};
    std::atomic<size_t> unexpected{0};
    auto failed = std::vector<std::vector<size_t>>(kAdders);

    auto adder = [&](size_t a) {
        auto rng = std::mt19937{static_cast<uint32_t>(a)};
        // Some adds fail early, some late, and some not at all.
        auto when = std::uniform_int_distribution<size_t>{1, 500};
        for (size_t i = 0; i < kAddsPerAdder; ++i) {
            const size_t k = a * kAddsPerAdder + i;
            const auto points = slice(extra, k, 1);
            const auto ids = std::vector<size_t>{kInitial + k};
            const size_t n = when(rng);
            try {
                auto failure = FailNthAllocation(n);
                index->add_points(points, ids);
            } catch (const std::bad_alloc&) { failed[a].push_back(k); } catch (...) {
                unexpected.fetch_add(1);
            }
        }
        adders_running.fetch_sub(1);
    };
    auto remover = [&] {
        try {
            for (size_t id = 0; id < kInitial && adders_running.load() != 0; id += 3) {
                index->delete_entries(std::vector<size_t>{id});
                index->consolidate();
            }
        } catch (...) { unexpected.fetch_add(1); }
    };
    auto searcher = [&] {
        const auto queries = slice(base, 0, 4);
        try {
            while (adders_running.load() != 0) {
                search(*index, queries);
            }
        } catch (...) { unexpected.fetch_add(1); }
    };

    auto threads = std::vector<std::thread>{};
    for (size_t a = 0; a < kAdders; ++a) {
        threads.emplace_back(adder, a);
    }
    threads.emplace_back(remover);
    threads.emplace_back(searcher);
    for (auto& thread : threads) {
        thread.join();
    }
    CATCH_REQUIRE(unexpected.load() == 0);

    auto failed_ids = std::vector<size_t>{};
    for (const auto& ks : failed) {
        for (auto k : ks) {
            failed_ids.push_back(kInitial + k);
        }
    }
    CATCH_REQUIRE(!failed_ids.empty());
    auto failed_points = Points(failed_ids.size(), kDim);
    for (size_t j = 0; j < failed_ids.size(); ++j) {
        failed_points.set_datum(j, extra.get_datum(failed_ids[j] - kInitial));
    }

    // A failed add leaves no trace, even with other writes around it. Consolidation can
    // leave edges from Deleted slots into freed ones, so only the sizes are checked here.
    for (auto id : failed_ids) {
        CATCH_REQUIRE_FALSE(index->has_id(id));
    }
    const auto status = index->status_snapshot();
    CATCH_REQUIRE(std::count(status.begin(), status.end(), cc::SlotMetadata::Pending) == 0);
    CATCH_REQUIRE_NOTHROW(index->debug_check_size());
    svs_test::check_exact_reverse_edges(index->view_graph());

    // The failed IDs can be added again.
    index->add_points(failed_points, failed_ids);
    for (size_t k = 0; k < kAdders * kAddsPerAdder; ++k) {
        CATCH_REQUIRE(index->has_id(kInitial + k));
    }
    index->consolidate();
    index->compact();
    CATCH_REQUIRE_NOTHROW(index->debug_check_invariants(false));
    svs_test::check_exact_reverse_edges(index->view_graph());
}

namespace {

using DeleteResponse = svs::index::vamana::DeleteResponse;

// After a failed consolidation the index is valid and searchable. After a finished one,
// only the entry point may stay Deleted.
void check_consolidation(
    Index& index,
    const Points& base,
    std::span<const size_t> live,
    std::span<const size_t> deleted,
    bool finished
) {
    CATCH_REQUIRE(index.size() == live.size());
    for (auto id : deleted) {
        CATCH_REQUIRE_FALSE(index.has_id(id));
    }
    const auto status = index.status_snapshot();
    CATCH_REQUIRE(
        std::count(status.begin(), status.end(), cc::SlotMetadata::RollingBack) == 0
    );
    CATCH_REQUIRE(std::count(status.begin(), status.end(), cc::SlotMetadata::Pending) == 0);
    if (finished) {
        for (size_t i = 0; i < status.size(); ++i) {
            if (status[i] == cc::SlotMetadata::Deleted) {
                CATCH_REQUIRE(i == index.entry_point());
            }
        }
    }
    CATCH_REQUIRE_NOTHROW(index.debug_check_invariants(!finished));
    svs_test::check_exact_reverse_edges(index.view_graph());

    auto queries = Points(live.size(), kDim);
    for (size_t q = 0; q < live.size(); ++q) {
        queries.set_datum(q, base.get_datum(live[q]));
    }
    const auto results = search(index, queries);
    for (size_t q = 0; q < live.size(); ++q) {
        CATCH_REQUIRE(index.has_id(live[q]));
        CATCH_REQUIRE(returns(results, q, live[q]));
        for (auto id : deleted) {
            CATCH_REQUIRE_FALSE(returns(results, q, id));
        }
    }
}

// Fails the n-th heap allocation of `consolidate(index, response)` for n = 1, 2, ...,
// each time on a fresh index with `deleted` soft-deleted, until it makes fewer than n
// allocations. `response` is what the delete reported.
template <typename Consolidate>
void sweep_consolidation_failures(
    const Points& base,
    std::span<const size_t> live,
    std::span<const size_t> deleted,
    const Consolidate& consolidate
) {
    for (size_t n = 1; n < kMaxAllocations; ++n) {
        CATCH_INFO("failing heap allocation " << n);
        auto index = build(base);
        auto response = DeleteResponse{};
        index->delete_entries(deleted, &response);
        bool threw = false;
        bool failed = false;
        {
            auto failure = FailNthAllocation(n);
            try {
                consolidate(*index, response);
            } catch (const std::bad_alloc&) { threw = true; }
            failed = failure.failed();
        }
        if (!threw) {
            // Either the consolidation handled the failure itself, or it never reached
            // allocation n.
            check_consolidation(*index, base, live, deleted, true);
            if (!failed) {
                return;
            }
            continue;
        }
        check_consolidation(*index, base, live, deleted, false);

        // A later pass finishes the work.
        consolidate(*index, response);
        check_consolidation(*index, base, live, deleted, true);
        index->compact();
        CATCH_REQUIRE_NOTHROW(index->debug_check_invariants(false));
        svs_test::check_exact_reverse_edges(index->view_graph());
    }
    CATCH_FAIL("consolidation did not stop failing");
}

} // namespace

CATCH_TEST_CASE("Concurrent index consolidate heap failures", "[concurrent][exceptions]") {
    const auto base = random_points(63, 1);
    auto deleted = std::vector<size_t>{};
    auto live = std::vector<size_t>{};
    for (size_t id = 0; id < base.size(); ++id) {
        if (id % 4 == 1) {
            deleted.push_back(id);
        } else {
            live.push_back(id);
        }
    }

    CATCH_SECTION("All Deleted slots") {
        sweep_consolidation_failures(
            base,
            live,
            deleted,
            [](Index& index, const DeleteResponse&) { index.consolidate(); }
        );
    }

    CATCH_SECTION("Listed external IDs") {
        sweep_consolidation_failures(
            base,
            live,
            deleted,
            [&](Index& index, const DeleteResponse&) { index.consolidate(deleted); }
        );
    }

    CATCH_SECTION("Internal IDs reported by the delete") {
        sweep_consolidation_failures(
            base,
            live,
            deleted,
            [](Index& index, const DeleteResponse& response) {
                index.consolidate_edges_of(response);
            }
        );
    }
}

namespace {

// Pause after the claim and before gathering predecessors. Run the other
// worker's repair inline so neither ordering depends on thread scheduling.
struct HookedGraph : Graph {
    using Graph::Graph;
    using Graph::reverse_edges;
    mutable std::function<void()> after_claim;

    auto* reverse_edges() {
        if (after_claim) {
            std::exchange(after_claim, {})();
        }
        return Graph::reverse_edges();
    }
};

} // namespace

CATCH_TEST_CASE(
    "Failed consolidation restores a chain of overlapping deletions",
    "[concurrent][exceptions]"
) {
    // 1 has two branches, and 4 -> 1 closes a cycle. Row 2 is reclaimed
    // first, so R(4) starts with 2 even though rollback reaches 4 through 3.
    auto graph = HookedGraph(7, 2, Graph::allocator_type{kBlocking});
    graph.add_edge(0, 1);
    graph.add_edge(1, 3);
    graph.add_edge(1, 6);
    graph.add_edge(2, 4);
    graph.add_edge(3, 4);
    graph.add_edge(4, 1);
    graph.add_edge(4, 5);
    graph.add_edge(6, 5);
    auto data = Data(7, 1, Data::allocator_type{kBlocking});
    for (Idx i = 0; i < 7; ++i) {
        data.get_datum(i)[0] = static_cast<float>(i);
    }
    auto index = cc::MutableVamanaIndex<HookedGraph, Data, Distance>{
        std::move(graph),
        std::move(data),
        0,
        Distance{},
        std::vector<size_t>{0, 1, 2, 3, 4, 5, 6},
        CallingThreadPool{1}};
    index.set_max_candidates(7);
    index.set_prune_to(2);
    index.delete_entries(std::vector<size_t>{1, 2, 3, 4, 6});
    CATCH_REQUIRE(index.consolidate(std::vector<size_t>{2}) == 1);

    auto& after_claim = index.view_graph().after_claim;
    CATCH_SECTION("Both branches have finished when compaction fails") {
        after_claim = [&] {
            CATCH_REQUIRE(index.consolidate_locked(std::vector<Idx>{3, 4, 6}) == 3);
            const auto status = index.status_snapshot();
            for (Idx i : {3, 4, 6}) {
                CATCH_REQUIRE(status[i] == cc::SlotMetadata::Empty);
            }
            throw std::bad_alloc{};
        };
        CATCH_REQUIRE_THROWS_AS(index.compact(), std::bad_alloc);
    }
    CATCH_SECTION("The second worker still owns its claim") {
        const auto second = std::vector<Idx>{3};
        after_claim = [&] {
            index.consolidate_locked(std::vector<Idx>{4});
            after_claim = [] { throw std::bad_alloc{}; };
            CATCH_REQUIRE_THROWS_AS(
                index.consolidate_locked(std::vector<Idx>{1}), std::bad_alloc
            );
            const auto status = index.status_snapshot();
            CATCH_REQUIRE(status[3] == cc::SlotMetadata::RollingBack);
            CATCH_REQUIRE(index.consolidate_locked(second) == 0);
        };
        CATCH_REQUIRE(index.consolidate(second) == 0);
    }
    const auto status = index.status_snapshot();
    CATCH_REQUIRE(status[2] == cc::SlotMetadata::Empty);
    for (Idx i : {1, 3, 4, 6}) {
        CATCH_REQUIRE(status[i] == cc::SlotMetadata::Deleted);
    }
    CATCH_REQUIRE(index.view_graph().has_edge(1, 3));
    CATCH_REQUIRE(index.view_graph().has_edge(3, 4));
    CATCH_REQUIRE(index.view_graph().has_edge(1, 6));
    CATCH_REQUIRE_NOTHROW(index.debug_check_invariants(true));
    svs_test::check_exact_reverse_edges(index.view_graph());

    index.compact();
    CATCH_REQUIRE(index.view_graph().has_edge(0, 1));
    CATCH_REQUIRE_NOTHROW(index.debug_check_invariants(false));
    svs_test::check_exact_reverse_edges(index.view_graph());
}

CATCH_TEST_CASE(
    "Compaction retry uses the live centroid after consolidation rollback",
    "[concurrent][exceptions]"
) {
    constexpr size_t n = 6;
    auto status = std::vector<cc::SlotMetadata>(n, cc::SlotMetadata::Valid);
    auto deleted = std::vector<size_t>{1};
    CATCH_SECTION("The restored successor still contributes to the running sum") {
        deleted.push_back(2);
    }
    CATCH_SECTION("The loaded successor was excluded from the running sum") {
        status[2] = cc::SlotMetadata::Deleted;
    }

    // The anchor reaches all survivors directly. ID 4 is at their mean (10).
    // Skipping or repeating a subtraction would select ID 3 or 5 instead.
    constexpr float values[n] = {40, 80, 160, 9, 10, 11};
    auto data = Data(n, 1, Data::allocator_type{kBlocking});
    for (Idx i = 0; i < n; ++i) {
        data.get_datum(i)[0] = values[i];
    }
    auto graph = HookedGraph(n, 4, Graph::allocator_type{kBlocking});
    for (Idx i : {1, 3, 4, 5}) {
        graph.add_edge(0, i);
    }
    graph.add_edge(1, 2);
    graph.add_edge(2, 3);
    const auto config = svs::index::vamana::VamanaIndexParameters{
        0,
        svs::index::vamana::VamanaBuildParameters{1.2f, 4, n, n, 4, true},
        svs::index::vamana::VamanaSearchParameters{}.buffer_config({n})};
    auto index = cc::MutableVamanaIndex<HookedGraph, Data, Distance>{
        config,
        std::move(data),
        std::move(graph),
        Distance{},
        status,
        svs::IDTranslator::Identity(n),
        CallingThreadPool{1}};
    CATCH_REQUIRE(index.delete_entries(deleted) == deleted.size());
    index.view_graph().after_claim = [&] {
        CATCH_REQUIRE(index.consolidate_locked(std::vector<Idx>{2}) == 1);
        CATCH_REQUIRE(index.status_snapshot()[2] == cc::SlotMetadata::Empty);
        throw std::bad_alloc{};
    };
    CATCH_REQUIRE_THROWS_AS(index.compact(), std::bad_alloc);
    CATCH_REQUIRE(index.status_snapshot()[2] == cc::SlotMetadata::Deleted);

    // Retire the anchor only on retry so election uses the sum after rollback.
    CATCH_REQUIRE(index.delete_entries(std::vector<size_t>{0}) == 1);
    index.compact();
    CATCH_REQUIRE(index.view_data().size() == 3);
    CATCH_REQUIRE(index.translate_internal_id(index.entry_point()) == 4);
}

CATCH_TEST_CASE(
    "Concurrent index prune_to above the max degree", "[concurrent][exceptions]"
) {
    constexpr size_t kHuge = std::numeric_limits<size_t>::max();
    const auto base = random_points(63, 1);

    CATCH_SECTION("Set") {
        // A reserve of this size throws, so every consolidation and add would fail.
        auto index = build(base);
        index->set_prune_to(kHuge);
        CATCH_REQUIRE(index->get_prune_to() == kMaxDegree);
        index->delete_entries(std::vector<size_t>{1, 5, 9});
        index->consolidate();
        index->add_points(random_points(1, 2), std::vector<size_t>{63});
        CATCH_REQUIRE(index->has_id(63));
    }

    CATCH_SECTION("Loaded") {
        // Assembled from parts, as a load does, with a value that no save writes.
        auto data = Data(base.size(), kDim, Data::allocator_type{kBlocking});
        for (size_t i = 0; i < base.size(); ++i) {
            data.set_datum(i, base.get_datum(i));
        }
        auto config = svs::index::vamana::VamanaIndexParameters{
            0,
            svs::index::vamana::VamanaBuildParameters{
                1.2f, kMaxDegree, 2 * kMaxDegree, 64, kHuge, true},
            svs::index::vamana::VamanaSearchParameters{}};
        auto index = Index{
            config,
            std::move(data),
            Graph(base.size(), kMaxDegree, Graph::allocator_type{kBlocking}),
            Distance{},
            std::vector<cc::SlotMetadata>(base.size(), cc::SlotMetadata::Valid),
            svs::IDTranslator(svs::IDTranslator::Identity(base.size())),
            CallingThreadPool{kPoolSize}};
        CATCH_REQUIRE(index.get_prune_to() == kMaxDegree);
    }
}

namespace {

struct SplitIds {
    std::vector<size_t> live;
    std::vector<size_t> deleted;
};

// IDs 1, 5, 9, ... below `n` are to be deleted. Compaction then moves slots from the end
// into their holes.
SplitIds split_ids(size_t n) {
    auto ids = SplitIds{};
    for (size_t id = 0; id < n; ++id) {
        if (id % 4 == 1) {
            ids.deleted.push_back(id);
        } else {
            ids.live.push_back(id);
        }
    }
    return ids;
}

// After a failed compaction no slot has moved, and the index is valid and searchable.
void check_failed_compaction(Index& index, const Points& base, const SplitIds& ids) {
    CATCH_REQUIRE(index.status_snapshot().size() == base.size());
    CATCH_REQUIRE(index.view_graph().reverse_edges()->recording());
    check_consolidation(index, base, ids.live, ids.deleted, false);
}

// After a finished compaction only the live slots are left.
void check_finished_compaction(Index& index, const Points& base, const SplitIds& ids) {
    CATCH_REQUIRE(index.status_snapshot().size() == ids.live.size());
    check_consolidation(index, base, ids.live, ids.deleted, true);
}

} // namespace

CATCH_TEST_CASE("Concurrent index compact heap failures", "[concurrent][exceptions]") {
    const auto base = random_points(63, 1);
    const auto ids = split_ids(base.size());

    // Fail the n-th heap allocation of `compact()` for n = 1, 2, ..., each time on a fresh
    // index, until the compaction makes fewer than n allocations.
    for (size_t n = 1; n < kMaxAllocations; ++n) {
        CATCH_INFO("failing heap allocation " << n);
        auto index = build(base);
        index->delete_entries(ids.deleted);
        bool threw = false;
        bool failed = false;
        {
            auto failure = FailNthAllocation(n);
            try {
                index->compact();
            } catch (const std::bad_alloc&) { threw = true; }
            failed = failure.failed();
        }
        if (!threw) {
            // Either the compaction handled the failure itself, or it never reached
            // allocation n.
            check_finished_compaction(*index, base, ids);
            if (!failed) {
                return;
            }
            continue;
        }
        check_failed_compaction(*index, base, ids);

        // A later compaction succeeds.
        index->compact();
        check_finished_compaction(*index, base, ids);
    }
    CATCH_FAIL("compact did not stop failing");
}

CATCH_TEST_CASE("Concurrent index compact pool failures", "[concurrent][exceptions]") {
    const auto base = random_points(63, 1);
    const auto ids = split_ids(base.size());

    // Fail each `parallel_for` call of the compaction in turn, until it makes fewer calls.
    for (size_t call = 1;; ++call) {
        CATCH_INFO("failing parallel_for call " << call);
        auto index = build(base);
        index->delete_entries(ids.deleted);
        index->set_threadpool(FailingPool{kPoolSize, call});
        bool threw = false;
        try {
            index->compact();
        } catch (const InjectedFailure&) { threw = true; }
        // The checks search, so they must not reach the failing call.
        index->set_threadpool(CallingThreadPool{kPoolSize});
        if (!threw) {
            check_finished_compaction(*index, base, ids);
            break;
        }
        check_failed_compaction(*index, base, ids);

        // A later compaction succeeds.
        index->compact();
        check_finished_compaction(*index, base, ids);
    }
}

namespace {

// Loads an index that `Index::save(std::ostream&)` wrote.
Index load_index(std::istream& stream) {
    svs::lib::detail::Deserializer::build(stream);
    return cc::auto_dynamic_assemble(
        stream,
        [&]() -> Graph { return Graph::load(stream, Graph::allocator_type{kBlocking}); },
        [&]() -> Data {
            return svs::lib::load_from_stream<Data>(
                stream, Data::allocator_type{kBlocking}
            );
        },
        Distance{},
        CallingThreadPool{kPoolSize}
    );
}

// Accepts the first `capacity` bytes written, then fails every write.
class LimitedBuffer : public std::streambuf {
  public:
    explicit LimitedBuffer(size_t capacity)
        : data_(capacity) {
        setp(data_.data(), data_.data() + data_.size());
    }

  protected:
    // Report the write position, so that a save pads as it does into a stringstream.
    pos_type seekoff(
        off_type off, std::ios_base::seekdir dir, std::ios_base::openmode which
    ) override {
        if (off == 0 && dir == std::ios_base::cur && (which & std::ios_base::out)) {
            return pos_type(pptr() - pbase());
        }
        return pos_type(off_type(-1));
    }

  private:
    std::vector<char> data_;
};

} // namespace

CATCH_TEST_CASE(
    "Concurrent index rejects inconsistent saved state",
    "[concurrent][exceptions][saveload]"
) {
    using Catch::Matchers::ContainsSubstring;
    constexpr Idx slots = 32;
    auto index = build(random_points(slots, 1));
    // Leave an unmapped slot so an unknown state cannot fail a translation check.
    const Idx hole = index->entry_point() == 0 ? 1 : 0;
    index->delete_entries(std::vector<size_t>{hole});
    index->consolidate();
    auto status = index->status_snapshot();
    CATCH_REQUIRE(status[hole] == cc::SlotMetadata::Empty);

    CATCH_SECTION("Directory") {
        svs::lib::UniqueTempDirectory dir{"svs_inconsistent_index"};
        const auto config = dir.get() / "config";
        index->save(config, dir.get() / "graph", dir.get() / "data");
        // The number of mappings still fits, but the last internal ID no longer does.
        CATCH_REQUIRE_THROWS_WITH(
            svs::index::vamana::detail::auto_load_state<cc::SlotMetadata>(
                config, false, slots - 1
            ),
            ContainsSubstring("Internal ID")
        );
        auto graph = Graph::load(dir.get() / "graph", Graph::allocator_type{kBlocking});
        auto load = [&] {
            return cc::auto_dynamic_assemble(
                config,
                std::move(graph),
                Data::load(dir.get() / "data", Data::allocator_type{kBlocking}),
                Distance{},
                CallingThreadPool{kPoolSize}
            );
        };
        CATCH_SECTION("Degree above the maximum") {
            graph.get_data().get_datum(index->entry_point())[0] = kMaxDegree + 1;
            CATCH_REQUIRE_THROWS_WITH(load(), ContainsSubstring("above the maximum"));
        }
        CATCH_SECTION("Valid slot with an Empty neighbor") {
            const auto entry = index->entry_point();
            graph.replace_node(entry, std::vector<Idx>{hole});
            auto loaded = load();
            CATCH_REQUIRE(loaded.view_graph().get_node_degree(entry) == 0);
            svs_test::check_exact_reverse_edges(loaded.view_graph());
        }
    }

    CATCH_SECTION("Native stream") {
        std::stringstream stream;
        index->save(stream);
        svs::lib::detail::Deserializer::build(stream);
        auto metadata = svs::lib::StreamArchiver::read_table(stream);
        // Use the actual end of the padded metadata to locate the translation pairs.
        stream.seekp(stream.tellg());
        auto load = [&]() {
            stream.seekg(0);
            return load_index(stream);
        };

        CATCH_SECTION("More translations than slots") {
            auto* state = metadata.at(svs::lib::config_object_key).as_table();
            CATCH_REQUIRE(state != nullptr);
            const auto count = svs::lib::narrow<int64_t>(index->view_translator().size());
            state->insert_or_assign("num_status", count - 1);
            stream.seekp(0);
            svs::lib::begin_serialization(stream);
            svs::lib::StreamArchiver::write_table(stream, metadata);
            CATCH_REQUIRE_THROWS_WITH(load(), ContainsSubstring("Cannot map"));
        }
        CATCH_SECTION("Invalid translation pairs") {
            auto write_pair = [&](uint64_t external, Idx internal) {
                svs::lib::write_binary(stream, external);
                svs::lib::write_binary(stream, internal);
            };
            write_pair(2, 2);
            CATCH_SECTION("Duplicate external ID") {
                write_pair(2, 3);
                CATCH_REQUIRE_THROWS_WITH(
                    load(), ContainsSubstring("Duplicate external ID")
                );
            }
            CATCH_SECTION("Duplicate internal ID") {
                write_pair(3, 2);
                CATCH_REQUIRE_THROWS_WITH(
                    load(), ContainsSubstring("Duplicate internal ID")
                );
            }
            CATCH_SECTION("Internal ID outside the slot table") {
                write_pair(3, slots);
                CATCH_REQUIRE_THROWS_WITH(load(), ContainsSubstring("Internal ID"));
            }
        }
        CATCH_SECTION("Unknown slot state") {
            index->view_translator().save(stream);
            status[hole] = static_cast<cc::SlotMetadata>(0xff);
            svs::lib::write_binary(stream, status);
            CATCH_REQUIRE_THROWS_WITH(load(), ContainsSubstring("Unknown state"));
        }
        CATCH_SECTION("Graph rows") {
            // Deleted slots still route searches, so their edges must be checked.
            status[index->entry_point()] = cc::SlotMetadata::Deleted;
            index->view_translator().save(stream);
            svs::lib::write_binary(stream, status);
            svs::lib::save_to_stream(index->view_data(), stream);
            Graph graph(slots, kMaxDegree, Graph::allocator_type{kBlocking});
            CATCH_SECTION("Deleted slot with a neighbor outside the graph") {
                auto row = graph.get_data().get_datum(index->entry_point());
                row[0] = 1;
                row[1] = slots;
                svs::lib::save_to_stream(graph, stream);
                CATCH_REQUIRE_THROWS_WITH(load(), ContainsSubstring("neighbor"));
            }
            CATCH_SECTION("Valid slot with an Empty neighbor") {
                const auto valid = std::ranges::find(status, cc::SlotMetadata::Valid);
                CATCH_REQUIRE(valid != status.end());
                const auto src = svs::lib::narrow<Idx>(valid - status.begin());
                const auto entry = index->entry_point();
                graph.replace_node(src, std::vector<Idx>{hole, entry});
                graph.add_edge(entry, hole);
                svs::lib::save_to_stream(graph, stream);
                auto loaded = load();
                const auto& repaired = loaded.view_graph();
                CATCH_REQUIRE(repaired.get_node_degree(src) == 1);
                CATCH_REQUIRE(repaired.has_edge(src, entry));
                CATCH_REQUIRE(repaired.get_node_degree(entry) == 0);
                svs_test::check_exact_reverse_edges(repaired);
            }
            CATCH_SECTION("Empty rows may retain stale edges") {
                graph.get_data().get_datum(hole)[0] = kMaxDegree + 1;
                svs::lib::save_to_stream(graph, stream);
                auto loaded = load();
                CATCH_REQUIRE(loaded.view_graph().raw_row(hole).front() == 0);
            }
        }
    }
}

// Allocation failures propagate as `std::bad_alloc` except when libc++'s stringbuf
// reports a failed write (see ThrowingStreamScope). Accept that stream error only
// when the injected allocation failed. Short writes and truncated reads must throw.
CATCH_TEST_CASE(
    "Concurrent index save and load heap failures", "[concurrent][exceptions]"
) {
    const auto base = random_points(63, 1);
    auto index = build(base);
    index->delete_entries(std::vector<size_t>{1, 5, 9});

    CATCH_SECTION("Save") {
        for (size_t n = 1; n < kMaxAllocations; ++n) {
            CATCH_INFO("failing heap allocation " << n);
            auto stream = std::stringstream{};
            bool threw = false;
            bool failed = false;
            {
                auto failure = FailNthAllocation(n);
                try {
                    index->save(stream);
                } catch (const std::bad_alloc&) {
                    threw = true;
                }
#ifdef _LIBCPP_VERSION
                catch (const std::ios_base::failure&) {
                    if (!failure.failed()) {
                        throw;
                    }
                    threw = true;
                }
#endif
                failed = failure.failed();
            }
            if (threw) {
                continue;
            }
            // A save that returns after the failure fired has swallowed it.
            CATCH_REQUIRE_FALSE(failed);
            CATCH_REQUIRE(load_index(stream).size() == index->size());
            return;
        }
        CATCH_FAIL("save did not stop failing");
    }

    CATCH_SECTION("Load") {
        auto saved = std::stringstream{};
        index->save(saved);
        const auto bytes = saved.str();
        for (size_t n = 1; n < kMaxAllocations; ++n) {
            CATCH_INFO("failing heap allocation " << n);
            auto stream = std::stringstream{bytes};
            bool threw = false;
            bool failed = false;
            size_t size = 0;
            {
                auto failure = FailNthAllocation(n);
                try {
                    size = load_index(stream).size();
                } catch (const std::bad_alloc&) {
                    threw = true;
                }
#ifdef _LIBCPP_VERSION
                catch (const std::ios_base::failure&) {
                    if (!failure.failed()) {
                        throw;
                    }
                    threw = true;
                }
#endif
                failed = failure.failed();
            }
            if (threw) {
                continue;
            }
            // A load that returns after the failure fired has swallowed it.
            CATCH_REQUIRE_FALSE(failed);
            CATCH_REQUIRE(size == index->size());
            return;
        }
        CATCH_FAIL("load did not stop failing");
    }

    CATCH_SECTION("Save to a failing stream") {
        auto reference = std::stringstream{};
        index->save(reference);
        const size_t size = reference.str().size();
        // A stream that fails before the whole index is written makes the save throw.
        for (size_t capacity = 0; capacity < size; ++capacity) {
            CATCH_INFO("stream fails after " << capacity << " bytes");
            auto buffer = LimitedBuffer{capacity};
            auto stream = std::ostream{&buffer};
            CATCH_REQUIRE_THROWS(index->save(stream));
        }
    }

    CATCH_SECTION("Load from a failing stream") {
        auto saved = std::stringstream{};
        index->save(saved);
        const auto bytes = saved.str();
        // A stream that ends before the whole index is read makes the load throw.
        for (size_t length = 0; length < bytes.size(); ++length) {
            CATCH_INFO("stream ends after " << length << " bytes");
            auto stream = std::stringstream{bytes.substr(0, length)};
            CATCH_REQUIRE_THROWS(load_index(stream));
        }
    }
}

namespace {

// A failed operation can leave a deleted routing anchor even with no live points.
// Reload must preserve the entry point and allow the IDs to be added again.
void check_reload(Index& index, const Points& points, std::span<const size_t> ids) {
    CATCH_REQUIRE(index.size() == 0);
    const auto status = index.status_snapshot();
    CATCH_REQUIRE_FALSE(status.empty());
    const auto entry = index.entry_point();
    if (entry != Index::NO_ENTRY) {
        CATCH_REQUIRE(status.at(entry) == cc::SlotMetadata::Deleted);
    }

    auto stream = std::stringstream{};
    index.save(stream);
    auto loaded = load_index(stream);
    CATCH_REQUIRE(loaded.size() == 0);
    CATCH_REQUIRE(loaded.entry_point() == entry);
    loaded.add_points(points, ids);
    const auto results = search(loaded, points);
    for (size_t q = 0; q < ids.size(); ++q) {
        CATCH_REQUIRE(loaded.has_id(ids[q]));
        CATCH_REQUIRE(returns(results, q, ids[q]));
    }
}

// Fails each `parallel_for` call of `operation` in turn, each time on a fresh index from
// `setup`, until the operation makes fewer calls.
template <typename Setup, typename Operation>
void sweep_reload_failures(
    const Setup& setup,
    const Operation& operation,
    const Points& points,
    std::span<const size_t> ids
) {
    bool saw_original_entry = false;
    bool saw_no_entry = false;
    for (size_t call = 1;; ++call) {
        CATCH_INFO("failing parallel_for call " << call);
        auto index = setup();
        const auto original = index->entry_point();
        index->set_threadpool(FailingPool{kPoolSize, call});
        bool threw = false;
        try {
            operation(*index);
        } catch (const InjectedFailure&) { threw = true; }
        index->set_threadpool(CallingThreadPool{kPoolSize});
        if (!threw) {
            break;
        }
        const auto entry = index->entry_point();
        CATCH_REQUIRE((entry == original || entry == Index::NO_ENTRY));
        saw_original_entry = saw_original_entry || entry == original;
        saw_no_entry = saw_no_entry || entry == Index::NO_ENTRY;
        check_reload(*index, points, ids);

        // Only the delete-all setup starts with an anchor. Retry on the original
        // index so reload cannot hide a failure in compaction bookkeeping.
        if (original != Index::NO_ENTRY) {
            index->compact();
            CATCH_REQUIRE(index->entry_point() == Index::NO_ENTRY);
            CATCH_REQUIRE(index->status_snapshot().empty());
        }
    }
    CATCH_REQUIRE(saw_original_entry);
    CATCH_REQUIRE(saw_no_entry);
}

} // namespace

CATCH_TEST_CASE(
    "Concurrent index reload with no live points after a failure",
    "[concurrent][exceptions]"
) {
    CATCH_SECTION("First add to an empty index") {
        // The add fails before its slot becomes the entry point.
        const auto points = random_points(1, 2);
        const auto ids = std::vector<size_t>{0};
        sweep_reload_failures(
            [] { return build(Points(0, kDim)); },
            [&](Index& index) { index.add_points(points, ids); },
            points,
            ids
        );
    }

    CATCH_SECTION("Compaction after deleting every point") {
        // Summing deleted vectors can fail before retirement. Clearing the
        // resulting holes can fail after retirement. Exercise both states.
        const auto base = random_points(2, 1);
        const auto ids = std::vector<size_t>{0, 1};
        auto setup = [&] {
            auto index = build(base);
            index->delete_entries(ids);
            CATCH_REQUIRE(index->entry_point() != Index::NO_ENTRY);
            return index;
        };
        sweep_reload_failures(
            setup, [](Index& index) { index.compact(); }, base, ids
        );
    }
}

namespace {

// Run the hook before the chosen call on the creating thread. A concurrent add
// uses the same pool and must be able to finish while the first add is paused.
class HookedPool {
  public:
    HookedPool(size_t size, size_t call, std::function<void()> hook)
        : pool_{size}
        , calls_left_{call}
        , hook_{std::move(hook)}
        , owner_{std::this_thread::get_id()} {}

    size_t size() const { return pool_.size(); }

    void parallel_for(std::function<void(size_t)> f, size_t n) {
        if (std::this_thread::get_id() == owner_ && calls_left_ != 0 &&
            --calls_left_ == 0) {
            hook_();
        }
        pool_.parallel_for(std::move(f), n);
    }

  private:
    CallingThreadPool pool_;
    size_t calls_left_;
    std::function<void()> hook_;
    std::thread::id owner_;
};

// `scale` times the first unit vector, far from `random_points` for a large `scale`.
Points far_point(float scale) {
    auto point = Points(1, kDim);
    auto datum = point.get_datum(0);
    std::fill(datum.begin(), datum.end(), 0.0f);
    datum[0] = scale;
    return point;
}

} // namespace

// Pause A (10) before it selects neighbors. With distance-only pruning, B (18)
// and C (12) both link only to Pending A, dropping the entry point (0). When A
// resumes, C prunes A's backlink to B, leaving B unreachable even though all adds
// succeeded. Sweep the pool calls so the test does not depend on their numbering.
CATCH_TEST_CASE(
    "Concurrent successful adds keep the first writer's neighbors reachable",
    "[concurrent][index]"
) {
    const auto b = far_point(18.0f);
    for (size_t call = 1;; ++call) {
        CATCH_INFO("pausing before parallel_for call " << call);
        auto index = build(far_point(0.0f));
        bool ran = false;
        auto add_b_and_c = [&] {
            ran = true;
            std::async(std::launch::async, [&] {
                index->add_points(b, std::vector<size_t>{2});
                index->add_points(far_point(12.0f), std::vector<size_t>{3});
            }).get();
        };
        index->set_threadpool(HookedPool{kPoolSize, call, add_b_and_c});
        index->add_points(far_point(10.0f), std::vector<size_t>{1});
        if (!ran) {
            CATCH_REQUIRE(call > 1);
            break;
        }
        const auto results = search(*index, b);
        for (size_t id = 0; id < 4; ++id) {
            CATCH_REQUIRE(returns(results, 0, id));
        }
    }
}

// While the add of A is in flight, the add of B can take A as a candidate. A lies between
// B and the data, so a prune by distance alone keeps only A, and B's only in-edge is
// A -> B. If A then fails, B must still be reachable from the entry point. The prune also
// gets a pool that is not sorted by distance: the data first, then the closer A.
CATCH_TEST_CASE(
    "Concurrent index failed add does not strand a concurrent one",
    "[concurrent][exceptions]"
) {
    // Few points, so no list is full and every back-edge to B is published.
    const auto base = random_points(8, 1);
    const auto a = far_point(50.0f);
    const auto b = far_point(100.0f);
    const auto a_ids = std::vector<size_t>{100};
    const auto b_ids = std::vector<size_t>{101};

    // Fail each `parallel_for` call of A's add in turn, and add B just before it fails.
    size_t failures = 0;
    for (size_t call = 1;; ++call) {
        CATCH_INFO("failing parallel_for call " << call);
        auto index = build(base);
        bool b_added = false;
        auto add_b = [&] {
            std::thread([&] {
                try {
                    index->add_points(b, b_ids);
                    b_added = true;
                } catch (...) {}
            }).join();
            throw InjectedFailure{};
        };
        index->set_threadpool(HookedPool{kPoolSize, call, add_b});
        bool threw = false;
        try {
            index->add_points(a, a_ids);
        } catch (const InjectedFailure&) { threw = true; }
        // The checks search, so they must not reach the failing call.
        index->set_threadpool(CallingThreadPool{kPoolSize});
        if (!threw) {
            break;
        }
        ++failures;

        CATCH_REQUIRE(b_added);
        CATCH_REQUIRE_FALSE(index->has_id(a_ids[0]));
        CATCH_REQUIRE(index->has_id(b_ids[0]));
        CATCH_REQUIRE_NOTHROW(index->debug_check_invariants(true));
        svs_test::check_exact_reverse_edges(index->view_graph());
        CATCH_REQUIRE(returns(search(*index, b), 0, b_ids[0]));

        // The repair of A's in-neighbor B keeps B reachable.
        index->consolidate();
        CATCH_REQUIRE(returns(search(*index, b), 0, b_ids[0]));
    }
    CATCH_REQUIRE(failures != 0);
}
