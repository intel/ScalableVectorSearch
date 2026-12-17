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

// Concurrency tests for ``svs::index::vamana::concurrent::MutableVamanaIndex``: correctness
// of searches issued while other threads insert, delete, and consolidate.
//
// The rest of the suite (``dynamic_index.cpp``, ``dynamic_index_2.cpp``, ``multi.cpp``,
// ``iterator.cpp``) covers single-threaded functional parity with the pre-existing dynamic
// index. This file covers the property that motivates a separate index in the first place:
// searches and mutations may overlap in time.
//
// Recall thresholds here are deliberately coarse. They exist to catch a graph that has been
// corrupted into uselessness, not to track search quality -- that is the job of the
// benchmark suite.
//
// Assertions inside the hot loops accumulate into counters and are checked once at the end.
// Catch2's assertion bookkeeping is not free, and these loops run for millions of
// iterations.

// header under test
#include "svs/concurrent/dynamic_index.h"

// For the definition of the `BatchIterator` that `make_batch_iterator` returns.
#include "svs/concurrent/iterator.h"

#include "svs/core/data.h"
#include "svs/core/distance.h"
#include "svs/lib/neighbor.h"
#include "svs/lib/threads.h"
#include "svs/lib/type_traits.h"

// catch2
#include "catch2/catch_test_macros.hpp"

// stl
#include <algorithm>
#include <array>
#include <atomic>
#include <barrier>
#include <chrono>
#include <cstdint>
#include <functional>
#include <future>
#include <memory>
#include <numeric>
#include <random>
#include <span>
#include <thread>
#include <unordered_set>
#include <utility>
#include <vector>

namespace cc = svs::index::vamana::concurrent;
namespace ccg = svs::index::vamana::concurrent::graphs;

namespace {

// Races and broken invariants show up just as readily in a small index, so the small size
// is the default. At full size these four tests take ~10 minutes of serial ctest time on a
// 4-vCPU CI runner, more than half of the whole suite, and run in every matrix job.
// `SVS_TEST_CONCURRENT_FULL_SIZE` restores the larger problem for stress runs.
//
// ThreadSanitizer costs roughly an order of magnitude in both time and memory, so it always
// uses the small size, even when full size is requested.
#if defined(SVS_TEST_CONCURRENT_FULL_SIZE) && \
    !(defined(__SANITIZE_THREAD__) || defined(SVS_THREAD_SANITIZER))
constexpr size_t kInitialPoints = 20000;
constexpr size_t kIncrementalPoints = 5000;
constexpr size_t kNumQueries = 200;
#else
constexpr size_t kInitialPoints = 4000;
constexpr size_t kIncrementalPoints = 1000;
constexpr size_t kNumQueries = 50;
#endif

constexpr size_t kDim = 32;
constexpr size_t kMaxDegree = 32;
constexpr size_t kNumNeighbors = 10;
constexpr size_t kBuildThreads = 8;

using Idx = uint32_t;
using Distance = svs::distance::DistanceL2;
using ConcurrentData = cc::SegmentedBlockedData<float>;
using ConcurrentGraph = ccg::SimpleBlockedGraph<Idx>;
using ConcurrentIndex = cc::MutableVamanaIndex<ConcurrentGraph, ConcurrentData, Distance>;

std::vector<float> random_vectors(size_t n, size_t dim, uint32_t seed) {
    std::mt19937 rng{seed};
    std::normal_distribution<float> dist{0.0f, 1.0f};
    std::vector<float> out(n * dim);
    for (auto& v : out) {
        v = dist(rng);
    }
    return out;
}

svs::data::SimpleData<float> make_dataset(const std::vector<float>& raw, size_t dim) {
    const size_t n = raw.size() / dim;
    auto data = svs::data::SimpleData<float>(n, dim);
    for (size_t i = 0; i < n; ++i) {
        data.set_datum(i, std::span<const float>(raw.data() + i * dim, dim));
    }
    return data;
}

// Build a concurrent index over ``raw`` through the ordinary build constructor.
std::unique_ptr<ConcurrentIndex> build_index(
    const std::vector<float>& raw, size_t dim, std::span<const size_t> ids, size_t threads
) {
    const size_t n = raw.size() / dim;
    auto data = ConcurrentData(n, dim);
    for (size_t i = 0; i < n; ++i) {
        data.set_datum(i, std::span<const float>(raw.data() + i * dim, dim));
    }

    auto parameters = svs::index::vamana::VamanaBuildParameters{
        1.2f, kMaxDegree, 2 * kMaxDegree, 750, kMaxDegree, true};
    return std::make_unique<ConcurrentIndex>(
        parameters,
        std::move(data),
        std::vector<size_t>(ids.begin(), ids.end()),
        Distance{},
        threads
    );
}

// Brute-force ground truth over the given set of live external IDs.
std::vector<std::vector<size_t>> ground_truth(
    const std::vector<float>& base,
    const std::unordered_set<size_t>& live,
    const std::vector<float>& queries,
    size_t dim,
    size_t k
) {
    const size_t nq = queries.size() / dim;
    std::vector<std::vector<size_t>> result(nq);
    for (size_t q = 0; q < nq; ++q) {
        std::vector<std::pair<float, size_t>> scored;
        scored.reserve(live.size());
        for (size_t id : live) {
            float d = 0;
            for (size_t j = 0; j < dim; ++j) {
                float diff = queries[q * dim + j] - base[id * dim + j];
                d += diff * diff;
            }
            scored.emplace_back(d, id);
        }
        std::partial_sort(
            scored.begin(),
            scored.begin() + static_cast<long>(std::min(k, scored.size())),
            scored.end()
        );
        for (size_t i = 0; i < std::min(k, scored.size()); ++i) {
            result[q].push_back(scored[i].second);
        }
    }
    return result;
}

double recall_at_k(
    const svs::QueryResult<size_t>& got, const std::vector<std::vector<size_t>>& expected
) {
    size_t hits = 0, total = 0;
    for (size_t q = 0; q < expected.size(); ++q) {
        std::unordered_set<size_t> truth{expected[q].begin(), expected[q].end()};
        for (size_t j = 0; j < got.n_neighbors(); ++j) {
            if (truth.count(got.index(q, j))) {
                ++hits;
            }
        }
        total += truth.size();
    }
    return total == 0 ? 1.0 : static_cast<double>(hits) / static_cast<double>(total);
}

// Insert ``[first, first + n)`` of ``base`` as a single batch.
void add_batch(
    ConcurrentIndex& index, const std::vector<float>& base, size_t first, size_t n
) {
    auto batch = svs::data::SimpleData<float>(n, kDim);
    std::vector<size_t> batch_ids(n);
    for (size_t i = 0; i < n; ++i) {
        batch.set_datum(i, std::span<const float>(base.data() + (first + i) * kDim, kDim));
        batch_ids[i] = first + i;
    }
    index.add_points(batch, batch_ids);
}

// Pause the caller after scoring finishes and before search translates the batch.
struct InlinePool {
    std::function<void()>* after_job;
    std::thread::id search_thread;

    size_t size() const { return 1; }

    void parallel_for(std::function<void(size_t)> job, size_t n) {
        for (size_t i = 0; i < n; ++i) {
            job(i);
        }
        if (std::this_thread::get_id() == search_thread && *after_job) {
            std::exchange(*after_job, {})();
        }
    }
};

} // namespace

CATCH_TEST_CASE("Concurrent MutableVamanaIndex quiescent recall", "[concurrent][index]") {
    auto base = random_vectors(kInitialPoints, kDim, 1234);
    std::vector<size_t> ids(kInitialPoints);
    std::iota(ids.begin(), ids.end(), 0);

    auto index = build_index(base, kDim, ids, kBuildThreads);
    CATCH_REQUIRE(index->size() == kInitialPoints);

    auto queries_raw = random_vectors(kNumQueries, kDim, 999);
    auto queries = make_dataset(queries_raw, kDim);

    auto sp = index->get_search_parameters();
    sp.buffer_config({100});
    index->set_search_parameters(sp);

    auto results = svs::QueryResult<size_t>{kNumQueries, kNumNeighbors};
    index->search(results.view(), queries, index->get_search_parameters());

    std::unordered_set<size_t> live{ids.begin(), ids.end()};
    auto truth = ground_truth(base, live, queries_raw, kDim, kNumNeighbors);
    const double recall = recall_at_k(results, truth);

    // A correctly built Vamana graph at this window size should be well above 0.9.
    CATCH_INFO("quiescent recall@" << kNumNeighbors << " = " << recall);
    CATCH_REQUIRE(recall > 0.90);
}

// The core test: searches run continuously while writers insert new vectors and delete
// existing ones. Any torn adjacency read, use-after-free from a resize, or missing ID
// translation surfaces as a crash, an exception, or an inconsistent ID round-trip.
CATCH_TEST_CASE(
    "Concurrent MutableVamanaIndex search during mutation", "[concurrent][index]"
) {
    const size_t total = kInitialPoints + kIncrementalPoints;
    auto base = random_vectors(total, kDim, 4321);

    std::vector<size_t> initial_ids(kInitialPoints);
    std::iota(initial_ids.begin(), initial_ids.end(), 0);
    // Build over the first ``kInitialPoints`` only; the tail is inserted concurrently
    // below.
    auto initial_slice = std::vector<float>(
        base.begin(), base.begin() + static_cast<long>(kInitialPoints * kDim)
    );
    auto index = build_index(initial_slice, kDim, initial_ids, kBuildThreads);

    auto sp = index->get_search_parameters();
    sp.buffer_config({100});
    index->set_search_parameters(sp);

    auto queries_raw = random_vectors(kNumQueries, kDim, 777);
    auto queries = make_dataset(queries_raw, kDim);

    std::atomic<size_t> writers_running{0};
    std::atomic<size_t> searches_completed{0};
    std::atomic<size_t> bad_roundtrips{0};
    std::atomic<size_t> duplicate_ids{0};
    std::atomic<size_t> exceptions{0};

    // Two writer threads insert *disjoint* halves of the incremental points concurrently.
    // Concurrent `add_points` is the headline capability of this index: the slot allocator
    // is the only serialized section, and graph/data growth is lock-free.
    constexpr size_t kWriters = 2;
    constexpr size_t kBatch = 500;
    const size_t per_writer = kIncrementalPoints / kWriters;

    auto writer = [&](size_t w) {
        try {
            const size_t begin = kInitialPoints + w * per_writer;
            for (size_t offset = 0; offset < per_writer; offset += kBatch) {
                const size_t n = std::min(kBatch, per_writer - offset);
                add_batch(*index, base, begin + offset, n);

                // Delete a fresh, disjoint set of the original IDs each round, *spread*
                // across the whole ID range with a stride. A contiguous low-ID slice would
                // almost never intersect a query's top-k, so the interesting race -- a
                // result slot retired between selection and ID translation -- would go
                // unexercised. Each (writer, round) pair takes its own residue class mod
                // 40, so the rounds are disjoint and together retire a quarter of the
                // original vectors.
                const size_t round = w * (per_writer / kBatch) + offset / kBatch;
                std::vector<size_t> to_delete;
                for (size_t id = round; id < kInitialPoints; id += 40) {
                    to_delete.push_back(id);
                }
                index->delete_entries(to_delete);
            }
        } catch (const std::exception& e) {
            CATCH_WARN("writer threw: " << e.what());
            exceptions.fetch_add(1);
        }
        writers_running.fetch_sub(1);
    };

    // Searchers: hammer the index with single-query searches throughout.
    auto searcher = [&] {
        try {
            auto scratch = index->scratchspace();
            std::unordered_set<Idx> seen_ids;
            while (writers_running.load(std::memory_order_relaxed) != 0) {
                for (size_t q = 0; q < kNumQueries; ++q) {
                    auto query =
                        std::span<const float>(queries_raw.data() + q * kDim, kDim);
                    index->search(query, scratch);
                    // ``[0, valid())`` is the region a caller is allowed to read: skipped
                    // (deleted) candidates have been compacted out by this point.
                    const size_t n =
                        std::min<size_t>(kNumNeighbors, scratch.buffer.valid());
                    seen_ids.clear();
                    for (size_t j = 0; j < n; ++j) {
                        auto internal = scratch.buffer[j].id();
                        // A ranked result must never list the same vector twice. Torn
                        // adjacency reads or a botched retry in the seqlock section would
                        // show up here, because the search buffer dedupes by ID and can
                        // only be fooled by inconsistent input.
                        if (!seen_ids.insert(internal).second) {
                            duplicate_ids.fetch_add(1, std::memory_order_relaxed);
                        }
                        // Every ID a search hands back either still maps to a live external
                        // ID -- in which case the mapping must round-trip exactly -- or it
                        // names a slot retired by a concurrent deleter, which is expected
                        // and unobservable from here (``translate_internal_id`` returns
                        // ``no_external_id`` when the entry has been erased).
                        auto external = index->translate_internal_id(internal);
                        if (index->has_id(external) &&
                            index->translate_external_id(external) != internal) {
                            bad_roundtrips.fetch_add(1, std::memory_order_relaxed);
                        }
                    }
                    searches_completed.fetch_add(1, std::memory_order_relaxed);
                }
            }
        } catch (const std::exception& e) {
            CATCH_WARN("searcher threw: " << e.what());
            exceptions.fetch_add(1);
        }
    };

    std::vector<std::thread> threads;
    writers_running.store(kWriters);
    for (size_t w = 0; w < kWriters; ++w) {
        threads.emplace_back(writer, w);
    }
    for (int i = 0; i < 8; ++i) {
        threads.emplace_back(searcher);
    }
    for (auto& t : threads) {
        t.join();
    }

    CATCH_INFO("searches completed: " << searches_completed.load());
    CATCH_REQUIRE(exceptions.load() == 0);
    CATCH_REQUIRE(bad_roundtrips.load() == 0);
    CATCH_REQUIRE(duplicate_ids.load() == 0);
    CATCH_REQUIRE(searches_completed.load() > 0);

    // Post-mutation the index must still be a correct index.
    index->debug_check_invariants(true);
    std::unordered_set<size_t> live;
    index->on_ids([&live](size_t id) { live.insert(id); });
    CATCH_REQUIRE(live.size() == index->size());

    auto truth = ground_truth(base, live, queries_raw, kDim, kNumNeighbors);
    auto results = svs::QueryResult<size_t>{kNumQueries, kNumNeighbors};
    index->search(results.view(), queries, index->get_search_parameters());
    const double recall = recall_at_k(results, truth);
    CATCH_INFO("post-mutation recall@" << kNumNeighbors << " = " << recall);
    CATCH_REQUIRE(recall > 0.85);

    // And consolidation/compaction must leave it correct too.
    index->consolidate();
    index->compact();
    index->debug_check_invariants(false);
    auto results2 = svs::QueryResult<size_t>{kNumQueries, kNumNeighbors};
    index->search(results2.view(), queries, index->get_search_parameters());
    const double recall2 = recall_at_k(results2, truth);
    CATCH_INFO("post-consolidate/compact recall@" << kNumNeighbors << " = " << recall2);
    CATCH_REQUIRE(recall2 > 0.85);
    CATCH_REQUIRE(index->size() == live.size());
}

// `consolidate()` walks the reverse-edge index and rewires in-neighbors of deleted slots in
// place. Unlike `compact()` it does not shrink storage, so it is allowed to run while
// searches are in flight. That is the property under test here.
CATCH_TEST_CASE(
    "Concurrent MutableVamanaIndex consolidate during search", "[concurrent][index]"
) {
    auto base = random_vectors(kInitialPoints, kDim, 8642);
    std::vector<size_t> ids(kInitialPoints);
    std::iota(ids.begin(), ids.end(), 0);
    auto index = build_index(base, kDim, ids, kBuildThreads);

    auto sp = index->get_search_parameters();
    sp.buffer_config({100});
    index->set_search_parameters(sp);

    auto queries_raw = random_vectors(kNumQueries, kDim, 555);

    std::atomic<bool> writer_done{false};
    std::atomic<size_t> searches_completed{0};
    std::atomic<size_t> exceptions{0};

    std::thread writer{[&] {
        try {
            // Five rounds of "delete a stride, then consolidate", retiring 25% overall.
            for (size_t round = 0; round < 5; ++round) {
                std::vector<size_t> to_delete;
                for (size_t id = round; id < kInitialPoints; id += 20) {
                    to_delete.push_back(id);
                }
                index->delete_entries(to_delete);
                index->consolidate();
            }
        } catch (const std::exception& e) {
            CATCH_WARN("writer threw: " << e.what());
            exceptions.fetch_add(1);
        }
        writer_done.store(true);
    }};

    auto searcher = [&] {
        try {
            auto scratch = index->scratchspace();
            while (!writer_done.load(std::memory_order_relaxed)) {
                for (size_t q = 0; q < kNumQueries; ++q) {
                    auto query =
                        std::span<const float>(queries_raw.data() + q * kDim, kDim);
                    index->search(query, scratch);
                    searches_completed.fetch_add(1, std::memory_order_relaxed);
                }
            }
        } catch (const std::exception& e) {
            CATCH_WARN("searcher threw: " << e.what());
            exceptions.fetch_add(1);
        }
    };

    std::vector<std::thread> searchers;
    for (int i = 0; i < 6; ++i) {
        searchers.emplace_back(searcher);
    }
    writer.join();
    for (auto& t : searchers) {
        t.join();
    }

    CATCH_INFO("searches completed: " << searches_completed.load());
    CATCH_REQUIRE(exceptions.load() == 0);
    CATCH_REQUIRE(searches_completed.load() > 0);
    index->debug_check_invariants(false);

    // The surviving 75% must still be reachable at a reasonable rate.
    std::unordered_set<size_t> live;
    index->on_ids([&live](size_t id) { live.insert(id); });
    CATCH_REQUIRE(live.size() == index->size());

    auto queries = make_dataset(queries_raw, kDim);
    auto truth = ground_truth(base, live, queries_raw, kDim, kNumNeighbors);
    auto results = svs::QueryResult<size_t>{kNumQueries, kNumNeighbors};
    index->search(results.view(), queries, index->get_search_parameters());
    const double recall = recall_at_k(results, truth);
    CATCH_INFO("post-consolidate recall@" << kNumNeighbors << " = " << recall);
    CATCH_REQUIRE(recall > 0.85);
}

// The batch iterator holds a cursor across calls. This checks it works at all, and that it
// keeps working while a writer mutates the index.
CATCH_TEST_CASE("Concurrent MutableVamanaIndex batch iterator", "[concurrent][index]") {
    const size_t total = kInitialPoints + kIncrementalPoints;
    auto base = random_vectors(total, kDim, 24680);

    std::vector<size_t> initial_ids(kInitialPoints);
    std::iota(initial_ids.begin(), initial_ids.end(), 0);
    auto initial_slice = std::vector<float>(
        base.begin(), base.begin() + static_cast<long>(kInitialPoints * kDim)
    );
    auto index = build_index(initial_slice, kDim, initial_ids, kBuildThreads);

    auto queries_raw = random_vectors(kNumQueries, kDim, 13579);

    CATCH_SECTION("quiescent") {
        // Batches must be non-overlapping, and each batch must be sorted.
        //
        // Batches are *not* globally monotonic and it would be wrong to assert that: the
        // iterator is approximate, so a later batch can surface a vector closer than one
        // the earlier batch's window had already returned. Count those inversions and
        // report them as a quality signal rather than a correctness one -- this is
        // pre-existing behaviour and has nothing to do with concurrency.
        auto query = std::span<const float>(queries_raw.data(), kDim);
        auto it = index->make_batch_iterator(query);
        std::unordered_set<size_t> all;
        float previous_worst = -1.0f;
        size_t batches = 0;
        size_t inversions = 0;
        size_t repeats = 0;
        size_t unsorted = 0;
        for (; batches < 5 && !it.done(); ++batches) {
            it.next(10);
            float last = -1.0f;
            for (const auto& n : it) {
                if (!all.insert(n.id()).second) {
                    ++repeats;
                }
                if (n.distance() < last) {
                    ++unsorted;
                }
                last = n.distance();
                if (n.distance() < previous_worst) {
                    ++inversions;
                }
            }
            if (it.size() != 0) {
                previous_worst = (it.end() - 1)->distance();
            }
        }
        CATCH_INFO(
            batches << " batches, " << all.size() << " distinct vectors, " << inversions
                    << " cross-batch inversions"
        );
        CATCH_REQUIRE(repeats == 0);
        CATCH_REQUIRE(unsorted == 0);
        CATCH_REQUIRE(all.size() >= 40);
    }

    CATCH_SECTION("during mutation") {
        // The claim under test is memory safety and per-batch consistency, *not* that a
        // long-lived cursor sees a stable snapshot.
        std::atomic<bool> writer_done{false};
        std::atomic<size_t> batches_completed{0};
        std::atomic<size_t> exceptions{0};
        std::atomic<size_t> bad_ids{0};

        std::thread writer{[&] {
            try {
                constexpr size_t kBatch = 500;
                for (size_t offset = 0; offset < kIncrementalPoints; offset += kBatch) {
                    const size_t n = std::min(kBatch, kIncrementalPoints - offset);
                    add_batch(*index, base, kInitialPoints + offset, n);
                }
            } catch (const std::exception& e) {
                CATCH_WARN("writer threw: " << e.what());
                exceptions.fetch_add(1);
            }
            writer_done.store(true);
        }};

        auto reader = [&] {
            try {
                while (!writer_done.load(std::memory_order_relaxed)) {
                    for (size_t q = 0; q < kNumQueries; ++q) {
                        auto query =
                            std::span<const float>(queries_raw.data() + q * kDim, kDim);
                        auto it = index->make_batch_iterator(query);
                        for (size_t b = 0; b < 3 && !it.done(); ++b) {
                            it.next(10);
                            for (const auto& n : it) {
                                // Any ID the iterator yields must name a slot that either
                                // is live or was retired mid-flight; a bad graph read shows
                                // up as an ID no larger than the highest slot ever handed
                                // out.
                                if (n.id() >= total) {
                                    bad_ids.fetch_add(1, std::memory_order_relaxed);
                                }
                            }
                            batches_completed.fetch_add(1, std::memory_order_relaxed);
                        }
                    }
                }
            } catch (const std::exception& e) {
                CATCH_WARN("reader threw: " << e.what());
                exceptions.fetch_add(1);
            }
        };

        std::vector<std::thread> readers;
        for (int i = 0; i < 4; ++i) {
            readers.emplace_back(reader);
        }
        writer.join();
        for (auto& t : readers) {
            t.join();
        }

        CATCH_INFO("batches completed during mutation: " << batches_completed.load());
        CATCH_REQUIRE(exceptions.load() == 0);
        CATCH_REQUIRE(bad_ids.load() == 0);
        CATCH_REQUIRE(batches_completed.load() > 0);
    }
}

CATCH_TEST_CASE(
    "Delete response survives only its slot incarnation", "[concurrent][slot_epoch]"
) {
    const std::array<size_t, 3> ids{100, 101, 102};
    auto index = build_index({0, 1, 2}, 1, ids, 1);
    const size_t slot = (index->entry_point() + 1) % ids.size();
    const size_t other = (slot + 1) % ids.size();
    svs::index::vamana::DeleteResponse old, replacement;
    CATCH_REQUIRE(index->delete_entries(std::array{ids[slot], ids[other]}, &old) == 2);
    CATCH_REQUIRE(index->consolidate(std::array{ids[slot]}) == 1);

    const std::array<size_t, 1> fresh{103};
    CATCH_REQUIRE(
        index->add_points(make_dataset({10}, 1), fresh, true) == std::vector<size_t>{slot}
    );
    CATCH_REQUIRE(index->delete_entries(fresh, &replacement) == 1);

    // The other member of the original batch still names its own deletion.
    CATCH_REQUIRE(index->consolidate_edges_of(old) == 1);
    CATCH_REQUIRE(index->translate_internal_id(slot) == fresh.front());
    CATCH_REQUIRE(index->consolidate_edges_of(replacement) == 1);
}

CATCH_TEST_CASE("Node read detects 128 completed writes", "[concurrent][slot_epoch]") {
    svs::SeqLockCounter counter;
    const auto before = counter.read_begin();
    CATCH_REQUIRE(before.has_value());
    for (size_t i = 0; i < 128; ++i) {
        counter.end_write(counter.begin_write());
    }
    CATCH_REQUIRE_FALSE(counter.read_validate(*before));
    CATCH_REQUIRE(counter.read_validate(counter.read_begin().value()));
}

CATCH_TEST_CASE(
    "Iterator rescans reused slots between batches", "[concurrent][slot_epoch]"
) {
    const std::array<size_t, 3> ids{100, 101, 102};
    auto index = build_index({0, 1, 2}, 1, ids, 1);
    const std::array query{0.0f};
    auto iterator = index->make_batch_iterator(std::span<const float>(query));
    iterator.next(1);
    CATCH_REQUIRE(iterator.size() == 1);
    CATCH_REQUIRE(iterator.begin()->id() == ids[0]);

    const size_t slot = index->entry_point() == 1 ? 2 : 1;
    const std::array old{ids[slot]};
    const std::array<size_t, 1> fresh{103};
    CATCH_REQUIRE(index->delete_entries(old) == 1);
    CATCH_REQUIRE(index->consolidate(old) == 1);
    CATCH_REQUIRE(
        index->add_points(make_dataset({10}, 1), fresh, true) == std::vector<size_t>{slot}
    );
    iterator.next(2);
    CATCH_REQUIRE(iterator.size() == 2);
    for (const auto& neighbor : iterator) {
        CATCH_REQUIRE(
            neighbor.distance() ==
            index->get_distance(neighbor.id(), std::span<const float>(query))
        );
    }
}

CATCH_TEST_CASE(
    "Concurrent deleters and cleaners count each removal once", "[concurrent][slot_epoch]"
) {
    std::vector<size_t> ids(32);
    std::iota(ids.begin(), ids.end(), 100);
    auto index = build_index(random_vectors(ids.size(), kDim, 7), kDim, ids, 1);
    std::barrier start{2};
    std::array<size_t, 2> deletions{}, cleaned{};
    std::array<svs::index::vamana::DeleteResponse, 2> responses;
    auto remove = [&](size_t worker) {
        start.arrive_and_wait();
        deletions[worker] = index->delete_entries(ids, &responses[worker]);
        start.arrive_and_wait();
        cleaned[worker] = index->consolidate(ids);
    };
    std::thread peer{remove, 1};
    remove(0);
    peer.join();
    CATCH_REQUIRE(index->size() == 0);
    CATCH_REQUIRE(deletions[0] + deletions[1] == ids.size());
    CATCH_REQUIRE(cleaned[0] + cleaned[1] == ids.size());
    std::vector<size_t> slots;
    for (size_t i = 0; i < responses.size(); ++i) {
        const auto& entries = responses[i].internal_ids;
        CATCH_REQUIRE(entries.size() == deletions[i]);
        slots.insert(slots.end(), entries.begin(), entries.end());
    }
    std::sort(slots.begin(), slots.end());
    CATCH_REQUIRE(std::adjacent_find(slots.begin(), slots.end()) == slots.end());
}

CATCH_TEST_CASE("Size waits for publication to finish", "[concurrent][slot_epoch]") {
    cc::detail::LiveCount count{1};
    std::promise<void> first_visible, finish_publication, sampling;
    auto finish = finish_publication.get_future();
    auto add = std::async(std::launch::async, [&] {
        count.publish(2, [&] {
            first_visible.set_value();
            finish.wait();
        });
    });
    first_visible.get_future().wait();
    auto sample = std::async(std::launch::async, [&] {
        sampling.set_value();
        return count.get();
    });
    sampling.get_future().wait();
    auto paused = sample.wait_for(std::chrono::milliseconds(50));
    finish_publication.set_value();
    add.get();
    CATCH_REQUIRE(paused == std::future_status::timeout);
    CATCH_REQUIRE(sample.get() == 3);
}

CATCH_TEST_CASE(
    "Batch search retains the scored vector through translation", "[concurrent][slot_epoch]"
) {
    const std::array<size_t, 3> ids{100, 101, 102};
    ConcurrentData data(3, 1);
    for (size_t i = 0; i < ids.size(); ++i) {
        const std::array row{10.0f * i};
        data.set_datum(i, std::span(row));
    }
    std::function<void()> after_job;
    const auto build = svs::index::vamana::VamanaBuildParameters{1.2f, 4, 8, 16, 4, true};
    ConcurrentIndex index(
        build,
        std::move(data),
        ids,
        Distance{},
        InlinePool{&after_job, std::this_thread::get_id()}
    );
    const size_t slot = index.entry_point() == 0 ? 1 : 0;
    const auto query = make_dataset({10.0f * slot}, 1);
    svs::QueryResult<size_t> result(1, 1);

    std::promise<void> deletion_finished;
    std::future<std::vector<size_t>> replacement;
    after_job = [&] {
        replacement = std::async(std::launch::async, [&] {
            const std::array target{ids[slot]};
            index.delete_entries(target);
            deletion_finished.set_value();
            index.consolidate(target);
            return index.add_points(
                make_dataset({1000.0f}, 1), std::array<size_t, 1>{200}, true
            );
        });
        deletion_finished.get_future().wait();
        replacement.wait_for(std::chrono::milliseconds(250));
    };
    index.search(result.view(), query.cview(), index.get_search_parameters());
    CATCH_REQUIRE(replacement.valid());
    CATCH_REQUIRE(replacement.get() == std::vector<size_t>{slot});
    CATCH_REQUIRE(result.index(0, 0) == ids[slot]);
    CATCH_REQUIRE(result.distance(0, 0) == 0.0f);
}

CATCH_TEST_CASE(
    "Concurrent exhaustive search ranks live external IDs after mutation",
    "[concurrent][exhaustive]"
) {
    const std::vector<float> rows{0, 4, 11, 21, 38, 60};
    const std::vector<size_t> ids{4, 1, 5, 0, 2, 3};
    auto index = build_index(rows, 1, ids, 2);
    const auto queries = make_dataset({9, 39}, 1);
    std::unordered_set<size_t> live(ids.begin(), ids.end());
    std::vector<float> coordinate(ids.size());
    for (size_t i = 0; i < ids.size(); ++i)
        coordinate[ids[i]] = rows[i];

    auto check = [&]<typename I>() {
        const size_t k = 5;
        svs::QueryResult<I> out(2, k);
        index->exhaustive_search(queries.cview(), k, out.view());
        auto truth = ground_truth(coordinate, live, {9, 39}, 1, k);
        for (size_t q = 0; q < 2; ++q) {
            for (size_t j = 0; j < truth[q].size(); ++j) {
                const auto id = truth[q][j];
                CATCH_REQUIRE(out.index(q, j) == id);
                const float delta = queries.get_datum(q)[0] - coordinate[id];
                CATCH_REQUIRE(out.distance(q, j) == delta * delta);
            }
            for (size_t j = truth[q].size(); j < k; ++j)
                CATCH_REQUIRE(out.index(q, j) == std::numeric_limits<I>::max());
        }
    };
    check.template operator()<size_t>();
    const std::array<size_t, 2> removed{1, 2};
    CATCH_REQUIRE(index->delete_entries(removed) == removed.size());
    for (auto id : removed)
        live.erase(id);
    check.template operator()<size_t>();
    index->consolidate();
    index->compact();
    check.template operator()<uint32_t>();
    const auto narrow_marker = std::numeric_limits<uint32_t>::max();
    if constexpr (sizeof(size_t) > sizeof(uint32_t)) {
        CATCH_REQUIRE(
            index->replace_external_id(5, narrow_marker) == cc::ReplaceExternalIdResult::Ok
        );
        svs::QueryResult<uint32_t> narrow(2, 5);
        CATCH_REQUIRE_THROWS_AS(
            index->exhaustive_search(queries.cview(), 5, narrow.view()), svs::ANNException
        );
    }
    const auto wrong_dimensions = make_dataset({1, 2}, 2);
    svs::QueryResult<size_t> single(1, 1);
    CATCH_REQUIRE_THROWS_AS(
        index->exhaustive_search(wrong_dimensions.cview(), 1, single.view()),
        svs::ANNException
    );
    CATCH_REQUIRE_THROWS_AS(
        index->exhaustive_search(queries.cview(), 1, single.view()), svs::ANNException
    );
    svs::QueryResult<size_t> empty(2, 0);
    index->exhaustive_search(queries.cview(), 0, empty.view());
    CATCH_REQUIRE_THROWS_AS(
        index->exhaustive_search(queries.cview(), 1, empty.view()), svs::ANNException
    );
}

CATCH_TEST_CASE("Flat scan finishes when its dataset grows", "[concurrent][exhaustive]") {
    cc::SegmentedBlockedData<float> data(1, 1);
    const auto queries = make_dataset({1}, 1);
    data.set_datum(0, queries.get_datum(0));
    std::function<void()> after_job;
    auto flat = svs::index::flat::temporary_flat_index(
        data,
        svs::distance::DistanceL2{},
        InlinePool{&after_job, std::this_thread::get_id()}
    );
    after_job = [&] { data.resize(2); };
    // Bound the old loop: it kept polling after reaching its original stop.
    size_t polls = 0;
    const size_t poll_limit = 16;
    svs::QueryResult<size_t> out(1, 1);
    flat.search(out.view(), queries.cview(), flat.get_search_parameters(), [&] {
        return ++polls == poll_limit;
    });
    CATCH_REQUIRE(data.size() == 2);
    CATCH_REQUIRE(polls < poll_limit);
    CATCH_REQUIRE(out.index(0, 0) == 0);
    CATCH_REQUIRE(out.distance(0, 0) == 0.0f);
}

// Execute each pruning batch on its caller so the test can hold the first cleaner
// after reverse-edge collection and observe the second cleaner's actual edge update.
namespace {
struct CleanupTestPool {
    static inline thread_local std::function<void()> before_batch, after_batch;
    size_t size() const { return 1; }
    void parallel_for(std::function<void(size_t)> run, size_t n) {
        if (before_batch)
            std::exchange(before_batch, {})();
        for (size_t i = 0; i < n; ++i)
            run(i);
        if (after_batch)
            after_batch();
    }
};
} // namespace

CATCH_TEST_CASE(
    "Independent graph cleanup progresses while another cleaner is paused",
    "[concurrent][cleanup_progress]"
) {
    const std::array<size_t, 4> ids{100, 101, 102, 103};
    Idx second_source = 2;
    std::vector<size_t> targets{ids[3]};
    CATCH_SECTION("Disjoint targets") {}
    CATCH_SECTION("One target already being cleaned") { targets.push_back(ids[1]); }
    CATCH_SECTION("Both targets have a common incoming source") { second_source = 0; }

    ConcurrentGraph graph(4, 3);
    graph.add_edge(0, 1);
    graph.add_edge(second_source, 3);
    if (second_source == 0)
        graph.add_edge(0, 2);
    ConcurrentData data(4, 1);
    for (size_t i = 0; i < ids.size(); ++i) {
        // Keep the live neighbor nearest to the source so heuristic pruning
        // selects it even while the other cleaner's target is still present.
        const std::array row{i == 2 ? 0.25f : static_cast<float>(i)};
        data.set_datum(i, std::span(row));
    }
    ConcurrentIndex index(
        std::move(graph), std::move(data), Idx{0}, Distance{}, ids, CleanupTestPool{}
    );
    index.set_max_candidates(8);
    index.set_prune_to(3);
    CATCH_REQUIRE(index.delete_entries(std::array{ids[1], ids[3]}) == 2);

    using namespace std::chrono_literals;
    CATCH_CAPTURE(targets);
    std::promise<void> collected, resume, started, pruned;
    auto resume_signal = resume.get_future();
    std::future<size_t> first, second;
    // Release the first worker even if an assertion or thread launch fails.
    auto release =
        svs::lib::make_dismissable_scope_guard([&]() noexcept { resume.set_value(); });
    first = std::async(std::launch::async, [&] {
        CleanupTestPool::before_batch = [&] {
            collected.set_value();
            resume_signal.wait();
        };
        return index.consolidate(std::array{ids[1]});
    });
    CATCH_REQUIRE(collected.get_future().wait_for(5s) == std::future_status::ready);
    second = std::async(std::launch::async, [&] {
        bool signaled = false;
        CleanupTestPool::after_batch = [&] {
            const auto edges = index.view_graph().get_node(second_source);
            if (!signaled && std::find(edges.begin(), edges.end(), Idx{3}) == edges.end()) {
                signaled = true;
                pruned.set_value();
            }
        };
        started.set_value();
        return index.consolidate(targets);
    });
    CATCH_REQUIRE(started.get_future().wait_for(5s) == std::future_status::ready);
    const auto progress = pruned.get_future().wait_for(5s);
    // A still owns the reverse-edge work for slot 1, whose incoming edge remains.
    const bool retained = index.is_deleted(1);
    release.dismiss();
    resume.set_value();
    const size_t first_count = first.get();
    const size_t second_count = second.get();
    CATCH_CHECK(first_count == 1);
    CATCH_CHECK(second_count == 1);
    CATCH_CHECK(retained);
    const auto first_edges = index.view_graph().get_node(0);
    if (second_source == 0) {
        CATCH_REQUIRE(first_edges.size() == 1);
        CATCH_CHECK(*first_edges.begin() == 2);
    } else {
        CATCH_CHECK(first_edges.size() == 0);
    }
    CATCH_CHECK(index.view_graph().get_node(2).size() == 0);
    CATCH_CHECK(progress == std::future_status::ready);
    CATCH_CHECK(index.has_id(ids[0]));
    CATCH_CHECK(index.has_id(ids[2]));
    const auto reused = index.add_points(
        make_dataset({10.0f, 30.0f}, 1), std::array<size_t, 2>{201, 203}, true
    );
    CATCH_CHECK(reused == std::vector<size_t>{1, 3});
}

CATCH_TEST_CASE(
    "Failed cleanup preserves incoming edges for retry", "[concurrent][cleanup_progress]"
) {
    ConcurrentGraph graph(2, 3);
    graph.add_edge(0, 1);
    ConcurrentData data(2, 1);
    const std::array rows{0.0f, 1.0f};
    data.set_datum(0, std::span(rows).first<1>());
    data.set_datum(1, std::span(rows).last<1>());
    const std::array<size_t, 2> ids{100, 101};
    ConcurrentIndex index(
        std::move(graph), std::move(data), Idx{0}, Distance{}, ids, CleanupTestPool{}
    );
    index.set_max_candidates(8);
    index.set_prune_to(3);
    const std::array target{ids[1]};
    CATCH_REQUIRE(index.delete_entries(target) == 1);
    CleanupTestPool::before_batch = [] { throw std::runtime_error("pruning interrupted"); };
    auto clear_callback =
        svs::lib::make_scope_guard([]() noexcept { CleanupTestPool::before_batch = {}; });
    CATCH_REQUIRE_THROWS_AS(index.consolidate(target), std::runtime_error);
    CATCH_CHECK(index.is_deleted(1));
    CATCH_CHECK(index.view_graph().get_node(0).size() == 1);
    const auto before_retry =
        index.add_points(make_dataset({2.0f}, 1), std::array<size_t, 1>{102}, true);
    CATCH_CHECK(before_retry == std::vector<size_t>{2});
    CATCH_REQUIRE(index.consolidate(target) == 1);
    const auto edges = index.view_graph().get_node(0);
    CATCH_CHECK(std::find(edges.begin(), edges.end(), Idx{1}) == edges.end());
    const auto after_retry =
        index.add_points(make_dataset({3.0f}, 1), std::array<size_t, 1>{103}, true);
    CATCH_CHECK(after_retry == std::vector<size_t>{1});
}

// A filtered search reads the label of every candidate while writers insert, delete and
// relabel. The filter passes even labels and the relabeler keeps flipping entries between
// an even and an odd label, so an entry accepted under a label it has since lost must not
// come back under the new one.
CATCH_TEST_CASE(
    "Concurrent MutableVamanaIndex filtered search during mutation", "[concurrent][index]"
) {
    const size_t total = kInitialPoints + kIncrementalPoints;
    auto base = random_vectors(total, kDim, 1357);

    std::vector<size_t> initial_ids(kInitialPoints);
    std::iota(initial_ids.begin(), initial_ids.end(), 0);
    auto initial_slice = std::vector<float>(
        base.begin(), base.begin() + static_cast<long>(kInitialPoints * kDim)
    );
    auto index = build_index(initial_slice, kDim, initial_ids, kBuildThreads);

    auto sp = index->get_search_parameters();
    sp.buffer_config({100});

    auto queries_raw = random_vectors(kNumQueries, kDim, 2468);
    auto queries = make_dataset(queries_raw, kDim);

    const auto passes = [](size_t id) { return id % 2 == 0; };
    const auto never_cancel = svs::lib::Returns(svs::lib::Const<false>());
    // Odd, and past every label the writer inserts.
    const size_t relabel_offset = 2 * total + 1;
    // The relabeler owns the labels with residue 0 modulo this stride.
    constexpr size_t kStride = 40;
    // What a filtered search writes to the result slots it could not fill.
    constexpr auto padding = svs::type_traits::
        sentinel_v<svs::Neighbor<size_t>, svs::distance::compare_t<Distance>>;

    std::atomic<bool> writer_done{false};
    std::atomic<size_t> searches_completed{0};
    std::atomic<size_t> filter_violations{0};
    std::atomic<size_t> bad_padding{0};
    std::atomic<size_t> duplicate_ids{0};
    std::atomic<size_t> failed_relabels{0};
    std::atomic<size_t> exceptions{0};

    std::thread writer{[&] {
        try {
            constexpr size_t kBatch = 250;
            for (size_t offset = 0; offset < kIncrementalPoints; offset += kBatch) {
                const size_t n = std::min(kBatch, kIncrementalPoints - offset);
                add_batch(*index, base, kInitialPoints + offset, n);

                // Retire passing labels: an even residue, never the relabeler's.
                const size_t residue = 2 * ((offset / kBatch) % (kStride / 2 - 1) + 1);
                std::vector<size_t> to_delete;
                for (size_t id = residue; id < kInitialPoints; id += kStride) {
                    to_delete.push_back(id);
                }
                index->delete_entries(to_delete);
            }
        } catch (const std::exception& e) {
            CATCH_WARN("writer threw: " << e.what());
            exceptions.fetch_add(1);
        }
        writer_done.store(true);
    }};

    std::thread relabeler{[&] {
        try {
            // Stop only after an even number of passes, so every entry ends under its
            // original label.
            bool flipped = false;
            while (!writer_done.load() || flipped) {
                for (size_t id = 0; id < kInitialPoints; id += kStride) {
                    const size_t from = flipped ? id + relabel_offset : id;
                    const size_t to = flipped ? id : id + relabel_offset;
                    if (index->replace_external_id(from, to) !=
                        cc::ReplaceExternalIdResult::Ok) {
                        failed_relabels.fetch_add(1, std::memory_order_relaxed);
                    }
                }
                flipped = !flipped;
                std::this_thread::yield();
            }
        } catch (const std::exception& e) {
            CATCH_WARN("relabeler threw: " << e.what());
            exceptions.fetch_add(1);
        }
    }};

    auto searcher = [&] {
        try {
            auto results = svs::QueryResult<size_t>{kNumQueries, kNumNeighbors};
            std::unordered_set<size_t> seen_ids;
            while (!writer_done.load(std::memory_order_relaxed)) {
                index->search(results.view(), queries, sp, never_cancel, passes);
                for (size_t q = 0; q < kNumQueries; ++q) {
                    seen_ids.clear();
                    for (size_t j = 0; j < kNumNeighbors; ++j) {
                        const size_t id = results.index(q, j);
                        // A relabel caught by the final re-check leaves padding anywhere
                        // in the row, not only at its end.
                        if (id == padding.id()) {
                            if (results.distance(q, j) != padding.distance()) {
                                bad_padding.fetch_add(1, std::memory_order_relaxed);
                            }
                            continue;
                        }
                        if (!passes(id)) {
                            filter_violations.fetch_add(1, std::memory_order_relaxed);
                        }
                        if (!seen_ids.insert(id).second) {
                            duplicate_ids.fetch_add(1, std::memory_order_relaxed);
                        }
                    }
                }
                searches_completed.fetch_add(1, std::memory_order_relaxed);
                // A batch search holds the index's thread pool for its whole duration and
                // `add_points` needs it too: step aside so the writer is not starved.
                std::this_thread::sleep_for(std::chrono::microseconds(200));
            }
        } catch (const std::exception& e) {
            CATCH_WARN("searcher threw: " << e.what());
            exceptions.fetch_add(1);
        }
    };

    std::vector<std::thread> searchers;
    for (int i = 0; i < 2; ++i) {
        searchers.emplace_back(searcher);
    }
    writer.join();
    relabeler.join();
    for (auto& t : searchers) {
        t.join();
    }

    CATCH_INFO("filtered searches completed: " << searches_completed.load());
    CATCH_REQUIRE(exceptions.load() == 0);
    CATCH_REQUIRE(failed_relabels.load() == 0);
    CATCH_REQUIRE(filter_violations.load() == 0);
    CATCH_REQUIRE(bad_padding.load() == 0);
    CATCH_REQUIRE(duplicate_ids.load() == 0);
    CATCH_REQUIRE(searches_completed.load() > 0);

    // Quiescent again, the filtered search must still find the passing neighbors.
    std::unordered_set<size_t> live;
    index->on_ids([&](size_t id) {
        if (passes(id)) {
            live.insert(id);
        }
    });
    auto truth = ground_truth(base, live, queries_raw, kDim, kNumNeighbors);
    auto results = svs::QueryResult<size_t>{kNumQueries, kNumNeighbors};
    index->search(results.view(), queries, sp, never_cancel, passes);
    const double recall = recall_at_k(results, truth);
    CATCH_INFO("post-mutation filtered recall@" << kNumNeighbors << " = " << recall);
    CATCH_REQUIRE(recall > 0.85);
}

// A range search returns rows of any length, translated and filtered again after the
// search itself. The writers are those of the filtered search test above; the rows must
// stay well formed and must not bring back what was deleted before the search began.
CATCH_TEST_CASE(
    "Concurrent MutableVamanaIndex range search during mutation", "[concurrent][index]"
) {
    using RangeResults = svs::RangeQueryResult<size_t>;
    const size_t total = kInitialPoints + kIncrementalPoints;
    auto base = random_vectors(total, kDim, 97531);

    std::vector<size_t> initial_ids(kInitialPoints);
    std::iota(initial_ids.begin(), initial_ids.end(), 0);
    auto initial_slice = std::vector<float>(
        base.begin(), base.begin() + static_cast<long>(kInitialPoints * kDim)
    );
    auto index = build_index(initial_slice, kDim, initial_ids, kBuildThreads);

    auto sp = index->get_search_parameters();
    sp.buffer_config({50});
    const size_t unlimited = svs::index::vamana::no_result_limit;

    auto queries_raw = random_vectors(kNumQueries, kDim, 8642);
    auto queries = make_dataset(queries_raw, kDim);

    const auto passes = [](size_t id) { return id % 2 == 0; };
    const auto never_cancel = svs::lib::Returns(svs::lib::Const<false>());
    // Odd, and past every label the writer inserts.
    const size_t relabel_offset = 2 * total + 1;
    // The relabeler owns the labels with residue 0 modulo this stride.
    constexpr size_t kStride = 40;

    auto distance_to = [&](size_t q, size_t id) {
        float d = 0;
        for (size_t j = 0; j < kDim; ++j) {
            const float diff = queries_raw[q * kDim + j] - base[id * kDim + j];
            d += diff * diff;
        }
        return d;
    };
    // About twice the search window of passing neighbors for the first query.
    auto first_distances = std::vector<float>{};
    for (size_t id = 0; id < kInitialPoints; id += 2) {
        first_distances.push_back(distance_to(0, id));
    }
    std::nth_element(
        first_distances.begin(), first_distances.begin() + 100, first_distances.end()
    );
    const float radius = first_distances[100];

    std::atomic<bool> writer_done{false};
    std::atomic<size_t> deleted_residues{0};
    std::atomic<size_t> searches_completed{0};
    std::atomic<size_t> incomplete_searches{0};
    std::atomic<size_t> filter_violations{0};
    std::atomic<size_t> outside_radius{0};
    std::atomic<size_t> unsorted{0};
    std::atomic<size_t> duplicate_ids{0};
    std::atomic<size_t> deleted_returned{0};
    std::atomic<size_t> failed_relabels{0};
    std::atomic<size_t> exceptions{0};

    std::thread writer{[&] {
        try {
            constexpr size_t kBatch = 250;
            for (size_t offset = 0; offset < kIncrementalPoints; offset += kBatch) {
                const size_t n = std::min(kBatch, kIncrementalPoints - offset);
                add_batch(*index, base, kInitialPoints + offset, n);

                // Retire passing labels: the next even residue, never the relabeler's.
                const size_t residue = 2 * (deleted_residues.load() + 1);
                if (residue >= kStride) {
                    continue;
                }
                std::vector<size_t> to_delete;
                for (size_t id = residue; id < kInitialPoints; id += kStride) {
                    to_delete.push_back(id);
                }
                index->delete_entries(to_delete);
                deleted_residues.fetch_add(1);
            }
        } catch (const std::exception& e) {
            CATCH_WARN("writer threw: " << e.what());
            exceptions.fetch_add(1);
        }
        writer_done.store(true);
    }};

    std::thread relabeler{[&] {
        try {
            // Stop only after an even number of passes, so every entry ends under its
            // original label.
            bool flipped = false;
            while (!writer_done.load() || flipped) {
                for (size_t id = 0; id < kInitialPoints; id += kStride) {
                    const size_t from = flipped ? id + relabel_offset : id;
                    const size_t to = flipped ? id : id + relabel_offset;
                    if (index->replace_external_id(from, to) !=
                        cc::ReplaceExternalIdResult::Ok) {
                        failed_relabels.fetch_add(1, std::memory_order_relaxed);
                    }
                }
                flipped = !flipped;
                std::this_thread::yield();
            }
        } catch (const std::exception& e) {
            CATCH_WARN("relabeler threw: " << e.what());
            exceptions.fetch_add(1);
        }
    }};

    auto searcher = [&] {
        try {
            auto results = RangeResults{};
            std::unordered_set<size_t> seen_ids;
            while (!writer_done.load(std::memory_order_relaxed)) {
                // Residues deleted before the search began, as `2, 4, ..., 2 * count`.
                const size_t deleted_before = deleted_residues.load();
                if (!index->range_search(
                        results, queries, radius, unlimited, sp, never_cancel, passes
                    )) {
                    incomplete_searches.fetch_add(1, std::memory_order_relaxed);
                }
                for (size_t q = 0; q < results.n_queries(); ++q) {
                    seen_ids.clear();
                    float previous = 0.0f;
                    for (size_t j = 0; j < results.n_neighbors(q); ++j) {
                        const size_t id = results.index(q, j);
                        const float distance = results.distance(q, j);
                        const size_t residue = id % kStride;
                        if (!passes(id)) {
                            filter_violations.fetch_add(1, std::memory_order_relaxed);
                        }
                        if (!(distance < radius)) {
                            outside_radius.fetch_add(1, std::memory_order_relaxed);
                        }
                        if (distance < previous) {
                            unsorted.fetch_add(1, std::memory_order_relaxed);
                        }
                        previous = distance;
                        if (!seen_ids.insert(id).second) {
                            duplicate_ids.fetch_add(1, std::memory_order_relaxed);
                        }
                        if (id < kInitialPoints && residue != 0 &&
                            residue <= 2 * deleted_before) {
                            deleted_returned.fetch_add(1, std::memory_order_relaxed);
                        }
                    }
                }
                searches_completed.fetch_add(1, std::memory_order_relaxed);
                // As above: step aside so the writer is not starved of the thread pool.
                std::this_thread::sleep_for(std::chrono::microseconds(200));
            }
        } catch (const std::exception& e) {
            CATCH_WARN("searcher threw: " << e.what());
            exceptions.fetch_add(1);
        }
    };

    std::vector<std::thread> searchers;
    for (int i = 0; i < 2; ++i) {
        searchers.emplace_back(searcher);
    }
    writer.join();
    relabeler.join();
    for (auto& t : searchers) {
        t.join();
    }

    CATCH_INFO("range searches completed: " << searches_completed.load());
    CATCH_REQUIRE(exceptions.load() == 0);
    CATCH_REQUIRE(failed_relabels.load() == 0);
    CATCH_REQUIRE(incomplete_searches.load() == 0);
    CATCH_REQUIRE(filter_violations.load() == 0);
    CATCH_REQUIRE(outside_radius.load() == 0);
    CATCH_REQUIRE(unsorted.load() == 0);
    CATCH_REQUIRE(duplicate_ids.load() == 0);
    CATCH_REQUIRE(deleted_returned.load() == 0);
    CATCH_REQUIRE(searches_completed.load() > 0);

    // Quiescent again, the range search must still find the passing neighbors.
    std::unordered_set<size_t> live;
    index->on_ids([&](size_t id) {
        if (passes(id)) {
            live.insert(id);
        }
    });
    auto results = RangeResults{};
    CATCH_REQUIRE(
        index->range_search(results, queries, radius, unlimited, sp, never_cancel, passes)
    );
    size_t hits = 0;
    size_t expected = 0;
    size_t longest = 0;
    for (size_t q = 0; q < kNumQueries; ++q) {
        for (size_t id : live) {
            expected += distance_to(q, id) < radius;
        }
        for (size_t id : results.indices(q)) {
            hits += live.contains(id) && distance_to(q, id) < radius;
        }
        longest = std::max(longest, results.n_neighbors(q));
    }
    const double recall = static_cast<double>(hits) / static_cast<double>(expected);
    CATCH_INFO("post-mutation range recall = " << recall << " of " << expected);
    // The search went on past its window.
    CATCH_REQUIRE(longest > sp.buffer_config_.get_search_window_size());
    CATCH_REQUIRE(recall > 0.85);
}
