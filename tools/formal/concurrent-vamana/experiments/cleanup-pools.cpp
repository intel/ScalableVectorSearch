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

#include "svs/concurrent/dynamic_index.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <barrier>
#include <chrono>
#include <iostream>
#include <numeric>
#include <thread>

namespace cc = svs::index::vamana::concurrent;
using Data = cc::SegmentedBlockedData<float>;
using Graph = cc::graphs::SimpleBlockedGraph<uint32_t>;
using Distance = svs::distance::DistanceL2;
using Index = cc::MutableVamanaIndex<Graph, Data, Distance>;
using Clock = std::chrono::steady_clock;

struct InlinePool {
    size_t size() const { return 1; }
    void parallel_for(std::function<void(size_t)> job, size_t n) {
        for (size_t i = 0; i < n; ++i)
            job(i);
    }
};

template <typename Pool>
void run(const char* pool_name, Pool pool, size_t workers, size_t replicate) {
    constexpr size_t groups = 4096;
    constexpr size_t batch = 16;
    constexpr size_t rows = 2 * groups + 1;
    Graph graph(rows, 4);
    Data data(rows, 1);
    std::vector<size_t> ids(rows);
    std::iota(ids.begin(), ids.end(), 0);
    std::vector<size_t> targets;
    for (size_t i = 0; i < rows; ++i) {
        const std::array point{static_cast<float>(i)};
        data.set_datum(i, std::span(point));
    }
    graph.add_edge(0, 1);
    for (size_t g = 0; g < groups; ++g) {
        const uint32_t src = 2 * g + 1;
        graph.add_edge(src, src + 1);
        graph.add_edge(src, g + 1 == groups ? 0 : src + 2);
        targets.push_back(src + 1);
    }
    Index index(
        std::move(graph), std::move(data), uint32_t{0}, Distance{}, ids, std::move(pool)
    );
    index.set_max_candidates(8);
    index.set_prune_to(4);
    if (index.delete_entries(targets) != groups)
        throw std::runtime_error("delete count");

    std::barrier ready(workers + 2);
    std::atomic<size_t> reclaimed{0};
    std::atomic<bool> done{false};
    std::vector<double> latencies;
    std::thread reader([&] {
        svs::data::SimpleData<float> query(1, 1);
        const std::array point{1.0f};
        query.set_datum(0, std::span(point));
        svs::QueryResult<size_t> result(1, 1);
        auto params = index.get_search_parameters();
        ready.arrive_and_wait();
        do {
            const auto start = Clock::now();
            index.search(result.view(), query.cview(), params);
            latencies.push_back(
                std::chrono::duration<double, std::micro>(Clock::now() - start).count()
            );
        } while (!done.load(std::memory_order_relaxed));
    });
    std::vector<std::thread> cleaners;
    for (size_t w = 0; w < workers; ++w) {
        cleaners.emplace_back([&, w] {
            ready.arrive_and_wait();
            for (size_t start = w * batch; start < groups; start += workers * batch) {
                reclaimed.fetch_add(
                    index.consolidate(std::span(targets).subspan(start, batch)),
                    std::memory_order_relaxed
                );
            }
        });
    }
    const auto start = Clock::now();
    ready.arrive_and_wait();
    for (auto& cleaner : cleaners)
        cleaner.join();
    const auto seconds = std::chrono::duration<double>(Clock::now() - start).count();
    done.store(true, std::memory_order_relaxed);
    reader.join();
    if (reclaimed != groups ||
        std::any_of(targets.begin(), targets.end(), [&](size_t slot) {
            return index.is_deleted(slot);
        })) {
        throw std::runtime_error("reclamation incomplete");
    }
    std::sort(latencies.begin(), latencies.end());
    std::cout << pool_name << ' ' << workers << ' ' << replicate << ' ' << groups / seconds
              << ' ' << latencies[(latencies.size() * 99 - 1) / 100] << ' '
              << latencies.size() << std::endl;
}

int main() {
    std::cout << "pool cleaners replicate slots_per_sec search_p99_us search_samples\n";
    for (size_t replicate = 1; replicate <= 3; ++replicate) {
        for (size_t workers : {1, 2, 4, 8}) {
            run("native", size_t{4}, workers, replicate);
            run("inline", InlinePool{}, workers, replicate);
        }
    }
}
