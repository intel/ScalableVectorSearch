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
#include <array>
#include <atomic>
#include <barrier>
#include <iostream>
#include <random>
#include <thread>

namespace cc = svs::index::vamana::concurrent;
using Index = cc::MutableVamanaIndex<
    cc::graphs::SimpleBlockedGraph<uint32_t>,
    cc::SegmentedBlockedData<float>,
    svs::distance::DistanceL2>;
struct Pool {
    size_t size() const { return 1; }
    void parallel_for(std::function<void(size_t)> task, size_t n) {
        for (size_t i = 0; i < n; ++i)
            task(i);
    }
};

struct Call {
    unsigned op, key, begin, end;
    int result;
};
int main(int argc, char** argv) {
    const unsigned shard = argc > 1 ? std::stoul(argv[1]) : 0;
    const unsigned shards = argc > 2 ? std::stoul(argv[2]) : 1;
    if (shards == 0 || shard >= shards)
        throw std::invalid_argument("invalid shard");
    std::mt19937 rng(20261211);
    for (unsigned h = 0; h < 1200; ++h) {
        std::array<Call, 9> calls{};
        for (auto& call : calls) {
            call.op = rng() % 4;
            call.key = rng() % 3;
        }
        if (h % 2 == 0) {
            calls[0].op = calls[3].op = 1;
            calls[0].key = calls[3].key = 0;
            calls[6].op = 3;
        }
        if (h % shards != shard)
            continue;
        const std::array<size_t, 3> initial{100, 200, 201};
        cc::SegmentedBlockedData<float> data(3, 1);
        for (size_t i = 0; i < 3; ++i) {
            const std::array val{float(i)};
            data.set_datum(i, std::span(val));
        }
        Index index(
            svs::index::vamana::VamanaBuildParameters{1.2f, 4, 8, 16, 4, true},
            std::move(data),
            initial,
            svs::distance::DistanceL2{},
            Pool{}
        );
        std::atomic<unsigned> stamp{0};
        std::barrier start(3);
        auto worker = [&](unsigned worker_id) {
            for (unsigned t = 0; t < 3; ++t) {
                auto& c = calls[worker_id * 3 + t];
                std::array<size_t, 1> target{200 + c.key};
                svs::data::SimpleData<float> point(1, 1);
                const std::array<float, 1> value{float(5 + c.key)};
                point.set_datum(0, std::span(value));
                start.arrive_and_wait();
                c.begin = stamp++;
                switch (c.op) {
                    case 0:
                        try {
                            c.result = (index.add_points(point, target, true).size() == 1)
                                           ? 1
                                           : -1;
                        } catch (const svs::ANNException& ex) {
                            if (std::string(ex.what()).find("already contains external ID"
                                ) == std::string::npos)
                                throw;
                            c.result = 0;
                        }
                        break;
                    case 1:
                        c.result = int(index.delete_entries(target));
                        break;
                    case 2:
                        c.result = index.has_id(target[0]);
                        break;
                    case 3:
                        c.result = int(index.size());
                        break;
                }
                c.end = stamp++;
            }
        };
        std::thread a(worker, 0), b(worker, 1);
        worker(2);
        a.join();
        b.join();
        unsigned mask = 0;
        for (unsigned key = 0; key < 3; ++key)
            if (index.has_id(200 + key))
                mask |= 1u << key;
        for (const auto& c : calls)
            std::cout << h << ' ' << c.op << ' ' << c.key << ' ' << c.begin << ' ' << c.end
                      << ' ' << c.result << ' ' << mask << ' ' << index.size() << '\n';
    }
}
