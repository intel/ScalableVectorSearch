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
#include <future>
#include <map>
#include <random>
#include <set>

#include <array>
#include <cassert>
#include <functional>
#include <iostream>
#include <thread>
#include <utility>

struct InlinePool {
    size_t size() const { return 1; }
    void parallel_for(std::function<void(size_t)> task, size_t size) {
        for (size_t i = 0; i < size; ++i)
            task(i);
    }
};

void history(unsigned seed) {
    namespace cc = svs::index::vamana::concurrent;
    using Index = cc::MutableVamanaIndex<
        cc::graphs::SimpleBlockedGraph<uint32_t>,
        cc::SegmentedBlockedData<float>,
        svs::distance::DistanceL2>;

    cc::SegmentedBlockedData<float> data(3, 1);
    for (size_t i = 0; i < 3; ++i) {
        const std::array row{10.0f * i};
        data.set_datum(i, std::span(row));
    }
    const std::array<size_t, 3> ids{100, 101, 102};
    const auto build = svs::index::vamana::VamanaBuildParameters{1.2f, 4, 8, 16, 4, true};
    Index index(build, std::move(data), ids, svs::distance::DistanceL2{}, InlinePool{});

    std::map<size_t, float> live{{100, 0}, {101, 10}, {102, 20}};
    std::set<size_t> tombstones;
    std::mt19937 rng(seed);
    for (size_t step = 0; step < 100; ++step) {
        const size_t id = 101 + rng() % 7;
        const size_t other = 101 + rng() % 7;
        const std::array<size_t, 1> one{id};
        auto check = [&](bool ok, const char* property) {
            if (!ok)
                throw std::runtime_error(
                    std::to_string(seed) + "/" + std::to_string(step) + " " + property
                );
        };
        switch (rng() % 5) {
            case 0:
                if (!live.contains(id)) {
                    svs::data::SimpleData<float> point(1, 1);
                    std::array<float, 1> row{static_cast<float>(1 + rng() % 64)};
                    point.set_datum(0, std::span(row));
                    index.add_points(point, one, true);
                    live.emplace(id, row[0]);
                    tombstones.erase(id);
                }
                break;
            case 1:
                if (live.contains(id))
                    tombstones.insert(id);
                check(index.delete_entries(one) == live.erase(id), "delete count");
                break;
            case 2:
                index.consolidate();
                tombstones.clear();
                break;
            case 3:
                index.compact();
                tombstones.clear();
                break;
            case 4:
                if (live.contains(id) && !live.contains(other)) {
                    auto result = index.replace_external_id(id, other);
                    if (tombstones.contains(other)) {
                        check(
                            result == cc::ReplaceExternalIdResult::NewIdExists,
                            "tombstone rename"
                        );
                        break;
                    }
                    check(result == cc::ReplaceExternalIdResult::Ok, "rename");
                    live[other] = live.at(id);
                    live.erase(id);
                }
                break;
        }
        auto observed = index.external_ids();
        std::sort(observed.begin(), observed.end());
        std::vector<size_t> wanted;
        for (auto [k, v] : live)
            wanted.push_back(k);
        check(observed == wanted && live.size() == index.size(), "live IDs and size");
        svs::data::SimpleData<float> queries(1, 1);
        std::array<float, 1> query{static_cast<float>(rng() % 65)};
        queries.set_datum(0, std::span(query));
        svs::QueryResult<size_t> out(1, 1);
        index.search(out.view(), queries.cview(), index.get_search_parameters());
        check(live.contains(out.index(0, 0)), "returned ID");
        float diff = query[0] - live.at(out.index(0, 0));
        check(diff * diff == out.distance(0, 0), "distance against reference");
    }
}
int main() {
    for (unsigned seed = 1; seed <= 32; ++seed)
        history(seed);
    std::cout << "32 histories x 100 steps passed\n";
}
