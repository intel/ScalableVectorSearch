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

#include <algorithm>
#include <map>
#include <set>
using Row = std::array<float, 3>;
Row transform(Row p, bool moved) {
    if (!moved)
        return p;
    return {32 - p[2], p[0] - 16, p[1] + 5};
}
float squared(const Row& a, const Row& b) {
    float total = 0;
    for (size_t k = 0; k < a.size(); ++k)
        total += (a[k] - b[k]) * (a[k] - b[k]);
    return total;
}
using Trace = std::vector<float>;
Trace run(unsigned seed, bool moved) {
    std::mt19937 rng(seed);
    constexpr size_t n = 24;
    std::vector<size_t> ids;
    cc::SegmentedBlockedData<float> data(n, 3);
    std::map<size_t, Row> original;
    for (size_t i = 0; i < n; ++i) {
        Row v;
        for (auto& f : v)
            f = float(int(rng() % 17) - 8);
        if (i % 5 == 1)
            v = original.at(100 + i - 1); // distance ties
        ids.push_back(100 + i);
        original[100 + i] = v;
        const Row physical = transform(v, moved);
        data.set_datum(i, std::span(physical));
    }
    Index idx(
        svs::index::vamana::VamanaBuildParameters{1.2f, 8, 16, 32, 8, true},
        std::move(data),
        ids,
        svs::distance::DistanceL2{},
        Pool{}
    );
    Trace trace;
    auto check = [&] {
        auto listed = idx.external_ids();
        std::sort(listed.begin(), listed.end());
        std::vector<size_t> expected;
        for (const auto& [id, v] : original)
            expected.push_back(id);
        if (listed != expected || idx.size() != expected.size())
            throw std::runtime_error("live IDs");
        for (unsigned q = 0; q < 8; ++q) {
            const Row logical{float(int(q) - 4), 1, float(q % 3)};
            const Row physical = transform(logical, moved);
            svs::data::SimpleData<float> query(1, 3);
            query.set_datum(0, std::span(physical));
            std::vector<float> oracle;
            for (const auto& [id, v] : original) {
                const float d = squared(logical, v);
                oracle.push_back(d);
                auto measured = idx.get_distance(id, std::span<const float>(physical));
                trace.push_back(measured);
                if (measured != d)
                    throw std::runtime_error("stored coordinate");
            }
            std::sort(oracle.begin(), oracle.end());
            constexpr size_t k = 4;
            svs::QueryResult<size_t> out(1, k);
            for (bool exact : {true, false}) {
                if (exact)
                    idx.exhaustive_search(query.cview(), k, out.view());
                else
                    idx.search(out.view(), query.cview(), idx.get_search_parameters());
                std::set<size_t> seen;
                for (size_t j = 0; j < k; ++j) {
                    const auto id = out.index(0, j);
                    if (!seen.insert(id).second || !original.contains(id) ||
                        out.distance(0, j) != squared(logical, original.at(id)))
                        throw std::runtime_error("neighbor identity or distance");
                    if (exact) {
                        if (out.distance(0, j) != oracle[j])
                            throw std::runtime_error("exact ranking");
                        trace.push_back(out.distance(0, j));
                    }
                }
            }
        }
    };
    check();
    for (size_t i = 0; i < n; i += 3) {
        auto old = ids[i];
        ids[i] += 1000;
        if (idx.replace_external_id(old, ids[i]) != cc::ReplaceExternalIdResult::Ok)
            throw std::runtime_error("rename");
        original[ids[i]] = original.at(old);
        original.erase(old);
    }
    check();
    std::vector<size_t> removed;
    for (size_t i = 0; i < n; i += 4) {
        removed.push_back(ids[i]);
        original.erase(ids[i]);
    }
    if (idx.delete_entries(removed) != removed.size())
        throw std::runtime_error("delete");
    check();
    idx.consolidate();
    check();
    idx.compact();
    check();
    return trace;
}
int main() {
    for (unsigned seed = 1; seed <= 64; ++seed) {
        const Trace plain = run(seed, false), transformed = run(seed, true);
        if (plain != transformed)
            return 1;
    }
    std::cout << "64 paired datasets, 5 checkpoints, 8 queries per layout passed\n";
}
