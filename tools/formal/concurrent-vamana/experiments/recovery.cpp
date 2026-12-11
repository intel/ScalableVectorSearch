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
#include <iostream>
#include <map>
#include <random>
#include <sstream>

namespace cc = svs::index::vamana::concurrent;
using Graph = cc::graphs::SimpleBlockedGraph<uint32_t>;
using Data = cc::SegmentedBlockedData<float>;
using Distance = svs::distance::DistanceL2;
using Index = cc::MutableVamanaIndex<Graph, Data, Distance>;
using Row = std::array<float, 2>;
using Model = std::map<size_t, Row>;
constexpr size_t absent = std::numeric_limits<size_t>::max();

void require(bool condition, const char* what) {
    if (!condition)
        throw std::runtime_error(what);
}

Index build(Model& model, std::mt19937& rng) {
    Data rows(12, 2);
    std::vector<size_t> ids;
    for (size_t i = 0; i < rows.size(); ++i) {
        size_t id = 100 + i;
        Row row{float(rng() % 20), float(rng() % 20)};
        ids.push_back(id);
        rows.set_datum(i, std::span(row));
        model.emplace(id, row);
    }
    return Index(
        svs::index::vamana::VamanaBuildParameters{1.2f, 8, 16, 32, 8, true},
        std::move(rows),
        ids,
        Distance{},
        size_t{1}
    );
}

void check(Index& index, const Model& model) {
    auto ids = index.external_ids();
    std::sort(ids.begin(), ids.end());
    std::vector<size_t> expected;
    for (const auto& [id, row] : model)
        expected.push_back(id);
    require(ids == expected && index.size() == model.size(), "live IDs");
    for (Row q : {Row{0, 0}, Row{7, 0}, Row{0, 7}}) {
        svs::data::SimpleData<float> query(1, 2);
        query.set_datum(0, std::span(q));
        std::map<size_t, float> distances;
        for (const auto& [id, row] : model) {
            auto dx = q[0] - row[0], dy = q[1] - row[1];
            distances[id] = dx * dx + dy * dy;
            require(
                index.get_distance(id, std::span<const float>(q)) == distances[id],
                "coordinate"
            );
        }
        svs::QueryResult<size_t> out(1, model.size() + 1);
        index.exhaustive_search(query.cview(), out.n_neighbors(), out.view());
        float previous = -1;
        for (size_t j = 0; j < model.size(); ++j) {
            size_t id = out.index(0, j);
            float d = out.distance(0, j);
            require(
                distances.contains(id) && distances.at(id) == d && d >= previous, "ranking"
            );
            distances.erase(id);
            previous = d;
        }
        require(out.index(0, model.size()) == absent, "padding");
    }
}

void add(Index& index, std::vector<size_t> ids) {
    svs::data::SimpleData<float> rows(3, 2);
    for (size_t i = 0; i < 3; ++i) {
        Row row{float(i), float(2 * i)};
        rows.set_datum(i, std::span(row));
    }
    index.add_points(rows, ids, true);
}

void record(Model& model, std::vector<size_t> ids) {
    for (size_t i = 0; i < ids.size(); ++i)
        model[ids[i]] = {float(i), float(2 * i)};
}

void erase(Index& index, Model& model, size_t id) {
    require(index.delete_entries(std::array{id}) == 1, "delete");
    model.erase(id);
}

int main() {
    unsigned observations = 0, failures = 0, roundtrips = 0;
    for (unsigned seed = 0; seed < 32; ++seed) {
        std::mt19937 rng(seed);
        std::cerr << "seed " << seed << std::endl;
        for (unsigned stage = 0; stage < 5; ++stage) {
            Model model;
            auto index = build(model, rng);
            erase(index, model, 101);
            erase(index, model, 105);
            if (stage >= 1)
                index.consolidate();
            if (stage >= 2) {
                add(index, {101, 205, 206});
                record(model, {101, 205, 206});
            }
            if (stage == 4) {
                const auto ids = index.external_ids();
                require(index.delete_entries(ids) == ids.size(), "delete all");
                model.clear();
            }
            if (stage >= 3)
                index.compact();
            if (seed == 0 && stage == 0) {
                Model wrong = model;
                wrong.begin()->second[0] += 1;
                bool detected = false;
                try {
                    check(index, wrong);
                } catch (const std::runtime_error& e) {
                    detected = std::string_view(e.what()) == "coordinate";
                }
                require(detected, "oracle negative control");
            }
            check(index, model);
            ++observations;
            std::stringstream archive;
            index.save(archive);
            auto header = svs::lib::detail::Deserializer::build(archive);
            require(header.is_native(), "archive header");
            auto loaded = cc::auto_dynamic_assemble(
                archive,
                [&] { return Graph::load(archive); },
                [&] { return svs::lib::load_from_stream<Data>(archive); },
                Distance{},
                size_t{1}
            );
            ++roundtrips;
            for (Index* branch : {&index, &loaded}) {
                Model expected = model;
                check(*branch, expected);
                ++observations;
                if (!expected.empty()) {
                    erase(*branch, expected, 103);
                    require(
                        branch->replace_external_id(100, 190) ==
                            cc::ReplaceExternalIdResult::Ok,
                        "rename"
                    );
                    expected[190] = expected.at(100);
                    expected.erase(100);
                }
                branch->consolidate();
                add(*branch, {103, 207, 208});
                record(expected, {103, 207, 208});
                branch->compact();
                check(*branch, expected);
                ++observations;
            }
        }
        for (unsigned fault = 0; fault < 4; ++fault)
            for (unsigned pos = 0; pos < 3; ++pos) {
                Model model;
                auto index = build(model, rng);
                erase(index, model, 101);
                if (seed % 2)
                    index.consolidate();
                std::vector<size_t> corrected{101, 210, 211}, invalid = corrected;
                if (fault == 0)
                    invalid[pos] = 104;
                if (fault == 1)
                    invalid[pos] = invalid[(pos + 1) % 3];
                if (fault == 2)
                    invalid[pos] = absent;
                if (fault == 3)
                    invalid.erase(invalid.begin() + pos);
                bool rejected = false;
                try {
                    add(index, invalid);
                } catch (const svs::ANNException&) { rejected = true; }
                require(rejected, "expected rejection");
                ++failures;
                check(index, model);
                ++observations;
                add(index, corrected);
                record(model, corrected);
                check(index, model);
                ++observations;
            }
    }
    std::cout << roundtrips << " round trips, " << failures
              << " rejected batches and corrected retries, " << observations
              << " oracle checkpoints passed\n";
}
