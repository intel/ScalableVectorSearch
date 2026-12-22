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

#include "svs/runtime/api_defs.h"
#include "svs/runtime/dynamic_vamana_index.h"
#include "svs/runtime/vamana_index.h"

#include "svs/lib/threads.h"
#include "svs/quantization/pq/pq.h"

#include <catch2/catch_test_macros.hpp>

#include <unistd.h>

#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <random>
#include <regex>
#include <span>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace {
namespace rt = svs::runtime::v0;

// The library reads these once, at its first log call; set any later, the float-graph
// line never reaches stderr and the float-graph test fails.
[[maybe_unused]] const bool log_env_set = [] {
    const char* level = std::getenv("SVS_LOG_LEVEL");
    std::string_view kept = level == nullptr ? "" : level;
    if (kept != "trace" && kept != "debug") {
        setenv("SVS_LOG_LEVEL", "info", 1);
    }
    setenv("SVS_LOG_SINK", "stderr", 1);
    return true;
}();

// Redirects fd 2 into a temporary file until `stop()`; the SVS stderr sink flushes each
// line, so `stop()` returns everything logged in between.
class StderrCapture {
  public:
    StderrCapture()
        : file_{std::tmpfile()} {
        CATCH_REQUIRE(file_ != nullptr);
        std::fflush(stderr);
        saved_ = dup(STDERR_FILENO);
        CATCH_REQUIRE(saved_ >= 0);
        CATCH_REQUIRE(dup2(fileno(file_), STDERR_FILENO) >= 0);
    }
    StderrCapture(const StderrCapture&) = delete;
    StderrCapture& operator=(const StderrCapture&) = delete;
    ~StderrCapture() {
        restore();
        std::fclose(file_);
    }

    std::string stop() {
        restore();
        std::string out;
        std::rewind(file_);
        char buffer[4096];
        size_t n = 0;
        while ((n = std::fread(buffer, 1, sizeof(buffer), file_)) > 0) {
            out.append(buffer, n);
        }
        return out;
    }

  private:
    void restore() {
        if (saved_ >= 0) {
            std::fflush(stderr);
            dup2(saved_, STDERR_FILENO);
            close(saved_);
            saved_ = -1;
        }
    }

    std::FILE* file_;
    int saved_ = -1;
};

// The `docs=` value of every float-graph build line in `log`.
std::vector<size_t> float_graph_builds(const std::string& log) {
    static const std::regex line{
        R"(svs-pq-float-graph docs=(\d+) graph_seconds=\d+\.\d{3}$)"};
    std::vector<size_t> docs;
    std::istringstream lines{log};
    for (std::string text; std::getline(lines, text);) {
        std::smatch match;
        if (std::regex_search(text, match, line)) {
            docs.push_back(std::stoull(match[1].str()));
        }
    }
    return docs;
}

constexpr size_t pq_n = 2000;
constexpr size_t pq_d = 32;
constexpr size_t pq_k = 10;

// Clustered data, so a 256-centroid codebook has structure to learn.
std::vector<float> make_clustered_data(size_t n, size_t d, unsigned seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> unit(0.0f, 1.0f);
    constexpr size_t num_clusters = 16;
    std::vector<float> centers(num_clusters * d);
    std::generate(centers.begin(), centers.end(), [&] { return 4.0f * unit(rng); });
    std::vector<float> data(n * d);
    for (size_t i = 0; i < n; ++i) {
        const float* c = centers.data() + (i % num_clusters) * d;
        for (size_t j = 0; j < d; ++j) {
            data[i * d + j] = c[j] + unit(rng);
        }
    }
    return data;
}

struct IndexDeleter {
    void operator()(rt::VamanaIndex* index) const { rt::VamanaIndex::destroy(index); }
};
using IndexPtr = std::unique_ptr<rt::VamanaIndex, IndexDeleter>;

IndexPtr build_pq(
    const std::vector<float>& data, rt::PQTableType table_type, rt::MetricType metric
) {
    rt::PQParameters pq_params;
    pq_params.subspace_width = 4;
    pq_params.table_type = table_type;
    rt::VamanaIndex::BuildParams build_params;
    build_params.graph_max_degree = 32;
    rt::VamanaIndex* raw = nullptr;
    auto status = rt::VamanaIndexPQ::build(&raw, pq_d, metric, pq_params, build_params);
    CATCH_REQUIRE(status.ok());
    IndexPtr index{raw};
    CATCH_REQUIRE(index->add(pq_n, data.data()).ok());
    return index;
}

std::vector<size_t>
search(const rt::VamanaIndex& index, const std::vector<float>& queries, size_t window) {
    size_t nq = queries.size() / pq_d;
    std::vector<size_t> labels(nq * pq_k);
    std::vector<float> distances(nq * pq_k);
    rt::VamanaIndex::SearchParams sp;
    sp.search_window_size = window;
    sp.search_buffer_capacity = window;
    auto status =
        index.search(nq, queries.data(), pq_k, distances.data(), labels.data(), &sp);
    CATCH_REQUIRE(status.ok());
    return labels;
}

// Mean fraction of each query's `expected` top-k that `actual` also returned.
double overlap(const std::vector<size_t>& actual, const std::vector<size_t>& expected) {
    size_t hits = 0;
    for (size_t q = 0; q < actual.size() / pq_k; ++q) {
        auto begin = expected.begin() + q * pq_k;
        for (size_t j = 0; j < pq_k; ++j) {
            hits += std::find(begin, begin + pq_k, actual[q * pq_k + j]) != begin + pq_k;
        }
    }
    return static_cast<double>(hits) / static_cast<double>(actual.size());
}

std::vector<size_t> exact_topk(
    const std::vector<float>& data, const std::vector<float>& queries, rt::MetricType metric
) {
    size_t nq = queries.size() / pq_d;
    std::vector<size_t> result(nq * pq_k);
    std::vector<std::pair<float, size_t>> scored(pq_n);
    for (size_t q = 0; q < nq; ++q) {
        for (size_t i = 0; i < pq_n; ++i) {
            float l2 = 0;
            float ip = 0;
            for (size_t j = 0; j < pq_d; ++j) {
                float diff = data[i * pq_d + j] - queries[q * pq_d + j];
                l2 += diff * diff;
                ip += data[i * pq_d + j] * queries[q * pq_d + j];
            }
            scored[i] = {metric == rt::MetricType::L2 ? l2 : -ip, i};
        }
        std::partial_sort(scored.begin(), scored.begin() + pq_k, scored.end());
        for (size_t j = 0; j < pq_k; ++j) {
            result[q * pq_k + j] = scored[j].second;
        }
    }
    return result;
}

// Runs every `fn(i)` serially on the calling thread and counts the `parallel_for` calls,
// so a test can assert a build used the pool it was given instead of spawning its own.
struct CountingThreadPool : svs::runtime::ThreadPoolInterface {
    size_t pool_size = 1;
    size_t num_calls = 0;

    size_t size() const override { return pool_size; }

    void parallel_for(size_t n, const std::function<void(size_t)>& fn) override {
        ++num_calls;
        for (size_t i = 0; i < n; ++i) {
            fn(i);
        }
    }
};

} // namespace

CATCH_TEST_CASE("PQ storage kind is static-Vamana only", "[runtime][pq]") {
    CATCH_REQUIRE(rt::VamanaIndex::check_storage_kind(rt::StorageKind::PQ).ok());
    CATCH_REQUIRE(!rt::DynamicVamanaIndex::check_storage_kind(rt::StorageKind::PQ).ok());

    rt::VamanaIndex* raw = nullptr;
    auto status = rt::VamanaIndex::build(
        &raw, pq_d, rt::MetricType::L2, rt::StorageKind::PQ, rt::VamanaIndex::BuildParams{}
    );
    CATCH_REQUIRE(!status.ok());
    CATCH_REQUIRE(raw == nullptr);
}

CATCH_TEST_CASE("PQ parameters are validated", "[runtime][pq]") {
    auto expect_invalid = [](const rt::PQParameters& pq_params) {
        rt::VamanaIndex* raw = nullptr;
        auto status = rt::VamanaIndexPQ::build(&raw, pq_d, rt::MetricType::L2, pq_params);
        CATCH_REQUIRE(status.code == rt::ErrorCode::INVALID_ARGUMENT);
        CATCH_REQUIRE(raw == nullptr);
    };
    expect_invalid(rt::PQParameters{});
    expect_invalid(rt::PQParameters{.subspace_width = 5});
    expect_invalid(rt::PQParameters{.subspace_width = 4, .num_centroids = 257});
}

CATCH_TEST_CASE("PQ Vamana builds, searches, saves and loads", "[runtime][pq]") {
    auto data = make_clustered_data(pq_n, pq_d, 7);
    auto queries = make_clustered_data(100, pq_d, 8);
    auto exact = exact_topk(data, queries, rt::MetricType::L2);

    for (auto table_type :
         {rt::PQTableType::FP32,
          rt::PQTableType::FP16,
          rt::PQTableType::UInt8,
          rt::PQTableType::Auto}) {
        CATCH_DYNAMIC_SECTION("table type " << static_cast<int>(table_type)) {
            auto index = build_pq(data, table_type, rt::MetricType::L2);
            // A window over the whole dataset makes the graph search an exhaustive PQ scan.
            auto exhaustive = search(*index, queries, pq_n);
            auto graph = search(*index, queries, 50);
            CATCH_REQUIRE(overlap(graph, exhaustive) >= 0.9);
            CATCH_REQUIRE(overlap(exhaustive, exact) >= 0.5);

            std::stringstream stream;
            CATCH_REQUIRE(index->save(stream).ok());
            std::string bytes = stream.str();

            rt::VamanaIndex* raw = nullptr;
            CATCH_REQUIRE(
                rt::VamanaIndexPQ::load(&raw, stream, rt::MetricType::L2, table_type).ok()
            );
            IndexPtr loaded{raw};
            CATCH_REQUIRE(search(*loaded, queries, 50) == graph);
            // Byte-equal on resave: the built index carries the same config a loaded one
            // does.
            std::stringstream resaved;
            CATCH_REQUIRE(loaded->save(resaved).ok());
            CATCH_REQUIRE(resaved.str() == bytes);

            raw = nullptr;
            size_t read_bytes = 0;
            CATCH_REQUIRE(rt::VamanaIndexPQ::map_to_memory(
                              &raw,
                              bytes.data(),
                              bytes.size(),
                              rt::MetricType::L2,
                              table_type,
                              &read_bytes
            )
                              .ok());
            IndexPtr mapped{raw};
            CATCH_REQUIRE(read_bytes == bytes.size());
            CATCH_REQUIRE(search(*mapped, queries, 50) == graph);
        }
    }
}

CATCH_TEST_CASE("PQ Vamana graph is built on the float data", "[runtime][pq]") {
    auto data = make_clustered_data(pq_n, pq_d, 12);
    auto queries = make_clustered_data(100, pq_d, 13);
    StderrCapture capture;
    auto index = build_pq(data, rt::PQTableType::FP32, rt::MetricType::L2);
    // Only the float build emits this line; a graph built on the PQ codes would not.
    CATCH_REQUIRE(float_graph_builds(capture.stop()) == std::vector<size_t>{pq_n});
    auto exhaustive = search(*index, queries, pq_n);
    auto exact = exact_topk(data, queries, rt::MetricType::L2);

    // Measured 0.94 and 0.97 on the float-built graph; the build is not deterministic.
    auto graph = search(*index, queries, 20);
    CATCH_REQUIRE(overlap(graph, exhaustive) >= 0.9);
    CATCH_REQUIRE(overlap(graph, exact) >= 0.9 * overlap(exhaustive, exact));

    // Only the codes stay: the float data would be pq_n * pq_d * 4 bytes.
    rt::MemoryBreakdown memory;
    CATCH_REQUIRE(index->get_memory_breakdown(&memory).ok());
    CATCH_REQUIRE(memory.data_bytes > 0);
    CATCH_REQUIRE(memory.data_bytes < pq_n * pq_d * sizeof(float) / 2);
}

CATCH_TEST_CASE("PQ Vamana supports inner product", "[runtime][pq]") {
    auto data = make_clustered_data(pq_n, pq_d, 9);
    auto queries = make_clustered_data(50, pq_d, 10);
    auto index = build_pq(data, rt::PQTableType::FP32, rt::MetricType::INNER_PRODUCT);
    auto exhaustive = search(*index, queries, pq_n);
    auto exact = exact_topk(data, queries, rt::MetricType::INNER_PRODUCT);
    // Judged against exact IP: a float-built graph does not follow the PQ scan's own
    // ranking as closely (measured 0.874 and 0.88 at window 50) but keeps its true recall.
    auto graph = search(*index, queries, 50);
    CATCH_REQUIRE(overlap(graph, exact) >= 0.9 * overlap(exhaustive, exact));
    CATCH_REQUIRE(overlap(graph, exhaustive) >= 0.8);
}

CATCH_TEST_CASE("PQ Vamana build runs on the injected pool", "[runtime][pq]") {
    auto data = make_clustered_data(pq_n, pq_d, 11);
    CountingThreadPool pool;
    pool.pool_size = 4;

    rt::PQParameters pq_params;
    pq_params.subspace_width = 4;
    rt::VamanaIndex* raw = nullptr;
    auto status = rt::VamanaIndexPQ::build(
        &raw, pq_d, rt::MetricType::L2, pq_params, pool, rt::VamanaIndex::BuildParams{}
    );
    CATCH_REQUIRE(status.ok());
    IndexPtr index{raw};

    // The PQ compress and the graph build happen inside add(), not build().
    CATCH_REQUIRE(pool.num_calls == 0);
    CATCH_REQUIRE(index->add(pq_n, data.data()).ok());
    CATCH_REQUIRE(pool.num_calls > 0);

    // Searches run on the runtime's own pool, never on the borrowed one.
    const size_t calls_after_add = pool.num_calls;
    std::vector<float> queries(data.begin(), data.begin() + 8 * pq_d);
    search(*index, queries, 50);
    CATCH_REQUIRE(pool.num_calls == calls_after_add);
}

CATCH_TEST_CASE("PQ Vamana searches after the injected pool is gone", "[runtime][pq]") {
    auto data = make_clustered_data(pq_n, pq_d, 11);
    auto pool = std::make_unique<CountingThreadPool>();
    pool->pool_size = 4;

    rt::PQParameters pq_params;
    pq_params.subspace_width = 4;
    rt::VamanaIndex* raw = nullptr;
    auto status = rt::VamanaIndexPQ::build(
        &raw, pq_d, rt::MetricType::L2, pq_params, *pool, rt::VamanaIndex::BuildParams{}
    );
    CATCH_REQUIRE(status.ok());
    IndexPtr index{raw};
    CATCH_REQUIRE(index->add(pq_n, data.data()).ok());
    pool.reset();

    std::vector<float> queries(data.begin(), data.begin() + 8 * pq_d);
    search(*index, queries, 50);
}

CATCH_TEST_CASE(
    "PQ Vamana codebook_path loads a pretrained codebook and skips training",
    "[runtime][pq]"
) {
    namespace pq = svs::quantization::pq;
    auto data = make_clustered_data(pq_n, pq_d, 14);
    svs::data::SimpleData<float> dataset{pq_n, pq_d};
    for (size_t i = 0; i < pq_n; ++i) {
        dataset.set_datum(i, std::span<const float>(data.data() + i * pq_d, pq_d));
    }
    auto threadpool = svs::threads::DefaultThreadPool(4);
    auto pretrained = pq::train_codebooks(dataset, 4, 256, threadpool);

    auto dir = std::filesystem::temp_directory_path() /
               ("svs_pq_codebook_test_" + std::to_string(::getpid()));
    std::filesystem::create_directories(dir);
    auto path = dir / "codebook.bin";
    pretrained.save_raw(path);

    rt::PQParameters pq_params;
    pq_params.subspace_width = 4;
    pq_params.codebook_path = path.string();
    rt::VamanaIndex* raw = nullptr;
    auto status = rt::VamanaIndexPQ::build(&raw, pq_d, rt::MetricType::L2, pq_params);
    CATCH_REQUIRE(status.ok());
    IndexPtr index{raw};

    StderrCapture capture;
    CATCH_REQUIRE(index->add(pq_n, data.data()).ok());
    auto log = capture.stop();
    CATCH_REQUIRE(log.find("svs-pq-codebook loaded") != std::string::npos);
    CATCH_REQUIRE(log.find("svs-pq-codebook trained") == std::string::npos);

    uint64_t id = 0;
    CATCH_REQUIRE(rt::VamanaIndexPQ::get_codebook_id(raw, &id).ok());
    CATCH_REQUIRE(id == pretrained.codebook_id());
    CATCH_REQUIRE(id != 0);

    std::filesystem::remove_all(dir);
}

namespace {

// A codebook trained on `data` (width 4, 256 centroids) and written with `save_raw` into
// a per-process temporary directory, removed with the object.
class PretrainedCodebook {
  public:
    PretrainedCodebook(
        const std::vector<float>& data, size_t width, const std::string& name
    )
        : dir_{
              std::filesystem::temp_directory_path() /
              ("svs_pq_codebook_test_" + std::to_string(::getpid()))} {
        svs::data::SimpleData<float> dataset{pq_n, pq_d};
        for (size_t i = 0; i < pq_n; ++i) {
            dataset.set_datum(i, std::span<const float>(data.data() + i * pq_d, pq_d));
        }
        auto threadpool = svs::threads::DefaultThreadPool(4);
        codebooks_ =
            svs::quantization::pq::train_codebooks(dataset, width, 256, threadpool);
        std::filesystem::create_directories(dir_);
        path_ = dir_ / name;
        codebooks_.save_raw(path_);
    }
    PretrainedCodebook(const PretrainedCodebook&) = delete;
    PretrainedCodebook& operator=(const PretrainedCodebook&) = delete;
    ~PretrainedCodebook() { std::filesystem::remove(path_); }

    const svs::quantization::pq::Codebooks& codebooks() const { return codebooks_; }
    std::string path() const { return path_.string(); }

  private:
    std::filesystem::path dir_;
    std::filesystem::path path_;
    svs::quantization::pq::Codebooks codebooks_;
};

rt::Status build_with_codebook(
    IndexPtr& index,
    const std::vector<float>& data,
    const std::string& path,
    uint64_t expected_id = 0
) {
    rt::PQParameters pq_params;
    pq_params.subspace_width = 4;
    pq_params.table_type = rt::PQTableType::FP32;
    pq_params.codebook_path = path;
    pq_params.expected_codebook_id = expected_id;
    rt::VamanaIndex* raw = nullptr;
    auto status = rt::VamanaIndexPQ::build(&raw, pq_d, rt::MetricType::L2, pq_params);
    CATCH_REQUIRE(status.ok());
    index.reset(raw);
    return index->add(pq_n, data.data());
}

std::vector<float> table_of(rt::VamanaIndex* index, const std::vector<float>& query) {
    std::vector<float> table;
    CATCH_REQUIRE(rt::VamanaIndexPQ::build_table(index, query.data(), pq_d, 0, &table).ok()
    );
    return table;
}

} // namespace

CATCH_TEST_CASE("PQ Vamana build_table matches the codebook's own table", "[runtime][pq]") {
    auto data = make_clustered_data(pq_n, pq_d, 15);
    auto query = make_clustered_data(1, pq_d, 16);
    PretrainedCodebook pretrained{data, 4, "table.bin"};
    IndexPtr index;
    CATCH_REQUIRE(build_with_codebook(index, data, pretrained.path()).ok());

    uint64_t id = 0;
    CATCH_REQUIRE(rt::VamanaIndexPQ::get_codebook_id(index.get(), &id).ok());
    CATCH_REQUIRE(id == pretrained.codebooks().codebook_id());

    std::vector<float> expected;
    pretrained.codebooks().build_table(
        svs::DistanceL2{}, std::span<const float>(query), expected
    );
    CATCH_REQUIRE(expected.size() == (pq_d / 4) * 256);
    CATCH_REQUIRE(table_of(index.get(), query) == expected);

    // A matching expected id is accepted; a wrong one fails loudly instead of silently
    // building the table anyway.
    std::vector<float> table;
    CATCH_REQUIRE(
        rt::VamanaIndexPQ::build_table(index.get(), query.data(), pq_d, id, &table).ok()
    );
    auto mismatch =
        rt::VamanaIndexPQ::build_table(index.get(), query.data(), pq_d, id + 1, &table);
    CATCH_REQUIRE(!mismatch.ok());
}

CATCH_TEST_CASE("PQ Vamana codebook survives save and load", "[runtime][pq]") {
    auto data = make_clustered_data(pq_n, pq_d, 17);
    auto query = make_clustered_data(1, pq_d, 18);
    auto index = build_pq(data, rt::PQTableType::FP32, rt::MetricType::L2);
    uint64_t built_id = 0;
    CATCH_REQUIRE(rt::VamanaIndexPQ::get_codebook_id(index.get(), &built_id).ok());
    CATCH_REQUIRE(built_id != 0);
    auto built_table = table_of(index.get(), query);

    std::stringstream stream;
    CATCH_REQUIRE(index->save(stream).ok());
    std::string bytes = stream.str();

    CATCH_SECTION("load") {
        rt::VamanaIndex* raw = nullptr;
        CATCH_REQUIRE(
            rt::VamanaIndexPQ::load(&raw, stream, rt::MetricType::L2, rt::PQTableType::FP32)
                .ok()
        );
        IndexPtr loaded{raw};
        uint64_t id = 0;
        CATCH_REQUIRE(rt::VamanaIndexPQ::get_codebook_id(raw, &id).ok());
        CATCH_REQUIRE(id == built_id);
        CATCH_REQUIRE(table_of(raw, query) == built_table);
    }
    CATCH_SECTION("map_to_memory") {
        rt::VamanaIndex* raw = nullptr;
        CATCH_REQUIRE(
            rt::VamanaIndexPQ::map_to_memory(
                &raw, bytes.data(), bytes.size(), rt::MetricType::L2, rt::PQTableType::FP32
            )
                .ok()
        );
        IndexPtr mapped{raw};
        uint64_t id = 0;
        CATCH_REQUIRE(rt::VamanaIndexPQ::get_codebook_id(raw, &id).ok());
        CATCH_REQUIRE(id == built_id);
        CATCH_REQUIRE(table_of(raw, query) == built_table);
    }
}

CATCH_TEST_CASE(
    "PQ Vamana rejects a mismatched codebook before the graph build", "[runtime][pq]"
) {
    auto data = make_clustered_data(pq_n, pq_d, 19);

    CATCH_SECTION("subspace width differs from the index's") {
        PretrainedCodebook wide{data, 8, "wide.bin"};
        IndexPtr index;
        StderrCapture capture;
        auto status = build_with_codebook(index, data, wide.path());
        auto log = capture.stop();
        CATCH_REQUIRE(!status.ok());
        CATCH_REQUIRE(
            std::string(status.message()).find("subspace_width 8") != std::string::npos
        );
        CATCH_REQUIRE(float_graph_builds(log).empty());
    }
    CATCH_SECTION("expected codebook id differs from the file's") {
        PretrainedCodebook pretrained{data, 4, "expected.bin"};
        const uint64_t real_id = pretrained.codebooks().codebook_id();
        IndexPtr index;
        StderrCapture capture;
        auto status = build_with_codebook(index, data, pretrained.path(), real_id + 1);
        auto log = capture.stop();
        CATCH_REQUIRE(!status.ok());
        CATCH_REQUIRE(
            std::string(status.message()).find(std::to_string(real_id)) != std::string::npos
        );
        CATCH_REQUIRE(float_graph_builds(log).empty());

        IndexPtr matching;
        CATCH_REQUIRE(build_with_codebook(matching, data, pretrained.path(), real_id).ok());
    }
    CATCH_SECTION("a missing file") {
        IndexPtr index;
        CATCH_REQUIRE(!build_with_codebook(index, data, "/nonexistent/codebook.bin").ok());
    }
}
