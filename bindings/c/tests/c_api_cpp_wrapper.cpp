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

// C++ wrappers of the C API
#include "svs/c/svs_c.hpp"

#include "c_api_test_utils.h"

// catch2
#include "catch2/catch_test_macros.hpp"

// stl
#include <algorithm>
#include <atomic>
#include <cstring>
#include <functional>
#include <memory_resource>
#include <numeric>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace {

namespace capi = svs::c;

constexpr size_t DIMENSION = 32;
constexpr size_t NUM_VECTORS = 1000;
constexpr size_t NUM_QUERIES = 8;
constexpr size_t K = 10;

std::vector<float> make_data(size_t num_vectors, unsigned seed) {
    std::vector<float> data;
    generate_random_test_data(data, num_vectors, DIMENSION, seed);
    return data;
}

capi::index_builder make_builder() {
    return capi::index_builder{
        capi::distance_metric::euclidean, DIMENSION, capi::vamana_algorithm{32, 64, 64}};
}

std::span<const float> vector_at(const std::vector<float>& data, size_t i) {
    return std::span<const float>{data}.subspan(i * DIMENSION, DIMENSION);
}

// Runs `f` and returns the code of the svs::c::error it must throw.
template <typename F> capi::error_code thrown_code(F&& f) {
    try {
        f();
    } catch (const capi::error& e) { return e.code(); }
    CATCH_FAIL("expected svs::c::error");
    return capi::error_code::ok;
}

// Creates a compressed storage with `make` and holds the outcome to the contract of
// check_storage_support(). Returns an empty storage where this build or host cannot
// provide it, so that the caller can skip what needs it.
template <typename F> capi::storage make_compressed_storage(F&& make) {
    capi::storage storage;
    svs_error_h error = svs_error_create();
    try {
        storage = make();
    } catch (const capi::error& e) {
        svs_error_set(error, capi::convert_to_c(e.code()), e.what());
    }
    const bool supported_as_expected = check_storage_support(storage.get(true), error);
    svs_error_free(error);
    CATCH_REQUIRE(supported_as_expected);
    return storage;
}

// A pool with the parallel_for signature of the SVS thread pools.
struct SequentialPool {
    size_t calls = 0;
    size_t size() const { return 1; }
    void parallel_for(std::function<void(size_t)> f, size_t n) {
        ++calls;
        for (size_t i = 0; i < n; ++i) {
            f(i);
        }
    }
};

struct ThrowingPool {
    size_t size() const { return 1; }
    void parallel_for(const capi::parallel_task&, size_t) {
        throw std::runtime_error{"pool is broken"};
    }
};

struct CountingResource : std::pmr::memory_resource {
    std::atomic<size_t> allocations{0};
    std::atomic<size_t> deallocations{0};

  private:
    void* do_allocate(size_t bytes, size_t alignment) override {
        ++allocations;
        return std::pmr::new_delete_resource()->allocate(bytes, alignment);
    }
    void do_deallocate(void* p, size_t bytes, size_t alignment) override {
        ++deallocations;
        std::pmr::new_delete_resource()->deallocate(p, bytes, alignment);
    }
    bool do_is_equal(const std::pmr::memory_resource& other) const noexcept override {
        return this == &other;
    }
};

// A byte_reader and byte_writer over a buffer.
struct ByteBuffer {
    std::vector<char> bytes;
    size_t position = 0;

    void write(const void* buf, size_t n) {
        const auto* first = static_cast<const char*>(buf);
        bytes.insert(bytes.end(), first, first + n);
    }
    size_t read(void* buf, size_t n) {
        n = std::min(n, bytes.size() - position);
        std::memcpy(buf, bytes.data() + position, n);
        position += n;
        return n;
    }
};

struct FailingWriter {
    void write(const void*, size_t) { throw std::runtime_error{"disk is full"}; }
};

} // namespace

CATCH_TEST_CASE("C++ wrapper: handles and errors", "[c_api][cpp_wrapper]") {
    CATCH_SECTION("Version") {
        CATCH_REQUIRE(capi::get_version() == svs_get_version());
        CATCH_REQUIRE(
            std::string_view{capi::get_version_string()} == svs_get_version_string()
        );
    }

    CATCH_SECTION("Empty handle") {
        capi::vamana_algorithm empty;
        CATCH_REQUIRE(!empty);
        CATCH_REQUIRE(empty.get(true) == nullptr);
        CATCH_REQUIRE(thrown_code([&] {
                          empty.get_alpha();
                      }) == capi::error_code::invalid_argument);
    }

    CATCH_SECTION("Copies share the handle") {
        capi::vamana_algorithm algorithm{32, 64, 64};
        capi::vamana_algorithm copy = algorithm;
        CATCH_REQUIRE(copy == algorithm);
        copy.set_graph_degree(48);
        CATCH_REQUIRE(algorithm.get_graph_degree() == 48);

        capi::vamana_algorithm other{32, 64, 64};
        CATCH_REQUIRE(other != algorithm);
    }

    CATCH_SECTION("Weak wrapper leaves the handle to its owner") {
        capi::vamana_algorithm owner{32, 64, 64};
        {
            capi::vamana_algorithm weak{owner.get(), true};
            CATCH_REQUIRE(weak.get_graph_degree() == 32);
        }
        CATCH_REQUIRE(owner.get_graph_degree() == 32);
    }

    CATCH_SECTION("A failed call throws the code and message of the C API") {
        try {
            capi::vamana_search_params params{50};
            params.set_buffer_capacity(1);
            CATCH_FAIL("expected svs::c::error");
        } catch (const capi::error& e) {
            CATCH_REQUIRE(e.code() == capi::error_code::invalid_argument);
            CATCH_REQUIRE(std::string_view{e.what()}.size() > 0);
        }
    }
}

CATCH_TEST_CASE("C++ wrapper: configuration objects", "[c_api][cpp_wrapper]") {
    CATCH_SECTION("Vamana algorithm") {
        capi::vamana_algorithm algorithm{32, 64, 100};
        CATCH_REQUIRE(algorithm.get_type() == capi::algorithm_type::vamana);
        CATCH_REQUIRE(algorithm.get_graph_degree() == 32);
        CATCH_REQUIRE(algorithm.get_build_window_size() == 64);

        algorithm.set_alpha(1.1f);
        algorithm.set_build_window_size(128);
        algorithm.set_use_search_history(false);
        CATCH_REQUIRE(algorithm.get_alpha() == 1.1f);
        CATCH_REQUIRE(algorithm.get_build_window_size() == 128);
        CATCH_REQUIRE(algorithm.get_use_search_history() == false);

        // The accessors of a wrapper made from the base type reach the same handle.
        const capi::algorithm& base = algorithm;
        CATCH_REQUIRE(capi::vamana_algorithm{base}.get_graph_degree() == 32);
    }

    CATCH_SECTION("Vamana search parameters") {
        capi::vamana_search_params params{50};
        CATCH_REQUIRE(params.get_window_size() == 50);
        params.set_buffer_capacity(80);
        CATCH_REQUIRE(params.get_buffer_capacity() == 80);
        params.set_prefetch(4, 2);
        CATCH_REQUIRE(params.get_prefetch_lookahead() == 4);
        CATCH_REQUIRE(params.get_prefetch_step() == 2);
    }

    CATCH_SECTION("Storage") {
        CATCH_REQUIRE(
            capi::storage::simple(capi::data_type::float32).get_kind() ==
            capi::storage_kind::simple
        );
        CATCH_REQUIRE(
            capi::storage::sq(capi::data_type::uint8).get_kind() == capi::storage_kind::sq
        );

        auto lvq = make_compressed_storage([] {
            return capi::storage::lvq(capi::data_type::uint8, capi::data_type::none);
        });
        if (lvq) {
            CATCH_REQUIRE(lvq.get_kind() == capi::storage_kind::lvq);
        }
    }

    CATCH_SECTION("Logger") {
        auto logger = capi::logger::null();
        CATCH_REQUIRE(logger.get_level() == capi::log_level::warn);
        logger.set_level(capi::log_level::debug);
        CATCH_REQUIRE(logger.get_level() == capi::log_level::debug);
        logger.set_pattern("[test] %v");
        CATCH_REQUIRE(logger.get_pattern() == "[test] %v");
    }

    CATCH_SECTION("Memory estimates") {
        auto builder = make_builder();
        const auto breakdown = builder.estimate_memory(NUM_VECTORS);
        CATCH_REQUIRE(breakdown.data_bytes >= NUM_VECTORS * DIMENSION * sizeof(float));
        CATCH_REQUIRE(breakdown.graph_bytes > 0);

        CATCH_REQUIRE(builder.get_default_blocksize_bytes() > 0);
        CATCH_REQUIRE(builder.estimate_memory_dynamic(NUM_VECTORS).data_bytes > 0);
        CATCH_REQUIRE(builder.estimate_search_memory(NUM_QUERIES, K) > 0);
        CATCH_REQUIRE(builder.estimate_search_memory_dynamic(NUM_QUERIES, K) > 0);
    }
}

CATCH_TEST_CASE("C++ wrapper: static index", "[c_api][cpp_wrapper]") {
    const auto data = make_data(NUM_VECTORS, 1);
    const std::span<const float> queries{data.data(), NUM_QUERIES * DIMENSION};
    auto builder = make_builder();
    builder.set_storage(capi::storage::simple(capi::data_type::float32))
        .set_threadpool(capi::threadpool_kind::native, 2);
    auto index = builder.build(data);

    CATCH_SECTION("Introspection") {
        CATCH_REQUIRE(index.get_dimension() == DIMENSION);
        // The dimension is read from the C handle, also for a handle wrapped by hand.
        CATCH_REQUIRE(capi::index{index.get(), true}.get_dimension() == DIMENSION);
        CATCH_REQUIRE(capi::index{}.get_dimension() == 0);
        CATCH_REQUIRE(index.get_size() == NUM_VECTORS);
        CATCH_REQUIRE(index.get_num_threads() == 2);
        index.set_num_threads(1);
        CATCH_REQUIRE(index.get_num_threads() == 1);

        const auto breakdown = index.get_memory_breakdown();
        CATCH_REQUIRE(
            index.get_memory_usage() ==
            breakdown.graph_bytes + breakdown.data_bytes + breakdown.metadata_bytes
        );

        auto ids = index.get_all_ids();
        std::sort(ids.begin(), ids.end());
        std::vector<size_t> expected(NUM_VECTORS);
        std::iota(expected.begin(), expected.end(), size_t{0});
        CATCH_REQUIRE(ids == expected);

        capi::vamana_search_params params{index.get_search_params()};
        CATCH_REQUIRE(params.get_window_size() == 64);
    }

    CATCH_SECTION("A span that is not whole vectors is rejected") {
        const std::span<const float> ragged{data.data(), DIMENSION + 1};
        CATCH_REQUIRE(thrown_code([&] {
                          index.search_topk(ragged, K);
                      }) == capi::error_code::invalid_argument);
        CATCH_REQUIRE(thrown_code([&] {
                          builder.build(ragged);
                      }) == capi::error_code::invalid_argument);
    }

    CATCH_SECTION("TopK search returns rows that can be iterated") {
        const auto results = index.search_topk(queries, K);
        CATCH_REQUIRE(results.num_queries() == NUM_QUERIES);
        CATCH_REQUIRE(results.total_results() == NUM_QUERIES * K);
        CATCH_REQUIRE(results.offsets().size() == NUM_QUERIES + 1);
        CATCH_REQUIRE(results.ids().size() == NUM_QUERIES * K);

        size_t query = 0;
        for (auto row : results) {
            CATCH_REQUIRE(row.size() == K);
            // Each query is a vector of the index, so it is its own nearest neighbor.
            CATCH_REQUIRE(row[0].id == query);
            CATCH_REQUIRE(row.ids()[0] == query);
            float previous = 0.0f;
            size_t count = 0;
            for (auto [id, distance] : row) {
                CATCH_REQUIRE(id < NUM_VECTORS);
                CATCH_REQUIRE(distance >= previous);
                previous = distance;
                ++count;
            }
            CATCH_REQUIRE(count == K);
            ++query;
        }
        CATCH_REQUIRE(query == NUM_QUERIES);
    }

    CATCH_SECTION("Searching into one results object reuses its buffers") {
        capi::search_results results;
        capi::vamana_search_params params{100};
        CATCH_REQUIRE(
            index.search_topk(queries, K, results, params) == capi::search_status::complete
        );
        const auto* buffer = results.ids().data();
        CATCH_REQUIRE(
            index.search_topk(queries, K, results) == capi::search_status::complete
        );
        CATCH_REQUIRE(results.ids().data() == buffer);

        capi::search_results moved = std::move(results);
        CATCH_REQUIRE(moved.ids().data() == buffer);
        CATCH_REQUIRE(results.num_queries() == 0);
    }

    CATCH_SECTION("Results in caller-owned buffers") {
        std::vector<size_t> offsets(NUM_QUERIES + 1);
        std::vector<size_t> ids(NUM_QUERIES * K);
        std::vector<float> distances(NUM_QUERIES * K);
        capi::search_results results{offsets, ids, distances};
        index.search_topk(queries, K, results);
        CATCH_REQUIRE(results.ids().data() == ids.data());
        CATCH_REQUIRE(results[0][0].id == 0);

        std::vector<float> short_distances(K);
        CATCH_REQUIRE(thrown_code([&] {
                          capi::search_results{offsets, ids, short_distances};
                      }) == capi::error_code::invalid_argument);
    }

    CATCH_SECTION("ID filter") {
        const auto is_even = [](size_t id) { return id % 2 == 0; };
        const auto results = index.search_topk(queries, K, {}, is_even);
        CATCH_REQUIRE(results.num_queries() == NUM_QUERIES);
        for (auto row : results) {
            CATCH_REQUIRE(!row.empty());
            for (auto [id, distance] : row) {
                CATCH_REQUIRE(id % 2 == 0);
            }
        }

        const auto all_ids = index.get_all_ids();
        capi::id_filter_with_rate rated{is_even, 0.4f};
        CATCH_REQUIRE(capi::id_filter_hit_rate_sufficient(rated, all_ids));
        CATCH_REQUIRE(
            index.search_topk(queries, K, {}, rated).num_queries() == NUM_QUERIES
        );

        capi::id_filter_with_rate optimistic{is_even, 0.9f};
        CATCH_REQUIRE(!capi::id_filter_hit_rate_sufficient(optimistic, all_ids));
        CATCH_REQUIRE(capi::id_filter_hit_rate_sufficient({}, all_ids));
    }

    CATCH_SECTION("A filter stricter than its rate stops the search with partial results") {
        capi::id_filter_with_rate strict{[](size_t id) { return id < 3; }, 0.5f};
        capi::search_results results;
        CATCH_REQUIRE(
            index.search_topk(queries, K, results, {}, strict) ==
            capi::search_status::filter_too_strict
        );
        CATCH_REQUIRE(results.num_queries() == NUM_QUERIES);
        for (auto row : results) {
            CATCH_REQUIRE(row.size() <= 3);
        }
        CATCH_REQUIRE(thrown_code([&] {
                          index.search_topk(queries, K, {}, strict);
                      }) == capi::error_code::filter_too_strict);
    }

    CATCH_SECTION("Cancel predicate") {
        std::atomic<bool> stop{true};
        const auto cancel = [&] { return stop.load(); };
        capi::vamana_search_params params{64};
        params.set_cancel(cancel);

        capi::search_results results;
        CATCH_REQUIRE(
            index.search_topk(queries, K, results, params) == capi::search_status::cancelled
        );
        CATCH_REQUIRE(results.total_results() == 0);
        CATCH_REQUIRE(thrown_code([&] {
                          index.search_topk(queries, K, params);
                      }) == capi::error_code::cancelled);

        stop = false;
        CATCH_REQUIRE(
            index.search_topk(queries, K, results, params) == capi::search_status::complete
        );

        stop = true;
        params.reset_cancel();
        CATCH_REQUIRE(
            index.search_topk(queries, K, results, params) == capi::search_status::complete
        );
        CATCH_REQUIRE(results.total_results() == NUM_QUERIES * K);
    }

    CATCH_SECTION("Range search") {
        // The squared distance of two random vectors is far above this radius, so only
        // the query itself is in range.
        const float radius = 1e-3f;
        const auto results = index.search_range(queries, radius);
        CATCH_REQUIRE(results.num_queries() == NUM_QUERIES);
        size_t query = 0;
        for (auto row : results) {
            CATCH_REQUIRE(row.size() == 1);
            CATCH_REQUIRE(row[0].id == query++);
        }

        capi::search_results limited;
        CATCH_REQUIRE(
            index.search_range(queries, 1e6f, limited, 5) == capi::search_status::complete
        );
        for (auto row : limited) {
            CATCH_REQUIRE(row.size() == 5);
        }
    }

    CATCH_SECTION("Distance and reconstruction") {
        CATCH_REQUIRE(index.get_distance(7, vector_at(data, 7)) == 0.0f);
        const float expected = euclidean_distance(
            vector_at(data, 7).data(), vector_at(data, 8).data(), DIMENSION
        );
        CATCH_REQUIRE(
            std::abs(index.get_distance(7, vector_at(data, 8)) - expected) < 1e-3f
        );

        const std::vector<size_t> ids{3, 5};
        const auto vectors = index.reconstruct(ids);
        CATCH_REQUIRE(vectors.size() == 2 * DIMENSION);
        CATCH_REQUIRE(std::equal(
            vectors.begin(), vectors.begin() + DIMENSION, vector_at(data, 3).begin()
        ));
        CATCH_REQUIRE(std::equal(
            vectors.begin() + DIMENSION, vectors.end(), vector_at(data, 5).begin()
        ));

        std::vector<float> too_small(DIMENSION);
        CATCH_REQUIRE(thrown_code([&] {
                          index.reconstruct(ids, too_small);
                      }) == capi::error_code::invalid_argument);
    }

    CATCH_SECTION("Save to and load from a directory") {
        TempDir dir;
        index.save(dir.path());
        auto loaded = builder.load(dir.path());
        CATCH_REQUIRE(loaded.get_size() == NUM_VECTORS);
        CATCH_REQUIRE(loaded.search_topk(queries, K)[0][0].id == 0);

        CATCH_REQUIRE_THROWS_AS(builder.load(dir.path() / "missing"), capi::error);
    }

    CATCH_SECTION("A loaded index has the dimension of the saved one, not of the builder") {
        TempDir dir;
        index.save(dir.path());
        // Loading does not check the dimension of the builder against the saved index.
        capi::index_builder other{
            capi::distance_metric::euclidean,
            DIMENSION / 2,
            capi::vamana_algorithm{32, 64, 64}};
        auto loaded = other.load(dir.path());
        CATCH_REQUIRE(other.get_dimension() == DIMENSION / 2);
        CATCH_REQUIRE(loaded.get_dimension() == DIMENSION);
        const auto results = loaded.search_topk(queries, K);
        CATCH_REQUIRE(results.num_queries() == NUM_QUERIES);
        CATCH_REQUIRE(results[1][0].id == 1);
    }

    CATCH_SECTION("Save to and load from a std::iostream") {
        std::stringstream stream;
        index.save_stream(stream);
        auto loaded = builder.load_stream(stream);
        CATCH_REQUIRE(loaded.get_size() == NUM_VECTORS);
        CATCH_REQUIRE(loaded.search_topk(queries, K)[0][0].id == 0);
    }

    CATCH_SECTION("Save to and load from a byte reader and writer") {
        ByteBuffer buffer;
        index.save_stream(buffer);
        CATCH_REQUIRE(!buffer.bytes.empty());
        auto loaded = builder.load_stream(buffer);
        CATCH_REQUIRE(loaded.get_size() == NUM_VECTORS);

        try {
            index.save_stream(FailingWriter{});
            CATCH_FAIL("expected svs::c::error");
        } catch (const capi::error& e) {
            CATCH_REQUIRE(
                std::string_view{e.what()}.find("disk is full") != std::string_view::npos
            );
        }
    }

    CATCH_SECTION("Conversion to another storage") {
        auto sq_builder = make_builder();
        sq_builder.set_storage(capi::storage::sq(capi::data_type::uint8));
        auto converted = sq_builder.convert(index);
        CATCH_REQUIRE(converted.get_size() == NUM_VECTORS);
        CATCH_REQUIRE(converted.search_topk(queries, K)[0][0].id == 0);
    }
}

CATCH_TEST_CASE("C++ wrapper: custom interfaces", "[c_api][cpp_wrapper]") {
    const auto data = make_data(NUM_VECTORS, 2);
    const std::span<const float> queries{data.data(), NUM_QUERIES * DIMENSION};

    CATCH_SECTION("Thread pool") {
        SequentialPool pool;
        auto builder = make_builder();
        builder.set_threadpool_custom(pool);
        auto index = builder.build(data);
        CATCH_REQUIRE(pool.calls > 0);
        CATCH_REQUIRE(index.get_num_threads() == 1);

        const size_t calls = pool.calls;
        CATCH_REQUIRE(index.search_topk(queries, K).num_queries() == NUM_QUERIES);
        CATCH_REQUIRE(pool.calls > calls);
    }

    CATCH_SECTION("An exception of the thread pool fails the operation") {
        ThrowingPool pool;
        auto builder = make_builder();
        builder.set_threadpool_custom(pool);
        try {
            builder.build(data);
            CATCH_FAIL("expected svs::c::error");
        } catch (const capi::error& e) {
            CATCH_REQUIRE(
                std::string_view{e.what()}.find("pool is broken") != std::string_view::npos
            );
        }
    }

    CATCH_SECTION("Allocator") {
        CountingResource resource;
        {
            auto builder = make_builder();
            builder.set_allocator_custom(resource);
            auto index = builder.build(data);
            CATCH_REQUIRE(resource.allocations > 0);
            CATCH_REQUIRE(index.search_topk(queries, K).num_queries() == NUM_QUERIES);
        }
        CATCH_REQUIRE(resource.deallocations == resource.allocations);
    }

    CATCH_SECTION("Log sink") {
        std::vector<std::pair<capi::log_level, std::string>> messages;
        auto sink = [&](capi::log_level level, std::string_view message) {
            messages.emplace_back(level, message);
        };
        auto logger = capi::logger::custom(sink);
        logger.set_level(capi::log_level::trace);

        auto builder = make_builder();
        // The sequential pool keeps the sink, which is not synchronized, on one thread.
        SequentialPool pool;
        builder.set_logger(logger).set_threadpool_custom(pool);
        auto index = builder.build(data);
        CATCH_REQUIRE(!messages.empty());
        CATCH_REQUIRE(std::all_of(messages.begin(), messages.end(), [](const auto& m) {
            return m.first >= capi::log_level::trace && !m.second.empty();
        }));
    }
}

CATCH_TEST_CASE("C++ wrapper: dynamic index", "[c_api][cpp_wrapper]") {
    const auto data = make_data(NUM_VECTORS, 3);
    const auto extra = make_data(4, 4);
    auto builder = make_builder();

    CATCH_SECTION("Add, delete, consolidate and compact") {
        std::vector<size_t> ids(NUM_VECTORS);
        std::iota(ids.begin(), ids.end(), size_t{100});
        auto index = builder.build_dynamic(data, ids);
        CATCH_REQUIRE(index.get_sync_kind() == capi::sync_kind::none);
        CATCH_REQUIRE(index.get_dimension() == DIMENSION);
        CATCH_REQUIRE(index.get_size() == NUM_VECTORS);
        CATCH_REQUIRE(index.has_id(100));
        CATCH_REQUIRE(!index.has_id(0));

        const std::vector<size_t> new_ids{5000, 5001, 5002, 5003};
        CATCH_REQUIRE(index.add_points(extra, new_ids) == 4);
        CATCH_REQUIRE(index.has_id(5003));
        CATCH_REQUIRE(index.search_topk(vector_at(extra, 2), 1)[0][0].id == 5002);

        const std::vector<size_t> deleted{100, 5000};
        CATCH_REQUIRE(index.delete_points(deleted) == 2);
        CATCH_REQUIRE(!index.has_id(100));
        index.consolidate();
        index.compact();
        CATCH_REQUIRE(index.get_size() == NUM_VECTORS + 2);

        auto all_ids = index.get_all_ids();
        CATCH_REQUIRE(all_ids.size() == NUM_VECTORS + 2);
        CATCH_REQUIRE(std::find(all_ids.begin(), all_ids.end(), 5000) == all_ids.end());

        CATCH_REQUIRE(thrown_code([&] {
                          index.add_points(extra, deleted);
                      }) == capi::error_code::invalid_argument);
    }

    CATCH_SECTION("IDs default to the positions of the vectors") {
        auto index = builder.build_dynamic(data);
        CATCH_REQUIRE(index.has_id(0));
        CATCH_REQUIRE(index.has_id(NUM_VECTORS - 1));
        CATCH_REQUIRE(!index.has_id(NUM_VECTORS));
    }

    CATCH_SECTION("Save, load and convert keep a mutated index") {
        auto index = builder.build_dynamic(data);
        const std::vector<size_t> new_ids{5000, 5001, 5002, 5003};
        index.add_points(extra, new_ids);
        const std::vector<size_t> deleted{1};
        index.delete_points(deleted);

        std::stringstream stream;
        index.save_stream(stream);
        auto loaded =
            builder.load_stream_dynamic(stream, {.sync = capi::sync_kind::global});
        CATCH_REQUIRE(loaded.get_sync_kind() == capi::sync_kind::global);
        CATCH_REQUIRE(loaded.get_size() == NUM_VECTORS + 3);
        CATCH_REQUIRE(loaded.has_id(5003));
        CATCH_REQUIRE(!loaded.has_id(1));

        TempDir dir;
        index.save(dir.path());
        CATCH_REQUIRE(builder.load_dynamic(dir.path()).get_size() == NUM_VECTORS + 3);

        auto converted = builder.convert_dynamic(index);
        CATCH_REQUIRE(converted.get_size() == NUM_VECTORS + 3);
    }

    CATCH_SECTION("Deletion task of a fine-grain index") {
        auto index = builder.build_dynamic(data, {}, {.sync = capi::sync_kind::fine_grain});
        CATCH_REQUIRE(index.get_sync_kind() == capi::sync_kind::fine_grain);

        const std::vector<size_t> id{7};
        size_t deleted = 0;
        auto task = index.create_points_deletion(id, &deleted);
        CATCH_REQUIRE(task);
        CATCH_REQUIRE(deleted == 1);
        CATCH_REQUIRE(!index.has_id(7));
        task.complete();
        CATCH_REQUIRE(!task);
        CATCH_REQUIRE(index.get_size() == NUM_VECTORS - 1);

        // A task that is not completed is dropped by its destructor.
        const std::vector<size_t> other{8};
        { auto dropped = index.create_points_deletion(other); }
        CATCH_REQUIRE(!index.has_id(8));

        // The fine-grain index takes one query per call.
        const std::span<const float> two_queries{data.data(), 2 * DIMENSION};
        CATCH_REQUIRE(thrown_code([&] {
                          index.search_topk(two_queries, K);
                      }) == capi::error_code::not_implemented);
    }
}
