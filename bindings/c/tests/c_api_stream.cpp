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

// C API
#include "svs/c/svs_c.h"

// catch2
#include "catch2/catch_test_macros.hpp"

// Test utilities
#include "c_api_test_utils.h"

// Standard library
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <string>
#include <string_view>
#include <vector>

namespace {

// The streambuf adapter's buffer size (bindings/c/src/stream.hpp); not part of the public
// API, so tests that depend on it hardcode the value.
constexpr size_t STREAM_BUFFER_SIZE = 64 * 1024;

// In-memory sink/source backing the stream interface tests, capped at `max_read` per call
// so tests can force short reads.
struct MemoryStream {
    std::vector<char> bytes;
    size_t pos = 0;
    size_t max_read = std::numeric_limits<size_t>::max();
};

size_t memory_stream_read(void* self, void* buf, size_t n, svs_error_h /*out_err*/) {
    auto* stream = static_cast<MemoryStream*>(self);
    size_t remaining = stream->bytes.size() - stream->pos;
    size_t to_copy = std::min({n, remaining, stream->max_read});
    std::memcpy(buf, stream->bytes.data() + stream->pos, to_copy);
    stream->pos += to_copy;
    return to_copy;
}

bool memory_stream_write(void* self, const void* buf, size_t n, svs_error_h /*out_err*/) {
    auto* stream = static_cast<MemoryStream*>(self);
    const auto* src = static_cast<const char*>(buf);
    stream->bytes.insert(stream->bytes.end(), src, src + n);
    return true;
}

bool always_fail_write(
    void* /*self*/, const void* /*buf*/, size_t /*n*/, svs_error_h /*out_err*/
) {
    return false;
}

bool oom_write(void* /*self*/, const void* /*buf*/, size_t /*n*/, svs_error_h out_err) {
    svs_error_set(out_err, SVS_ERROR_OUT_OF_MEMORY, "simulated allocator exhaustion");
    return false;
}

size_t oom_read(void* /*self*/, void* /*buf*/, size_t /*n*/, svs_error_h out_err) {
    svs_error_set(out_err, SVS_ERROR_OUT_OF_MEMORY, "simulated allocator exhaustion");
    return 0;
}

size_t over_report_read(void* /*self*/, void* /*buf*/, size_t n, svs_error_h /*out_err*/) {
    return n + 1;
}

size_t error_with_bytes_read(void* self, void* buf, size_t n, svs_error_h out_err) {
    size_t copied = memory_stream_read(self, buf, n, out_err);
    svs_error_set(out_err, SVS_ERROR_RUNTIME, "error reported alongside returned bytes");
    return copied;
}

bool fail_write_with_ok_error(
    void* /*self*/, const void* /*buf*/, size_t /*n*/, svs_error_h out_err
) {
    svs_error_set(out_err, SVS_OK, "no error, yet still failing");
    return false;
}

// Sized so the saved payload (data + graph) provably exceeds two StreamBuf write buffers:
// data alone is 200 * 700 * 4 = 560'000 bytes, well over 2 * STREAM_BUFFER_SIZE = 131'072.
constexpr size_t MULTIBUFFER_NUM_VECTORS = 200;
constexpr size_t MULTIBUFFER_DIMENSION = 700;

// Owns the algorithm/builder/index triple built over the oversized data set above, shared
// by the sections that need a multi-buffer payload instead of duplicating build setup.
struct MultiBufferIndex {
    svs_algorithm_h algorithm = nullptr;
    svs_index_builder_h builder = nullptr;
    svs_index_h index = nullptr;
};

MultiBufferIndex build_multibuffer_index(std::vector<float>& data, svs_error_h error) {
    MultiBufferIndex result;
    result.algorithm = svs_algorithm_create_vamana(16, 32, 50, error);
    result.builder = svs_index_builder_create(
        SVS_DISTANCE_METRIC_EUCLIDEAN, MULTIBUFFER_DIMENSION, result.algorithm, error
    );
    svs_index_builder_set_threadpool(
        result.builder, SVS_THREADPOOL_KIND_SINGLE_THREAD, 1, error
    );
    generate_test_data(data, MULTIBUFFER_NUM_VECTORS, MULTIBUFFER_DIMENSION);
    result.index =
        svs_index_build(result.builder, data.data(), MULTIBUFFER_NUM_VECTORS, error);
    return result;
}

// Rejects a write smaller than the adapter's buffer and counts the full-size writes that
// succeeded before it, so a test can assert the failure was the *last* of several writes.
struct CountingFailSink {
    MemoryStream stream;
    size_t full_write_count = 0;
};

bool fail_partial_write_counted(
    void* self, const void* buf, size_t n, svs_error_h out_err
) {
    auto* sink = static_cast<CountingFailSink*>(self);
    if (n < STREAM_BUFFER_SIZE) {
        svs_error_set(out_err, SVS_ERROR_RUNTIME, "refusing partial write");
        return false;
    }
    sink->full_write_count++;
    return memory_stream_write(&sink->stream, buf, n, out_err);
}

// Fails once, on the fail_at_invocation'th call, then records any later call: a
// redelivery after failure means a rejected chunk reached the callback again.
struct RecordingFailSink {
    size_t fail_at_invocation = 0;
    size_t invocation_count = 0;
    size_t invocations_after_failure = 0;
    bool has_failed = false;
};

bool fail_after_n_write(void* self, const void* /*buf*/, size_t n, svs_error_h out_err) {
    auto* sink = static_cast<RecordingFailSink*>(self);
    if (sink->has_failed) {
        sink->invocations_after_failure++;
        return false;
    }
    sink->invocation_count++;
    if (sink->invocation_count == sink->fail_at_invocation) {
        sink->has_failed = true;
        svs_error_set(out_err, SVS_ERROR_RUNTIME, "simulated failure mid-stream");
        return false;
    }
    return true;
}

enum class StorageKind { Float16, ScalarQuantization, Lvq, LeanVec };

constexpr std::array<StorageKind, 4> STORAGE_KINDS = {
    StorageKind::Float16,
    StorageKind::ScalarQuantization,
    StorageKind::Lvq,
    StorageKind::LeanVec,
};

const char* storage_kind_name(StorageKind kind) {
    switch (kind) {
        case StorageKind::Float16:
            return "float16";
        case StorageKind::ScalarQuantization:
            return "scalar quantization (int8)";
        case StorageKind::Lvq:
            return "LVQ (int4 primary, int8 residual)";
        case StorageKind::LeanVec:
            return "LeanVec (int4 primary, int8 secondary)";
    }
    return "unknown";
}

svs_storage_h create_storage_case(StorageKind kind, size_t dimension, svs_error_h error) {
    switch (kind) {
        case StorageKind::Float16:
            return svs_storage_create_simple(SVS_DATA_TYPE_FLOAT16, error);
        case StorageKind::ScalarQuantization:
            return svs_storage_create_sq(SVS_DATA_TYPE_INT8, error);
        case StorageKind::Lvq:
            return svs_storage_create_lvq(SVS_DATA_TYPE_INT4, SVS_DATA_TYPE_INT8, error);
        case StorageKind::LeanVec:
            return svs_storage_create_leanvec(
                dimension / 2, SVS_DATA_TYPE_INT4, SVS_DATA_TYPE_INT8, error
            );
    }
    return nullptr;
}

// Compressed storages need not reproduce pre-save distances bit for bit.
bool distance_within_tolerance(float reloaded, float original) {
    float scale = std::max({std::fabs(reloaded), std::fabs(original), 1.0f});
    return std::fabs(reloaded - original) <= 1e-3f * scale;
}

} // namespace

CATCH_TEST_CASE("C API Stream Save and Load", "[c_api][index][stream]") {
    const size_t NUM_VECTORS = 100;
    const size_t DIMENSION = 32;
    const size_t K = 5;

    std::vector<float> data;
    std::vector<float> queries;
    generate_test_data(data, NUM_VECTORS, DIMENSION);
    generate_test_data(queries, 3, DIMENSION);

    svs_error_h error = svs_error_create();

    svs_algorithm_h algorithm = svs_algorithm_create_vamana(16, 32, 50, error);
    CATCH_REQUIRE(algorithm != nullptr);

    svs_index_builder_h builder = svs_index_builder_create(
        SVS_DISTANCE_METRIC_EUCLIDEAN, DIMENSION, algorithm, error
    );
    CATCH_REQUIRE(builder != nullptr);

    // Single-threaded so a greedy search visits the same path on both indexes.
    bool success = svs_index_builder_set_threadpool(
        builder, SVS_THREADPOOL_KIND_SINGLE_THREAD, 1, error
    );
    CATCH_REQUIRE(success);
    CATCH_REQUIRE(svs_error_ok(error));

    CATCH_SECTION("Static round-trip through an in-memory stream") {
        svs_index_h index = svs_index_build(builder, data.data(), NUM_VECTORS, error);
        CATCH_REQUIRE(index != nullptr);

        svs_search_results_t before = SVS_INIT_SEARCH_RESULTS();
        CATCH_REQUIRE(svs_index_search_topk(
            index, queries.data(), 3, K, &before, nullptr, nullptr, error
        ));
        CATCH_REQUIRE(svs_error_ok(error));

        MemoryStream stream;
        svs_stream_interface_ops write_ops =
            SVS_INIT_STREAM_OPS(nullptr, memory_stream_write);
        svs_stream_interface out_stream = SVS_MAKE_INTERFACE(&stream, write_ops);
        CATCH_REQUIRE(svs_index_save_stream(index, &out_stream, error));
        CATCH_REQUIRE(svs_error_ok(error));

        svs_stream_interface_ops read_ops =
            SVS_INIT_STREAM_OPS(memory_stream_read, nullptr);
        svs_stream_interface in_stream = SVS_MAKE_INTERFACE(&stream, read_ops);
        svs_index_h loaded = svs_index_load_stream(builder, &in_stream, error);
        CATCH_REQUIRE(loaded != nullptr);
        CATCH_REQUIRE(svs_error_ok(error));

        svs_search_results_t after = SVS_INIT_SEARCH_RESULTS();
        CATCH_REQUIRE(svs_index_search_topk(
            loaded, queries.data(), 3, K, &after, nullptr, nullptr, error
        ));
        CATCH_REQUIRE(svs_error_ok(error));
        CATCH_REQUIRE(after.num_queries == before.num_queries);
        for (size_t i = 0; i < before.num_queries * K; ++i) {
            CATCH_REQUIRE(after.indices[i] == before.indices[i]);
            CATCH_REQUIRE(after.distances[i] == before.distances[i]);
        }

        svs_search_results_free(&before);
        svs_search_results_free(&after);
        svs_index_free(loaded);
        svs_index_free(index);
    }

    CATCH_SECTION("Round-trip through an in-memory stream spanning multiple write buffers"
    ) {
        std::vector<float> big_data;
        MultiBufferIndex mb = build_multibuffer_index(big_data, error);
        CATCH_REQUIRE(mb.algorithm != nullptr);
        CATCH_REQUIRE(mb.builder != nullptr);
        CATCH_REQUIRE(mb.index != nullptr);
        CATCH_REQUIRE(svs_error_ok(error));

        std::vector<float> big_queries;
        generate_test_data(big_queries, 3, MULTIBUFFER_DIMENSION);

        svs_search_results_t before = SVS_INIT_SEARCH_RESULTS();
        CATCH_REQUIRE(svs_index_search_topk(
            mb.index, big_queries.data(), 3, K, &before, nullptr, nullptr, error
        ));
        CATCH_REQUIRE(svs_error_ok(error));

        MemoryStream stream;
        svs_stream_interface_ops write_ops =
            SVS_INIT_STREAM_OPS(nullptr, memory_stream_write);
        svs_stream_interface out_stream = SVS_MAKE_INTERFACE(&stream, write_ops);
        CATCH_REQUIRE(svs_index_save_stream(mb.index, &out_stream, error));
        CATCH_REQUIRE(svs_error_ok(error));
        // Proves the write path flushed several full buffers and a trailing partial one,
        // and the read path below refills the get area several times.
        CATCH_REQUIRE(stream.bytes.size() > 2 * STREAM_BUFFER_SIZE);

        svs_stream_interface_ops read_ops =
            SVS_INIT_STREAM_OPS(memory_stream_read, nullptr);
        svs_stream_interface in_stream = SVS_MAKE_INTERFACE(&stream, read_ops);
        svs_index_h loaded = svs_index_load_stream(mb.builder, &in_stream, error);
        CATCH_REQUIRE(loaded != nullptr);
        CATCH_REQUIRE(svs_error_ok(error));

        svs_search_results_t after = SVS_INIT_SEARCH_RESULTS();
        CATCH_REQUIRE(svs_index_search_topk(
            loaded, big_queries.data(), 3, K, &after, nullptr, nullptr, error
        ));
        CATCH_REQUIRE(svs_error_ok(error));
        CATCH_REQUIRE(after.num_queries == before.num_queries);
        for (size_t i = 0; i < before.num_queries * K; ++i) {
            CATCH_REQUIRE(after.indices[i] == before.indices[i]);
            CATCH_REQUIRE(after.distances[i] == before.distances[i]);
        }

        svs_search_results_free(&before);
        svs_search_results_free(&after);
        svs_index_free(loaded);
        svs_index_free(mb.index);
        svs_index_builder_free(mb.builder);
        svs_algorithm_free(mb.algorithm);
    }

    CATCH_SECTION("Save fails when only the final partial flush fails") {
        std::vector<float> big_data;
        MultiBufferIndex mb = build_multibuffer_index(big_data, error);
        CATCH_REQUIRE(mb.index != nullptr);
        CATCH_REQUIRE(svs_error_ok(error));

        MemoryStream probe;
        svs_stream_interface_ops probe_ops =
            SVS_INIT_STREAM_OPS(nullptr, memory_stream_write);
        svs_stream_interface probe_stream = SVS_MAKE_INTERFACE(&probe, probe_ops);
        CATCH_REQUIRE(svs_index_save_stream(mb.index, &probe_stream, error));
        // Needs two full buffers plus a partial one; otherwise the only flush failing
        // looks the same as the final one failing.
        CATCH_REQUIRE(probe.bytes.size() > 2 * STREAM_BUFFER_SIZE);
        // The sink rejects only writes shorter than the buffer; a payload ending exactly
        // on a buffer boundary leaves nothing for it to catch.
        CATCH_REQUIRE(probe.bytes.size() % STREAM_BUFFER_SIZE != 0);

        CountingFailSink sink;
        svs_stream_interface_ops fail_ops =
            SVS_INIT_STREAM_OPS(nullptr, fail_partial_write_counted);
        svs_stream_interface fail_stream = SVS_MAKE_INTERFACE(&sink, fail_ops);
        CATCH_REQUIRE_FALSE(svs_index_save_stream(mb.index, &fail_stream, error));
        CATCH_REQUIRE_FALSE(svs_error_ok(error));
        // At least two full-size writes must have succeeded before the failing partial one,
        // or this is once again just "the single flush failed".
        CATCH_REQUIRE(sink.full_write_count >= 2);

        svs_index_free(mb.index);
        svs_index_builder_free(mb.builder);
        svs_algorithm_free(mb.algorithm);
    }

    CATCH_SECTION("Write failure never redelivers the same bytes during destructor unwind"
    ) {
        std::vector<float> big_data;
        MultiBufferIndex mb = build_multibuffer_index(big_data, error);
        CATCH_REQUIRE(mb.index != nullptr);
        CATCH_REQUIRE(svs_error_ok(error));

        // Fails on the 3rd of many calls, so bytes remain that a double-delivery bug
        // would hand to the callback again.
        RecordingFailSink sink;
        sink.fail_at_invocation = 3;
        svs_stream_interface_ops fail_ops =
            SVS_INIT_STREAM_OPS(nullptr, fail_after_n_write);
        svs_stream_interface fail_stream = SVS_MAKE_INTERFACE(&sink, fail_ops);
        CATCH_REQUIRE_FALSE(svs_index_save_stream(mb.index, &fail_stream, error));
        CATCH_REQUIRE_FALSE(svs_error_ok(error));
        CATCH_REQUIRE(sink.invocation_count == 3);
        CATCH_REQUIRE(sink.invocations_after_failure == 0);

        svs_index_free(mb.index);
        svs_index_builder_free(mb.builder);
        svs_algorithm_free(mb.algorithm);
    }

    CATCH_SECTION("Write callback failure aborts save") {
        svs_index_h index = svs_index_build(builder, data.data(), NUM_VECTORS, error);
        CATCH_REQUIRE(index != nullptr);

        svs_stream_interface_ops fail_ops = SVS_INIT_STREAM_OPS(nullptr, always_fail_write);
        svs_stream_interface fail_stream = SVS_MAKE_INTERFACE(nullptr, fail_ops);
        CATCH_REQUIRE_FALSE(svs_index_save_stream(index, &fail_stream, error));
        CATCH_REQUIRE_FALSE(svs_error_ok(error));

        svs_index_free(index);
    }

    CATCH_SECTION("Write callback reports a specific error code") {
        svs_index_h index = svs_index_build(builder, data.data(), NUM_VECTORS, error);
        CATCH_REQUIRE(index != nullptr);

        svs_stream_interface_ops fail_ops = SVS_INIT_STREAM_OPS(nullptr, oom_write);
        svs_stream_interface fail_stream = SVS_MAKE_INTERFACE(nullptr, fail_ops);
        CATCH_REQUIRE_FALSE(svs_index_save_stream(index, &fail_stream, error));
        CATCH_REQUIRE(svs_error_get_code(error) == SVS_ERROR_OUT_OF_MEMORY);
        const auto expected = "Stream write callback failed: (" +
                              std::to_string(SVS_ERROR_OUT_OF_MEMORY) +
                              ") simulated allocator exhaustion";
        CATCH_CHECK(svs_error_get_message(error) == expected);

        svs_index_free(index);
    }

    CATCH_SECTION("Read callback reports a specific error code") {
        svs_stream_interface_ops fail_ops = SVS_INIT_STREAM_OPS(oom_read, nullptr);
        svs_stream_interface fail_stream = SVS_MAKE_INTERFACE(nullptr, fail_ops);
        svs_index_h loaded = svs_index_load_stream(builder, &fail_stream, error);
        CATCH_REQUIRE(loaded == nullptr);
        CATCH_REQUIRE(svs_error_get_code(error) == SVS_ERROR_OUT_OF_MEMORY);
        const auto expected = "Stream read callback failed: (" +
                              std::to_string(SVS_ERROR_OUT_OF_MEMORY) +
                              ") simulated allocator exhaustion";
        CATCH_CHECK(svs_error_get_message(error) == expected);

        CATCH_CHECK(svs_index_load_stream(builder, &fail_stream, nullptr) == nullptr);
    }

    CATCH_SECTION("Short reads and EOF on load") {
        svs_index_h index = svs_index_build(builder, data.data(), NUM_VECTORS, error);
        CATCH_REQUIRE(index != nullptr);

        MemoryStream stream;
        svs_stream_interface_ops write_ops =
            SVS_INIT_STREAM_OPS(nullptr, memory_stream_write);
        svs_stream_interface out_stream = SVS_MAKE_INTERFACE(&stream, write_ops);
        CATCH_REQUIRE(svs_index_save_stream(index, &out_stream, error));

        // Hand back at most 3 bytes per call, forcing many short reads before the final
        // 0-byte EOF.
        stream.max_read = 3;
        svs_stream_interface_ops read_ops =
            SVS_INIT_STREAM_OPS(memory_stream_read, nullptr);
        svs_stream_interface in_stream = SVS_MAKE_INTERFACE(&stream, read_ops);
        svs_index_h loaded = svs_index_load_stream(builder, &in_stream, error);
        CATCH_REQUIRE(loaded != nullptr);
        CATCH_REQUIRE(svs_error_ok(error));

        svs_search_results_t results = SVS_INIT_SEARCH_RESULTS();
        CATCH_REQUIRE(svs_index_search_topk(
            loaded, queries.data(), 3, K, &results, nullptr, nullptr, error
        ));
        CATCH_REQUIRE(svs_error_ok(error));
        CATCH_REQUIRE(results.num_queries == 3);

        svs_search_results_free(&results);
        svs_index_free(loaded);
        svs_index_free(index);
    }

    CATCH_SECTION("Load fails on an empty stream instead of hanging or crashing") {
        MemoryStream stream;
        svs_stream_interface_ops read_ops =
            SVS_INIT_STREAM_OPS(memory_stream_read, nullptr);
        svs_stream_interface in_stream = SVS_MAKE_INTERFACE(&stream, read_ops);
        svs_index_h loaded = svs_index_load_stream(builder, &in_stream, error);
        CATCH_REQUIRE(loaded == nullptr);
        CATCH_REQUIRE_FALSE(svs_error_ok(error));
    }

    CATCH_SECTION("Load fails on a stream truncated partway through a valid payload") {
        svs_index_h index = svs_index_build(builder, data.data(), NUM_VECTORS, error);
        CATCH_REQUIRE(index != nullptr);

        MemoryStream stream;
        svs_stream_interface_ops write_ops =
            SVS_INIT_STREAM_OPS(nullptr, memory_stream_write);
        svs_stream_interface out_stream = SVS_MAKE_INTERFACE(&stream, write_ops);
        CATCH_REQUIRE(svs_index_save_stream(index, &out_stream, error));
        CATCH_REQUIRE(svs_error_ok(error));

        // Cut the valid payload in half: the read callback hands back real bytes for a
        // while, then reports EOF (0 bytes) before the format is fully consumed.
        CATCH_REQUIRE(stream.bytes.size() > 1);
        stream.bytes.resize(stream.bytes.size() / 2);
        stream.pos = 0;

        svs_stream_interface_ops read_ops =
            SVS_INIT_STREAM_OPS(memory_stream_read, nullptr);
        svs_stream_interface in_stream = SVS_MAKE_INTERFACE(&stream, read_ops);
        svs_index_h loaded = svs_index_load_stream(builder, &in_stream, error);
        CATCH_REQUIRE(loaded == nullptr);
        CATCH_REQUIRE_FALSE(svs_error_ok(error));

        svs_index_free(index);
    }

    CATCH_SECTION("Load fails when the last 16 bytes of a valid payload are missing") {
        svs_index_h index = svs_index_build(builder, data.data(), NUM_VECTORS, error);
        CATCH_REQUIRE(index != nullptr);

        MemoryStream stream;
        svs_stream_interface_ops write_ops =
            SVS_INIT_STREAM_OPS(nullptr, memory_stream_write);
        svs_stream_interface out_stream = SVS_MAKE_INTERFACE(&stream, write_ops);
        CATCH_REQUIRE(svs_index_save_stream(index, &out_stream, error));
        CATCH_REQUIRE(svs_error_ok(error));
        CATCH_REQUIRE(stream.bytes.size() > 16);
        stream.bytes.resize(stream.bytes.size() - 16);
        stream.pos = 0;

        svs_stream_interface_ops read_ops =
            SVS_INIT_STREAM_OPS(memory_stream_read, nullptr);
        svs_stream_interface in_stream = SVS_MAKE_INTERFACE(&stream, read_ops);
        svs_index_h loaded = svs_index_load_stream(builder, &in_stream, error);
        CATCH_REQUIRE(loaded == nullptr);
        CATCH_REQUIRE_FALSE(svs_error_ok(error));

        svs_index_free(index);
    }

    CATCH_SECTION("Dynamic load fails when the last 16 bytes of a valid payload are missing"
    ) {
        std::vector<size_t> ids(NUM_VECTORS);
        std::iota(ids.begin(), ids.end(), size_t{0});
        const size_t BLOCK_SIZE = 1024 * 1024;
        svs_index_h index = svs_index_build_dynamic(
            builder, data.data(), ids.data(), NUM_VECTORS, BLOCK_SIZE, error
        );
        CATCH_REQUIRE(index != nullptr);

        MemoryStream stream;
        svs_stream_interface_ops write_ops =
            SVS_INIT_STREAM_OPS(nullptr, memory_stream_write);
        svs_stream_interface out_stream = SVS_MAKE_INTERFACE(&stream, write_ops);
        CATCH_REQUIRE(svs_index_save_stream(index, &out_stream, error));
        CATCH_REQUIRE(svs_error_ok(error));
        CATCH_REQUIRE(stream.bytes.size() > 16);
        stream.bytes.resize(stream.bytes.size() - 16);
        stream.pos = 0;

        svs_stream_interface_ops read_ops =
            SVS_INIT_STREAM_OPS(memory_stream_read, nullptr);
        svs_stream_interface in_stream = SVS_MAKE_INTERFACE(&stream, read_ops);
        svs_index_h loaded =
            svs_index_load_stream_dynamic(builder, &in_stream, BLOCK_SIZE, error);
        CATCH_REQUIRE(loaded == nullptr);
        CATCH_REQUIRE_FALSE(svs_error_ok(error));

        svs_index_free(index);
    }

    CATCH_SECTION("Read callback returning more bytes than requested fails the load") {
        svs_stream_interface_ops fail_ops = SVS_INIT_STREAM_OPS(over_report_read, nullptr);
        svs_stream_interface fail_stream = SVS_MAKE_INTERFACE(nullptr, fail_ops);
        svs_index_h loaded = svs_index_load_stream(builder, &fail_stream, error);
        CATCH_REQUIRE(loaded == nullptr);
        CATCH_REQUIRE_FALSE(svs_error_ok(error));
    }

    CATCH_SECTION("Read callback error is honored even when it also returns bytes") {
        svs_index_h index = svs_index_build(builder, data.data(), NUM_VECTORS, error);
        CATCH_REQUIRE(index != nullptr);

        MemoryStream stream;
        svs_stream_interface_ops write_ops =
            SVS_INIT_STREAM_OPS(nullptr, memory_stream_write);
        svs_stream_interface out_stream = SVS_MAKE_INTERFACE(&stream, write_ops);
        CATCH_REQUIRE(svs_index_save_stream(index, &out_stream, error));
        CATCH_REQUIRE(svs_error_ok(error));

        svs_stream_interface_ops read_ops =
            SVS_INIT_STREAM_OPS(error_with_bytes_read, nullptr);
        svs_stream_interface in_stream = SVS_MAKE_INTERFACE(&stream, read_ops);
        svs_index_h loaded = svs_index_load_stream(builder, &in_stream, error);
        CATCH_REQUIRE(loaded == nullptr);
        CATCH_REQUIRE(svs_error_get_code(error) == SVS_ERROR_RUNTIME);

        svs_index_free(index);
    }

    CATCH_SECTION("Write callback failure with SVS_OK error is not reported as success") {
        svs_index_h index = svs_index_build(builder, data.data(), NUM_VECTORS, error);
        CATCH_REQUIRE(index != nullptr);

        svs_stream_interface_ops fail_ops =
            SVS_INIT_STREAM_OPS(nullptr, fail_write_with_ok_error);
        svs_stream_interface fail_stream = SVS_MAKE_INTERFACE(nullptr, fail_ops);
        CATCH_REQUIRE_FALSE(svs_index_save_stream(index, &fail_stream, error));
        CATCH_REQUIRE_FALSE(svs_error_ok(error));
        CATCH_REQUIRE(svs_error_get_code(error) == SVS_ERROR_UNKNOWN);

        svs_index_free(index);
    }

    CATCH_SECTION("Dynamic round-trip, add_points, and search") {
        std::vector<size_t> ids(NUM_VECTORS);
        std::iota(ids.begin(), ids.end(), size_t{0});
        const size_t BLOCK_SIZE = 1024 * 1024;
        svs_index_h index = svs_index_build_dynamic(
            builder, data.data(), ids.data(), NUM_VECTORS, BLOCK_SIZE, error
        );
        CATCH_REQUIRE(index != nullptr);

        svs_search_results_t before = SVS_INIT_SEARCH_RESULTS();
        CATCH_REQUIRE(svs_index_search_topk(
            index, queries.data(), 3, K, &before, nullptr, nullptr, error
        ));
        CATCH_REQUIRE(svs_error_ok(error));

        MemoryStream stream;
        svs_stream_interface_ops write_ops =
            SVS_INIT_STREAM_OPS(nullptr, memory_stream_write);
        svs_stream_interface out_stream = SVS_MAKE_INTERFACE(&stream, write_ops);
        CATCH_REQUIRE(svs_index_save_stream(index, &out_stream, error));
        CATCH_REQUIRE(svs_error_ok(error));

        svs_stream_interface_ops read_ops =
            SVS_INIT_STREAM_OPS(memory_stream_read, nullptr);
        svs_stream_interface in_stream = SVS_MAKE_INTERFACE(&stream, read_ops);
        svs_index_h loaded =
            svs_index_load_stream_dynamic(builder, &in_stream, BLOCK_SIZE, error);
        CATCH_REQUIRE(loaded != nullptr);
        CATCH_REQUIRE(svs_error_ok(error));

        // Compares element-by-element against the pre-save index, so a load that
        // corrupts data or graph cannot pass just by returning.
        svs_search_results_t after = SVS_INIT_SEARCH_RESULTS();
        CATCH_REQUIRE(svs_index_search_topk(
            loaded, queries.data(), 3, K, &after, nullptr, nullptr, error
        ));
        CATCH_REQUIRE(svs_error_ok(error));
        CATCH_REQUIRE(after.num_queries == before.num_queries);
        for (size_t i = 0; i < before.num_queries * K; ++i) {
            CATCH_REQUIRE(after.indices[i] == before.indices[i]);
            CATCH_REQUIRE(after.distances[i] == before.distances[i]);
        }
        svs_search_results_free(&before);
        svs_search_results_free(&after);

        std::vector<float> new_data;
        std::vector<size_t> new_ids = {NUM_VECTORS, NUM_VECTORS + 1};
        generate_test_data(new_data, 2, DIMENSION);
        size_t added_count = 0;
        CATCH_REQUIRE(svs_index_dynamic_add_points(
            loaded, new_data.data(), new_ids.data(), 2, &added_count, error
        ));
        CATCH_REQUIRE(added_count == 2);
        CATCH_REQUIRE(svs_error_ok(error));

        svs_search_results_t results = SVS_INIT_SEARCH_RESULTS();
        CATCH_REQUIRE(svs_index_search_topk(
            loaded, queries.data(), 3, K, &results, nullptr, nullptr, error
        ));
        CATCH_REQUIRE(svs_error_ok(error));
        CATCH_REQUIRE(results.num_queries == 3);

        // Queries with a newly added point's exact vector and requires its id in the
        // result, so a load that dropped or corrupted the graph cannot pass on count alone.
        std::vector<float> probe_query(
            new_data.begin(), new_data.begin() + static_cast<ptrdiff_t>(DIMENSION)
        );
        svs_search_results_t probe_results = SVS_INIT_SEARCH_RESULTS();
        CATCH_REQUIRE(svs_index_search_topk(
            loaded, probe_query.data(), 1, K, &probe_results, nullptr, nullptr, error
        ));
        CATCH_REQUIRE(svs_error_ok(error));
        bool found_new_id = std::any_of(
            probe_results.indices,
            probe_results.indices + K,
            [new_id = new_ids[0]](size_t idx) { return idx == new_id; }
        );
        CATCH_REQUIRE(found_new_id);

        svs_search_results_free(&results);
        svs_search_results_free(&probe_results);
        svs_index_free(loaded);
        svs_index_free(index);
    }

    CATCH_SECTION("Dynamic directory and stream loads with sync kind") {
        std::vector<size_t> ids(NUM_VECTORS);
        std::iota(ids.begin(), ids.end(), size_t{0});
        const size_t BLOCK_SIZE = 1024 * 1024;
        svs_index_h index = svs_index_build_dynamic(
            builder, data.data(), ids.data(), NUM_VECTORS, BLOCK_SIZE, error
        );
        CATCH_REQUIRE(index != nullptr);

        MemoryStream stream;
        svs_stream_interface_ops write_ops =
            SVS_INIT_STREAM_OPS(nullptr, memory_stream_write);
        svs_stream_interface out_stream = SVS_MAKE_INTERFACE(&stream, write_ops);
        CATCH_REQUIRE(svs_index_save_stream(index, &out_stream, error));
        CATCH_REQUIRE(svs_error_ok(error));

        svs_stream_interface_ops read_ops =
            SVS_INIT_STREAM_OPS(memory_stream_read, nullptr);
        svs_stream_interface in_stream = SVS_MAKE_INTERFACE(&stream, read_ops);
        svs_dynamic_index_params_t params = SVS_INIT_DYNAMIC_INDEX_PARAMS();
        params.blocksize_bytes = BLOCK_SIZE;
        params.sync_kind = SVS_SYNC_KIND_FINE_GRAIN;
        svs_index_h loaded =
            svs_index_load_stream_dynamic_ex(builder, &in_stream, &params, error);
        CATCH_REQUIRE(loaded != nullptr);

        svs_sync_kind_t kind = SVS_SYNC_KIND_NONE;
        CATCH_REQUIRE(svs_index_dynamic_get_sync_kind(loaded, &kind, error));
        CATCH_REQUIRE(kind == SVS_SYNC_KIND_FINE_GRAIN);
        size_t size = 0;
        CATCH_REQUIRE(svs_index_get_size(loaded, &size, error));
        CATCH_REQUIRE(size == NUM_VECTORS);
        svs_index_free(loaded);

        // NULL params selects the defaults, i.e. no synchronization.
        stream.pos = 0;
        loaded = svs_index_load_stream_dynamic_ex(builder, &in_stream, nullptr, error);
        CATCH_REQUIRE(loaded != nullptr);
        kind = SVS_SYNC_KIND_FINE_GRAIN;
        CATCH_REQUIRE(svs_index_dynamic_get_sync_kind(loaded, &kind, error));
        CATCH_REQUIRE(kind == SVS_SYNC_KIND_NONE);
        svs_index_free(loaded);

        TempDir dir;
        CATCH_REQUIRE(svs_index_save(index, dir.string().c_str(), error));
        svs_index_builder_h smaller_builder = svs_index_builder_create(
            SVS_DISTANCE_METRIC_EUCLIDEAN, DIMENSION - 1, algorithm, error
        );
        CATCH_REQUIRE(smaller_builder != nullptr);
        CATCH_REQUIRE(svs_index_builder_set_threadpool(
            smaller_builder, SVS_THREADPOOL_KIND_SINGLE_THREAD, 1, error
        ));

        for (auto sync_kind :
             {SVS_SYNC_KIND_NONE, SVS_SYNC_KIND_GLOBAL, SVS_SYNC_KIND_FINE_GRAIN}) {
            CATCH_CAPTURE(sync_kind);
            params.sync_kind = sync_kind;
            CATCH_REQUIRE(
                svs_index_load_dynamic_ex(
                    smaller_builder, dir.string().c_str(), &params, error
                ) == nullptr
            );
            CATCH_REQUIRE(svs_error_get_code(error) == SVS_ERROR_INVALID_ARGUMENT);

            stream.pos = 0;
            CATCH_REQUIRE(
                svs_index_load_stream_dynamic_ex(
                    smaller_builder, &in_stream, &params, error
                ) == nullptr
            );
            CATCH_REQUIRE(svs_error_get_code(error) == SVS_ERROR_INVALID_ARGUMENT);
        }
        svs_index_builder_free(smaller_builder);
        svs_index_free(index);
    }

    CATCH_SECTION("Fine-grained load rejects inconsistent index data") {
        TrackingAllocator tracker;
        svs_allocator_ops_t ops = SVS_INIT_ALLOCATOR_OPS(
            tracking_allocator_allocate, tracking_allocator_deallocate
        );
        svs_allocator_t allocator = SVS_MAKE_INTERFACE(&tracker, ops);
        CATCH_REQUIRE(svs_index_builder_set_allocator_custom(builder, &allocator, error));

        // A single-digit slot count lets us change the TOML entry point in place.
        constexpr size_t live = 6;
        constexpr size_t slots = live + 1;
        svs_dynamic_index_params_t params = SVS_INIT_DYNAMIC_INDEX_PARAMS();
        params.sync_kind = SVS_SYNC_KIND_FINE_GRAIN;
        params.blocksize_bytes = 1 << 20;
        using Index = std::unique_ptr<svs_index, decltype(&svs_index_free)>;
        Index index{
            svs_index_build_dynamic_ex(builder, data.data(), nullptr, live, &params, error),
            svs_index_free};
        CATCH_REQUIRE(index != nullptr);
        // A new point cannot be the entry point. Leave an unmapped Empty slot so
        // an unknown state cannot be rejected by the translator checks alone.
        CATCH_REQUIRE(svs_index_dynamic_add_points(
            index.get(), data.data() + live * DIMENSION, &live, 1, nullptr, error
        ));
        CATCH_REQUIRE(svs_index_dynamic_delete_points(index.get(), &live, 1, nullptr, error)
        );
        CATCH_REQUIRE(svs_index_dynamic_consolidate(index.get(), error));

        MemoryStream saved;
        svs_stream_interface_ops write_ops =
            SVS_INIT_STREAM_OPS(nullptr, memory_stream_write);
        svs_stream_interface output = SVS_MAKE_INTERFACE(&saved, write_ops);
        CATCH_REQUIRE(svs_index_save_stream(index.get(), &output, error));
        index.reset();
        CATCH_REQUIRE(tracker.live_bytes.load() == 0);

        auto damaged = saved;
        auto& bytes = damaged.bytes;
        // Native streams start with a uint64_t magic. Each metadata table is
        // prefixed by its padded byte count. Translation pairs have no padding.
        auto table_end = [&](size_t offset) {
            uint64_t length;
            CATCH_REQUIRE(offset + sizeof(length) <= bytes.size());
            std::memcpy(&length, bytes.data() + offset, sizeof(length));
            offset += sizeof(length);
            CATCH_REQUIRE(length <= bytes.size() - offset);
            return offset + static_cast<size_t>(length);
        };
        const auto translations = table_end(sizeof(uint64_t));
        constexpr size_t pair_size = sizeof(uint64_t) + sizeof(uint32_t);
        const auto status = translations + live * pair_size;
        const auto vectors = table_end(status + slots);
        const auto graph = table_end(vectors + slots * DIMENSION * sizeof(float));
        CATCH_REQUIRE(bytes[status + live] == 0);
        CATCH_REQUIRE(graph + 2 * sizeof(uint32_t) <= bytes.size());
        auto write_id = [&](size_t offset, uint32_t value) {
            std::memcpy(bytes.data() + offset, &value, sizeof(value));
        };
        auto set_number = [&](std::string_view key, char digit) {
            std::string_view view{bytes.data(), bytes.size()};
            auto start = view.find(key);
            CATCH_REQUIRE(start != std::string_view::npos);
            start += key.size();
            const auto end = view.find_first_not_of("0123456789", start);
            CATCH_REQUIRE(end > start);
            CATCH_REQUIRE(end < bytes.size());
            std::fill_n(bytes.data() + start, end - start, ' ');
            bytes[start] = digit;
        };

        bool reject_before_data = false;
        auto load_params = params;
        using Builder =
            std::unique_ptr<svs_index_builder, decltype(&svs_index_builder_free)>;
        Builder other{nullptr, svs_index_builder_free};
        CATCH_SECTION("Neighbor outside the graph") {
            write_id(graph, 1);
            write_id(graph + sizeof(uint32_t), slots);
        }
        CATCH_SECTION("Degree exceeds the row capacity") {
            write_id(graph, std::numeric_limits<uint32_t>::max());
        }
        CATCH_SECTION("Unknown slot state") { bytes[status + live] = 3; }
        CATCH_SECTION("Pending slot") { bytes[status + live] = 4; }
        CATCH_SECTION("Consolidating slot") { bytes[status + live] = 5; }
        CATCH_SECTION("Duplicate external ID") {
            reject_before_data = true;
            std::memcpy(
                bytes.data() + translations + pair_size,
                bytes.data() + translations,
                sizeof(uint64_t)
            );
        }
        CATCH_SECTION("Duplicate internal ID") {
            reject_before_data = true;
            const auto first = translations + sizeof(uint64_t);
            std::memcpy(
                bytes.data() + first + pair_size, bytes.data() + first, sizeof(uint32_t)
            );
        }
        CATCH_SECTION("Internal ID outside the slot table") {
            reject_before_data = true;
            write_id(translations + sizeof(uint64_t), slots);
        }
        CATCH_SECTION("More translations than slots") {
            reject_before_data = true;
            set_number("num_status = ", '5');
        }
        CATCH_SECTION("Entry point outside the graph") {
            set_number("entry_point = ", '9');
        }
        CATCH_SECTION("Zero dimensions") {
            reject_before_data = true;
            set_number("dims = ", '0');
        }
        CATCH_SECTION("Builder dimension mismatch") {
            other.reset(svs_index_builder_create(
                SVS_DISTANCE_METRIC_EUCLIDEAN, DIMENSION - 1, algorithm, error
            ));
            CATCH_REQUIRE(other != nullptr);
            CATCH_REQUIRE(svs_index_builder_set_threadpool(
                other.get(), SVS_THREADPOOL_KIND_SINGLE_THREAD, 1, error
            ));
            CATCH_REQUIRE(
                svs_index_builder_set_allocator_custom(other.get(), &allocator, error)
            );
        }
        CATCH_SECTION("Block byte count overflows") {
            reject_before_data = true;
            load_params.blocksize_bytes = 0;
            load_params.blocksize_elements =
                2 * std::bit_floor(
                        std::numeric_limits<size_t>::max() / (DIMENSION * sizeof(float))
                    );
        }

        svs_stream_interface_ops read_ops =
            SVS_INIT_STREAM_OPS(memory_stream_read, nullptr);
        auto load = [&](svs_index_builder_h target,
                        MemoryStream& stream,
                        const svs_dynamic_index_params_t& layout) {
            svs_stream_interface input = SVS_MAKE_INTERFACE(&stream, read_ops);
            index.reset(svs_index_load_stream_dynamic_ex(target, &input, &layout, error));
        };
        const auto allocations = tracker.alloc_count.load();
        load(other ? other.get() : builder, damaged, load_params);
        CATCH_REQUIRE(index == nullptr);
        CATCH_REQUIRE(svs_error_get_code(error) != SVS_OK);
        CATCH_REQUIRE(tracker.live_bytes.load() == 0);
        // A later missing-ID check can also reject a duplicate translation.
        // The loader must catch it before allocating the data and graph.
        if (reject_before_data) {
            CATCH_REQUIRE(tracker.alloc_count.load() == allocations);
        }

        load(builder, saved, params);
        CATCH_REQUIRE(index != nullptr);
        CATCH_REQUIRE(svs_error_ok(error));
        size_t size = 0;
        CATCH_REQUIRE(svs_index_get_size(index.get(), &size, error));
        CATCH_REQUIRE(size == live);
        index.reset();
        CATCH_REQUIRE(tracker.live_bytes.load() == 0);
    }

    CATCH_SECTION("Dynamic Stream Load Uses Custom Allocator For Graph") {
        // Assert same number of bytes are allocated during original construction and after
        // a streaming I/O loop
        std::vector<size_t> ids(NUM_VECTORS);
        std::iota(ids.begin(), ids.end(), size_t{0});
        const size_t BLOCK_SIZE = 1024 * 1024;

        TrackingAllocator build_tracker;
        svs_allocator_interface_ops build_alloc_ops = SVS_INIT_ALLOCATOR_OPS(
            tracking_allocator_allocate, tracking_allocator_deallocate
        );
        svs_allocator_interface build_allocator =
            SVS_MAKE_INTERFACE(&build_tracker, build_alloc_ops);
        CATCH_REQUIRE(
            svs_index_builder_set_allocator_custom(builder, &build_allocator, error)
        );
        CATCH_REQUIRE(svs_error_ok(error));

        svs_index_h index = svs_index_build_dynamic(
            builder, data.data(), ids.data(), NUM_VECTORS, BLOCK_SIZE, error
        );
        CATCH_REQUIRE(index != nullptr);
        CATCH_REQUIRE(svs_error_ok(error));
        size_t built_bytes = build_tracker.live_bytes;

        MemoryStream stream;
        svs_stream_interface_ops write_ops =
            SVS_INIT_STREAM_OPS(nullptr, memory_stream_write);
        svs_stream_interface out_stream = SVS_MAKE_INTERFACE(&stream, write_ops);
        CATCH_REQUIRE(svs_index_save_stream(index, &out_stream, error));
        CATCH_REQUIRE(svs_error_ok(error));

        svs_index_builder_h load_builder = svs_index_builder_create(
            SVS_DISTANCE_METRIC_EUCLIDEAN, DIMENSION, algorithm, error
        );
        CATCH_REQUIRE(load_builder != nullptr);
        CATCH_REQUIRE(svs_index_builder_set_threadpool(
            load_builder, SVS_THREADPOOL_KIND_SINGLE_THREAD, 1, error
        ));
        CATCH_REQUIRE(svs_error_ok(error));

        TrackingAllocator load_tracker;
        svs_allocator_interface_ops load_alloc_ops = SVS_INIT_ALLOCATOR_OPS(
            tracking_allocator_allocate, tracking_allocator_deallocate
        );
        svs_allocator_interface load_allocator =
            SVS_MAKE_INTERFACE(&load_tracker, load_alloc_ops);
        CATCH_REQUIRE(
            svs_index_builder_set_allocator_custom(load_builder, &load_allocator, error)
        );
        CATCH_REQUIRE(svs_error_ok(error));

        svs_stream_interface_ops read_ops =
            SVS_INIT_STREAM_OPS(memory_stream_read, nullptr);
        svs_stream_interface in_stream = SVS_MAKE_INTERFACE(&stream, read_ops);
        svs_index_h loaded =
            svs_index_load_stream_dynamic(load_builder, &in_stream, BLOCK_SIZE, error);
        CATCH_REQUIRE(loaded != nullptr);
        CATCH_REQUIRE(svs_error_ok(error));

        size_t loaded_bytes = load_tracker.live_bytes;
        CATCH_REQUIRE(loaded_bytes == built_bytes);
        CATCH_REQUIRE(load_tracker.alloc_count > 0);

        svs_index_free(loaded);
        svs_index_free(index);
        svs_index_builder_free(load_builder);
    }

    CATCH_SECTION("Static Stream Load Uses Custom Allocator For Graph") {
        // Assert same number of bytes are allocated during original construction and after
        // a streaming I/O loop
        TrackingAllocator build_tracker;
        svs_allocator_interface_ops build_alloc_ops = SVS_INIT_ALLOCATOR_OPS(
            tracking_allocator_allocate, tracking_allocator_deallocate
        );
        svs_allocator_interface build_allocator =
            SVS_MAKE_INTERFACE(&build_tracker, build_alloc_ops);
        CATCH_REQUIRE(
            svs_index_builder_set_allocator_custom(builder, &build_allocator, error)
        );
        CATCH_REQUIRE(svs_error_ok(error));

        svs_index_h index = svs_index_build(builder, data.data(), NUM_VECTORS, error);
        CATCH_REQUIRE(index != nullptr);
        CATCH_REQUIRE(svs_error_ok(error));
        size_t built_bytes = build_tracker.live_bytes;

        MemoryStream stream;
        svs_stream_interface_ops write_ops =
            SVS_INIT_STREAM_OPS(nullptr, memory_stream_write);
        svs_stream_interface out_stream = SVS_MAKE_INTERFACE(&stream, write_ops);
        CATCH_REQUIRE(svs_index_save_stream(index, &out_stream, error));
        CATCH_REQUIRE(svs_error_ok(error));

        svs_index_builder_h load_builder = svs_index_builder_create(
            SVS_DISTANCE_METRIC_EUCLIDEAN, DIMENSION, algorithm, error
        );
        CATCH_REQUIRE(load_builder != nullptr);
        CATCH_REQUIRE(svs_index_builder_set_threadpool(
            load_builder, SVS_THREADPOOL_KIND_SINGLE_THREAD, 1, error
        ));
        CATCH_REQUIRE(svs_error_ok(error));

        TrackingAllocator load_tracker;
        svs_allocator_interface_ops load_alloc_ops = SVS_INIT_ALLOCATOR_OPS(
            tracking_allocator_allocate, tracking_allocator_deallocate
        );
        svs_allocator_interface load_allocator =
            SVS_MAKE_INTERFACE(&load_tracker, load_alloc_ops);
        CATCH_REQUIRE(
            svs_index_builder_set_allocator_custom(load_builder, &load_allocator, error)
        );
        CATCH_REQUIRE(svs_error_ok(error));

        svs_stream_interface_ops read_ops =
            SVS_INIT_STREAM_OPS(memory_stream_read, nullptr);
        svs_stream_interface in_stream = SVS_MAKE_INTERFACE(&stream, read_ops);
        svs_index_h loaded = svs_index_load_stream(load_builder, &in_stream, error);
        CATCH_REQUIRE(loaded != nullptr);
        CATCH_REQUIRE(svs_error_ok(error));

        size_t loaded_bytes = load_tracker.live_bytes;
        CATCH_REQUIRE(loaded_bytes == built_bytes);
        CATCH_REQUIRE(load_tracker.alloc_count > 0);

        svs_index_free(loaded);
        svs_index_free(index);
        svs_index_builder_free(load_builder);
    }

    svs_index_builder_free(builder);
    svs_algorithm_free(algorithm);
    svs_error_free(error);
}

CATCH_TEST_CASE("C API Stream Interface Validation", "[c_api][index][stream][error]") {
    const size_t NUM_VECTORS = 20;
    const size_t DIMENSION = 8;

    std::vector<float> data;
    generate_test_data(data, NUM_VECTORS, DIMENSION);

    svs_error_h error = svs_error_create();

    svs_algorithm_h algorithm = svs_algorithm_create_vamana(16, 32, 50, error);
    CATCH_REQUIRE(algorithm != nullptr);

    svs_index_builder_h builder = svs_index_builder_create(
        SVS_DISTANCE_METRIC_EUCLIDEAN, DIMENSION, algorithm, error
    );
    CATCH_REQUIRE(builder != nullptr);

    bool success = svs_index_builder_set_threadpool(
        builder, SVS_THREADPOOL_KIND_SINGLE_THREAD, 1, error
    );
    CATCH_REQUIRE(success);

    svs_index_h index = svs_index_build(builder, data.data(), NUM_VECTORS, error);
    CATCH_REQUIRE(index != nullptr);

    CATCH_SECTION("Null interface pointer is rejected") {
        CATCH_REQUIRE_FALSE(svs_index_save_stream(index, nullptr, error));
        CATCH_REQUIRE(svs_error_get_code(error) == SVS_ERROR_INVALID_ARGUMENT);

        CATCH_REQUIRE(svs_index_load_stream(builder, nullptr, error) == nullptr);
        CATCH_REQUIRE(svs_error_get_code(error) == SVS_ERROR_INVALID_ARGUMENT);
    }

    CATCH_SECTION("Null ops pointer is rejected") {
        svs_stream_interface stream{nullptr, nullptr};
        CATCH_REQUIRE_FALSE(svs_index_save_stream(index, &stream, error));
        CATCH_REQUIRE(svs_error_get_code(error) == SVS_ERROR_INVALID_ARGUMENT);

        CATCH_REQUIRE(svs_index_load_stream(builder, &stream, error) == nullptr);
        CATCH_REQUIRE(svs_error_get_code(error) == SVS_ERROR_INVALID_ARGUMENT);
    }

    CATCH_SECTION("struct_size smaller than expected is rejected") {
        svs_stream_interface_ops ops =
            SVS_INIT_STREAM_OPS(memory_stream_read, memory_stream_write);
        ops.struct_size = sizeof(uint32_t) + sizeof(size_t);
        svs_stream_interface stream = SVS_MAKE_INTERFACE(nullptr, ops);
        CATCH_REQUIRE_FALSE(svs_index_save_stream(index, &stream, error));
        CATCH_REQUIRE(svs_error_get_code(error) == SVS_ERROR_INVALID_ARGUMENT);

        CATCH_REQUIRE(svs_index_load_stream(builder, &stream, error) == nullptr);
        CATCH_REQUIRE(svs_error_get_code(error) == SVS_ERROR_INVALID_ARGUMENT);
    }

    CATCH_SECTION("version above svs_get_version() is rejected") {
        svs_stream_interface_ops ops =
            SVS_INIT_STREAM_OPS(memory_stream_read, memory_stream_write);
        ops.version = svs_get_version() + 1;
        svs_stream_interface stream = SVS_MAKE_INTERFACE(nullptr, ops);
        CATCH_REQUIRE_FALSE(svs_index_save_stream(index, &stream, error));
        CATCH_REQUIRE(svs_error_get_code(error) == SVS_ERROR_INVALID_ARGUMENT);

        CATCH_REQUIRE(svs_index_load_stream(builder, &stream, error) == nullptr);
        CATCH_REQUIRE(svs_error_get_code(error) == SVS_ERROR_INVALID_ARGUMENT);
    }

    CATCH_SECTION("NULL write on save is rejected") {
        svs_stream_interface_ops ops = SVS_INIT_STREAM_OPS(memory_stream_read, nullptr);
        svs_stream_interface stream = SVS_MAKE_INTERFACE(nullptr, ops);
        CATCH_REQUIRE_FALSE(svs_index_save_stream(index, &stream, error));
        CATCH_REQUIRE(svs_error_get_code(error) == SVS_ERROR_INVALID_ARGUMENT);
    }

    CATCH_SECTION("NULL read on load is rejected") {
        svs_stream_interface_ops ops = SVS_INIT_STREAM_OPS(nullptr, memory_stream_write);
        svs_stream_interface stream = SVS_MAKE_INTERFACE(nullptr, ops);
        CATCH_REQUIRE(svs_index_load_stream(builder, &stream, error) == nullptr);
        CATCH_REQUIRE(svs_error_get_code(error) == SVS_ERROR_INVALID_ARGUMENT);
    }

    svs_index_free(index);
    svs_index_builder_free(builder);
    svs_algorithm_free(algorithm);
    svs_error_free(error);
}

CATCH_TEST_CASE("C API Stream Storage Round Trips", "[c_api][index][stream][storage]") {
    const size_t NUM_VECTORS = 100;
    const size_t DIMENSION = 32;
    const size_t K = 5;

    std::vector<float> data;
    std::vector<float> queries;
    generate_test_data(data, NUM_VECTORS, DIMENSION);
    generate_test_data(queries, 3, DIMENSION);

    CATCH_SECTION("Static round trip per storage kind") {
        for (StorageKind kind : STORAGE_KINDS) {
            CATCH_INFO("storage kind: " << storage_kind_name(kind));
            svs_error_h error = svs_error_create();

            svs_storage_h build_storage = create_storage_case(kind, DIMENSION, error);
            CATCH_REQUIRE(check_storage_support(build_storage, error));
            if (!storage_usable(build_storage)) {
                svs_storage_free(build_storage);
                svs_error_free(error);
                continue;
            }

            svs_algorithm_h algorithm = svs_algorithm_create_vamana(16, 32, 50, error);
            CATCH_REQUIRE(algorithm != nullptr);
            svs_index_builder_h builder = svs_index_builder_create(
                SVS_DISTANCE_METRIC_EUCLIDEAN, DIMENSION, algorithm, error
            );
            CATCH_REQUIRE(builder != nullptr);
            CATCH_REQUIRE(svs_index_builder_set_threadpool(
                builder, SVS_THREADPOOL_KIND_SINGLE_THREAD, 1, error
            ));
            CATCH_REQUIRE(svs_index_builder_set_storage(builder, build_storage, error));
            svs_storage_free(build_storage);

            svs_index_h index = svs_index_build(builder, data.data(), NUM_VECTORS, error);
            CATCH_REQUIRE(index != nullptr);
            CATCH_REQUIRE(svs_error_ok(error));

            svs_search_results_t before = SVS_INIT_SEARCH_RESULTS();
            CATCH_REQUIRE(svs_index_search_topk(
                index, queries.data(), 3, K, &before, nullptr, nullptr, error
            ));
            CATCH_REQUIRE(svs_error_ok(error));

            MemoryStream stream;
            svs_stream_interface_ops write_ops =
                SVS_INIT_STREAM_OPS(nullptr, memory_stream_write);
            svs_stream_interface out_stream = SVS_MAKE_INTERFACE(&stream, write_ops);
            CATCH_REQUIRE(svs_index_save_stream(index, &out_stream, error));
            CATCH_REQUIRE(svs_error_ok(error));

            // Load dispatch follows the builder's storage, not the stream's metadata, so
            // the load builder must use the kind that saved it.
            svs_storage_h load_storage = create_storage_case(kind, DIMENSION, error);
            CATCH_REQUIRE(storage_usable(load_storage));
            svs_index_builder_h load_builder = svs_index_builder_create(
                SVS_DISTANCE_METRIC_EUCLIDEAN, DIMENSION, algorithm, error
            );
            CATCH_REQUIRE(load_builder != nullptr);
            CATCH_REQUIRE(svs_index_builder_set_threadpool(
                load_builder, SVS_THREADPOOL_KIND_SINGLE_THREAD, 1, error
            ));
            CATCH_REQUIRE(svs_index_builder_set_storage(load_builder, load_storage, error));
            svs_storage_free(load_storage);

            svs_stream_interface_ops read_ops =
                SVS_INIT_STREAM_OPS(memory_stream_read, nullptr);
            svs_stream_interface in_stream = SVS_MAKE_INTERFACE(&stream, read_ops);
            svs_index_h loaded = svs_index_load_stream(load_builder, &in_stream, error);
            CATCH_REQUIRE(loaded != nullptr);
            CATCH_REQUIRE(svs_error_ok(error));

            svs_search_results_t after = SVS_INIT_SEARCH_RESULTS();
            CATCH_REQUIRE(svs_index_search_topk(
                loaded, queries.data(), 3, K, &after, nullptr, nullptr, error
            ));
            CATCH_REQUIRE(svs_error_ok(error));
            CATCH_REQUIRE(after.num_queries == before.num_queries);
            for (size_t i = 0; i < before.num_queries * K; ++i) {
                CATCH_REQUIRE(after.indices[i] == before.indices[i]);
                CATCH_REQUIRE(
                    distance_within_tolerance(after.distances[i], before.distances[i])
                );
            }

            svs_search_results_free(&before);
            svs_search_results_free(&after);
            svs_index_free(loaded);
            svs_index_free(index);
            svs_index_builder_free(load_builder);
            svs_index_builder_free(builder);
            svs_algorithm_free(algorithm);
            svs_error_free(error);
        }
    }

    CATCH_SECTION("Dynamic round trip, add_points, and search per storage kind") {
        std::vector<size_t> ids(NUM_VECTORS);
        std::iota(ids.begin(), ids.end(), size_t{0});
        const size_t BLOCK_SIZE = 1024 * 1024;

        for (StorageKind kind : STORAGE_KINDS) {
            CATCH_INFO("storage kind: " << storage_kind_name(kind));
            svs_error_h error = svs_error_create();

            svs_storage_h build_storage = create_storage_case(kind, DIMENSION, error);
            CATCH_REQUIRE(check_storage_support(build_storage, error));
            if (!storage_usable(build_storage)) {
                svs_storage_free(build_storage);
                svs_error_free(error);
                continue;
            }

            svs_algorithm_h algorithm = svs_algorithm_create_vamana(16, 32, 50, error);
            CATCH_REQUIRE(algorithm != nullptr);
            svs_index_builder_h builder = svs_index_builder_create(
                SVS_DISTANCE_METRIC_EUCLIDEAN, DIMENSION, algorithm, error
            );
            CATCH_REQUIRE(builder != nullptr);
            CATCH_REQUIRE(svs_index_builder_set_threadpool(
                builder, SVS_THREADPOOL_KIND_SINGLE_THREAD, 1, error
            ));
            CATCH_REQUIRE(svs_index_builder_set_storage(builder, build_storage, error));
            svs_storage_free(build_storage);

            svs_index_h index = svs_index_build_dynamic(
                builder, data.data(), ids.data(), NUM_VECTORS, BLOCK_SIZE, error
            );
            CATCH_REQUIRE(index != nullptr);
            CATCH_REQUIRE(svs_error_ok(error));

            svs_search_results_t before = SVS_INIT_SEARCH_RESULTS();
            CATCH_REQUIRE(svs_index_search_topk(
                index, queries.data(), 3, K, &before, nullptr, nullptr, error
            ));
            CATCH_REQUIRE(svs_error_ok(error));

            MemoryStream stream;
            svs_stream_interface_ops write_ops =
                SVS_INIT_STREAM_OPS(nullptr, memory_stream_write);
            svs_stream_interface out_stream = SVS_MAKE_INTERFACE(&stream, write_ops);
            CATCH_REQUIRE(svs_index_save_stream(index, &out_stream, error));
            CATCH_REQUIRE(svs_error_ok(error));

            svs_storage_h load_storage = create_storage_case(kind, DIMENSION, error);
            CATCH_REQUIRE(storage_usable(load_storage));
            svs_index_builder_h load_builder = svs_index_builder_create(
                SVS_DISTANCE_METRIC_EUCLIDEAN, DIMENSION, algorithm, error
            );
            CATCH_REQUIRE(load_builder != nullptr);
            CATCH_REQUIRE(svs_index_builder_set_threadpool(
                load_builder, SVS_THREADPOOL_KIND_SINGLE_THREAD, 1, error
            ));
            CATCH_REQUIRE(svs_index_builder_set_storage(load_builder, load_storage, error));
            svs_storage_free(load_storage);

            svs_stream_interface_ops read_ops =
                SVS_INIT_STREAM_OPS(memory_stream_read, nullptr);
            svs_stream_interface in_stream = SVS_MAKE_INTERFACE(&stream, read_ops);
            svs_index_h loaded =
                svs_index_load_stream_dynamic(load_builder, &in_stream, BLOCK_SIZE, error);
            CATCH_REQUIRE(loaded != nullptr);
            CATCH_REQUIRE(svs_error_ok(error));

            svs_search_results_t after = SVS_INIT_SEARCH_RESULTS();
            CATCH_REQUIRE(svs_index_search_topk(
                loaded, queries.data(), 3, K, &after, nullptr, nullptr, error
            ));
            CATCH_REQUIRE(svs_error_ok(error));
            CATCH_REQUIRE(after.num_queries == before.num_queries);
            for (size_t i = 0; i < before.num_queries * K; ++i) {
                CATCH_REQUIRE(after.indices[i] == before.indices[i]);
                CATCH_REQUIRE(
                    distance_within_tolerance(after.distances[i], before.distances[i])
                );
            }
            svs_search_results_free(&before);
            svs_search_results_free(&after);

            std::vector<float> new_data;
            std::vector<size_t> new_ids = {NUM_VECTORS, NUM_VECTORS + 1};
            generate_test_data(new_data, 2, DIMENSION);
            size_t added_count = 0;
            CATCH_REQUIRE(svs_index_dynamic_add_points(
                loaded, new_data.data(), new_ids.data(), 2, &added_count, error
            ));
            CATCH_REQUIRE(added_count == 2);
            CATCH_REQUIRE(svs_error_ok(error));

            // An exact-vector probe must return the new id; a corrupted graph would still
            // pass a count check.
            std::vector<float> probe_query(
                new_data.begin(), new_data.begin() + static_cast<ptrdiff_t>(DIMENSION)
            );
            svs_search_results_t probe_results = SVS_INIT_SEARCH_RESULTS();
            CATCH_REQUIRE(svs_index_search_topk(
                loaded, probe_query.data(), 1, K, &probe_results, nullptr, nullptr, error
            ));
            CATCH_REQUIRE(svs_error_ok(error));
            bool found_new_id = std::any_of(
                probe_results.indices,
                probe_results.indices + K,
                [new_id = new_ids[0]](size_t idx) { return idx == new_id; }
            );
            CATCH_REQUIRE(found_new_id);

            svs_search_results_free(&probe_results);
            svs_index_free(loaded);
            svs_index_free(index);
            svs_index_builder_free(load_builder);
            svs_index_builder_free(builder);
            svs_algorithm_free(algorithm);
            svs_error_free(error);
        }
    }
}
