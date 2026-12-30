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

#include "../../../tests/utils/fail_nth_allocation.h"
#include "../../../tests/utils/threadpool.h"
#include "c_api_sync_fixture.h"

#include "catch2/catch_test_macros.hpp"
#include "catch2/generators/catch_generators.hpp"
#include "catch2/matchers/catch_matchers_contains.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <functional>
#include <memory>
#include <new>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using namespace svs_test;

// A full block forces the next add to grow both the data and the graph.
constexpr size_t full_block = 32;

enum class Failure {
    CallerHeap,
    BucketGrowth,
    BucketReinsert,
    JobHeap,
    Growth,
    ReadError,
    Truncated,
    Worker,
    Rejected,
    NoCode,
    OkCode,
    Reinsert,
    Overlap
};

struct AddFailures {
    struct Rejected {};
    TestThreadPool pool{2};
    TrackingAllocator memory;
    Failure scenario;
    size_t remaining = 0;
    std::function<void()> before_job;
    std::function<void()> on_failure;
    std::string rejection;
    bool fail_formatting = false;
    std::optional<FailNthAllocation> formatting_failure;

    explicit AddFailures(Failure scenario)
        : scenario{scenario} {
        if (scenario == Failure::Rejected) {
            rejection.assign(8192, 'x');
        }
    }

    static size_t size(void* self) noexcept {
        return static_cast<AddFailures*>(self)->pool.size();
    }

    static bool parallel_for(
        void* self, void (*func)(void*, size_t), void* arg, size_t n, svs_error_h error
    ) noexcept {
        auto& state = *static_cast<AddFailures*>(self);
        svs_error_code_t code;
        try {
            state.pool.parallel_for(
                [&](size_t i) {
                    if (state.before_job) {
                        // The callback can submit another job to this pool.
                        std::exchange(state.before_job, {})();
                    }
                    if (state.scenario == Failure::JobHeap && state.remaining) {
                        // Only count allocations inside SVS. Each call waits for its
                        // single job, so the next worker can resume the countdown.
                        FailNthAllocation failure(state.remaining);
                        func(arg, i);
                        state.remaining = failure.remaining();
                        return;
                    }
                    func(arg, i);
                    // A pool can report failure after SVS has already published edges.
                    if (state.scenario == Failure::Growth || !state.remaining ||
                        --state.remaining != 0) {
                        return;
                    }
                    if (state.on_failure) {
                        state.on_failure();
                    }
                    if (state.scenario == Failure::Rejected ||
                        state.scenario == Failure::NoCode ||
                        state.scenario == Failure::OkCode) {
                        throw Rejected{};
                    }
                    throw std::bad_alloc{};
                },
                n
            );
            return true;
        } catch (const std::bad_alloc&) {
            code = SVS_ERROR_OUT_OF_MEMORY;
        } catch (const Rejected&) {
            if (state.scenario == Failure::NoCode) {
                return false;
            }
            code = state.scenario == Failure::OkCode ? SVS_OK : SVS_ERROR_INVALID_OPERATION;
        } catch (...) { code = SVS_ERROR_RUNTIME; }
        svs_error_set(
            error,
            code,
            state.rejection.empty() ? "worker failure" : state.rejection.c_str()
        );
        if (state.fail_formatting) {
            // Keep failing on the caller through error formatting and add rollback.
            state.formatting_failure.emplace(1, FailNthAllocation::Mode::Persistent);
        }
        return false;
    }

    static void* allocate(void* self, size_t bytes, size_t align, svs_error_h error) {
        auto& state = *static_cast<AddFailures*>(self);
        if (state.scenario == Failure::Growth && state.remaining &&
            --state.remaining == 0) {
            svs_error_set(error, SVS_ERROR_INVALID_OPERATION, "allocation rejected");
            return nullptr;
        }
        return tracking_allocator_allocate(&state.memory, bytes, align, error);
    }

    static void deallocate(void* self, void* ptr, size_t bytes, size_t align) {
        auto& state = *static_cast<AddFailures*>(self);
        tracking_allocator_deallocate(&state.memory, ptr, bytes, align);
    }
};

struct AddFixture {
    AddFailures failures;
    SyncFixture fx;
    std::unique_ptr<svs_index, decltype(&svs_index_free)> owner{nullptr, svs_index_free};

    explicit AddFixture(Failure scenario)
        : failures{scenario} {
        svs_threadpool_ops_t ops =
            SVS_INIT_THREADPOOL_OPS(AddFailures::size, AddFailures::parallel_for);
        svs_threadpool_t pool = SVS_MAKE_INTERFACE(&failures, ops);
        CATCH_REQUIRE(svs_index_builder_set_threadpool_custom(fx.builder, &pool, fx.error));
        svs_allocator_ops_t alloc_ops =
            SVS_INIT_ALLOCATOR_OPS(AddFailures::allocate, AddFailures::deallocate);
        svs_allocator_t allocator = SVS_MAKE_INTERFACE(&failures, alloc_ops);
        CATCH_REQUIRE(
            svs_index_builder_set_allocator_custom(fx.builder, &allocator, fx.error)
        );
    }

    AddFixture(Failure scenario, size_t base)
        : AddFixture{scenario} {
        svs_dynamic_index_params_t params = SVS_INIT_DYNAMIC_INDEX_PARAMS();
        params.sync_kind = SVS_SYNC_KIND_FINE_GRAIN;
        params.blocksize_elements = std::bit_ceil(base);
        generate_random_test_data(fx.data, base + 2, DIMENSION, 42);
        for (size_t id = fx.ids.size(); id < base; ++id) {
            fx.ids.push_back(id);
        }
        owner.reset(svs_index_build_dynamic_ex(
            fx.builder, fx.data.data(), fx.ids.data(), base, &params, fx.error
        ));
        CATCH_REQUIRE(owner != nullptr);
    }

    const float* point(size_t row) const { return fx.data.data() + row * DIMENSION; }

    bool inject(size_t n, auto&& operation) {
        if (failures.scenario == Failure::CallerHeap) {
            FailNthAllocation failure(n);
            operation();
            return failure.failed();
        }
        failures.remaining = n;
        operation();
        return std::exchange(failures.remaining, 0) == 0;
    }

    auto search_with_distances(const float* query) {
        size_t offsets[2];
        std::array<size_t, K> ids;
        std::array<float, K> distances;
        svs_search_results_t results = SVS_INIT_SEARCH_RESULTS_WITH_BUFFERS(
            offsets, ids.data(), distances.data(), 2, K
        );
        CATCH_REQUIRE(svs_index_search_topk(
            owner.get(), query, 1, K, &results, nullptr, nullptr, fx.error
        ));
        CATCH_REQUIRE(results.total_results == K);
        return std::pair{ids, distances};
    }

    std::array<size_t, K> search(const float* query) {
        return search_with_distances(query).first;
    }

    void add_deleted_slots(size_t live) {
        // Neither added point is the entry point. Leave one Empty and one Deleted.
        for (size_t id = live; id <= live + 1; ++id) {
            CATCH_REQUIRE(svs_index_dynamic_add_points(
                owner.get(), point(id), &id, 1, nullptr, fx.error
            ));
            CATCH_REQUIRE(
                svs_index_dynamic_delete_points(owner.get(), &id, 1, nullptr, fx.error)
            );
            if (id == live) {
                CATCH_REQUIRE(svs_index_dynamic_consolidate(owner.get(), fx.error));
            }
        }
    }

    void check_live_points(size_t live) {
        size_t size = 0;
        CATCH_REQUIRE(svs_index_get_size(owner.get(), &size, fx.error));
        CATCH_REQUIRE(size == live);
        for (size_t id = live; id <= live + 1; ++id) {
            bool present = true;
            CATCH_REQUIRE(svs_index_dynamic_has_id(owner.get(), id, &present, fx.error));
            CATCH_REQUIRE_FALSE(present);
        }
        std::vector<float> data(live * DIMENSION);
        CATCH_REQUIRE(svs_index_reconstruct(
            owner.get(), fx.ids.data(), size, data.data(), DIMENSION, fx.error
        ));
        CATCH_REQUIRE(std::equal(data.begin(), data.end(), fx.data.begin()));
    }

    void check_reinsert(size_t id) {
        CATCH_REQUIRE(
            svs_index_dynamic_add_points(owner.get(), point(id), &id, 1, nullptr, fx.error)
        );
        bool present = false;
        CATCH_REQUIRE(svs_index_dynamic_has_id(owner.get(), id, &present, fx.error));
        CATCH_REQUIRE(present);
    }
};

struct CallbackFailure {
    std::optional<FailNthAllocation> allocation;

    static void report(void* self, svs_error_h error) {
        svs_error_set(error, SVS_ERROR_INVALID_OPERATION, "callback rejected");
        // Fail prefix formatting after the callback's own message has been stored.
        static_cast<CallbackFailure*>(self)->allocation.emplace(1);
    }

    static size_t read(void* self, void*, size_t, svs_error_h error) {
        report(self, error);
        return 0;
    }

    static bool write(void* self, const void*, size_t, svs_error_h error) {
        report(self, error);
        return false;
    }

    static void* allocate(void* self, size_t, size_t, svs_error_h error) {
        report(self, error);
        return nullptr;
    }

    void check(svs_error_h error, svs_error_code_t expected) {
        const bool injected = allocation && allocation->failed();
        allocation.reset();
        CATCH_REQUIRE(injected);
        CATCH_CHECK(svs_error_get_code(error) == expected);
        CATCH_CHECK(std::string_view(svs_error_get_message(error)) == "callback rejected");
    }
};

} // namespace

CATCH_TEST_CASE(
    "C API preserves callback error codes when copying or formatting messages fails",
    "[c_api][exceptions]"
) {
    CallbackFailure failure;
    SyncFixture fx;
    // The failure countdown is thread-local. Check it on the callback's thread.
    CATCH_REQUIRE(svs_index_builder_set_threadpool(
        fx.builder, SVS_THREADPOOL_KIND_SINGLE_THREAD, 1, fx.error
    ));
    std::unique_ptr<svs_index, decltype(&svs_index_free)> index{nullptr, svs_index_free};

    CATCH_SECTION("Stream read") {
        svs_stream_interface_ops ops = SVS_INIT_STREAM_OPS(CallbackFailure::read, nullptr);
        svs_stream_interface stream = SVS_MAKE_INTERFACE(&failure, ops);
        index.reset(svs_index_load_stream(fx.builder, &stream, fx.error));
        failure.check(fx.error, SVS_ERROR_INVALID_OPERATION);
        CATCH_REQUIRE(index == nullptr);
    }

    CATCH_SECTION("Stream read fails to copy the callback message") {
        bool copy_failed = false;
        auto read = [](void* self, void*, size_t, svs_error_h error) -> size_t {
            FailNthAllocation failure(1);
            const bool copied = svs_error_set(
                error,
                SVS_ERROR_INVALID_OPERATION,
                "The stream callback rejected the read while loading the index."
            );
            *static_cast<bool*>(self) = failure.failed() && !copied;
            return 0;
        };
        svs_stream_interface_ops ops = SVS_INIT_STREAM_OPS(read, nullptr);
        svs_stream_interface stream = SVS_MAKE_INTERFACE(&copy_failed, ops);
        index.reset(svs_index_load_stream(fx.builder, &stream, fx.error));
        CATCH_REQUIRE(copy_failed);
        CATCH_REQUIRE(index == nullptr);
        CATCH_CHECK(svs_error_get_code(fx.error) == SVS_ERROR_INVALID_OPERATION);
        CATCH_CHECK(
            std::string_view(svs_error_get_message(fx.error)) ==
            "Failed to allocate memory for error message"
        );
    }

    CATCH_SECTION("Stream write") {
        index.reset(svs_index_build(fx.builder, fx.data.data(), NUM_VECTORS, fx.error));
        CATCH_REQUIRE(index != nullptr);
        svs_stream_interface_ops ops = SVS_INIT_STREAM_OPS(nullptr, CallbackFailure::write);
        svs_stream_interface stream = SVS_MAKE_INTERFACE(&failure, ops);
        const bool saved = svs_index_save_stream(index.get(), &stream, fx.error);
        failure.check(fx.error, SVS_ERROR_INVALID_OPERATION);
        CATCH_REQUIRE_FALSE(saved);
    }

    CATCH_SECTION("Custom allocation") {
        svs_allocator_ops_t ops =
            SVS_INIT_ALLOCATOR_OPS(CallbackFailure::allocate, failing_allocator_deallocate);
        svs_allocator_t allocator = SVS_MAKE_INTERFACE(&failure, ops);
        CATCH_REQUIRE(
            svs_index_builder_set_allocator_custom(fx.builder, &allocator, fx.error)
        );
        index.reset(svs_index_build(fx.builder, fx.data.data(), NUM_VECTORS, fx.error));
        failure.check(fx.error, SVS_ERROR_OUT_OF_MEMORY);
        CATCH_REQUIRE(index == nullptr);
    }
}

CATCH_TEST_CASE(
    "C API preserves the new error code when copying the message fails",
    "[c_api][error][exceptions]"
) {
    std::unique_ptr<svs_error_desc, decltype(&svs_error_free)> owner{
        svs_error_create(), svs_error_free};
    auto error = owner.get();
    CATCH_REQUIRE(error != nullptr);
    CATCH_REQUIRE(std::string_view(svs_error_get_message(error)) == "Success");
    CATCH_REQUIRE(svs_error_set(error, SVS_ERROR_RUNTIME, "old message"));
    CATCH_REQUIRE(std::string_view(svs_error_get_message(error)) == "old message");

    bool copied, injected;
    {
        FailNthAllocation failure(1);
        copied = svs_error_set(
            error,
            SVS_ERROR_INVALID_ARGUMENT,
            "This replacement message exceeds the capacity of the previous short message."
        );
        injected = failure.failed();
    }
    CATCH_REQUIRE(injected);
    CATCH_REQUIRE_FALSE(copied);
    CATCH_REQUIRE(svs_error_get_code(error) == SVS_ERROR_INVALID_ARGUMENT);

    const char* message;
    bool allocated;
    {
        FailNthAllocation failure(1);
        message = svs_error_get_message(error);
        allocated = failure.failed();
    }
    CATCH_CHECK_FALSE(allocated);
    CATCH_CHECK(std::string_view(message) == "Failed to allocate memory for error message");
}

CATCH_TEST_CASE(
    "C API duplicate add survives allocation failures during error reporting",
    "[c_api][index][dynamic][exceptions]"
) {
    constexpr size_t base = full_block;
    AddFixture test{Failure::CallerHeap, base};
    auto index = test.owner.get();
    auto error = test.fx.error;
    const size_t id = base - 1;
    // A failure before the duplicate-ID exception is thrown is an OOM. A failure
    // copying its diagnostic must preserve the duplicate-ID error code.
    bool saw_copy_failure = false;
    for (size_t n = 1; n < kMaxAllocations; ++n) {
        CATCH_CAPTURE(n);
        bool ok, failed;
        {
            FailNthAllocation failure(n);
            ok = svs_index_dynamic_add_points(
                index, test.point(base), &id, 1, nullptr, error
            );
            failed = failure.failed();
        }
        CATCH_REQUIRE_FALSE(ok);
        const auto code = svs_error_get_code(error);
        if (failed && code == SVS_ERROR_OUT_OF_MEMORY) {
            continue;
        }
        CATCH_REQUIRE(code == SVS_ERROR_GENERIC);
        const char* message = svs_error_get_message(error);
        if (failed) {
            CATCH_REQUIRE(
                std::string_view(message) == "Failed to allocate memory for error message"
            );
            saw_copy_failure = true;
            continue;
        }
        CATCH_REQUIRE(saw_copy_failure);
        CATCH_CHECK(
            std::string_view(message).find("already contains") != std::string_view::npos
        );
        CATCH_CHECK(svs_error_get_message(error) == message);
        float distance = 0;
        CATCH_REQUIRE(svs_index_get_distance(index, id, test.point(id), &distance, error));
        CATCH_REQUIRE(distance == 0);
        CATCH_REQUIRE(svs_error_ok(error));
        return;
    }
    CATCH_FAIL("duplicate add allocation sweep did not finish");
}

CATCH_TEST_CASE(
    "C API fine-grained failed add preserves live vectors and permits retry",
    "[c_api][index][dynamic][sync][exceptions]"
) {
    const auto scenario = GENERATE(
        Failure::CallerHeap,
        Failure::BucketGrowth,
        Failure::BucketReinsert,
        Failure::JobHeap,
        Failure::Growth,
        Failure::Worker,
        Failure::Rejected,
        Failure::NoCode,
        Failure::OkCode,
        Failure::Reinsert,
        Failure::Overlap
    );
    CATCH_CAPTURE(scenario);
    const bool grow_bucket =
        scenario == Failure::BucketGrowth || scenario == Failure::BucketReinsert;
    const bool caller_heap = scenario == Failure::CallerHeap || grow_bucket;
    const bool reinsert =
        scenario == Failure::Reinsert || scenario == Failure::BucketReinsert;
    // At 63 slots the next add grows the SegmentedVector buckets while still fitting
    // in the 64-element data and graph blocks. Soft deletion keeps the slot occupied.
    const size_t base = grow_bucket ? 63 : full_block;
    const size_t id = reinsert ? base - 1 : svs_test::WRITER_ID_BASE;

    // Rebuilding also resets the pool queue, whose allocations depend on past calls.
    size_t failures = 0;
    for (size_t n = 1; n < kMaxAllocations; ++n) {
        CATCH_CAPTURE(n);
        AddFixture test{scenario, base};
        auto& fx = test.fx;
        auto index = test.owner.get();
        auto point = test.point(base + 1);
        size_t live = base;
        if (reinsert) {
            size_t deleted = 0;
            CATCH_REQUIRE(svs_index_dynamic_delete_points(index, &id, 1, &deleted, fx.error)
            );
            CATCH_REQUIRE(deleted == 1);
            --live;
        }

        bool other_added = false;
        if (scenario == Failure::Overlap) {
            // The failing worker waits for this add. The second worker runs its jobs.
            test.failures.on_failure = [&] {
                auto error = svs_error_create();
                size_t added = 0;
                other_added = svs_index_dynamic_add_points(
                                  index, test.point(base), &base, 1, &added, error
                              ) &&
                              added == 1 && svs_error_ok(error);
                svs_error_free(error);
            };
        }

        bool ok, injected;
        if (caller_heap) {
            FailNthAllocation failure(n);
            ok = svs_index_dynamic_add_points(index, point, &id, 1, nullptr, fx.error);
            injected = failure.failed();
        } else {
            test.failures.remaining = n;
            // The first job copies the vector after the ID has been mapped.
            test.failures.fail_formatting =
                n == 1 && (scenario == Failure::Worker || scenario == Failure::Rejected);
            ok = svs_index_dynamic_add_points(index, point, &id, 1, nullptr, fx.error);
            injected = test.failures.remaining == 0;
            test.failures.remaining = 0;
            if (test.failures.fail_formatting) {
                auto& failure = test.failures.formatting_failure;
                const bool failed = failure && failure->failed();
                failure.reset();
                CATCH_REQUIRE(failed);
            }
        }
        if (!injected) {
            CATCH_REQUIRE(ok);
            CATCH_REQUIRE(failures > 0);
            return;
        }
        if (ok) {
            // Some allocations can be recovered internally. Keep sweeping past them.
            CATCH_REQUIRE((caller_heap || scenario == Failure::JobHeap));
            CATCH_REQUIRE_THAT(test.search(point), Catch::Matchers::Contains(id));
            continue;
        }
        ++failures;
        if (scenario == Failure::Rejected) {
            CATCH_REQUIRE(svs_error_get_code(fx.error) == SVS_ERROR_INVALID_OPERATION);
            std::string_view message = svs_error_get_message(fx.error);
            if (test.failures.fail_formatting) {
                CATCH_CHECK(message == test.failures.rejection);
            } else {
                const auto expected = "Custom threadpool parallel_for failed: (" +
                                      std::to_string(SVS_ERROR_INVALID_OPERATION) + ") " +
                                      test.failures.rejection;
                CATCH_CHECK(message == expected);
            }
        } else if (scenario == Failure::NoCode || scenario == Failure::OkCode) {
            CATCH_REQUIRE(svs_error_get_code(fx.error) == SVS_ERROR_RUNTIME);
        } else {
            CATCH_REQUIRE(svs_error_get_code(fx.error) == SVS_ERROR_OUT_OF_MEMORY);
        }
        if (scenario == Failure::Growth) {
            const auto expected = "Custom allocator failed to allocate memory: (" +
                                  std::to_string(SVS_ERROR_INVALID_OPERATION) +
                                  ") allocation rejected";
            CATCH_CHECK(svs_error_get_message(fx.error) == expected);
        }
        if (scenario == Failure::Overlap) {
            CATCH_REQUIRE(other_added);
            ++live;
            CATCH_REQUIRE_THAT(
                test.search(test.point(base)), Catch::Matchers::Contains(base)
            );
        }

        size_t size = 0;
        CATCH_REQUIRE(svs_index_get_size(index, &size, fx.error));
        CATCH_REQUIRE(size == live);
        bool present = true;
        CATCH_REQUIRE(svs_index_dynamic_has_id(index, id, &present, fx.error));
        CATCH_REQUIRE_FALSE(present);
        std::vector<float> data(live * svs_test::DIMENSION);
        CATCH_REQUIRE(svs_index_reconstruct(
            index, fx.ids.data(), live, data.data(), svs_test::DIMENSION, fx.error
        ));
        CATCH_REQUIRE(std::equal(data.begin(), data.end(), fx.data.begin()));
        for (auto found : test.search(point)) {
            CATCH_REQUIRE(found < live);
        }

        size_t count = 0;
        CATCH_REQUIRE(svs_index_dynamic_add_points(index, point, &id, 1, &count, fx.error));
        CATCH_REQUIRE(count == 1);
        CATCH_REQUIRE(svs_index_get_size(index, &size, fx.error));
        CATCH_REQUIRE(size == live + 1);
        CATCH_REQUIRE(svs_index_dynamic_has_id(index, id, &present, fx.error));
        CATCH_REQUIRE(present);
        CATCH_REQUIRE_THAT(test.search(point), Catch::Matchers::Contains(id));
        float distance = 0;
        CATCH_REQUIRE(svs_index_get_distance(index, id, point, &distance, fx.error));
        CATCH_REQUIRE(distance == 0);
    }
    CATCH_FAIL("add allocation sweep did not finish");
}

CATCH_TEST_CASE(
    "C API fine-grained failed delete leaves the ID fully present or fully deleted",
    "[c_api][index][dynamic][sync][exceptions]"
) {
    const bool with_task = GENERATE(false, true);
    CATCH_CAPTURE(with_task);
    constexpr size_t id = full_block - 1;
    bool saw_present = false;
    bool saw_deleted = false;
    for (size_t n = 1; n < kMaxAllocations; ++n) {
        CATCH_CAPTURE(n);
        // A fresh index forces the first deletion to grow the deletion log.
        AddFixture test{Failure::CallerHeap, full_block};
        auto& fx = test.fx;
        auto index = test.owner.get();
        std::unique_ptr<svs_task, decltype(&svs_task_drop)> task{nullptr, svs_task_drop};
        size_t deleted = 0;
        auto erase = [&] {
            if (!with_task) {
                return svs_index_dynamic_delete_points(index, &id, 1, &deleted, fx.error);
            }
            task.reset(svs_task_create_points_deletion(index, &id, 1, &deleted, fx.error));
            return task != nullptr;
        };

        bool ok, injected;
        {
            FailNthAllocation failure(n);
            ok = erase();
            injected = failure.failed();
        }
        if (!injected) {
            CATCH_REQUIRE(ok);
            CATCH_REQUIRE(deleted == 1);
            CATCH_REQUIRE(saw_present);
            // Only the task response can allocate after the deletion commits.
            CATCH_REQUIRE(saw_deleted == with_task);
            return;
        }
        CATCH_REQUIRE_FALSE(ok);
        CATCH_REQUIRE(svs_error_get_code(fx.error) == SVS_ERROR_OUT_OF_MEMORY);

        bool present = false;
        CATCH_REQUIRE(svs_index_dynamic_has_id(index, id, &present, fx.error));
        const size_t live = present ? full_block : full_block - 1;
        size_t size = 0;
        CATCH_REQUIRE(svs_index_get_size(index, &size, fx.error));
        CATCH_REQUIRE(size == live);
        std::vector<float> data(live * svs_test::DIMENSION);
        CATCH_REQUIRE(svs_index_reconstruct(
            index, fx.ids.data(), live, data.data(), svs_test::DIMENSION, fx.error
        ));
        CATCH_REQUIRE(std::equal(data.begin(), data.end(), fx.data.begin()));

        bool retry_delete = true;
        if (present) {
            saw_present = true;
            CATCH_REQUIRE_THAT(test.search(test.point(id)), Catch::Matchers::Contains(id));
        } else {
            saw_deleted = true;
            CATCH_REQUIRE_THAT(test.search(test.point(id)), !Catch::Matchers::Contains(id));
            CATCH_REQUIRE_FALSE(svs_index_reconstruct(
                index, &id, 1, data.data(), svs_test::DIMENSION, fx.error
            ));
            // Retrying deletion first could hide a stale mapping from the next add.
            retry_delete = GENERATE(false, true);
        }
        if (retry_delete) {
            deleted = full_block;
            CATCH_REQUIRE(erase());
            CATCH_REQUIRE(deleted == (present ? 1 : 0));
        }

        const auto* replacement = test.point(full_block);
        size_t added = 0;
        CATCH_REQUIRE(
            svs_index_dynamic_add_points(index, replacement, &id, 1, &added, fx.error)
        );
        CATCH_REQUIRE(added == 1);
        CATCH_REQUIRE(svs_index_get_size(index, &size, fx.error));
        CATCH_REQUIRE(size == full_block);
        float distance = 0;
        CATCH_REQUIRE(svs_index_get_distance(index, id, replacement, &distance, fx.error));
        CATCH_REQUIRE(distance == 0);
        CATCH_REQUIRE_THAT(test.search(replacement), Catch::Matchers::Contains(id));
    }
    CATCH_FAIL("delete allocation sweep did not finish");
}

CATCH_TEST_CASE(
    "C API fine-grained failed consolidation permits retry or direct compaction",
    "[c_api][index][dynamic][sync][exceptions]"
) {
    const bool with_task = GENERATE(false, true);
    const auto scenario = GENERATE(Failure::CallerHeap, Failure::JobHeap);
    const bool compact = GENERATE(false, true);
    CATCH_CAPTURE(with_task, scenario, compact);

    // New points cannot be the retained entry point. Two deletions let a full pass
    // finish one repair before failing on the next.
    const size_t total = full_block + (with_task ? 1 : 2);
    for (size_t n = 1; n < kMaxAllocations; ++n) {
        CATCH_CAPTURE(n);
        AddFixture test{scenario, full_block};
        auto& fx = test.fx;
        auto index = test.owner.get();
        std::unique_ptr<svs_task, decltype(&svs_task_drop)> task{nullptr, svs_task_drop};
        for (size_t id = full_block; id < total; ++id) {
            CATCH_REQUIRE(svs_index_dynamic_add_points(
                index, test.point(id), &id, 1, nullptr, fx.error
            ));
        }
        for (size_t id = full_block; id < total; ++id) {
            size_t deleted = 0;
            if (with_task) {
                task.reset(
                    svs_task_create_points_deletion(index, &id, 1, &deleted, fx.error)
                );
                CATCH_REQUIRE(task != nullptr);
            } else {
                CATCH_REQUIRE(
                    svs_index_dynamic_delete_points(index, &id, 1, &deleted, fx.error)
                );
            }
            CATCH_REQUIRE(deleted == 1);
        }

        auto consolidate = [&] {
            if (!with_task) {
                return svs_index_dynamic_consolidate(index, fx.error);
            }
            if (!svs_task_complete(task.get(), fx.error)) {
                return false;
            }
            // Only successful completion frees the handle.
            task.release();
            return true;
        };

        bool ok, injected;
        if (scenario == Failure::CallerHeap) {
            // Include the allocation of EmptyTask after the worker has committed.
            FailNthAllocation failure(n);
            ok = consolidate();
            injected = failure.failed();
        } else {
            test.failures.remaining = n;
            ok = consolidate();
            injected = test.failures.remaining == 0;
            test.failures.remaining = 0;
        }
        if (!injected) {
            CATCH_REQUIRE(ok);
            CATCH_REQUIRE(n > 1);
            return;
        }
        CATCH_REQUIRE_FALSE(ok);
        CATCH_REQUIRE(svs_error_get_code(fx.error) == SVS_ERROR_OUT_OF_MEMORY);

        auto check_index = [&] {
            size_t size = 0;
            CATCH_REQUIRE(svs_index_get_size(index, &size, fx.error));
            CATCH_REQUIRE(size == full_block);
            std::array<float, full_block * svs_test::DIMENSION> data;
            CATCH_REQUIRE(svs_index_reconstruct(
                index, fx.ids.data(), size, data.data(), svs_test::DIMENSION, fx.error
            ));
            CATCH_REQUIRE(std::equal(data.begin(), data.end(), fx.data.begin()));
            CATCH_REQUIRE_THAT(
                test.search(test.point(0)), Catch::Matchers::Contains(size_t{0})
            );
            for (size_t id = full_block; id < total; ++id) {
                bool present = true;
                CATCH_REQUIRE(svs_index_dynamic_has_id(index, id, &present, fx.error));
                CATCH_REQUIRE_FALSE(present);
                for (auto found : test.search(test.point(id))) {
                    CATCH_REQUIRE(found < full_block);
                }
            }
        };

        check_index();
        if (compact) {
            task.reset();
            CATCH_REQUIRE(svs_index_dynamic_compact(index, 0, fx.error));
        } else {
            CATCH_REQUIRE(consolidate());
        }
        check_index();
    }
    CATCH_FAIL("consolidation allocation sweep did not finish");
}

CATCH_TEST_CASE(
    "C API retries a failed full consolidation overlapping a deletion task",
    "[c_api][index][dynamic][sync][exceptions]"
) {
    constexpr size_t first = full_block;
    constexpr size_t second = full_block + 1;
    for (size_t n = 1; n < kMaxAllocations; ++n) {
        CATCH_CAPTURE(n);
        AddFixture test{Failure::JobHeap, full_block};
        auto index = test.owner.get();
        auto error = test.fx.error;
        for (auto id : {first, second}) {
            CATCH_REQUIRE(
                svs_index_dynamic_add_points(index, test.point(id), &id, 1, nullptr, error)
            );
        }
        CATCH_REQUIRE(svs_index_dynamic_delete_points(index, &first, 1, nullptr, error));
        std::unique_ptr<svs_task, decltype(&svs_task_drop)> task{
            svs_task_create_points_deletion(index, &second, 1, nullptr, error),
            svs_task_drop};
        CATCH_REQUIRE(task != nullptr);

        // Pause the deletion task after it selects the second slot. The other
        // worker can then fail while consolidating both slots in a full pass.
        bool injected = false;
        bool ok = false;
        test.failures.before_job = [&] {
            injected =
                test.inject(n, [&] { ok = svs_index_dynamic_consolidate(index, error); });
        };
        // Keep the full pass's error intact when the deletion task resumes.
        CATCH_REQUIRE(svs_task_complete(task.get(), nullptr));
        task.release();
        if (!injected) {
            CATCH_REQUIRE(ok);
            CATCH_REQUIRE(n > 1);
            return;
        }
        CATCH_REQUIRE_FALSE(ok);
        CATCH_REQUIRE(svs_error_get_code(error) == SVS_ERROR_OUT_OF_MEMORY);

        auto check_index = [&] {
            test.check_live_points(full_block);
            for (size_t id = 0; id < full_block; ++id) {
                CATCH_CAPTURE(id);
                const auto found = test.search(test.point(id));
                CATCH_REQUIRE_THAT(found, Catch::Matchers::Contains(id));
                for (auto result : found) {
                    CATCH_REQUIRE(result < full_block);
                }
            }
        };
        check_index();
        CATCH_REQUIRE(svs_index_dynamic_consolidate(index, error));
        check_index();
    }
    CATCH_FAIL("overlapping consolidation allocation sweep did not finish");
}

CATCH_TEST_CASE(
    "C API fine-grained failed compaction preserves live vectors and permits retry",
    "[c_api][index][dynamic][sync][exceptions]"
) {
    const auto scenario = GENERATE(Failure::CallerHeap, Failure::JobHeap, Failure::Worker);
    CATCH_CAPTURE(scenario);

    // The last three points must fill these holes before compaction can free
    // the second block.
    constexpr size_t total = full_block + 2;
    constexpr std::array<size_t, 3> deleted{1, 5, 9};
    std::vector<size_t> live;
    for (size_t id = 0; id < total; ++id) {
        if (std::ranges::find(deleted, id) == deleted.end()) {
            live.push_back(id);
        }
    }

    for (size_t n = 1; n < kMaxAllocations; ++n) {
        CATCH_CAPTURE(n);
        AddFixture test{scenario, full_block};
        auto& fx = test.fx;
        auto index = test.owner.get();
        for (size_t id = full_block; id < total; ++id) {
            CATCH_REQUIRE(svs_index_dynamic_add_points(
                index, test.point(id), &id, 1, nullptr, fx.error
            ));
        }
        for (auto id : deleted) {
            size_t count = 0;
            CATCH_REQUIRE(svs_index_dynamic_delete_points(index, &id, 1, &count, fx.error));
            CATCH_REQUIRE(count == 1);
        }

        const size_t bytes_before = test.failures.memory.live_bytes.load();
        auto compact = [&] { return svs_index_dynamic_compact(index, 0, fx.error); };
        bool ok, injected;
        if (scenario == Failure::CallerHeap) {
            FailNthAllocation failure(n);
            ok = compact();
            injected = failure.failed();
        } else {
            // Worker can fail after the final reverse-edge remap. JobHeap cannot
            // interrupt that step because it allocates nothing.
            test.failures.remaining = n;
            ok = compact();
            injected = test.failures.remaining == 0;
            test.failures.remaining = 0;
        }
        if (!injected) {
            CATCH_REQUIRE(ok);
            CATCH_REQUIRE(n > 1);
            return;
        }
        CATCH_REQUIRE_FALSE(ok);
        CATCH_REQUIRE(svs_error_get_code(fx.error) == SVS_ERROR_OUT_OF_MEMORY);

        auto check_index = [&] {
            size_t size = 0;
            CATCH_REQUIRE(svs_index_get_size(index, &size, fx.error));
            CATCH_REQUIRE(size == live.size());
            std::vector<float> data(size * svs_test::DIMENSION);
            CATCH_REQUIRE(svs_index_reconstruct(
                index, live.data(), size, data.data(), svs_test::DIMENSION, fx.error
            ));
            for (size_t i = 0; i < size; ++i) {
                const auto* row = data.data() + i * svs_test::DIMENSION;
                CATCH_REQUIRE(
                    std::equal(row, row + svs_test::DIMENSION, test.point(live[i]))
                );
            }
            for (auto id : deleted) {
                bool present = true;
                CATCH_REQUIRE(svs_index_dynamic_has_id(index, id, &present, fx.error));
                CATCH_REQUIRE_FALSE(present);
                for (auto found : test.search(test.point(id))) {
                    CATCH_REQUIRE(std::binary_search(live.begin(), live.end(), found));
                }
            }
            for (size_t id = live.size(); id < total; ++id) {
                CATCH_REQUIRE_THAT(
                    test.search(test.point(id)), Catch::Matchers::Contains(id)
                );
            }
        };

        check_index();
        CATCH_REQUIRE(compact());
        CATCH_REQUIRE(test.failures.memory.live_bytes.load() < bytes_before);
        check_index();
    }
    CATCH_FAIL("compaction allocation sweep did not finish");
}

CATCH_TEST_CASE(
    "C API failed fine-grained conversion leaves the source unchanged and usable",
    "[c_api][index][dynamic][sync][convert][exceptions]"
) {
    const auto scenario = GENERATE(Failure::CallerHeap, Failure::JobHeap, Failure::Growth);
    CATCH_CAPTURE(scenario);
    std::unique_ptr<svs_error_desc, decltype(&svs_error_free)> error{
        svs_error_create(), svs_error_free};
    CATCH_REQUIRE(error != nullptr);
    std::unique_ptr<svs_storage, decltype(&svs_storage_free)> storage{
        nullptr, svs_storage_free};
    CATCH_SECTION("SQ8") {
        storage.reset(svs_storage_create_sq(SVS_DATA_TYPE_INT8, error.get()));
        CATCH_REQUIRE(storage != nullptr);
    }
    CATCH_SECTION("LVQ8") {
        storage.reset(
            svs_storage_create_lvq(SVS_DATA_TYPE_INT8, SVS_DATA_TYPE_VOID, error.get())
        );
    }
    CATCH_SECTION("LVQ4x8") {
        storage.reset(
            svs_storage_create_lvq(SVS_DATA_TYPE_INT4, SVS_DATA_TYPE_INT8, error.get())
        );
    }
    CATCH_SECTION("LeanVec4x8") {
        storage.reset(svs_storage_create_leanvec(
            svs_test::DIMENSION / 2, SVS_DATA_TYPE_INT4, SVS_DATA_TYPE_INT8, error.get()
        ));
    }
    CATCH_REQUIRE(check_storage_support(storage.get(), error.get()));
    if (!storage_usable(storage.get())) {
        return;
    }

    svs_dynamic_index_params_t params = SVS_INIT_DYNAMIC_INDEX_PARAMS();
    params.sync_kind = SVS_SYNC_KIND_FINE_GRAIN;
    params.blocksize_elements = full_block;
    constexpr size_t soft_deleted = full_block + 1;
    for (size_t n = 0; n < kMaxAllocations; ++n) {
        CATCH_CAPTURE(n);
        AddFixture test{scenario, full_block};
        auto& fx = test.fx;
        auto source = test.owner.get();
        CATCH_REQUIRE(svs_index_builder_set_storage(fx.builder, storage.get(), fx.error));

        test.add_deleted_slots(full_block);
        auto convert = [&] {
            return svs_index_convert_dynamic_ex(fx.builder, source, &params, fx.error);
        };
        std::unique_ptr<svs_index, decltype(&svs_index_free)> converted{
            nullptr, svs_index_free};
        if (n == 0) {
            // Initialize the shared conversion dispatcher before counting allocations.
            converted.reset(convert());
            CATCH_REQUIRE(converted != nullptr);
            continue;
        }

        const auto live_query = test.search_with_distances(test.point(0));
        const auto deleted_query = test.search_with_distances(test.point(soft_deleted));
        const size_t bytes_before = test.failures.memory.live_bytes.load();
        bool injected;
        if (scenario == Failure::CallerHeap) {
            FailNthAllocation failure(n);
            converted.reset(convert());
            injected = failure.failed();
        } else {
            test.failures.remaining = n;
            converted.reset(convert());
            injected = test.failures.remaining == 0;
            test.failures.remaining = 0;
        }
        if (!injected) {
            CATCH_REQUIRE(converted != nullptr);
            CATCH_REQUIRE(n > 1);
            return;
        }
        CATCH_REQUIRE(converted == nullptr);
        CATCH_REQUIRE(svs_error_get_code(fx.error) == SVS_ERROR_OUT_OF_MEMORY);
        CATCH_REQUIRE(test.failures.memory.live_bytes.load() == bytes_before);

        test.check_live_points(full_block);
        CATCH_REQUIRE(test.search_with_distances(test.point(0)) == live_query);
        CATCH_REQUIRE(
            test.search_with_distances(test.point(soft_deleted)) == deleted_query
        );

        converted.reset(convert());
        CATCH_REQUIRE(converted != nullptr);
        test.check_reinsert(soft_deleted);
    }
    CATCH_FAIL("conversion allocation sweep did not finish");
}

CATCH_TEST_CASE(
    "C API failed fine-grained stream save leaves the live index unchanged and usable",
    "[c_api][index][dynamic][sync][stream][exceptions]"
) {
    const bool fail_write = GENERATE(false, true);
    CATCH_CAPTURE(fail_write);
    // The vectors alone fill two 64 KiB buffers, so a write can fail after a
    // successful full buffer and before the final partial flush.
    const size_t live = fail_write ? 1024 : full_block;
    const size_t soft_deleted = live + 1;

    // Keep the callback allocation-free so the heap sweep targets SVS alone.
    struct Sink {
        size_t fail_at = 0;
        size_t calls = 0;
        size_t first_size = 0;
        size_t last_size = 0;

        static bool write(void* self, const void*, size_t bytes, svs_error_h) {
            auto& sink = *static_cast<Sink*>(self);
            if (++sink.calls == 1) {
                sink.first_size = bytes;
            }
            sink.last_size = bytes;
            return sink.calls != sink.fail_at;
        }
    };
    svs_stream_interface_ops ops = SVS_INIT_STREAM_OPS(nullptr, Sink::write);
    for (size_t n = 1; n < kMaxAllocations; ++n) {
        CATCH_CAPTURE(n);
        AddFixture test{Failure::CallerHeap, live};
        test.add_deleted_slots(live);
        const auto live_query = test.search_with_distances(test.point(0));
        const auto deleted_query = test.search_with_distances(test.point(soft_deleted));
        const size_t bytes_before = test.failures.memory.live_bytes.load();
        auto save = [&](Sink& sink) {
            svs_stream_interface stream = SVS_MAKE_INTERFACE(&sink, ops);
            return svs_index_save_stream(test.owner.get(), &stream, test.fx.error);
        };

        Sink sink;
        bool ok, injected;
        if (fail_write) {
            sink.fail_at = n;
            ok = save(sink);
            injected = sink.calls >= n;
        } else {
            FailNthAllocation failure(n);
            ok = save(sink);
            injected = failure.failed();
        }
        if (!injected) {
            CATCH_REQUIRE(ok);
            CATCH_REQUIRE(n > 1);
            if (fail_write) {
                CATCH_REQUIRE(sink.calls >= 3);
                CATCH_REQUIRE(sink.last_size < sink.first_size);
            }
            return;
        }
        CATCH_REQUIRE_FALSE(ok);
        // A write callback can return false without providing an error code.
        const auto expected = fail_write ? SVS_ERROR_UNKNOWN : SVS_ERROR_OUT_OF_MEMORY;
        CATCH_REQUIRE(svs_error_get_code(test.fx.error) == expected);
        CATCH_REQUIRE(test.failures.memory.live_bytes.load() == bytes_before);
        test.check_live_points(live);
        CATCH_REQUIRE(test.search_with_distances(test.point(0)) == live_query);
        CATCH_REQUIRE(
            test.search_with_distances(test.point(soft_deleted)) == deleted_query
        );

        Sink retry;
        CATCH_REQUIRE(save(retry));
        CATCH_REQUIRE(retry.calls > 0);
        test.check_reinsert(soft_deleted);
    }
    CATCH_FAIL("stream save failure sweep did not finish");
}

CATCH_TEST_CASE(
    "C API failed fine-grained stream load releases resources and permits retry",
    "[c_api][index][dynamic][sync][stream][exceptions]"
) {
    const auto scenario = GENERATE(
        Failure::CallerHeap,
        Failure::JobHeap,
        Failure::Growth,
        Failure::ReadError,
        Failure::Truncated
    );
    CATCH_CAPTURE(scenario);
    const bool short_read =
        scenario == Failure::ReadError || scenario == Failure::Truncated;
    svs_dynamic_index_params_t params = SVS_INIT_DYNAMIC_INDEX_PARAMS();
    params.sync_kind = SVS_SYNC_KIND_FINE_GRAIN;
    params.blocksize_elements = full_block;

    auto write = [](void* self, const void* data, size_t n, svs_error_h) {
        static_cast<std::string*>(self)->append(static_cast<const char*>(data), n);
        return true;
    };
    AddFixture original{scenario, full_block};
    original.add_deleted_slots(full_block);
    const auto live_query = original.search_with_distances(original.point(0));
    const auto deleted_query =
        original.search_with_distances(original.point(full_block + 1));
    std::string bytes;
    svs_stream_interface_ops write_ops = SVS_INIT_STREAM_OPS(nullptr, write);
    svs_stream_interface output = SVS_MAKE_INTERFACE(&bytes, write_ops);
    CATCH_REQUIRE(svs_index_save_stream(original.owner.get(), &output, original.fx.error));
    CATCH_REQUIRE_FALSE(bytes.empty());
    original.owner.reset();

    struct Source {
        std::string_view bytes;
        bool report_error;

        static size_t read(void* self, void* data, size_t n, svs_error_h error) {
            auto& source = *static_cast<Source*>(self);
            if (source.bytes.empty() && source.report_error) {
                svs_error_set(error, SVS_ERROR_INVALID_OPERATION, "read rejected");
                return 0;
            }
            const size_t count = source.bytes.copy(static_cast<char*>(data), n);
            source.bytes.remove_prefix(count);
            return count;
        }
    };
    svs_stream_interface_ops read_ops = SVS_INIT_STREAM_OPS(Source::read, nullptr);

    // A fresh pool keeps queue allocations at the same position in each sweep.
    for (size_t n = 1; n < kMaxAllocations; ++n) {
        CATCH_CAPTURE(n);
        AddFixture test{scenario};
        auto& fx = test.fx;
        fx.data = original.fx.data;
        auto load = [&](std::string_view payload, bool report_error = false) {
            Source source{payload, report_error};
            svs_stream_interface input = SVS_MAKE_INTERFACE(&source, read_ops);
            test.owner.reset(
                svs_index_load_stream_dynamic_ex(fx.builder, &input, &params, fx.error)
            );
        };
        bool injected;
        if (short_read) {
            // Withhold the last graph byte after both data and graph blocks are owned.
            auto prefix = std::string_view{bytes};
            prefix.remove_suffix(1);
            load(prefix, scenario == Failure::ReadError);
            injected = true;
        } else if (scenario == Failure::CallerHeap) {
            FailNthAllocation failure(n);
            load(bytes);
            injected = failure.failed();
        } else {
            test.failures.remaining = n;
            load(bytes);
            injected = test.failures.remaining == 0;
            test.failures.remaining = 0;
        }
        if (!injected) {
            CATCH_REQUIRE(test.owner != nullptr);
            CATCH_REQUIRE(n > 1);
            return;
        }
        CATCH_REQUIRE(test.owner == nullptr);
        const auto code = svs_error_get_code(fx.error);
        if (scenario == Failure::ReadError) {
            CATCH_REQUIRE(code == SVS_ERROR_INVALID_OPERATION);
        } else if (scenario == Failure::Truncated) {
            CATCH_REQUIRE(code != SVS_OK);
        } else {
            CATCH_REQUIRE(code == SVS_ERROR_OUT_OF_MEMORY);
        }
        CATCH_REQUIRE(test.failures.memory.live_bytes.load() == 0);

        load(bytes);
        CATCH_REQUIRE(test.owner != nullptr);
        CATCH_REQUIRE(svs_error_ok(fx.error));
        test.check_live_points(full_block);
        CATCH_REQUIRE(test.search_with_distances(test.point(0)) == live_query);
        CATCH_REQUIRE(
            test.search_with_distances(test.point(full_block + 1)) == deleted_query
        );
        test.owner.reset();
        CATCH_REQUIRE(test.failures.memory.live_bytes.load() == 0);
        if (short_read) {
            return;
        }
    }
    CATCH_FAIL("stream load failure sweep did not finish");
}

CATCH_TEST_CASE(
    "C API failed fine-grained TopK search leaves the index unchanged and usable",
    "[c_api][index][dynamic][sync][search][exceptions]"
) {
    const auto [scenario, filtered] = GENERATE(
        std::pair{Failure::CallerHeap, false},
        std::pair{Failure::CallerHeap, true},
        std::pair{Failure::JobHeap, false},
        std::pair{Failure::JobHeap, true},
        std::pair{Failure::Rejected, true}
    );
    CATCH_CAPTURE(scenario, filtered);

    struct Filter {
        static bool is_member(void*, size_t id) { return id % 2 == 0; }
        static float rate(void*) { return 0.0f; }
    };
    svs_id_filter_ops_t ops = SVS_INIT_ID_FILTER_OPS(Filter::is_member, Filter::rate);
    svs_id_filter_t filter = SVS_MAKE_INTERFACE(nullptr, ops);
    auto* id_filter = filtered ? &filter : nullptr;
    struct Results {
        svs_search_results_t rows = SVS_INIT_SEARCH_RESULTS();
        ~Results() { svs_search_results_free(&rows); }
    };
    using Params = std::unique_ptr<svs_search_params, decltype(&svs_search_params_free)>;

    for (size_t n = 1; n < kMaxAllocations; ++n) {
        CATCH_CAPTURE(n);
        AddFixture test{scenario, full_block};
        test.add_deleted_slots(full_block);
        auto index = test.owner.get();
        auto error = test.fx.error;
        auto default_buffer = [&] {
            Params defaults{
                svs_index_get_search_params(index, error), svs_search_params_free};
            CATCH_REQUIRE(defaults != nullptr);
            size_t window, capacity;
            CATCH_REQUIRE(
                svs_search_params_vamana_get_window_size(defaults.get(), &window, error)
            );
            CATCH_REQUIRE(svs_search_params_vamana_get_buffer_capacity(
                defaults.get(), &capacity, error
            ));
            return std::pair{window, capacity};
        };
        const auto buffer = default_buffer();
        const auto prefetch = get_prefetch(index, error);
        Params params{
            svs_search_params_create_vamana(buffer.first + 1, error),
            svs_search_params_free};
        CATCH_REQUIRE(params != nullptr);

        auto search = [&](Results& out) {
            return svs_index_search_topk(
                index,
                test.point(1),
                1,
                svs_test::K,
                &out.rows,
                params.get(),
                id_filter,
                error
            );
        };
        Results before;
        CATCH_REQUIRE(search(before));
        const size_t count = before.rows.total_results;
        CATCH_REQUIRE(count > 0);

        bool ok, injected;
        {
            Results output;
            if (scenario == Failure::CallerHeap) {
                FailNthAllocation failure(n);
                ok = search(output);
                injected = failure.failed();
            } else {
                // The second filtered job rechecks external IDs after translation.
                test.failures.remaining = scenario == Failure::Rejected ? 2 : n;
                ok = search(output);
                injected = test.failures.remaining == 0;
                test.failures.remaining = 0;
            }
        }
        if (!injected) {
            CATCH_REQUIRE(ok);
            CATCH_REQUIRE(n > 1);
            return;
        }
        CATCH_REQUIRE_FALSE(ok);
        const auto expected = scenario == Failure::Rejected ? SVS_ERROR_INVALID_OPERATION
                                                            : SVS_ERROR_OUT_OF_MEMORY;
        CATCH_REQUIRE(svs_error_get_code(error) == expected);
        CATCH_REQUIRE(default_buffer() == buffer);
        CATCH_REQUIRE(get_prefetch(index, error) == prefetch);
        test.check_live_points(full_block);

        Results retry;
        CATCH_REQUIRE(search(retry));
        CATCH_REQUIRE(retry.rows.total_results == count);
        CATCH_REQUIRE(
            std::equal(before.rows.indices, before.rows.indices + count, retry.rows.indices)
        );
        CATCH_REQUIRE(std::equal(
            before.rows.distances, before.rows.distances + count, retry.rows.distances
        ));
        test.check_reinsert(full_block + 1);
        if (scenario == Failure::Rejected) {
            return;
        }
    }
    CATCH_FAIL("TopK search allocation sweep did not finish");
}

CATCH_TEST_CASE("C API setup reports allocation failures", "[c_api][exceptions]") {
    svs_test::SyncFixture fx;
    auto check = [&](auto create, auto release, auto... args) {
        for (size_t n = 1; n < kMaxAllocations; ++n) {
            CATCH_CAPTURE(n);
            decltype(create(args..., fx.error)) handle;
            bool injected;
            {
                FailNthAllocation failure(n);
                handle = create(args..., fx.error);
                injected = failure.failed();
            }
            const bool ok = handle != nullptr;
            release(handle);
            if (!injected) {
                CATCH_REQUIRE(ok);
                CATCH_REQUIRE(n > 1);
                return;
            }
            CATCH_REQUIRE_FALSE(ok);
            CATCH_REQUIRE(svs_error_get_code(fx.error) == SVS_ERROR_OUT_OF_MEMORY);
        }
        CATCH_FAIL("setup allocation sweep did not finish");
    };

    CATCH_SECTION("Error handle") {
        svs_error_h error;
        bool injected;
        {
            FailNthAllocation failure(1);
            error = svs_error_create();
            injected = failure.failed();
        }
        const bool ok = error != nullptr;
        svs_error_free(error);
        CATCH_REQUIRE(injected);
        CATCH_REQUIRE_FALSE(ok);
    }
    CATCH_SECTION("Algorithm") {
        check(svs_algorithm_create_vamana, svs_algorithm_free, 16, 32, 50);
    }
    CATCH_SECTION("Storage") {
        check(svs_storage_create_simple, svs_storage_free, SVS_DATA_TYPE_FLOAT32);
        check(svs_storage_create_sq, svs_storage_free, SVS_DATA_TYPE_INT8);
    }
    CATCH_SECTION("Builder") {
        check(
            svs_index_builder_create,
            svs_index_builder_free,
            SVS_DISTANCE_METRIC_EUCLIDEAN,
            svs_test::DIMENSION,
            fx.algorithm
        );
    }
    CATCH_SECTION("Search parameters") {
        check(svs_search_params_create_vamana, svs_search_params_free, 50);
    }
}

CATCH_TEST_CASE(
    "C API fine-grained first-vector build reports OOM and permits retry",
    "[c_api][index][dynamic][sync][exceptions]"
) {
    const auto scenario = GENERATE(Failure::CallerHeap, Failure::JobHeap, Failure::Growth);
    CATCH_CAPTURE(scenario);
    svs_dynamic_index_params_t params = SVS_INIT_DYNAMIC_INDEX_PARAMS();
    params.sync_kind = SVS_SYNC_KIND_FINE_GRAIN;
    params.blocksize_elements = full_block;
    for (size_t n = 0; n < kMaxAllocations; ++n) {
        CATCH_CAPTURE(n);
        AddFixture test{scenario};
        auto& fx = test.fx;
        auto build = [&] {
            test.owner.reset(svs_index_build_dynamic_ex(
                fx.builder, fx.data.data(), fx.ids.data(), 1, &params, fx.error
            ));
        };
        if (n == 0) {
            // Initialize the shared dispatcher before counting allocations.
            build();
            CATCH_REQUIRE(test.owner != nullptr);
            continue;
        }
        if (!test.inject(n, build)) {
            CATCH_REQUIRE(test.owner != nullptr);
            CATCH_REQUIRE(n > 1);
            return;
        }
        CATCH_REQUIRE(test.owner == nullptr);
        CATCH_REQUIRE(svs_error_get_code(fx.error) == SVS_ERROR_OUT_OF_MEMORY);
        CATCH_REQUIRE(test.failures.memory.live_bytes.load() == 0);
        build();
        CATCH_REQUIRE(test.owner != nullptr);
        test.check_live_points(1);
    }
    CATCH_FAIL("first-vector build allocation sweep did not finish");
}

CATCH_TEST_CASE(
    "C API fine-grained reconstruction reports OOM and permits retry",
    "[c_api][index][dynamic][sync][exceptions]"
) {
    const auto scenario = GENERATE(Failure::CallerHeap, Failure::JobHeap);
    CATCH_CAPTURE(scenario);
    AddFixture test{scenario};
    auto& fx = test.fx;
    // SQ8 allocates a decompression buffer inside the job. FP32 copies directly.
    std::unique_ptr<svs_storage, decltype(&svs_storage_free)> storage{
        svs_storage_create_sq(SVS_DATA_TYPE_INT8, fx.error), svs_storage_free};
    CATCH_REQUIRE(storage != nullptr);
    CATCH_REQUIRE(svs_index_builder_set_storage(fx.builder, storage.get(), fx.error));
    test.owner.reset(fx.build(SVS_SYNC_KIND_FINE_GRAIN));
    CATCH_REQUIRE(test.owner != nullptr);

    auto reconstruct = [&](auto& data) {
        return svs_index_reconstruct(
            test.owner.get(), fx.ids.data(), 1, data.data(), svs_test::DIMENSION, fx.error
        );
    };
    std::array<float, svs_test::DIMENSION> expected, actual;
    CATCH_REQUIRE(reconstruct(expected));
    bool ok;
    const bool injected = test.inject(1, [&] { ok = reconstruct(actual); });
    CATCH_REQUIRE(injected);
    CATCH_REQUIRE_FALSE(ok);
    CATCH_REQUIRE(svs_error_get_code(fx.error) == SVS_ERROR_OUT_OF_MEMORY);
    CATCH_REQUIRE(reconstruct(actual));
    CATCH_REQUIRE(actual == expected);
}

CATCH_TEST_CASE(
    "C API LeanVec training reports OOM and permits retry", "[c_api][leanvec][exceptions]"
) {
    using FreeTrainingData = decltype(&svs_leanvec_training_data_free);
    // PCA computes the mean using a per-job accumulator.
    const auto [scenario, with_queries] = GENERATE(
        std::pair{Failure::CallerHeap, true},
        std::pair{Failure::CallerHeap, false},
        std::pair{Failure::JobHeap, false}
    );
    CATCH_CAPTURE(scenario, with_queries);
    for (size_t n = 0; n < kMaxAllocations; ++n) {
        CATCH_CAPTURE(n);
        AddFixture test{scenario};
        auto& fx = test.fx;
        std::unique_ptr<svs_leanvec_training_data, FreeTrainingData> data{
            nullptr, svs_leanvec_training_data_free};
        auto train = [&] {
            data.reset(svs_leanvec_training_data_build(
                fx.builder,
                svs_test::DIMENSION / 2,
                svs_test::NUM_VECTORS,
                fx.data.data(),
                with_queries ? svs_test::NUM_QUERIES : 0,
                with_queries ? fx.queries.data() : nullptr,
                fx.error
            ));
        };
        if (n == 0) {
            train();
            CATCH_REQUIRE(check_training_data_support(data.get(), fx.error));
            if (!training_data_usable(data.get())) {
                return;
            }
            continue;
        }
        if (!test.inject(n, train)) {
            CATCH_REQUIRE(data != nullptr);
            CATCH_REQUIRE(n > 1);
            return;
        }
        CATCH_REQUIRE(data == nullptr);
        CATCH_REQUIRE(svs_error_get_code(fx.error) == SVS_ERROR_OUT_OF_MEMORY);
        train();
        CATCH_REQUIRE(data != nullptr);
    }
    CATCH_FAIL("LeanVec training allocation sweep did not finish");
}
