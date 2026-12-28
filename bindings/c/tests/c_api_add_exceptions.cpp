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
#include "c_api_sync_fixture.h"

#include "catch2/catch_test_macros.hpp"

#include <cstddef>
#include <memory>
#include <optional>
#include <string_view>

namespace {

using namespace svs_test;

constexpr size_t base = 32;

struct AddFixture {
    SyncFixture fx;
    std::unique_ptr<svs_index, decltype(&svs_index_free)> owner{nullptr, svs_index_free};

    AddFixture() {
        svs_dynamic_index_params_t params = SVS_INIT_DYNAMIC_INDEX_PARAMS();
        params.sync_kind = SVS_SYNC_KIND_FINE_GRAIN;
        params.blocksize_elements = base;
        generate_random_test_data(fx.data, base + 2, DIMENSION, 42);
        owner.reset(svs_index_build_dynamic_ex(
            fx.builder, fx.data.data(), fx.ids.data(), base, &params, fx.error
        ));
        CATCH_REQUIRE(owner != nullptr);
    }

    const float* point(size_t row) const { return fx.data.data() + row * DIMENSION; }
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
    AddFixture test;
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
