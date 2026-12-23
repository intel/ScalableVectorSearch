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

CATCH_TEST_CASE("C API Search Parameters", "[c_api][search_params]") {
    CATCH_SECTION("Vamana Search Parameters Creation") {
        svs_error_h error = svs_error_create();

        size_t search_window_size = 100;
        svs_search_params_h params =
            svs_search_params_create_vamana(search_window_size, error);
        CATCH_REQUIRE(params != nullptr);
        CATCH_REQUIRE(svs_error_ok(error) == true);

        svs_search_params_free(params);
        svs_error_free(error);
    }

    CATCH_SECTION("Vamana Search Parameters Various Sizes") {
        svs_error_h error = svs_error_create();

        size_t sizes[] = {10, 50, 100, 200, 500, 1000};
        for (size_t i = 0; i < sizeof(sizes) / sizeof(sizes[0]); ++i) {
            svs_search_params_h params = svs_search_params_create_vamana(sizes[i], error);
            CATCH_REQUIRE(params != nullptr);
            CATCH_REQUIRE(svs_error_ok(error) == true);
            svs_search_params_free(params);
        }

        svs_error_free(error);
    }

    CATCH_SECTION("Search Parameters with NULL Error") {
        svs_search_params_h params = svs_search_params_create_vamana(100, nullptr);
        CATCH_REQUIRE(params != nullptr);

        svs_search_params_free(params);
    }

    CATCH_SECTION("Multiple Search Parameters Handles") {
        svs_error_h error = svs_error_create();

        svs_search_params_h params1 = svs_search_params_create_vamana(50, error);
        svs_search_params_h params2 = svs_search_params_create_vamana(100, error);
        svs_search_params_h params3 = svs_search_params_create_vamana(200, error);

        CATCH_REQUIRE(params1 != nullptr);
        CATCH_REQUIRE(params2 != nullptr);
        CATCH_REQUIRE(params3 != nullptr);
        CATCH_REQUIRE(svs_error_ok(error) == true);

        svs_search_params_free(params1);
        svs_search_params_free(params2);
        svs_search_params_free(params3);
        svs_error_free(error);
    }

    CATCH_SECTION("Search Parameters with Invalid Size") {
        svs_error_h error = svs_error_create();

        // Try to create with size 0
        svs_search_params_h params = svs_search_params_create_vamana(0, error);
        CATCH_REQUIRE(params == nullptr);
        CATCH_REQUIRE(svs_error_ok(error) == false);
        CATCH_REQUIRE(svs_error_get_code(error) == SVS_ERROR_INVALID_ARGUMENT);

        const char* msg = svs_error_get_message(error);
        CATCH_REQUIRE(msg != nullptr);
        CATCH_REQUIRE(msg[0] != '\0');

        svs_error_free(error);
    }
    CATCH_SECTION("Vamana Search Parameters Buffer Capacity") {
        svs_error_h error = svs_error_create();
        svs_search_params_h params = svs_search_params_create_vamana(100, error);
        CATCH_REQUIRE(params != nullptr);

        size_t window_size = 0;
        size_t buffer_capacity = 0;
        CATCH_REQUIRE(svs_search_params_vamana_get_window_size(params, &window_size, error)
        );
        CATCH_REQUIRE(window_size == 100);
        CATCH_REQUIRE(
            svs_search_params_vamana_get_buffer_capacity(params, &buffer_capacity, error)
        );
        CATCH_REQUIRE(buffer_capacity == 100);

        CATCH_REQUIRE(svs_search_params_vamana_set_buffer_capacity(params, 250, error));
        CATCH_REQUIRE(svs_error_ok(error));
        CATCH_REQUIRE(
            svs_search_params_vamana_get_buffer_capacity(params, &buffer_capacity, error)
        );
        CATCH_REQUIRE(buffer_capacity == 250);
        CATCH_REQUIRE(svs_search_params_vamana_get_window_size(params, &window_size, error)
        );
        CATCH_REQUIRE(window_size == 100);

        // Equal to the window size is the lower bound and is accepted.
        CATCH_REQUIRE(svs_search_params_vamana_set_buffer_capacity(params, 100, error));
        CATCH_REQUIRE(
            svs_search_params_vamana_get_buffer_capacity(params, &buffer_capacity, error)
        );
        CATCH_REQUIRE(buffer_capacity == 100);

        // Below the window size is rejected and leaves the capacity unchanged.
        CATCH_REQUIRE_FALSE(svs_search_params_vamana_set_buffer_capacity(params, 99, error)
        );
        CATCH_REQUIRE(svs_error_get_code(error) == SVS_ERROR_INVALID_ARGUMENT);
        CATCH_REQUIRE(
            svs_search_params_vamana_get_buffer_capacity(params, &buffer_capacity, nullptr)
        );
        CATCH_REQUIRE(buffer_capacity == 100);

        svs_search_params_free(params);
        svs_error_free(error);
    }

    CATCH_SECTION("Vamana Search Parameters Accessors with NULL Arguments") {
        svs_error_h error = svs_error_create();
        size_t value = 0;

        CATCH_REQUIRE_FALSE(svs_search_params_vamana_get_window_size(nullptr, &value, error)
        );
        CATCH_REQUIRE(svs_error_get_code(error) == SVS_ERROR_INVALID_ARGUMENT);
        CATCH_REQUIRE_FALSE(
            svs_search_params_vamana_get_buffer_capacity(nullptr, &value, error)
        );
        CATCH_REQUIRE(svs_error_get_code(error) == SVS_ERROR_INVALID_ARGUMENT);
        CATCH_REQUIRE_FALSE(svs_search_params_vamana_set_buffer_capacity(nullptr, 10, error)
        );
        CATCH_REQUIRE(svs_error_get_code(error) == SVS_ERROR_INVALID_ARGUMENT);

        svs_search_params_h params = svs_search_params_create_vamana(10, error);
        CATCH_REQUIRE(params != nullptr);
        CATCH_REQUIRE_FALSE(svs_search_params_vamana_get_window_size(params, nullptr, error)
        );
        CATCH_REQUIRE(svs_error_get_code(error) == SVS_ERROR_INVALID_ARGUMENT);
        CATCH_REQUIRE_FALSE(
            svs_search_params_vamana_get_buffer_capacity(params, nullptr, error)
        );
        CATCH_REQUIRE(svs_error_get_code(error) == SVS_ERROR_INVALID_ARGUMENT);

        svs_search_params_free(params);
        svs_error_free(error);
    }
}

CATCH_TEST_CASE("C API Flat Search Parameters", "[c_api][search_params][flat]") {
    svs_error_h error = svs_error_create();
    size_t value = static_cast<size_t>(-1);
    auto require_rejected = [&](bool ok) {
        CATCH_REQUIRE_FALSE(ok);
        CATCH_REQUIRE(svs_error_get_code(error) == SVS_ERROR_INVALID_ARGUMENT);
    };

    CATCH_SECTION("Creation and batch sizes") {
        // (0, 0) leaves both batch sizes to the library and is reported as given.
        svs_search_params_h params = svs_search_params_create_flat(0, 0, error);
        CATCH_REQUIRE(params != nullptr);
        CATCH_REQUIRE(svs_error_ok(error));
        CATCH_REQUIRE(svs_search_params_flat_get_data_batch_size(params, &value, error));
        CATCH_REQUIRE(value == 0);
        value = static_cast<size_t>(-1);
        CATCH_REQUIRE(svs_search_params_flat_get_query_batch_size(params, &value, error));
        CATCH_REQUIRE(value == 0);
        svs_search_params_free(params);

        params = svs_search_params_create_flat(4096, 16, nullptr);
        CATCH_REQUIRE(params != nullptr);
        CATCH_REQUIRE(svs_search_params_flat_get_data_batch_size(params, &value, nullptr));
        CATCH_REQUIRE(value == 4096);
        CATCH_REQUIRE(svs_search_params_flat_get_query_batch_size(params, &value, nullptr));
        CATCH_REQUIRE(value == 16);
        svs_search_params_free(params);
    }

    CATCH_SECTION("Accessors with NULL arguments") {
        require_rejected(svs_search_params_flat_get_data_batch_size(nullptr, &value, error)
        );
        require_rejected(svs_search_params_flat_get_query_batch_size(nullptr, &value, error)
        );

        svs_search_params_h params = svs_search_params_create_flat(0, 0, error);
        CATCH_REQUIRE(params != nullptr);
        require_rejected(svs_search_params_flat_get_data_batch_size(params, nullptr, error)
        );
        require_rejected(svs_search_params_flat_get_query_batch_size(params, nullptr, error)
        );
        svs_search_params_free(params);
    }

    CATCH_SECTION("Each family's accessors reject the other family's parameters") {
        svs_search_params_h flat = svs_search_params_create_flat(0, 0, error);
        svs_search_params_h vamana = svs_search_params_create_vamana(100, error);
        CATCH_REQUIRE(flat != nullptr);
        CATCH_REQUIRE(vamana != nullptr);

        require_rejected(svs_search_params_flat_get_data_batch_size(vamana, &value, error));
        require_rejected(svs_search_params_flat_get_query_batch_size(vamana, &value, error)
        );

        require_rejected(svs_search_params_vamana_get_window_size(flat, &value, error));
        require_rejected(svs_search_params_vamana_get_buffer_capacity(flat, &value, error));
        require_rejected(svs_search_params_vamana_set_buffer_capacity(flat, 200, error));
        require_rejected(svs_search_params_get_prefetch_lookahead(flat, &value, error));
        require_rejected(svs_search_params_get_prefetch_step(flat, &value, error));
        require_rejected(svs_search_params_set_prefetch(flat, 4, 1, error));

        svs_search_params_free(vamana);
        svs_search_params_free(flat);
    }

    svs_error_free(error);
}

namespace {
bool never_cancelled(void*) { return false; }
} // namespace

CATCH_TEST_CASE(
    "C API Search Cancel Interface arguments", "[c_api][search_params][cancel]"
) {
    svs_error_h error = svs_error_create();
    svs_cancel_ops_t ops = SVS_INIT_CANCEL_OPS(never_cancelled);
    svs_cancel_t cancel = SVS_MAKE_INTERFACE(nullptr, ops);

    CATCH_REQUIRE_FALSE(svs_search_params_set_cancel(nullptr, &cancel, error));
    CATCH_REQUIRE(svs_error_get_code(error) == SVS_ERROR_INVALID_ARGUMENT);

    svs_search_params_h params = svs_search_params_create_vamana(100, nullptr);
    CATCH_REQUIRE(params != nullptr);
    // A NULL error handle is allowed, and a NULL interface removes the previous one.
    CATCH_REQUIRE(svs_search_params_set_cancel(params, &cancel, nullptr));
    CATCH_REQUIRE(svs_search_params_set_cancel(params, nullptr, nullptr));

    // The interface belongs to the parameters of every algorithm.
    svs_search_params_h flat_params = svs_search_params_create_flat(0, 0, nullptr);
    CATCH_REQUIRE(flat_params != nullptr);
    CATCH_REQUIRE(svs_search_params_set_cancel(flat_params, &cancel, error));
    CATCH_REQUIRE(svs_search_params_set_cancel(flat_params, nullptr, error));
    svs_search_params_free(flat_params);

    // Invalid interfaces are rejected.
    auto expect_invalid = [&](svs_cancel_i bad) {
        CATCH_REQUIRE_FALSE(svs_search_params_set_cancel(params, bad, error));
        CATCH_REQUIRE(svs_error_get_code(error) == SVS_ERROR_INVALID_ARGUMENT);
    };
    svs_cancel_t no_ops = {nullptr, nullptr};
    expect_invalid(&no_ops);

    svs_cancel_ops_t bad_version = ops;
    bad_version.version = svs_get_version() + 1;
    svs_cancel_t bad_version_cancel = SVS_MAKE_INTERFACE(nullptr, bad_version);
    expect_invalid(&bad_version_cancel);

    svs_cancel_ops_t bad_size = ops;
    bad_size.struct_size = sizeof(svs_cancel_ops_t) - 1;
    svs_cancel_t bad_size_cancel = SVS_MAKE_INTERFACE(nullptr, bad_size);
    expect_invalid(&bad_size_cancel);

    svs_cancel_ops_t no_fn = ops;
    no_fn.is_cancelled = nullptr;
    svs_cancel_t no_fn_cancel = SVS_MAKE_INTERFACE(nullptr, no_fn);
    expect_invalid(&no_fn_cancel);

    svs_search_params_free(params);
    svs_error_free(error);
}
