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
#pragma once

#include "svs/c/svs_c.h"

#include <exception>
#include <new>
#include <stdexcept>
#include <string>
#include <utility>

#include <svs/lib/exception.h>

// C API error structure
struct svs_error_desc {
    svs_error_code_t code = SVS_OK;
    std::string message;
};

#define NOT_IMPLEMENTED_IF(cond, msg)                   \
    do {                                                \
        if (cond) {                                     \
            throw svs::c_runtime::not_implemented(msg); \
        }                                               \
    } while (0)

#define INVALID_ARGUMENT_IF(cond, msg)        \
    do {                                      \
        if (cond) {                           \
            throw std::invalid_argument(msg); \
        }                                     \
    } while (0)

#define EXPECT_ARG_IN_RANGE(arg, min_val, max_val)              \
    INVALID_ARGUMENT_IF(                                        \
        (arg) < (min_val) || (arg) > (max_val),                 \
        #arg " should be in range [" #min_val ", " #max_val "]" \
    )

#define EXPECT_ARG_GT_THAN(arg, threshold) \
    INVALID_ARGUMENT_IF((arg) <= (threshold), #arg " should be greater than " #threshold)

#define EXPECT_ARG_GE_THAN(arg, threshold)                                          \
    INVALID_ARGUMENT_IF(                                                            \
        (arg) < (threshold), #arg " should be greater than or equal to " #threshold \
    )

#define EXPECT_ARG_NOT_NULL(arg) \
    INVALID_ARGUMENT_IF((arg) == nullptr, #arg " should not be NULL")

#define EXPECT_ARG_IS_NULL(arg) \
    INVALID_ARGUMENT_IF((arg) != nullptr, #arg " should be NULL")

#define EXPECT_ARG_EQ_TO(actual, expected)                                       \
    INVALID_ARGUMENT_IF(                                                         \
        (actual) != (expected), "Expected " #actual " to be equal to " #expected \
    )

#define EXPECT_ARG_NE_TO(actual, expected)                                           \
    INVALID_ARGUMENT_IF(                                                             \
        (actual) == (expected), "Expected " #actual " to be not equal to " #expected \
    )

namespace svs::c_runtime {

class not_implemented : public std::logic_error {
  public:
    using std::logic_error::logic_error;
};

class invalid_operation : public std::logic_error {
  public:
    using std::logic_error::logic_error;
};

class unsupported_hw : public std::runtime_error {
  public:
    using std::runtime_error::runtime_error;
};

class out_of_memory : public std::runtime_error {
  public:
    using std::runtime_error::runtime_error;
};

// Keep the callback's code and message even if adding context runs out of memory.
struct coded_error : std::exception {
    coded_error(const char* source, svs_error_desc&& result) noexcept
        : error{std::move(result)} {
        if (error.message.empty()) {
            // Preserve the allocation failure fallback in svs_error_get_message().
            return;
        }
        try {
            error.message = std::string(source) + ": (" + std::to_string(error.code) +
                            ") " + error.message;
        } catch (...) {}
    }

    const char* what() const noexcept override { return error.message.c_str(); }

    svs_error_desc error;
};

// A helper to wrap C++ exceptions and convert them to C error codes/messages.
template <typename Callable, typename Result = std::invoke_result_t<Callable>>
Result wrap_exceptions(Callable&& func, svs_error_h err, Result err_res = {}) noexcept {
    try {
        svs_error_set(err, SVS_OK, nullptr);
        return func();
    } catch (const std::invalid_argument& ex) {
        svs_error_set(err, SVS_ERROR_INVALID_ARGUMENT, ex.what());
        return err_res;
    } catch (const svs::c_runtime::not_implemented& ex) {
        svs_error_set(err, SVS_ERROR_NOT_IMPLEMENTED, ex.what());
        return err_res;
    } catch (const svs::c_runtime::invalid_operation& ex) {
        svs_error_set(err, SVS_ERROR_INVALID_OPERATION, ex.what());
        return err_res;
    } catch (const svs::c_runtime::unsupported_hw& ex) {
        svs_error_set(err, SVS_ERROR_UNSUPPORTED_HW, ex.what());
        return err_res;
    } catch (const svs::c_runtime::out_of_memory& ex) {
        svs_error_set(err, SVS_ERROR_OUT_OF_MEMORY, ex.what());
        return err_res;
    } catch (const svs::lib::ANNException& ex) {
        svs_error_set(err, SVS_ERROR_GENERIC, ex.what());
        return err_res;
    } catch (const std::bad_alloc& ex) {
        svs_error_set(err, SVS_ERROR_OUT_OF_MEMORY, ex.what());
        return err_res;
    } catch (svs::c_runtime::coded_error& ex) {
        if (err) {
            *err = std::move(ex.error);
        }
        return err_res;
    } catch (const std::logic_error& ex) {
        svs_error_set(err, SVS_ERROR_INVALID_OPERATION, ex.what());
        return err_res;
    } catch (const std::runtime_error& ex) {
        svs_error_set(err, SVS_ERROR_RUNTIME, ex.what());
        return err_res;
    } catch (const std::exception& ex) {
        svs_error_set(err, SVS_ERROR_UNKNOWN, ex.what());
        return err_res;
    } catch (...) {
        svs_error_set(err, SVS_ERROR_UNKNOWN, "An unknown error has occurred.");
        return err_res;
    }
}
} // namespace svs::c_runtime
