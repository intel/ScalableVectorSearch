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

#include "svs/c/svs_c_config.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

// SVS C API requires a C99 or later compiler, or a C++20 or later compiler. If the
// compiler does not meet these requirements, a compilation error will be generated with a
// clear message indicating the required standard version.
#if defined(__cplusplus)
#if __cplusplus < 202002L
#error \
    "svs_c.h requires C++20 or later (designated initializers in SVS_INIT_* / SVS_MAKE_INTERFACE)."
#endif
#elif defined(__STDC_VERSION__)
#if __STDC_VERSION__ < 199901L
#error \
    "svs_c.h requires C99 or later (designated initializers in SVS_INIT_* / SVS_MAKE_INTERFACE)."
#endif
#else
#error "svs_c.h requires C99 or later, or C++20 or later."
#endif

#ifdef __cplusplus
extern "C" {
#endif

/// @brief Error codes returned by the API and stored in svs_error_h handles.
/// @remarks Values are stable across API versions: existing codes are never renumbered;
/// new codes are only appended. Do not assume the set is contiguous.
enum svs_error_code {
    SVS_OK = 0,
    SVS_ERROR_GENERIC = 1,
    SVS_ERROR_INVALID_ARGUMENT = 2,
    SVS_ERROR_OUT_OF_MEMORY = 3,
    SVS_ERROR_NOT_IMPLEMENTED = 5,
    SVS_ERROR_UNSUPPORTED_HW = 6,
    SVS_ERROR_RUNTIME = 7,
    SVS_ERROR_INVALID_OPERATION = 8,
    /// A search was stopped by the cancel interface set with
    /// svs_search_params_set_cancel(). The results hold the neighbors found so far.
    SVS_ERROR_CANCELLED = 9,
    /// A search was stopped because the ID filter passed a smaller share of the IDs than
    /// its own `filter_rate` estimate, the lowest at which a graph search stays fast. The
    /// results hold the neighbors found so far; an exhaustive search over the IDs that
    /// pass the filter may suit such a filter better.
    SVS_ERROR_FILTER_TOO_STRICT = 10,
    SVS_ERROR_UNKNOWN = 1000
};

/// @brief Severity of a log message.
enum svs_log_level {
    SVS_LOG_LEVEL_TRACE = 0,
    SVS_LOG_LEVEL_DEBUG = 1,
    SVS_LOG_LEVEL_INFO = 2,
    SVS_LOG_LEVEL_WARN = 3,
    SVS_LOG_LEVEL_ERROR = 4,
    SVS_LOG_LEVEL_CRITICAL = 5,
    SVS_LOG_LEVEL_OFF = 6
};

/// @brief Output of a logger created with svs_logger_create().
enum svs_logging_kind {
    SVS_LOGGING_KIND_NONE = 0,
    SVS_LOGGING_KIND_STDOUT = 1,
    SVS_LOGGING_KIND_STDERR = 2,
    SVS_LOGGING_KIND_FILE_APPEND = 3,
    SVS_LOGGING_KIND_FILE_TRUNCATE = 4
};

typedef struct svs_error_desc* svs_error_h;

/// @brief Distance metric used to compare vectors.
enum svs_distance_metric {
    SVS_DISTANCE_METRIC_EUCLIDEAN = 0,
    SVS_DISTANCE_METRIC_COSINE = 1,
    SVS_DISTANCE_METRIC_DOT_PRODUCT = 2
};

/// @brief Index search algorithm kind.
enum svs_algorithm_type {
    SVS_ALGORITHM_TYPE_VAMANA = 0,
    SVS_ALGORITHM_TYPE_FLAT = 1,
    SVS_ALGORITHM_TYPE_IVF = 2,
};

/// @brief Element data type for vectors and quantization configurations.
/// @remarks Each value encodes its category, sub-kind, and bit-width so it can be
/// classified directly with bitwise operations:
///   - bits 0-7   element width in bits: @c (dt & 0xFF)
///   - bits 8-11  category: @c ((dt >> 8) & 0xF) — 0 = none, 1 = unsigned integer,
///                2 = signed integer, 3 = floating-point
///   - bits 12-15 variant: @c ((dt >> 12) & 0xF) — 0 for the default, distinguishes
///                types sharing the same category and width (e.g. 1 marks bfloat16
///                apart from float16)
/// So a value is @c ((variant << 12) | (category << 8) | bits). Values are stable across
/// API versions: existing values are never changed; new types are added with a fresh
/// encoding.
enum svs_data_type {
    SVS_DATA_TYPE_NONE = 0, ///< Unspecified / absent type (e.g. "no residual" in LVQ)
    SVS_DATA_TYPE_VOID = SVS_DATA_TYPE_NONE, ///< Alias of SVS_DATA_TYPE_NONE

    SVS_DATA_TYPE_UINT4 = (0 << 12) | (1 << 8) | 4,
    SVS_DATA_TYPE_UINT8 = (0 << 12) | (1 << 8) | 8,
    SVS_DATA_TYPE_UINT16 = (0 << 12) | (1 << 8) | 16,
    SVS_DATA_TYPE_UINT32 = (0 << 12) | (1 << 8) | 32,
    SVS_DATA_TYPE_UINT64 = (0 << 12) | (1 << 8) | 64,

    SVS_DATA_TYPE_INT4 = (0 << 12) | (2 << 8) | 4,
    SVS_DATA_TYPE_INT8 = (0 << 12) | (2 << 8) | 8,
    SVS_DATA_TYPE_INT16 = (0 << 12) | (2 << 8) | 16,
    SVS_DATA_TYPE_INT32 = (0 << 12) | (2 << 8) | 32,
    SVS_DATA_TYPE_INT64 = (0 << 12) | (2 << 8) | 64,

    SVS_DATA_TYPE_FLOAT16 = (0 << 12) | (3 << 8) | 16,
    SVS_DATA_TYPE_BFLOAT16 = (1 << 12) | (3 << 8) | 16,
    SVS_DATA_TYPE_FLOAT32 = (0 << 12) | (3 << 8) | 32,
    SVS_DATA_TYPE_FLOAT64 = (0 << 12) | (3 << 8) | 64
};

/// @brief Vector storage / compression scheme.
enum svs_storage_kind {
    SVS_STORAGE_KIND_SIMPLE = 0,
    SVS_STORAGE_KIND_LEANVEC = 1,
    SVS_STORAGE_KIND_LVQ = 2,
    SVS_STORAGE_KIND_SQ = 3
};

/// @brief Thread pool implementation used for parallel operations.
/// @remarks SVS_THREADPOOL_KIND_OMP is available only if the library was built with
/// OpenMP support; otherwise selecting it fails with SVS_ERROR_NOT_IMPLEMENTED.
enum svs_threadpool_kind {
    SVS_THREADPOOL_KIND_NATIVE = 0,
    SVS_THREADPOOL_KIND_OMP = 1,
    SVS_THREADPOOL_KIND_SINGLE_THREAD = 2,
    SVS_THREADPOOL_KIND_CUSTOM = 3
};

/// @brief Operations table for a custom logging interface
/// @remarks The user must ensure that the log function is thread-safe (it may be called
/// from SVS worker threads and must not throw or longjmp) and that the operations table
/// and @p self remain valid while any logger, index or default logger using them exists.
/// @var svs_logging_interface_ops::version
///   Version of the logging interface.
/// @var svs_logging_interface_ops::struct_size
///   Size of the structure, used for versioning and compatibility checks.
/// @var svs_logging_interface_ops::log
///   Function pointer to log a message.
///   @param self Pointer to the logging interface instance.
///   @param level Logging level of the message.
///   @param message Null-terminated bare message text, valid only for the duration of the
///   call.
struct svs_logging_interface_ops {
    uint32_t version;
    size_t struct_size;
    void (*log)(void* self, enum svs_log_level level, const char* message);
};

/// @brief Macro to create a user-defined logging interface operations structure
/// @param log_func Function pointer to log a message
#define SVS_INIT_LOGGING_OPS(log_func)                                            \
    {                                                                             \
        .version = SVS_C_API_VERSION,                                             \
        .struct_size = sizeof(struct svs_logging_interface_ops), .log = &log_func \
    }

/// @brief Structure representing a custom logging interface
/// @var svs_logging_interface::ops
///   Function pointers for the logging operations.
/// @var svs_logging_interface::self
///   Pointer to the user-defined logger instance. This pointer is passed to the
///   function pointers in @p ops when they are called.
struct svs_logging_interface {
    const struct svs_logging_interface_ops* ops;
    void* self;
};

/// @brief Operations table for a custom thread pool interface
/// @remarks The user must ensure that the thread pool implementation is thread-safe and
/// that the provided function pointers remain valid for the lifetime of the thread pool
/// interface.
///
/// @var svs_threadpool_interface_ops::version
///   Version of the thread pool interface.
/// @var svs_threadpool_interface_ops::struct_size
///   Size of the structure, used for versioning and compatibility checks.
/// @var svs_threadpool_interface_ops::size
///   Function pointer to retrieve the number of threads in the thread pool.
///   @param self Pointer to the thread pool instance.
///   @return Number of threads in the thread pool.
///
/// @var svs_threadpool_interface_ops::parallel_for
///   Function pointer to execute a function in parallel across the thread pool.
///   The user is responsible for ensuring that @p func and @p svs_param remain valid
///   for the duration of the parallel execution. The implementation must call @p func
///   exactly once for each index in [0, n). If @p func signals failure via @p out_err,
///   the parallel execution should be aborted.
///   @param self Pointer to the thread pool instance.
///   @param func Function pointer to execute per iteration. Takes a user data pointer
///     (@p svs_param) and a zero-based iteration index (@p i).
///   @param svs_param Pointer to user-defined data passed to each @p func invocation.
///   @param n Number of iterations to execute in parallel.
///   @param out_err Handle to capture any error that occurs during execution. User code may
///   call svs_error_set() to set the error code and message if an error occurs.
///   @return @c true if all iterations completed successfully, @c false otherwise.
// clang-format off
struct svs_threadpool_interface_ops {
    uint32_t version;
    size_t struct_size;
    size_t (*size)(void* self);
    bool (*parallel_for)(
        void* self,
        void (*func)(void* svs_param, size_t i),
        void* svs_param,
        size_t n,
        svs_error_h out_err
    );
};
// clang-format on

/// @brief Macro to create a user-defined thread pool interface operations structure
/// @param size_func Function pointer to retrieve the number of threads in the thread pool
/// @param parallel_for_func Function pointer to execute a function in parallel across the
/// thread pool
#define SVS_INIT_THREADPOOL_OPS(size_func, parallel_for_func)                           \
    {                                                                                   \
        .version = SVS_C_API_VERSION,                                                   \
        .struct_size = sizeof(struct svs_threadpool_interface_ops), .size = &size_func, \
        .parallel_for = &parallel_for_func                                              \
    }

/// @brief Structure representing a custom thread pool interface
/// @var svs_threadpool_interface_ops::ops
///   Function pointers for the thread pool operations.
/// @var svs_threadpool_interface_ops::self
///   Pointer to the user-defined thread pool instance. This pointer is passed to the
///   function pointers in @p ops when they are called.
struct svs_threadpool_interface {
    struct svs_threadpool_interface_ops* ops;
    void* self;
};

/// @brief Allocators used for memory management in the SVS C API.
enum svs_allocator_kind {
    SVS_ALLOCATOR_KIND_DEFAULT = 0,
    SVS_ALLOCATOR_KIND_SIMPLE = 1,
    SVS_ALLOCATOR_KIND_HUGE_PAGE = 2,
    SVS_ALLOCATOR_KIND_CUSTOM = 3
};

/// @brief Operations table for a custom allocator interface
/// @remarks The user must ensure that the allocator implementation is thread-safe and
/// that the provided function pointers remain valid for the lifetime of the allocator
/// interface.
/// @var svs_allocator_interface_ops::version
///   Version of the allocator interface.
/// @var svs_allocator_interface_ops::struct_size
///   Size of the structure, used for versioning and compatibility checks.
/// @var svs_allocator_interface_ops::allocate
///   Function pointer to allocate memory with the specified size and alignment.
///   @param self Pointer to the allocator instance.
///   @param size Size of the memory to allocate in bytes.
///   @param alignment Alignment requirement for the allocated memory in bytes.
///   @param out_err Handle to capture any error that occurs during allocation. User code
///   may call svs_error_set() to set the error code and message if an error occurs.
///   @return Pointer to the allocated memory, or NULL if allocation fails.
/// @var svs_allocator_interface_ops::deallocate
///   Function pointer to deallocate memory previously allocated by the allocator.
///   @param self Pointer to the allocator instance.
///   @param ptr Pointer to the memory to deallocate.
///   @param size Size of the memory to deallocate in bytes.
///   @param alignment Alignment requirement for the allocated memory in bytes.
struct svs_allocator_interface_ops {
    uint32_t version;
    size_t struct_size;
    void* (*allocate)(void* self, size_t size, size_t alignment, svs_error_h out_err);
    void (*deallocate)(void* self, void* ptr, size_t size, size_t alignment);
};

/// @brief Macro to create a user-defined allocator interface operations structure
/// @param allocate_func Function pointer to allocate memory with the specified size and
/// alignment
/// @param deallocate_func Function pointer to deallocate memory previously allocated by the
/// allocator
#define SVS_INIT_ALLOCATOR_OPS(allocate_func, deallocate_func)     \
    {                                                              \
        .version = SVS_C_API_VERSION,                              \
        .struct_size = sizeof(struct svs_allocator_interface_ops), \
        .allocate = &allocate_func, .deallocate = &deallocate_func \
    }

/// @brief Structure representing a custom allocator interface
/// @var svs_allocator_interface::ops
///   Function pointers for the allocator operations.
/// @var svs_allocator_interface::self
///   Pointer to the user-defined allocator instance. This pointer is passed to the
///   function pointers in @p ops when they are called.
struct svs_allocator_interface {
    struct svs_allocator_interface_ops* ops;
    void* self;
};

/// @brief Operations table for a custom ID filter interface
/// @remarks The user must ensure that the ID filter implementation is thread-safe and
/// that the provided function pointers remain valid for the lifetime of the ID filter
/// interface.
/// @var svs_id_filter_interface_ops::version
///   Version of the ID filter interface.
/// @var svs_id_filter_interface_ops::struct_size
///   Size of the structure, used for versioning and compatibility checks.
/// @var svs_id_filter_interface_ops::is_member
///   Function pointer to check if a given ID is a member of the filter.
/// @var svs_id_filter_interface_ops::filter_rate
///   Optional function pointer to get the estimated selectivity of the filter, i.e., the
///   fraction of IDs that are expected to pass the filter. A value of 0.01 indicates that
///   1% of IDs are expected to pass, while a value of 1.0 indicates that all IDs are
///   expected to pass. If the filter does not provide an estimate, it should be set to NULL
///   or return 0.0.
struct svs_id_filter_interface_ops {
    uint32_t version;
    size_t struct_size;
    bool (*is_member)(void* self, size_t id);
    float (*filter_rate)(void* self);
};

/// @brief Macro to create a user-defined ID filter interface operations structure
/// @param is_member_func Function pointer to check if a given ID is a member of the filter
/// @param ... Optional function pointer to get the estimated selectivity of the filter;
/// when omitted, @c filter_rate is left NULL via designated-initializer zero-init.
#define SVS_INIT_ID_FILTER_OPS(is_member_func, ...)                            \
    {                                                                          \
        .version = SVS_C_API_VERSION,                                          \
        .struct_size = sizeof(struct svs_id_filter_interface_ops),             \
        .is_member = &is_member_func __VA_OPT__(, .filter_rate = &__VA_ARGS__) \
    }

/// @brief Structure representing a custom ID filter interface
/// @var svs_id_filter_interface::ops
///   Function pointers for the ID filter operations.
/// @var svs_id_filter_interface::self
///  Pointer to the user-defined ID filter instance. This pointer is passed to the
///  function pointers in @p ops when they are called.
struct svs_id_filter_interface {
    struct svs_id_filter_interface_ops* ops;
    void* self;
};

/// @brief Check the @c filter_rate estimate of an ID filter on a set of IDs
/// @details Calls @c is_member on each of @p ids and compares the share that passes with
/// @c filter_rate. A search with the filter makes the same comparison on the IDs it asks
/// the filter about and fails with SVS_ERROR_FILTER_TOO_STRICT if the share is lower;
/// this check tells it in advance, so that a search that would fail can be skipped, for
/// example in favor of an exhaustive search over the IDs that pass. A random choice of
/// max(200, 1 / @c filter_rate) IDs from svs_index_get_all_ids() is enough to tell the
/// share from chance.
/// @param id_filter The ID filter interface
/// @param ids The IDs to check
/// @param num_ids The number of IDs in @p ids
/// @return false if less than @c filter_rate of @p ids pass the filter; true otherwise,
///   also when the filter has no @c filter_rate (NULL or not greater than 0) or
///   @p num_ids is 0
static inline bool svs_id_filter_hit_rate_sufficient(
    const struct svs_id_filter_interface* id_filter, const size_t* ids, size_t num_ids
) {
    float filter_rate = 0.0f;
    if (id_filter->ops->filter_rate) {
        filter_rate = id_filter->ops->filter_rate(id_filter->self);
    }
    if (!(filter_rate > 0.0f) || num_ids == 0) {
        return true;
    }
    size_t hits = 0;
    for (size_t i = 0; i < num_ids; ++i) {
        if (id_filter->ops->is_member(id_filter->self, ids[i])) {
            ++hits;
        }
    }
    return (float)hits / (float)num_ids >= filter_rate;
}

/// @brief Operations table for a custom search cancellation interface
/// @remarks The user must ensure that the cancellation implementation is thread-safe and
/// that the provided function pointers remain valid for the lifetime of the cancellation
/// interface.
/// @var svs_cancel_interface_ops::version
///   Version of the cancellation interface.
/// @var svs_cancel_interface_ops::struct_size
///   Size of the structure, used for versioning and compatibility checks.
/// @var svs_cancel_interface_ops::is_cancelled
///   Function pointer to check if the search should be stopped. It must not throw or
///   longjmp out of the library, and must not call back into the SVS C API.
struct svs_cancel_interface_ops {
    uint32_t version;
    size_t struct_size;
    bool (*is_cancelled)(void* self);
};

/// @brief Macro to create a user-defined cancellation interface operations structure
/// @param is_cancelled_func Function pointer to check if the search should be stopped
#define SVS_INIT_CANCEL_OPS(is_cancelled_func)                  \
    {                                                           \
        .version = SVS_C_API_VERSION,                           \
        .struct_size = sizeof(struct svs_cancel_interface_ops), \
        .is_cancelled = &is_cancelled_func                      \
    }

/// @brief Structure representing a custom search cancellation interface
/// @var svs_cancel_interface::ops
///   Function pointers for the cancellation operations.
/// @var svs_cancel_interface::self
///  Pointer to the user-defined cancellation state. This pointer is passed to the
///  function pointers in @p ops when they are called.
struct svs_cancel_interface {
    struct svs_cancel_interface_ops* ops;
    void* self;
};

/// @brief Operations table for a caller-supplied byte stream.
/// @remarks Access is strictly sequential: the library never repositions the stream. Both
/// callbacks are invoked serially from the thread that called the streaming save or load
/// function, so no synchronization is required
/// @remarks Exactly one direction is required per operation: @ref svs_index_save_stream
/// needs @p write, the load functions need @p read. The unused callback may be NULL.
/// @var svs_stream_interface_ops::version
///   Interface version, set by @ref SVS_INIT_STREAM_OPS.
/// @var svs_stream_interface_ops::struct_size
///   Size of this structure, set by @ref SVS_INIT_STREAM_OPS.
/// @var svs_stream_interface_ops::read
///   Reads at most @p n bytes into @p buf.
///   @param self Pointer to the stream instance.
///   @param buf Destination buffer.
///   @param n Maximum number of bytes to read.
///   @param out_err Handle to capture any error that occurs during the read. Returning 0
///   with an error set on @p out_err via svs_error_set() reports a failed read and aborts
///   the load with that error code; returning 0 without setting one is a clean end of
///   stream. This differs from @p write, which signals failure through its return value.
///   @return The number of bytes read; 0 signals end of stream unless @p out_err carries an
///   error. A short read is not an error and the library will call again.
/// @var svs_stream_interface_ops::write
///   Writes exactly @p n bytes from @p buf.
///   @param self Pointer to the stream instance.
///   @param buf Source buffer.
///   @param n Number of bytes to write.
///   @param out_err Handle to capture any error that occurs during the write. User code may
///   call svs_error_set() to set the error code and message if an error occurs.
///   @return True on success. A partial write must be reported as failure.
struct svs_stream_interface_ops {
    uint32_t version;
    size_t struct_size;
    size_t (*read)(void* self, void* buf, size_t n, svs_error_h out_err);
    bool (*write)(void* self, const void* buf, size_t n, svs_error_h out_err);
};

/// @brief Macro to create a user-defined stream interface operations structure
/// @param read_func Function pointer that reads at most @p n bytes into @p buf, or NULL for
/// a write-only stream
/// @param write_func Function pointer that writes exactly @p n bytes from @p buf, or NULL
/// for a read-only stream
#define SVS_INIT_STREAM_OPS(read_func, write_func)                                   \
    {                                                                                \
        .version = SVS_C_API_VERSION,                                                \
        .struct_size = sizeof(struct svs_stream_interface_ops), .read = (read_func), \
        .write = (write_func)                                                        \
    }

/// @brief Structure representing a caller-supplied byte stream
/// @var svs_stream_interface::ops
///   Function pointers for the stream operations.
/// @var svs_stream_interface::self
///   Pointer to the user-defined stream instance. This pointer is passed to the function
///   pointers in @p ops when they are called.
struct svs_stream_interface {
    struct svs_stream_interface_ops* ops;
    void* self;
};

/// @brief Macro to create a user-defined interface implementation structure
/// @param user_ptr Pointer to the user-defined object
/// @param vtable Function pointers for the interface operations
/// @return A fully initialized interface implementation structure
#define SVS_MAKE_INTERFACE(user_ptr, vtable) \
    { .ops = &vtable, .self = (void*)(user_ptr) }

/// @brief Structure to hold search results in a compressed sparse row (CSR) layout.
///
/// Row @p q (results for query @p q) occupies half-open range
/// [@p offsets[q], @p offsets[q+1]) in @p indices and @p distances. This supports
/// variadic per-query result counts (filtered search, range search) while keeping
/// the data flat and cache-friendly. For fixed top-k searches @p offsets[q] equals
/// @p q * k, so the classical @p indices[q*k+j] / @p distances[q*k+j] access pattern
/// remains valid.
///
/// Ownership: when @p owns_buffers is true the library allocated @p offsets,
/// @p indices, @p distances and svs_search_results_free() will release them.
/// When false, the caller is responsible for the storage; svs_search_results_free()
/// only resets the descriptor. On zero-initialized objects the free call is a no-op.
///
/// Buffer reuse: passing the same object to consecutive search calls lets the
/// library reuse existing library-owned buffers whenever capacity is sufficient;
/// steady-state batches of equal shape allocate only on the first call.
///
/// Forward-compatibility contract: On any write to this OUT struct, the library
/// only touches fields covered by the caller-supplied @p struct_size. A caller
/// compiled against an older header will never observe writes beyond its known
/// fields. Any optional field added in a future API version is written only when
/// the caller opts in by supplying a large-enough @p struct_size (e.g. via the
/// SVS_INIT_SEARCH_RESULTS() macro from the newer header).
///
/// @var svs_search_results::version
///   API version at which the struct was initialized (SVS_C_API_VERSION).
/// @var svs_search_results::struct_size
///   Size of this structure, used for versioning and forward compatibility.
/// @var svs_search_results::num_queries
///   Number of populated rows (queries) in this result set.
/// @var svs_search_results::total_results
///   Total number of populated results; equals offsets[num_queries].
/// @var svs_search_results::offsets
///   Row start offsets, length @p num_queries + 1. Monotonically non-decreasing.
/// @var svs_search_results::indices
///   Neighbor IDs, length @p total_results.
/// @var svs_search_results::distances
///   Neighbor distances, length @p total_results.
/// @var svs_search_results::offsets_capacity
///   Number of elements allocated in @p offsets.
/// @var svs_search_results::results_capacity
///   Number of elements allocated in @p indices and @p distances.
/// @var svs_search_results::owns_buffers
///   True if the library owns @p offsets, @p indices, and @p distances and must
///   free them; false if the buffers are caller-provided.
struct svs_search_results {
    uint32_t version;
    size_t struct_size;

    size_t num_queries;
    size_t total_results;
    size_t* offsets;
    size_t* indices;
    float* distances;

    size_t offsets_capacity;
    size_t results_capacity;
    bool owns_buffers;
};

/// @brief Macro to initialize a svs_search_results structure with default values
#define SVS_INIT_SEARCH_RESULTS()                                                       \
    {                                                                                   \
        .version = SVS_C_API_VERSION, .struct_size = sizeof(struct svs_search_results), \
        .num_queries = 0, .total_results = 0, .offsets = NULL, .indices = NULL,         \
        .distances = NULL, .offsets_capacity = 0, .results_capacity = 0,                \
        .owns_buffers = false                                                           \
    }

/// @brief Initialize a svs_search_results structure with caller-provided buffers.
///
/// Ownership stays with the caller (owns_buffers = false); svs_search_results_free()
/// will not release the buffers. The library reuses these buffers on search calls
/// as long as their capacities are sufficient; otherwise the call fails without
/// reallocating caller-owned storage.
///
/// @param p_offsets   Pointer to caller-owned offsets buffer (size_t[p_offsets_cap]).
///                    Must hold at least @p num_queries + 1 elements at call time.
/// @param p_indices   Pointer to caller-owned indices buffer (size_t[p_results_cap]).
/// @param p_distances Pointer to caller-owned distances buffer (float[p_results_cap]).
/// @param p_offsets_cap Number of elements allocated in @p p_offsets.
/// @param p_results_cap Number of elements allocated in @p p_indices and @p p_distances.
/// @example
/// size_t offsets[NQ + 1];
/// size_t indices[NQ * K];
/// float distances[NQ * K];
/// svs_search_results_t results = SVS_INIT_SEARCH_RESULTS_WITH_BUFFERS(
///     offsets, indices, distances, NQ + 1, NQ * K
/// );
#define SVS_INIT_SEARCH_RESULTS_WITH_BUFFERS(                                           \
    p_offsets, p_indices, p_distances, p_offsets_cap, p_results_cap                     \
)                                                                                       \
    {                                                                                   \
        .version = SVS_C_API_VERSION, .struct_size = sizeof(struct svs_search_results), \
        .num_queries = 0, .total_results = 0, .offsets = (p_offsets),                   \
        .indices = (p_indices), .distances = (p_distances),                             \
        .offsets_capacity = (p_offsets_cap), .results_capacity = (p_results_cap),       \
        .owns_buffers = false                                                           \
    }

/// @brief Convenience accessor for one query's row (O(1)).
/// @param results Pointer to a populated search results structure.
/// @param q Zero-based query index; must be < @p results->num_queries.
/// @param out_ids Optional out pointer to the first neighbor ID for query @p q.
/// @param out_distances Optional out pointer to the first neighbor distance for
///   query @p q.
/// @param out_count Optional out pointer to the number of results for query @p q.
static inline void svs_search_results_row(
    const struct svs_search_results* results,
    size_t q,
    const size_t** out_ids,
    const float** out_distances,
    size_t* out_count
) {
    size_t begin = q < results->num_queries ? results->offsets[q] : 0;
    size_t end = q < results->num_queries ? results->offsets[q + 1] : 0;
    if (begin == end) {
        if (out_ids) {
            *out_ids = NULL;
        }
        if (out_distances) {
            *out_distances = NULL;
        }
        if (out_count) {
            *out_count = 0;
        }
        return;
    }
    if (out_ids) {
        *out_ids = results->indices + begin;
    }
    if (out_distances) {
        *out_distances = results->distances + begin;
    }
    if (out_count) {
        *out_count = end - begin;
    }
    return;
}

/// @brief Structure to hold memory breakdown for an index.
///
/// Forward-compatibility contract: On any write to this OUT struct, the library
/// only touches fields covered by the caller-supplied @p struct_size. A caller
/// compiled against an older header will never observe writes beyond its known
/// fields. Any optional field added in a future API version is written only when
/// the caller opts in by supplying a large-enough @p struct_size (e.g. via the
/// SVS_INIT_MEMORY_BREAKDOWN() macro from the newer header).
struct svs_memory_breakdown {
    uint32_t version;      ///< Version of the memory breakdown structure
    size_t struct_size;    ///< Size of the structure, used for versioning
    size_t graph_bytes;    ///< Allocated bytes for the graph structure
    size_t data_bytes;     ///< Allocated bytes for the data vectors
    size_t metadata_bytes; ///< Allocated bytes for metadata (entry points, status, etc.)
};

/// @brief Macro to initialize a svs_memory_breakdown structure with default values
#define SVS_INIT_MEMORY_BREAKDOWN()                                                       \
    {                                                                                     \
        .version = SVS_C_API_VERSION, .struct_size = sizeof(struct svs_memory_breakdown), \
        .graph_bytes = 0, .data_bytes = 0, .metadata_bytes = 0                            \
    }

/// @brief Dynamic index synchronization kind.
///
/// With synchronization enabled, the dynamic index handle guards itself with an internal
/// reader/writer lock. Read-only operations (search, has_id, get_distance, reconstruct,
/// get_size, get_num_threads) always take a shared lock and may run concurrently.
///
/// With SVS_SYNC_KIND_GLOBAL, mutating operations (add_points, delete_points,
/// consolidate, compact, save, set_num_threads) take an exclusive lock. Memory queries
/// and use as a conversion source take a shared lock.
///
/// With SVS_SYNC_KIND_FINE_GRAIN, the handle is backed by a concurrent index that
/// synchronizes online updates. Add, delete and consolidate take a shared lock
/// and may run alongside searches and each other. save also takes a shared lock: it runs
/// alongside searches and makes writers wait. Compaction, set_num_threads, memory
/// queries and use as a conversion source take an exclusive lock.
///
/// @remarks Synchronization covers operations on the index only:
/// * svs_index_free() must not run concurrently with any other call on the same handle.
/// * Each thread must use its own svs_search_results_t and svs_error_h.
/// * Once an exclusive caller acquires the gate, new shared calls wait while earlier
///   calls finish. Admission order at the gate is unspecified.
/// * With FINE_GRAIN, counts returned by add_points/delete_points and the index size
///   reflect a point in time and may be affected by concurrent updates.
/// * With FINE_GRAIN, TopK search, range search, add_points and delete_points accept at
///   most one query, vector or ID per call; larger batches fail with
///   SVS_ERROR_NOT_IMPLEMENTED.
/// * The sync kind is a runtime property: it is not persisted by svs_index_save(), so
///   pass it again to svs_index_load_dynamic_ex().
enum svs_sync_kind {
    SVS_SYNC_KIND_NONE = 0,      ///< No internal synchronization; caller must synchronize
    SVS_SYNC_KIND_GLOBAL = 1,    ///< Index-wide reader/writer lock
    SVS_SYNC_KIND_FINE_GRAIN = 2 ///< Concurrent index; updates run in parallel
};

/// @brief Structure to hold dynamic index parameters.
///
/// Forward-compatibility contract: fields not covered by the caller-supplied
/// @p struct_size are treated as their defaults. Initialize with
/// SVS_INIT_DYNAMIC_INDEX_PARAMS(). Passing NULL to an `_ex` function is equivalent to
/// passing a structure with all defaults.
///
/// The `_ex` functions reject (with SVS_ERROR_INVALID_ARGUMENT) a @p version newer than
/// the library, a @p struct_size larger than the library's structure, block sizes that
/// are not 0 or a power of two, and unknown @p sync_kind values. Unlike the legacy
/// `blocksize_bytes` arguments, block sizes are not rounded down to a power of two.
struct svs_dynamic_index_params {
    uint32_t version;          ///< Version of the dynamic index parameters structure
    size_t struct_size;        ///< Size of the structure, used for versioning
    size_t blocksize_bytes;    ///< Bytes per block: 0 (default) or a power of two
    size_t blocksize_elements; ///< Vectors (graph nodes) per block: 0 (unset) or a power
                               ///< of two; takes precedence over blocksize_bytes
    uint32_t sync_kind;        ///< Synchronization kind, one of svs_sync_kind values
};

/// @brief Macro to initialize a svs_dynamic_index_params structure with default values
#define SVS_INIT_DYNAMIC_INDEX_PARAMS()                                               \
    {                                                                                 \
        .version = SVS_C_API_VERSION,                                                 \
        .struct_size = sizeof(struct svs_dynamic_index_params), .blocksize_bytes = 0, \
        .blocksize_elements = 0, .sync_kind = SVS_SYNC_KIND_NONE                      \
    }

// Handle typedefs; "_h" suffix indicates a handle to an opaque struct
///
/// @remarks Thread-safety: unless a specific function documents otherwise, handles
/// (svs_error_h, svs_index_h, svs_index_builder_h, svs_algorithm_h, svs_storage_h,
/// svs_search_params_h, svs_task_h) are not internally synchronized. Do not operate on
/// the same handle from multiple threads concurrently without external synchronization.
/// Exception: dynamic indices built or loaded with a svs_sync_kind other than
/// SVS_SYNC_KIND_NONE are internally synchronized, with the limits listed in
/// svs_sync_kind.
typedef struct svs_index* svs_index_h;
typedef struct svs_index_builder* svs_index_builder_h;
typedef struct svs_algorithm* svs_algorithm_h;
typedef struct svs_storage* svs_storage_h;
typedef struct svs_search_params* svs_search_params_h;
typedef struct svs_leanvec_training_data* svs_leanvec_training_data_h;
typedef struct svs_logger* svs_logger_h;
typedef struct svs_task* svs_task_h;

// Fully defined types; "_t" suffix indicates a fully defined struct
typedef enum svs_error_code svs_error_code_t;
typedef enum svs_logging_kind svs_logging_kind_t;
typedef enum svs_log_level svs_log_level_t;
typedef enum svs_distance_metric svs_distance_metric_t;
typedef enum svs_algorithm_type svs_algorithm_type_t;
typedef enum svs_data_type svs_data_type_t;
typedef enum svs_storage_kind svs_storage_kind_t;
typedef enum svs_threadpool_kind svs_threadpool_kind_t;
typedef enum svs_allocator_kind svs_allocator_kind_t;
typedef enum svs_sync_kind svs_sync_kind_t;

typedef struct svs_logging_interface_ops svs_logging_ops_t;
typedef struct svs_logging_interface svs_logging_t;
typedef struct svs_logging_interface* svs_logging_i;
typedef struct svs_threadpool_interface_ops svs_threadpool_ops_t;
typedef struct svs_threadpool_interface svs_threadpool_t;
typedef struct svs_threadpool_interface* svs_threadpool_i;
typedef struct svs_allocator_interface_ops svs_allocator_ops_t;
typedef struct svs_allocator_interface svs_allocator_t;
typedef struct svs_allocator_interface* svs_allocator_i;

typedef struct svs_id_filter_interface_ops svs_id_filter_ops_t;
typedef struct svs_id_filter_interface svs_id_filter_t;
typedef struct svs_id_filter_interface* svs_id_filter_i;

typedef struct svs_cancel_interface_ops svs_cancel_ops_t;
typedef struct svs_cancel_interface svs_cancel_t;
typedef struct svs_cancel_interface* svs_cancel_i;

typedef struct svs_stream_interface_ops svs_stream_ops_t;
typedef struct svs_stream_interface svs_stream_t;
typedef struct svs_stream_interface* svs_stream_i;

typedef struct svs_search_results svs_search_results_t;
typedef struct svs_memory_breakdown svs_memory_breakdown_t;
typedef struct svs_dynamic_index_params svs_dynamic_index_params_t;

/// @brief Get SVS version information
/// @return An integer representing the version of the SVS library, encoded as (major << 16)
/// | (minor << 8) | patch
SVS_API uint32_t svs_get_version();

/// @brief Get SVS version string
/// @return A string representing the version of the SVS library in "major.minor.patch"
/// format
SVS_API const char* svs_get_version_string();

/// @brief Create an error handle
/// @return A handle to the created error object or NULL if creation failed (e.g., due to
/// memory allocation failure)
/// @remarks If this returns NULL, the value may still be passed as the optional @c out_err
/// argument to other API functions; error details simply will not be captured.
SVS_API svs_error_h svs_error_create();

/// @brief Set an error code and message in the error handle
/// @param err The error handle to set
/// @param code The error code to set
/// @param message A string describing the error
/// @return true if the error was set successfully, false if failed (e.g., if the error
/// handle is NULL)
SVS_API bool svs_error_set(svs_error_h err, svs_error_code_t code, const char* message);

/// @brief Check if the error handle indicates success
/// @param err The error handle to check
/// @return true if no error occurred, false otherwise
SVS_API bool svs_error_ok(svs_error_h err);

/// @brief Get the error code from the error handle
/// @param err The error handle
/// @return The error code
SVS_API svs_error_code_t svs_error_get_code(svs_error_h err);

/// @brief Get the error message from the error handle
/// @param err The error handle
/// @return A string describing the error
/// @remarks The returned string is valid until the error handle is freed or modified.
SVS_API const char* svs_error_get_message(svs_error_h err);

/// @brief Free the error handle
/// @param err The error handle to free
SVS_API void svs_error_free(svs_error_h err);

/// @brief Create a logger writing to a built-in output
/// @param kind The output kind of the logger
/// @param path The file to write to for the SVS_LOGGING_KIND_FILE_* kinds; ignored
/// otherwise
/// @param out_err An optional error handle to capture errors
/// @return A handle to the created logger or NULL if creation failed
/// @remarks The output of a logger is fixed at creation; a new logger has level
/// SVS_LOG_LEVEL_WARN and pattern "%v".
SVS_API svs_logger_h svs_logger_create(
    svs_logging_kind_t kind, const char* path, svs_error_h out_err /*=NULL*/
);

/// @brief Create a logger forwarding every message to a user callback
/// @param user_logger The custom logging interface, initialized with SVS_INIT_LOGGING_OPS
/// @param out_err An optional error handle to capture errors
/// @return A handle to the created logger or NULL if creation failed
/// @remarks The callback may be called from SVS worker threads and must be thread-safe and
/// must not throw or longjmp. It receives the bare message; the logger pattern does not
/// apply to it.
SVS_API svs_logger_h
svs_logger_create_custom(svs_logging_i user_logger, svs_error_h out_err /*=NULL*/);

/// @brief Free a logger handle
/// @param logger The logger handle to free
/// @remarks Indexes and the SVS default logger using this logger keep it alive after the
/// handle is freed.
SVS_API void svs_logger_free(svs_logger_h logger);

/// @brief Set the logging level for a logger
/// @param logger The logger handle
/// @param level The logging level to set
/// @param out_err An optional error handle to capture errors
/// @return true on success, false on failure
/// @remarks Unknown level values fail with SVS_ERROR_INVALID_ARGUMENT.
SVS_API bool svs_logger_set_level(
    svs_logger_h logger, svs_log_level_t level, svs_error_h out_err /*=NULL*/
);

/// @brief Get the logging level for a logger
/// @param logger The logger handle
/// @param out_level Pointer to store the retrieved logging level
/// @param out_err An optional error handle to capture errors
/// @return true on success, false on failure
SVS_API bool svs_logger_get_level(
    svs_logger_h logger, svs_log_level_t* out_level, svs_error_h out_err /*=NULL*/
);

/// @brief Set format pattern for a logger
/// @param logger The logger handle
/// @param pattern The format pattern to set, in spdlog syntax (e.g. "[index A] %v")
/// Pattern syntax: https://github.com/gabime/spdlog/wiki/Custom-formatting
/// @param out_err An optional error handle to capture errors
/// @return true on success, false on failure
/// @remarks The pattern applies to the stdout, stderr and file outputs; custom callbacks
/// receive the bare message.
SVS_API bool svs_logger_set_pattern(
    svs_logger_h logger, const char* pattern, svs_error_h out_err /*=NULL*/
);

/// @brief Get the format pattern for a logger
/// @param logger The logger handle
/// @param out_pattern Pointer to store the retrieved format pattern (default "%v")
/// @param out_err An optional error handle to capture errors
/// @return true on success, false on failure
/// @remarks The returned pointer is valid until the next svs_logger_set_pattern() call on
/// the handle or until svs_logger_free().
SVS_API bool svs_logger_get_pattern(
    svs_logger_h logger, const char** out_pattern, svs_error_h out_err /*=NULL*/
);

/// @brief Set default logger for SVS library
/// @param logger The logger handle to set as default; NULL restores the SVS built-in
/// default
/// @param out_err An optional error handle to capture errors
/// @return true on success, false on failure
/// @remarks Indexes keep the default logger current when they are built or loaded.
SVS_API bool svs_set_default_logger(
    svs_logger_h logger, svs_error_h out_err /*=NULL*/
);

/// @brief Create a Vamana algorithm configuration
/// @param graph_degree The graph degree parameter
/// @param build_window_size The build window size parameter
/// @param search_window_size Default search window size parameter
/// @param out_err An optional error handle to capture errors
/// @return A handle to the created Vamana algorithm
SVS_API svs_algorithm_h svs_algorithm_create_vamana(
    size_t graph_degree,
    size_t build_window_size,
    size_t search_window_size,
    svs_error_h out_err /*=NULL*/
);

/// @brief Create a Flat (exhaustive search) algorithm configuration
/// @details An index created with a Flat algorithm compares every query with every
/// stored vector. It supports:
/// - svs_index_build, svs_index_load, svs_index_load_stream, svs_index_save and
///   svs_index_save_stream;
/// - svs_index_search_topk with a cancel interface and without an ID filter;
/// - svs_index_get_distance, svs_index_get_size, svs_index_get_all_ids,
///   svs_index_get_num_threads, svs_index_set_num_threads and
///   svs_index_get_search_params.
///
/// With a Flat algorithm the following fail with SVS_ERROR_NOT_IMPLEMENTED:
/// svs_index_search_topk with an ID filter, svs_index_search_range,
/// svs_index_reconstruct, svs_index_get_memory_usage, svs_index_get_memory_breakdown,
/// the svs_index_builder_estimate_* functions, the svs_index_convert* functions, the
/// functions that create a dynamic index (svs_index_build_dynamic,
/// svs_index_load_dynamic, svs_index_load_stream_dynamic and their @c _ex variants),
/// and the creation of an index by a builder with LeanVec storage.
/// @param data_batch_size Default number of stored vectors a search scans at a time; all
/// threads of the index work on the same batch. 0 selects the library default
/// @param query_batch_size Default number of queries a thread takes at a time. 0 divides
/// the queries of each search evenly among the threads of the index
/// @param out_err An optional error handle to capture errors
/// @return A handle to the created Flat algorithm
/// @remarks The batch sizes are the search parameters of an index created with this
/// algorithm: a search given NULL search parameters uses them, and
/// svs_index_get_search_params returns them. They do not change the search results.
SVS_API svs_algorithm_h svs_algorithm_create_flat(
    size_t data_batch_size, size_t query_batch_size, svs_error_h out_err /*=NULL*/
);

/// @brief Get algorithm type from an algorithm handle
/// @param algorithm The algorithm handle
/// @param out_type Pointer to store the retrieved algorithm type
/// @param out_err An optional error handle to capture errors
/// @return true on success, false on failure
SVS_API bool svs_algorithm_get_type(
    svs_algorithm_h algorithm, svs_algorithm_type_t* out_type, svs_error_h out_err /*=NULL*/
);

/// @brief Free the algorithm configuration handle
/// @param algorithm The algorithm handle to free
SVS_API void svs_algorithm_free(svs_algorithm_h algorithm);

/// @brief Get the alpha parameter from a Vamana algorithm configuration
/// @param algorithm The algorithm handle
/// @param out_alpha Pointer to store the retrieved alpha parameter
/// @param out_err An optional error handle to capture errors
/// @return true on success, false on failure
SVS_API bool svs_algorithm_vamana_get_alpha(
    svs_algorithm_h algorithm, float* out_alpha, svs_error_h out_err /*=NULL*/
);

/// @brief Set the alpha parameter in a Vamana algorithm configuration
/// @param algorithm The algorithm handle
/// @param alpha The alpha parameter to set
/// @param out_err An optional error handle to capture errors
/// @return true on success, false on failure
SVS_API bool svs_algorithm_vamana_set_alpha(
    svs_algorithm_h algorithm, float alpha, svs_error_h out_err /*=NULL*/
);

/// @brief Get the graph degree parameter from a Vamana algorithm configuration
/// @param algorithm The algorithm handle
/// @param out_graph_degree Pointer to store the retrieved graph degree parameter
/// @param out_err An optional error handle to capture errors
/// @return true on success, false on failure
SVS_API bool svs_algorithm_vamana_get_graph_degree(
    svs_algorithm_h algorithm, size_t* out_graph_degree, svs_error_h out_err /*=NULL*/
);

/// @brief Set the graph degree parameter in a Vamana algorithm configuration
/// @param algorithm The algorithm handle
/// @param graph_degree The graph degree parameter to set
/// @param out_err An optional error handle to capture errors
/// @return true on success, false on failure
SVS_API bool svs_algorithm_vamana_set_graph_degree(
    svs_algorithm_h algorithm, size_t graph_degree, svs_error_h out_err /*=NULL*/
);

/// @brief Get the build window size parameter from a Vamana algorithm configuration
/// @param algorithm The algorithm handle
/// @param out_build_window_size Pointer to store the retrieved build window size parameter
/// @param out_err An optional error handle to capture errors
/// @return true on success, false on failure
SVS_API bool svs_algorithm_vamana_get_build_window_size(
    svs_algorithm_h algorithm, size_t* out_build_window_size, svs_error_h out_err /*=NULL*/
);

/// @brief Set the build window size parameter in a Vamana algorithm configuration
/// @param algorithm The algorithm handle
/// @param build_window_size The build window size parameter to set
/// @param out_err An optional error handle to capture errors
/// @return true on success, false on failure
SVS_API bool svs_algorithm_vamana_set_build_window_size(
    svs_algorithm_h algorithm, size_t build_window_size, svs_error_h out_err /*=NULL*/
);

/// @brief Get whether to use full search history in the Vamana algorithm
/// @param algorithm The algorithm handle
/// @param out_use_full_search_history Pointer to store whether full search history is used
/// @param out_err An optional error handle to capture errors
/// @return true on success, false on failure
SVS_API bool svs_algorithm_vamana_get_use_search_history(
    svs_algorithm_h algorithm,
    bool* out_use_full_search_history,
    svs_error_h out_err /*=NULL*/
);

/// @brief Set whether to use full search history in the Vamana algorithm
/// @param algorithm The algorithm handle
/// @param use_full_search_history Whether to use full search history
/// @param out_err An optional error handle to capture errors
/// @return true on success, false on failure
SVS_API bool svs_algorithm_vamana_set_use_search_history(
    svs_algorithm_h algorithm, bool use_full_search_history, svs_error_h out_err /*=NULL*/
);

/// @brief Create Vamana search parameters
/// @param search_window_size The search window size parameter
/// @param out_err An optional error handle to capture errors
/// @return A handle to the created Vamana search parameters
SVS_API svs_search_params_h svs_search_params_create_vamana(
    size_t search_window_size, svs_error_h out_err /*=NULL*/
);

/// @brief Create Flat search parameters
/// @param data_batch_size Number of stored vectors a search scans at a time; 0 selects
/// the library default
/// @param query_batch_size Number of queries a thread takes at a time; 0 divides the
/// queries of each search evenly among the threads of the index
/// @param out_err An optional error handle to capture errors
/// @return A handle to the created Flat search parameters
/// @remarks See svs_algorithm_create_flat for the batch sizes. The handle has no setters
/// for them: create another handle to search with other sizes.
SVS_API svs_search_params_h svs_search_params_create_flat(
    size_t data_batch_size, size_t query_batch_size, svs_error_h out_err /*=NULL*/
);

/// @brief Free the search parameters handle
/// @param params The search parameters handle to free
SVS_API void svs_search_params_free(svs_search_params_h params);

/// @brief Set a cancel interface that lets the caller interrupt searches that use @p params
/// @details Used by svs_index_search_topk() and svs_index_search_range() (also filtered).
/// The interface is polled once at call start, before each query and once per visited
/// node. It may be called concurrently from several threads, so it must be thread-safe and
/// cheap. After it returns true, other threads may still call it a few more times before
/// they stop. The search then returns false with SVS_ERROR_CANCELLED and @c out_results
/// holds, per query, the neighbors found so far: possibly fewer than k for TopK search,
/// and the in-radius neighbors found so far, sorted, for range search. Queries that had
/// not started when the cancel fired return no results. If the interface already returns
/// true when the call starts (and the call is otherwise valid), no search is run and
/// @c out_results holds no results. The call is reported cancelled only if the interface
/// returned true during the call.
/// A Flat index polls the interface at call start, for every stored vector a thread
/// scans and once when the scan ends; a cancelled search of a Flat index holds no
/// results.
/// @note @p params must not be modified (including by another call to this function)
/// while a search using it is running; handles are not internally synchronized.
/// @param params The search parameters handle
/// @param cancel The cancel interface, or NULL to remove a previously set one. The
/// operations table is copied; @c cancel->self is not, and it must stay valid for every
/// search that uses @p params while the interface is set
/// @param out_err An optional error handle to capture errors
/// @return true on success, false on failure
/// @error SVS_ERROR_INVALID_ARGUMENT if @p params is NULL, or @p cancel is not NULL and
/// has a NULL or unsupported operations table or a NULL @c is_cancelled
SVS_API bool svs_search_params_set_cancel(
    svs_search_params_h params, svs_cancel_i cancel /*=NULL*/, svs_error_h out_err /*=NULL*/
);

/// @brief Get the search window size of Vamana search parameters
/// @param params The Vamana search parameters handle
/// @param out_window_size Pointer to store the search window size
/// @param out_err An optional error handle to capture errors
/// @return true on success, false on failure
SVS_API bool svs_search_params_vamana_get_window_size(
    svs_search_params_h params, size_t* out_window_size, svs_error_h out_err /*=NULL*/
);

/// @brief Get the search buffer capacity of Vamana search parameters
/// @param params The Vamana search parameters handle
/// @param out_buffer_capacity Pointer to store the search buffer capacity
/// @param out_err An optional error handle to capture errors
/// @return true on success, false on failure
SVS_API bool svs_search_params_vamana_get_buffer_capacity(
    svs_search_params_h params, size_t* out_buffer_capacity, svs_error_h out_err /*=NULL*/
);

/// @brief Set the search buffer capacity of Vamana search parameters
/// @param params The Vamana search parameters handle
/// @param buffer_capacity The search buffer capacity
/// @param out_err An optional error handle to capture errors
/// @return true on success, false on failure
/// @error SVS_ERROR_INVALID_ARGUMENT if buffer_capacity is less than the search window
/// size
SVS_API bool svs_search_params_vamana_set_buffer_capacity(
    svs_search_params_h params, size_t buffer_capacity, svs_error_h out_err /*=NULL*/
);

/// @brief Get the data batch size of Flat search parameters
/// @param params The Flat search parameters handle
/// @param out_data_batch_size Pointer to store the data batch size; 0 means the library
/// default (see svs_algorithm_create_flat)
/// @param out_err An optional error handle to capture errors
/// @return true on success, false on failure
/// @error SVS_ERROR_INVALID_ARGUMENT if params or out_data_batch_size is NULL, or if
/// params is not Flat search parameters
SVS_API bool svs_search_params_flat_get_data_batch_size(
    svs_search_params_h params, size_t* out_data_batch_size, svs_error_h out_err /*=NULL*/
);

/// @brief Get the query batch size of Flat search parameters
/// @param params The Flat search parameters handle
/// @param out_query_batch_size Pointer to store the query batch size; 0 means an even
/// division among threads (see svs_algorithm_create_flat)
/// @param out_err An optional error handle to capture errors
/// @return true on success, false on failure
/// @error SVS_ERROR_INVALID_ARGUMENT if params or out_query_batch_size is NULL, or if
/// params is not Flat search parameters
SVS_API bool svs_search_params_flat_get_query_batch_size(
    svs_search_params_h params, size_t* out_query_batch_size, svs_error_h out_err /*=NULL*/
);

/// @brief Get the number of search iterations ahead for which candidate vectors are
/// prefetched
/// @param params The search parameters handle
/// @param out_prefetch_lookahead Pointer to store the prefetch lookahead; 0 means
/// prefetching is disabled
/// @param out_err An optional error handle to capture errors
/// @return true on success, false on failure
/// @remarks Search parameters carry prefetch settings if they were obtained with
/// svs_index_get_search_params or the settings were set with
/// svs_search_params_set_prefetch. A search given @p params uses these settings, even on
/// an index other than the one they were read from; a search given parameters without
/// them uses the searched index's own. A search with an ID filter always uses the
/// searched index's own settings, because filtered search runs through the index's batch
/// iterator, which takes no search parameters. An index estimates its settings from its
/// stored vectors when it is built, and restores the saved settings when it is loaded. A
/// converted index keeps the source's settings unless the estimate for the new storage
/// differs from the source's, in which case it re-estimates them.
/// @error SVS_ERROR_INVALID_ARGUMENT if params or out_prefetch_lookahead is NULL, if
/// params is not Vamana search parameters, or if params carries no prefetch settings
SVS_API bool svs_search_params_get_prefetch_lookahead(
    svs_search_params_h params,
    size_t* out_prefetch_lookahead,
    svs_error_h out_err /*=NULL*/
);

/// @brief Get the prefetch step, which controls how quickly prefetching ramps up to the
/// lookahead at the start of a search
/// @param params The search parameters handle
/// @param out_prefetch_step Pointer to store the prefetch step
/// @param out_err An optional error handle to capture errors
/// @return true on success, false on failure
/// @remarks See svs_search_params_get_prefetch_lookahead.
/// @error SVS_ERROR_INVALID_ARGUMENT if params or out_prefetch_step is NULL, if params
/// is not Vamana search parameters, or if params carries no prefetch settings
SVS_API bool svs_search_params_get_prefetch_step(
    svs_search_params_h params, size_t* out_prefetch_step, svs_error_h out_err /*=NULL*/
);

/// @brief Set the prefetch settings that a search given these parameters uses
/// @param params The search parameters handle
/// @param prefetch_lookahead The number of search iterations ahead for which candidate
/// vectors are prefetched; 0 disables prefetching
/// @param prefetch_step How quickly prefetching ramps up to the lookahead at the start of
/// a search; 0 disables prefetching
/// @param out_err An optional error handle to capture errors
/// @return true on success, false on failure
/// @remarks Both settings are set together because an index estimates them jointly from
/// its stored vectors. See svs_search_params_get_prefetch_lookahead for how a search
/// uses them.
/// @error SVS_ERROR_INVALID_ARGUMENT if params is NULL or is not Vamana search
/// parameters, the only algorithm whose search uses these settings
SVS_API bool svs_search_params_set_prefetch(
    svs_search_params_h params,
    size_t prefetch_lookahead,
    size_t prefetch_step,
    svs_error_h out_err /*=NULL*/
);

/// @brief Create a simple storage configuration
/// @param data_type The data type of the vectors
/// @param out_err An optional error handle to capture errors
/// @return A handle to the created simple storage
SVS_API svs_storage_h
svs_storage_create_simple(svs_data_type_t data_type, svs_error_h out_err);

/// @brief Create a LeanVec storage configuration
/// @param leanvec_dims The number of LeanVec dimensions
/// @param primary The data type of the primary quantization
/// @param secondary The data type of the secondary quantization
/// @param out_err An optional error handle to capture errors
/// @return A handle to the created LeanVec storage
SVS_API svs_storage_h svs_storage_create_leanvec(
    size_t leanvec_dims,
    svs_data_type_t primary,
    svs_data_type_t secondary,
    svs_error_h out_err /*=NULL*/
);

/// @brief Create an LVQ storage configuration
/// @param primary The data type of the primary quantization
/// @param residual The data type of the residual quantization
/// @param out_err An optional error handle to capture errors
/// @return A handle to the created LVQ storage
SVS_API svs_storage_h svs_storage_create_lvq(
    svs_data_type_t primary, svs_data_type_t residual, svs_error_h out_err /*=NULL*/
);

/// @brief Create a Scalar Quantization storage configuration
/// @param data_type The data type of the quantized vectors
/// @param out_err An optional error handle to capture errors
/// @return A handle to the created Scalar Quantization storage
SVS_API svs_storage_h svs_storage_create_sq(
    svs_data_type_t data_type, svs_error_h out_err /*=NULL*/
);

/// @brief Get the kind of storage configuration
/// @param storage The storage handle
/// @param out_kind Pointer to store the retrieved storage kind
/// @param out_err An optional error handle to capture errors
/// @return true on success, false on failure
SVS_API bool svs_storage_get_kind(
    svs_storage_h storage, svs_storage_kind_t* out_kind, svs_error_h out_err /*=NULL*/
);

/// @brief Free the storage handle
/// @param storage The storage handle to free
SVS_API void svs_storage_free(svs_storage_h storage);

/// @brief Train LeanVec dimensionality-reduction matrices from a data sample
/// @param builder The index builder handle
/// @param leanvec_dims The reduced number of LeanVec dimensions
/// @param num_vectors The number of data vectors in x
/// @param x Pointer to the data vectors [num_vectors x dim] (float array)
/// @param num_queries The number of training queries in x_q (0 for in-distribution)
/// @param x_q Pointer to the training queries [num_queries x dim], or NULL. When
/// provided, matrices are trained out-of-distribution (OOD) using these queries;
/// when num_queries is 0 or x_q is NULL, in-distribution (PCA) matrices are computed.
/// @param out_err An optional error handle to capture errors
/// @return A handle to the trained LeanVec matrices
/// @remarks
/// * The training data build process depends on the index builder's dimension and thread
/// pool configuration, so the builder must be configured with the correct dimension and
/// thread pool before calling this function.
/// * The input arrays are consumed synchronously and are not retained, so the caller may
/// free or modify @p x and @p x_q once this call returns.
/// * The training data built by this function is used to create a LeanVec storage
/// configuration via svs_storage_create_leanvec_trained(). The training data handle may be
/// freed once svs_storage_create_leanvec_trained() returns, as the storage retains a
/// reference to the trained matrices.
SVS_API svs_leanvec_training_data_h svs_leanvec_training_data_build(
    svs_index_builder_h builder,
    size_t leanvec_dims,
    size_t num_vectors,
    const float* x,
    size_t num_queries,
    const float* x_q,   /*=NULL*/
    svs_error_h out_err /*=NULL*/
);

/// @brief Free the LeanVec training data handle
/// @param training_data The training data handle to free
SVS_API void svs_leanvec_training_data_free(svs_leanvec_training_data_h training_data);

/// @brief Create a LeanVec storage configuration from pre-trained matrices
/// @param training_data The trained LeanVec matrices to use when reducing the data,
/// instead of computing PCA matrices at build time. The number of LeanVec dimensions
/// is taken from the training data. The storage retains a reference to the trained
/// matrices, so the training data handle may be freed once this call returns.
/// @param primary The data type of the primary quantization
/// @param secondary The data type of the secondary quantization
/// @param out_err An optional error handle to capture errors
/// @return A handle to the created LeanVec storage
SVS_API svs_storage_h svs_storage_create_leanvec_trained(
    svs_leanvec_training_data_h training_data,
    svs_data_type_t primary,
    svs_data_type_t secondary,
    svs_error_h out_err /*=NULL*/
);

/// @brief Create an index builder configuration
/// @param metric The distance metric to use
/// @param dimension The dimensionality of the vectors
/// @param algorithm The algorithm configuration to use
/// @param out_err An optional error handle to capture errors
/// @return A handle to the created index builder
/// @remarks Default storage configuration is equivalent to
/// svs_storage_create_simple(SVS_DATA_TYPE_FLOAT32)
SVS_API svs_index_builder_h svs_index_builder_create(
    svs_distance_metric_t metric,
    size_t dimension,
    svs_algorithm_h algorithm,
    svs_error_h out_err /*=NULL*/
);

/// @brief Free the index builder handle
/// @param builder The index builder handle to free
SVS_API void svs_index_builder_free(svs_index_builder_h builder);

/// @brief Set the logger for the index builder
/// @param builder The index builder handle
/// @param logger The logger handle for indexes built, loaded or converted with this
/// builder; NULL uses the global default logger
/// @param out_err An optional error handle to capture errors
/// @return true on success, false on failure
/// @remarks Indexes keep the logger they were created with; the handle may be freed after
/// this call.
SVS_API bool svs_index_builder_set_logger(
    svs_index_builder_h builder, svs_logger_h logger, svs_error_h out_err /*=NULL*/
);

/// @brief Set the storage configuration for the index builder
/// @param builder The index builder handle
/// @param storage The storage configuration handle
/// @param out_err An optional error handle to capture errors
/// @return true on success, false on failure
SVS_API bool svs_index_builder_set_storage(
    svs_index_builder_h builder, svs_storage_h storage, svs_error_h out_err /*=NULL*/
);

/// @brief Set the thread pool configuration for the index builder
/// @param builder The index builder handle
/// @param kind The kind of thread pool to use
/// @param num_threads The number of threads to use (if applicable)
/// @param out_err An optional error handle to capture errors
/// @return true on success, false on failure
/// @error On failure, if out_err is provided, it will contain:
/// - SVS_ERROR_INVALID_ARGUMENT if builder is NULL, num_threads is zero, or @p kind is
///   SVS_THREADPOOL_KIND_CUSTOM (use svs_index_builder_set_threadpool_custom() instead)
/// - SVS_ERROR_NOT_IMPLEMENTED if @p kind is SVS_THREADPOOL_KIND_OMP and the library was
///   built without OpenMP support
SVS_API bool svs_index_builder_set_threadpool(
    svs_index_builder_h builder,
    svs_threadpool_kind_t kind,
    size_t num_threads,
    svs_error_h out_err /*=NULL*/
);

/// @brief Set the custom thread pool for the index builder
/// @param builder The index builder handle
/// @param pool The custom thread pool interface
/// @param out_err An optional error handle to capture errors
/// @return true on success, false on failure
/// @remarks The builder copies @p pool (the interface struct and its ops table) by value
/// before returning, so the caller may free or modify @p pool and its ops table once this
/// call returns.
SVS_API bool svs_index_builder_set_threadpool_custom(
    svs_index_builder_h builder, svs_threadpool_i pool, svs_error_h out_err /*=NULL*/
);

/// @brief Set the allocator configuration for the index builder
/// @param builder The index builder handle
/// @param kind The kind of allocator to use
/// @param out_err An optional error handle to capture errors
/// @return true on success, false on failure
SVS_API bool svs_index_builder_set_allocator(
    svs_index_builder_h builder, svs_allocator_kind_t kind, svs_error_h out_err /*=NULL*/
);

/// @brief Set the custom allocator for the index builder
/// @param builder The index builder handle
/// @param allocator The custom allocator interface
/// @param out_err An optional error handle to capture errors
/// @return true on success, false on failure
/// @remarks The builder copies @p allocator and its ops table by value, so those two
/// objects may be freed or modified after this call returns. The object referenced by
/// @p allocator->self is not copied and must outlive the builder and every index built or
/// loaded with it.
SVS_API bool svs_index_builder_set_allocator_custom(
    svs_index_builder_h builder, svs_allocator_i allocator, svs_error_h out_err /*=NULL*/
);

/// @brief Estimate the memory usage of an index based on the builder configuration and
/// number of vectors
/// @param builder The index builder handle
/// @param num_vectors The number of vectors to be indexed
/// @param out_breakdown Pointer to a structure to hold the memory breakdown
/// @param out_err An optional error handle to capture errors
/// @return true on success, false on failure
/// @remarks The estimated memory size is approximate.
SVS_API bool svs_index_builder_estimate_memory(
    svs_index_builder_h builder,
    size_t num_vectors,
    svs_memory_breakdown_t* out_breakdown,
    svs_error_h out_err /*=NULL*/
);

/// @brief Returns default block size in bytes for dynamic index building based on the
/// builder configuration
/// @param builder The index builder handle
/// @param out_blocksize_bytes Pointer to a variable to receive the default block size in
/// bytes
/// @param out_err An optional error handle to capture errors
/// @return true on success, false on failure
SVS_API bool svs_index_builder_get_default_blocksize_bytes(
    svs_index_builder_h builder, size_t* out_blocksize_bytes, svs_error_h out_err /*=NULL*/
);

/// @brief Estimate the memory usage of a dynamic index based on the builder configuration,
/// number of vectors, and block size
/// @param builder The index builder handle
/// @param num_vectors The number of vectors to be indexed
/// @param blocksize_bytes The block size in bytes for dynamic index building (0 for
/// default)
/// @param out_breakdown Pointer to a structure to hold the memory breakdown
/// @param out_err An optional error handle to capture errors
/// @return true on success, false on failure
/// @remarks The estimated memory size is approximate.
SVS_API bool svs_index_builder_estimate_memory_dynamic(
    svs_index_builder_h builder,
    size_t num_vectors,
    size_t blocksize_bytes,
    svs_memory_breakdown_t* out_breakdown,
    svs_error_h out_err /*=NULL*/
);

/// @brief Estimate the memory usage of a dynamic index based on the builder configuration,
/// number of vectors and parameters
/// @param builder The index builder handle
/// @param num_vectors The number of vectors to be indexed
/// @param params Pointer to the dynamic index parameters structure, or NULL for defaults;
/// the block size fields and @p sync_kind are used (SVS_SYNC_KIND_FINE_GRAIN adds the
/// concurrent index's reverse edges to graph_bytes)
/// @param out_breakdown Pointer to a structure to hold the memory breakdown
/// @param out_err An optional error handle to capture errors
/// @return true on success, false on failure
/// @remarks The estimated memory size is approximate.
/// @error SVS_ERROR_INVALID_ARGUMENT if @p params is invalid (see svs_dynamic_index_params)
SVS_API bool svs_index_builder_estimate_memory_dynamic_ex(
    svs_index_builder_h builder,
    size_t num_vectors,
    const svs_dynamic_index_params_t* params /*=NULL*/,
    svs_memory_breakdown_t* out_breakdown,
    svs_error_h out_err /*=NULL*/
);

/// @brief Estimate the memory usage of a search operation based on the builder
/// configuration, search parameters, number of queries, and nearest neighbors to retrieve
/// @param builder The index builder handle
/// @param num_queries The number of queries to be performed
/// @param num_neighbors The number of nearest neighbors to retrieve per query
/// @param search_params The search parameters handle; if NULL, the builder's default search
/// parameters are used
/// @param id_filter An optional ID filter interface; if NULL, no filtering is applied
/// @param out_size Pointer to a variable to receive the estimated memory size
/// @param out_err An optional error handle to capture errors
/// @return true on success, false on failure
/// @remarks If @p id_filter is provided with `filter_rate > 0.0` then the function will
/// account for the filter hit rate during the search, elsewhere it assumes all candidates
/// pass the filter. The estimated memory size is for the search operation itself and does
/// not include the memory used by the index, the query data and the results structure. The
/// estimated memory size is approximate. Actual memory consumption may vary depending on
/// the actual @id_filter behaviour, allocators configuration, etc.
SVS_API bool svs_index_builder_estimate_search_memory(
    svs_index_builder_h builder,
    size_t num_queries,
    size_t num_neighbors,
    svs_search_params_h search_params,
    svs_id_filter_i id_filter /*=NULL*/,
    size_t* out_size,
    svs_error_h out_err /*=NULL*/
);

/// @brief Estimate the memory usage of a dynamic search operation based on the builder
/// configuration, search parameters, number of queries, nearest neighbors to retrieve, and
/// block size
/// @param builder The index builder handle
/// @param num_queries The number of queries to be performed
/// @param num_neighbors The number of nearest neighbors to retrieve per query
/// @param search_params The search parameters handle; if NULL, the builder's default search
/// parameters are used
/// @param id_filter An optional ID filter interface; if NULL, no filtering is applied
/// @param blocksize_bytes The block size in bytes for dynamic search (0 for default) -
/// reserved for future use
/// @param out_size Pointer to a variable to receive the estimated memory size
/// @param out_err An optional error handle to capture errors
/// @return true on success, false on failure
/// @remarks If @p id_filter is provided with `filter_rate > 0.0` then the
/// function will account for the filter hit rate during the search, elsewhere it assumes
/// all candidates pass the filter. The estimated memory size is for the search operation
/// itself and does not include the memory used by the index, the query data and the results
/// structure. The estimated memory size is approximate. Actual memory consumption may vary
/// depending on the actual @id_filter behaviour, number of deleted vectors, allocators
/// configuration, etc.
SVS_API bool svs_index_builder_estimate_search_memory_dynamic(
    svs_index_builder_h builder,
    size_t num_queries,
    size_t num_neighbors,
    svs_search_params_h search_params,
    svs_id_filter_i id_filter /*=NULL*/,
    size_t blocksize_bytes,
    size_t* out_size,
    svs_error_h out_err /*=NULL*/
);

/// @brief Estimate the memory usage of a dynamic index search operation based on the
/// builder configuration, search parameters, number of queries, nearest neighbors to
/// retrieve, and dynamic parameters
/// @param builder The index builder handle
/// @param num_queries The number of queries to be performed
/// @param num_neighbors The number of nearest neighbors to retrieve per query
/// @param search_params The search parameters handle; if NULL, the builder's default search
/// parameters are used
/// @param id_filter An optional ID filter interface; if NULL, no filtering is applied
/// @param params Pointer to the dynamic index parameters structure, or NULL for defaults;
/// validated but currently not used in the estimate - reserved for future use
/// @param out_size Pointer to a variable to receive the estimated memory size
/// @param out_err An optional error handle to capture errors
/// @return true on success, false on failure
/// @remarks See svs_index_builder_estimate_search_memory_dynamic(). The result is
/// currently identical to that function's result.
/// @error SVS_ERROR_INVALID_ARGUMENT if @p params is invalid (see svs_dynamic_index_params)
SVS_API bool svs_index_builder_estimate_search_memory_dynamic_ex(
    svs_index_builder_h builder,
    size_t num_queries,
    size_t num_neighbors,
    svs_search_params_h search_params,
    svs_id_filter_i id_filter /*=NULL*/,
    const svs_dynamic_index_params_t* params /*=NULL*/,
    size_t* out_size,
    svs_error_h out_err /*=NULL*/
);

/// @brief Build an index from the provided data
/// @param builder The index builder handle
/// @param data Pointer to the vector data (float array)
/// @param num_vectors The number of vectors in the data
/// @param out_err An optional error handle to capture errors
/// @return A handle to the built index
/// @remarks @p data is a row-major array of @p num_vectors * dimension floats (dimension
/// as passed to svs_index_builder_create). The data is copied into the index's internal
/// storage, so the caller may free or modify @p data once this call returns.
SVS_API svs_index_h svs_index_build(
    svs_index_builder_h builder,
    const float* data,
    size_t num_vectors,
    svs_error_h out_err /*=NULL*/
);

/// @brief Build a dynamic index from the provided data and IDs
/// @param builder The index builder handle
/// @param data Pointer to the vector data (float array)
/// @param ids Pointer to the vector IDs (size_t array). Can be NULL if IDs should be
/// auto-generated from 0 to num_vectors-1.
/// @param num_vectors The number of vectors in the data
/// @param blocksize_bytes The block size in bytes for dynamic index building (0 for
/// default)
/// @param out_err An optional error handle to capture errors
/// @return A handle to the built dynamic index
/// @remarks Both @p data and @p ids are copied into the index's internal storage; the
/// caller may free or modify them once this call returns.
SVS_API svs_index_h svs_index_build_dynamic(
    svs_index_builder_h builder,
    const float* data,
    const size_t* ids /*=NULL*/,
    size_t num_vectors,
    size_t blocksize_bytes /*=0*/,
    svs_error_h out_err /*=NULL*/
);

/// @brief Build a dynamic index from the provided data and parameters
/// @param builder The index builder handle
/// @param data Pointer to the vector data (float array)
/// @param ids Pointer to the vector IDs (size_t array). Can be NULL if IDs should be
/// auto-generated from 0 to num_vectors-1.
/// @param num_vectors The number of vectors in the data
/// @param params Pointer to the dynamic index parameters structure, or NULL for defaults
/// @param out_err An optional error handle to capture errors
/// @return A handle to the built dynamic index
/// @remarks Both @p data and @p ids are copied into the index's internal storage; the
/// caller may free or modify them once this call returns. @p params is not retained.
/// @error SVS_ERROR_INVALID_ARGUMENT if @p params is invalid (see svs_dynamic_index_params)
SVS_API svs_index_h svs_index_build_dynamic_ex(
    svs_index_builder_h builder,
    const float* data,
    const size_t* ids /*=NULL*/,
    size_t num_vectors,
    const svs_dynamic_index_params_t* params /*=NULL*/,
    svs_error_h out_err /*=NULL*/
);

/// @brief Load an index from disk
/// @param builder The index builder handle (used for configuration)
/// @param directory The directory path to load the index from
/// @param out_err An optional error handle to capture errors
/// @return A handle to the loaded index
SVS_API svs_index_h svs_index_load(
    svs_index_builder_h builder, const char* directory, svs_error_h out_err /*=NULL*/
);

/// @brief Load a dynamic index from disk
/// @param builder The index builder handle (used for configuration)
/// @param directory The directory path to load the index from
/// @param blocksize_bytes The block size in bytes for dynamic index loading (0 for default)
/// @param out_err An optional error handle to capture errors
/// @return A handle to the loaded dynamic index
SVS_API svs_index_h svs_index_load_dynamic(
    svs_index_builder_h builder,
    const char* directory,
    size_t blocksize_bytes /*=0*/,
    svs_error_h out_err /*=NULL*/
);

/// @brief Load a dynamic index from disk with explicit parameters
/// @param builder The index builder handle (used for configuration)
/// @param directory The directory path to load the index from
/// @param params Pointer to the dynamic index parameters structure, or NULL for defaults
/// @param out_err An optional error handle to capture errors
/// @return A handle to the loaded dynamic index
/// @remarks The block parameters only affect the in-memory layout, not the on-disk
/// format. The sync kind is not persisted with the index and must be passed on every load.
/// @error SVS_ERROR_INVALID_ARGUMENT if @p params is invalid (see svs_dynamic_index_params)
SVS_API svs_index_h svs_index_load_dynamic_ex(
    svs_index_builder_h builder,
    const char* directory,
    const svs_dynamic_index_params_t* params /*=NULL*/,
    svs_error_h out_err /*=NULL*/
);

/// @brief Load an index from a caller-supplied stream
/// @param builder The index builder handle (used for configuration)
/// @param stream The stream interface to read the index from
/// @param out_err An optional error handle to capture errors
/// @return A handle to the loaded index
/// @remarks The operations table is copied, but @p stream->self is retained as-is. It only
///   needs to remain valid until this function returns, because index data is copied out of
///   the stream rather than referenced.
/// @remarks Accepts both the native stream encoding produced by @ref svs_index_save_stream
///   and a packed directory archive. The encoding is detected from the stream itself.
/// @remarks The native encoding carries no total length, so a load may read up to 64 KiB
///   past the end of the index. Callers embedding it in a larger stream must frame the
///   payload (e.g. with a length prefix) and bound reads to that frame.
SVS_API svs_index_h svs_index_load_stream(
    svs_index_builder_h builder, svs_stream_i stream, svs_error_h out_err /*=NULL*/
);

/// @brief Load a dynamic index from a caller-supplied stream
/// @param builder The index builder handle (used for configuration)
/// @param stream The stream interface to read the index from
/// @param blocksize_bytes The block size in bytes for dynamic index loading (0 for default)
/// @param out_err An optional error handle to capture errors
/// @return A handle to the loaded dynamic index
/// @remarks The operations table is copied, but @p stream->self is retained as-is. It only
///   needs to remain valid until this function returns, because index data is copied out of
///   the stream rather than referenced.
/// @remarks Accepts both the native stream encoding produced by @ref svs_index_save_stream
///   and a packed directory archive. The encoding is detected from the stream itself.
/// @remarks The native encoding carries no total length, so a load may read up to 64 KiB
///   past the end of the index. Callers embedding it in a larger stream must frame the
///   payload (e.g. with a length prefix) and bound reads to that frame.
SVS_API svs_index_h svs_index_load_stream_dynamic(
    svs_index_builder_h builder,
    svs_stream_i stream,
    size_t blocksize_bytes /*=0*/,
    svs_error_h out_err /*=NULL*/
);

/// @brief Load a dynamic index from a caller-supplied stream with explicit parameters
/// @param builder The index builder handle (used for configuration)
/// @param stream The stream interface to read the index from
/// @param params Pointer to the dynamic index parameters structure, or NULL for defaults
/// @param out_err An optional error handle to capture errors
/// @return A handle to the loaded dynamic index
/// @remarks The block parameters only affect the in-memory layout, not the on-disk
/// format. The sync kind is not persisted with the index and must be passed on every load.
/// @remarks The operations table is copied, but @p stream->self is retained as-is. It only
///   needs to remain valid until this function returns.
/// @remarks Accepts both the native stream encoding and a packed directory archive. The
///   native encoding carries no total length, so a load may read up to 64 KiB past the end
///   of the index; frame the payload if embedding it in a larger stream.
/// @error SVS_ERROR_INVALID_ARGUMENT if @p params is invalid (see svs_dynamic_index_params)
SVS_API svs_index_h svs_index_load_stream_dynamic_ex(
    svs_index_builder_h builder,
    svs_stream_i stream,
    const svs_dynamic_index_params_t* params /*=NULL*/,
    svs_error_h out_err /*=NULL*/
);

/// @brief Convert an index using new builder configuration
/// @param builder The index builder handle (used for configuration)
/// @param src_index The source index handle to convert from
/// @param out_err An optional error handle to capture errors
/// @return A handle to the newly converted index
SVS_API svs_index_h svs_index_convert(
    svs_index_builder_h builder, svs_index_h src_index, svs_error_h out_err /*=NULL*/
);

/// @brief Convert dynamic index using new builder configuration
/// @param builder The index builder handle (used for configuration)
/// @param src_index The source dynamic index handle to convert from
/// @param blocksize_bytes The block size in bytes for dynamic index conversion (0 for
/// default)
/// @param out_err An optional error handle to capture errors
/// @return A handle to the newly converted dynamic index
SVS_API svs_index_h svs_index_convert_dynamic(
    svs_index_builder_h builder,
    svs_index_h src_index,
    size_t blocksize_bytes /*=0*/,
    svs_error_h out_err /*=NULL*/
);

/// @brief Convert dynamic index using new builder configuration and explicit parameters
/// @param builder The index builder handle (used for configuration)
/// @param src_index The source dynamic index handle to convert from
/// @param params Pointer to the dynamic index parameters structure for the converted
/// index, or NULL for defaults
/// @param out_err An optional error handle to capture errors
/// @return A handle to the newly converted dynamic index
/// @remarks The sync kind of the converted index is taken from @p params, not from
/// @p src_index.
/// @error SVS_ERROR_INVALID_ARGUMENT if @p params is invalid (see svs_dynamic_index_params)
SVS_API svs_index_h svs_index_convert_dynamic_ex(
    svs_index_builder_h builder,
    svs_index_h src_index,
    const svs_dynamic_index_params_t* params /*=NULL*/,
    svs_error_h out_err /*=NULL*/
);

/// @brief Free the index handle
/// @param index The index handle to free
SVS_API void svs_index_free(svs_index_h index);

/// @brief Get index size
/// @param index The index handle
/// @param out_size Pointer to a size_t variable where the index size will be stored
/// @param out_err An optional error handle to capture errors
/// @return true on success, false on failure
/// @remarks For dynamic indices, returns the number of valid (non-deleted) vectors.
SVS_API bool svs_index_get_size(
    svs_index_h index, size_t* out_size, svs_error_h out_err /*=NULL*/
);

/// @brief Get every ID that a search of the index can return
/// @details A static index has the IDs 0 to size - 1; a dynamic index has the IDs of its
/// valid (non-deleted) vectors. The order is unspecified. The call takes O(index size)
/// time and 8 bytes of memory per vector (a FINE_GRAIN index walks its ID map under a
/// lock), so it is meant for occasional use, such as choosing IDs for
/// svs_id_filter_hit_rate_sufficient(), not for every search.
/// @param index The index handle
/// @param out_ids A caller-provided buffer of @p ids_capacity IDs, or NULL if
///   @p ids_capacity is 0
/// @param ids_capacity The number of IDs @p out_ids can hold
/// @param out_size Receives the number of IDs of the index: the number written on
///   success, the buffer size needed if @p ids_capacity is too small. A dynamic index
///   with SVS_SYNC_KIND_FINE_GRAIN can change between svs_index_get_size() and this call.
/// @param out_err An optional error handle to capture errors
/// @return true on success, false on failure
/// @error SVS_ERROR_INVALID_ARGUMENT if @p index or @p out_size is NULL, or @p out_ids
///   is NULL and @p ids_capacity is not 0
/// @error SVS_ERROR_INVALID_ARGUMENT if @p ids_capacity is less than the number of IDs;
///   nothing is written to @p out_ids
SVS_API bool svs_index_get_all_ids(
    svs_index_h index,
    size_t* out_ids,
    size_t ids_capacity,
    size_t* out_size,
    svs_error_h out_err /*=NULL*/
);

/// @brief TopK search the index with the provided queries and an optional ID filter
/// @details Performs a TopK search on the index with the provided queries and an optional
/// ID filter. The ID filter allows for filtering the search results based on specific IDs,
/// enabling more targeted searches. If the ID filter is NULL, the search will return the
/// top K results, except that SVS_SYNC_KIND_FINE_GRAIN may return fewer when concurrent
/// consolidation removes selected IDs. Use the CSR offsets to determine each query's
/// result count. If ID filter is provided, only the results that pass the filter will be
/// returned. Results are written into @p out_results in CSR layout (see
/// svs_search_results); library-owned buffers are reused across calls when their
/// capacity suffices. If ID filter is provided with `filter_rate > 0.0` then the
/// search stops early when the observed filter hit rate falls below `filter_rate`; it
/// returns the hits found so far (possibly fewer than @p k) in @p out_results and fails
/// with SVS_ERROR_FILTER_TOO_STRICT. The hit rate is judged as in
/// svs_index_search_range(), with @p k in place of `max_results`.
/// @note After use, release library-owned buffers with svs_search_results_free().
/// @param index The index handle
/// @param queries Pointer to the query data (float array)
/// @param num_queries The number of query vectors
/// @param k The number of nearest neighbors to retrieve per query
/// @param out_results Pointer to a caller-provided results structure (typically
///   initialized with SVS_INIT_SEARCH_RESULTS()). See svs_search_results for
///   ownership and buffer-reuse semantics.
/// @param search_params The search parameters handle (can be NULL for defaults)
/// @param id_filter The ID filter interface (can be NULL for no filtering)
/// @param out_err An optional error handle to capture errors
/// @return true on success, false on failure
/// @error SVS_ERROR_INVALID_ARGUMENT if caller-owned buffers in @p out_results hold
/// fewer than @p num_queries + 1 offsets or @p num_queries * @p k results
/// @error SVS_ERROR_INVALID_ARGUMENT if @p search_params were created for another
/// algorithm than the one of @p index
/// @error SVS_ERROR_NOT_IMPLEMENTED if @p index is a Flat index and @p id_filter is not
/// NULL
/// @error SVS_ERROR_NOT_IMPLEMENTED if @p index is a dynamic index with
/// SVS_SYNC_KIND_FINE_GRAIN and @p num_queries is greater than 1
/// @error SVS_ERROR_CANCELLED if the cancel interface of @p search_params returned true;
/// @p out_results then holds partial results (see svs_search_params_set_cancel())
/// @error SVS_ERROR_FILTER_TOO_STRICT if a filtered search with `filter_rate > 0.0`
/// stopped because the hit rate fell below `filter_rate`; @p out_results holds the hits
/// found so far. If both happen, SVS_ERROR_CANCELLED is reported.
SVS_API bool svs_index_search_topk(
    svs_index_h index,
    const float* queries,
    size_t num_queries,
    size_t k,
    svs_search_results_t* out_results,
    svs_search_params_h search_params /*=NULL*/,
    svs_id_filter_i id_filter /*=NULL*/,
    svs_error_h out_err /*=NULL*/
);

/// @brief Range search the index with the provided queries and an optional ID filter
/// @details Returns, for each query, the neighbors strictly within @p radius: distance <
/// @p radius for SVS_DISTANCE_METRIC_EUCLIDEAN (squared L2), and similarity > @p radius
/// for SVS_DISTANCE_METRIC_DOT_PRODUCT and SVS_DISTANCE_METRIC_COSINE. A neighbor at
/// exactly @p radius is not returned. Results are approximate, like TopK search. Rows are
/// sorted from the closest neighbor to the farthest and have a variable number of
/// results, possibly zero, capped by @p max_results; results are written into
/// @p out_results in CSR layout (see svs_search_results). If ID filter is provided, only
/// the results that pass the filter are returned.
///
/// If ID filter is provided with `filter_rate > 0.0`, the function accounts for the
/// actual filter hit rate, as TopK search does. The hit rate is observed on the IDs the
/// search asks the filter about, counted over all queries of the call, and judged once
/// the filter was asked max(@p max_results, 200, 1 / `filter_rate`) times for each query
/// searched at a time: enough to fill a row and to tell the hit rate from chance. If it is
/// less than `filter_rate`, the search stops, the function fails with
/// SVS_ERROR_FILTER_TOO_STRICT and @p out_results holds valid rows with the neighbors
/// found so far. `filter_rate` is the lowest hit rate at which the caller wants a graph
/// search, so it should be a lower bound of the hit rate expected, not its exact value:
/// the observed rate is compared with it as it is. A search that ends before the hit rate
/// is judged did not run long, and succeeds. svs_id_filter_hit_rate_sufficient() checks
/// the estimate before a search, to skip one that would fail.
/// @note After use, release library-owned buffers with svs_search_results_free().
/// @param index The index handle
/// @param queries Pointer to the query data (float array)
/// @param num_queries The number of query vectors
/// @param radius The distance (or similarity) threshold, in the units of the index
///   metric. Must be greater than 0 for every metric, so similarity thresholds of zero
///   and below are not available.
/// @param max_results The maximum number of results per query, or 0 for no limit. A
///   limited row holds the closest in-range neighbors found; reaching the limit is a
///   successful search.
/// @param out_results Pointer to a caller-provided results structure (typically
///   initialized with SVS_INIT_SEARCH_RESULTS()). See svs_search_results for
///   ownership and buffer-reuse semantics. The number of results is not known in
///   advance, so caller-owned buffers must be large enough for the actual result count;
///   @p num_queries * @p max_results results always suffice when @p max_results is set.
/// @param search_params The search parameters handle (can be NULL for defaults). The
///   search window size sets the search effort, as in TopK search: the search goes on
///   past it for as long as it finds neighbors within @p radius. The search buffer
///   capacity is not used: @p max_results limits the rows.
/// @param id_filter The ID filter interface (can be NULL for no filtering)
/// @param out_err An optional error handle to capture errors
/// @return true on success, false on failure
/// @error SVS_ERROR_INVALID_ARGUMENT if @p radius is not greater than 0
/// @error SVS_ERROR_INVALID_ARGUMENT if caller-owned buffers in @p out_results are too
/// small for the results; @p out_results is left unchanged
/// @error SVS_ERROR_INVALID_ARGUMENT if @p search_params were created for another
/// algorithm than the one of @p index
/// @error SVS_ERROR_NOT_IMPLEMENTED if @p index is a Flat index
/// @error SVS_ERROR_NOT_IMPLEMENTED if @p index is a dynamic index with
/// SVS_SYNC_KIND_FINE_GRAIN and @p num_queries is greater than 1
/// @error SVS_ERROR_CANCELLED if the cancel interface of @p search_params returned true;
/// @p out_results then holds partial results (see svs_search_params_set_cancel())
/// @error SVS_ERROR_FILTER_TOO_STRICT if the observed hit rate of @p id_filter is less
/// than its `filter_rate`; @p out_results holds the neighbors found so far. If both
/// happen, SVS_ERROR_CANCELLED is reported.
SVS_API bool svs_index_search_range(
    svs_index_h index,
    const float* queries,
    size_t num_queries,
    float radius,
    size_t max_results /*=0*/,
    svs_search_results_t* out_results,
    svs_search_params_h search_params /*=NULL*/,
    svs_id_filter_i id_filter /*=NULL*/,
    svs_error_h out_err /*=NULL*/
);

/// @brief Release library-owned buffers held by a search results structure and
/// reset it to the SVS_INIT_SEARCH_RESULTS() state.
/// @param results Pointer to the results structure. Safe on NULL, on
/// zero-initialized objects, and on caller-owned buffers (in which case only the
/// descriptor is reset). Safe to call multiple times.
SVS_API void svs_search_results_free(svs_search_results_t* results);

/// @brief Search the index with the provided queries
/// @param index The index handle
/// @param queries Pointer to the query data (float array)
/// @param num_queries The number of query vectors
/// @param k The number of nearest neighbors to retrieve per query
/// @param out_results Pointer to a caller-provided results structure (typically
///   initialized with SVS_INIT_SEARCH_RESULTS()). See svs_search_results for
///   ownership and buffer-reuse semantics.
/// @param search_params The search parameters handle (can be NULL for defaults)
/// @param out_err An optional error handle to capture errors
/// @return true on success, false on failure
/// @deprecated Use svs_index_search_topk() instead, which additionally supports an
/// optional ID filter. This function is equivalent to calling svs_index_search_topk()
/// with a NULL id_filter.
SVS_DEPRECATED("Use svs_index_search_topk() instead")
static inline bool svs_index_search(
    svs_index_h index,
    const float* queries,
    size_t num_queries,
    size_t k,
    svs_search_results_t* out_results,
    svs_search_params_h search_params /*=NULL*/,
    svs_error_h out_err /*=NULL*/
) {
    return svs_index_search_topk(
        index, queries, num_queries, k, out_results, search_params, NULL, out_err
    );
}

/// @brief Save the index to disk
/// @param index The index handle
/// @param directory The directory path to save the index to
/// @param out_err An optional error handle to capture errors
/// @return true on success, false on failure
SVS_API bool
svs_index_save(svs_index_h index, const char* directory, svs_error_h out_err /*=NULL*/);

/// @brief Save the index to a caller-supplied stream
/// @param index The index handle
/// @param stream The stream interface to write the index to
/// @param out_err An optional error handle to capture errors
/// @return true on success, false on failure
/// @remarks The operations table is copied, but @p stream->self is retained as-is. It only
///   needs to remain valid until this function returns.
/// @remarks Produces the native stream encoding only. An index previously written with
///   @ref svs_index_save cannot be converted to a stream through this API.
SVS_API bool svs_index_save_stream(
    svs_index_h index, svs_stream_i stream, svs_error_h out_err /*=NULL*/
);

/// @brief Add points to a dynamic index
/// @param index The dynamic index handle
/// @param new_points Pointer to the new vector data (float array)
/// @param ids Pointer to the new vector IDs (size_t array)
/// @param num_vectors The number of new vectors to add
/// @param out_added_count Optional pointer to store the number of successfully added
/// vectors
/// @param out_err An optional error handle to capture errors
/// @return true on success, false on failure
/// @error SVS_ERROR_NOT_IMPLEMENTED if @p index uses SVS_SYNC_KIND_FINE_GRAIN and
/// @p num_vectors is greater than 1
SVS_API bool svs_index_dynamic_add_points(
    svs_index_h index,
    const float* new_points,
    const size_t* ids,
    size_t num_vectors,
    size_t* out_added_count /*=NULL*/,
    svs_error_h out_err /*=NULL*/
);

/// @brief Delete points from a dynamic index
/// @param index The dynamic index handle
/// @param ids Pointer to the vector IDs to delete (size_t array)
/// @param num_ids The number of vector IDs to delete
/// @param out_deleted_count Optional pointer to store the number of successfully deleted
/// vectors
/// @param out_err An optional error handle to capture errors
/// @return true on success, false on failure
/// @error SVS_ERROR_NOT_IMPLEMENTED if @p index uses SVS_SYNC_KIND_FINE_GRAIN and
/// @p num_ids is greater than 1
SVS_API bool svs_index_dynamic_delete_points(
    svs_index_h index,
    const size_t* ids,
    size_t num_ids,
    size_t* out_deleted_count /*=NULL*/,
    svs_error_h out_err /*=NULL*/
);

/// @brief Start deletion of points from a dynamic index,
/// returns a task that finalizes the deletion.
/// Points aren't returnable by search after this operation.
/// @param index The dynamic index handle
/// @param ids Pointer to the vector IDs to delete (size_t array)
/// @param num_ids The number of vector IDs to delete
/// @param out_deleted_count Optional pointer to store the number of successfully deleted
/// vectors
/// @param out_err An optional error handle to capture errors
/// @return A handle to the follow-up deletion task or NULL if creation failed. Pass it to
/// svs_task_complete() or svs_task_drop()
/// @error SVS_ERROR_NOT_IMPLEMENTED if @p index doesn't use SVS_SYNC_KIND_FINE_GRAIN or
/// @p num_ids is greater than 1
SVS_API svs_task_h svs_task_create_points_deletion(
    svs_index_h index,
    const size_t* ids,
    size_t num_ids,
    size_t* out_deleted_count /*=NULL*/,
    svs_error_h out_err /*=NULL*/
);

/// @brief Complete a multi-stage task being started by one of the following calls:
/// svs_task_create_points_deletion()
/// @param task The task handle
/// @param out_err An optional error handle to capture errors
/// @return true on success, false on failure
/// @remarks Stages run in order. On success the task handle is freed. If a stage fails,
/// the earlier stages stay done and the handle stays valid at the failed stage: complete
/// it again to resume from there, or free it with svs_task_drop().
SVS_API bool svs_task_complete(
    svs_task_h task, svs_error_h out_err /*=NULL*/
);

/// @brief Free a task handle
/// @param task The task handle to free
/// @remarks Dropping a task that was not completed does not roll back its finished
/// stages: for svs_task_create_points_deletion(), the points stay deleted.
SVS_API void svs_task_drop(svs_task_h task);

/// @brief Check if a dynamic index has a specific ID
/// @param index The dynamic index handle
/// @param id The vector ID to check for
/// @param out_has_id Pointer to store whether the ID exists in the index
/// @param out_err An optional error handle to capture errors
/// @return true on success, false on failure
SVS_API bool svs_index_dynamic_has_id(
    svs_index_h index, size_t id, bool* out_has_id, svs_error_h out_err /*=NULL*/
);

/// @brief Get the synchronization kind of a dynamic index
/// @param index The dynamic index handle
/// @param out_sync_kind Pointer to store the synchronization kind
/// @param out_err An optional error handle to capture errors
/// @return true on success, false on failure
SVS_API bool svs_index_dynamic_get_sync_kind(
    svs_index_h index, svs_sync_kind_t* out_sync_kind, svs_error_h out_err /*=NULL*/
);

/// @brief Get the distance from a specific ID to a query vector in an index
/// @param index The index handle
/// @param id The vector ID to get the distance for
/// @param query Pointer to the query vector data (float array)
/// @param out_distance Pointer to store the retrieved distance
/// @param out_err An optional error handle to capture errors
/// @return true on success, false on failure
SVS_API bool svs_index_get_distance(
    svs_index_h index,
    size_t id,
    const float* query,
    float* out_distance,
    svs_error_h out_err /*=NULL*/
);

/// @brief Reconstruct the vectors for specific IDs in an index
/// @param index The index handle
/// @param ids Pointer to the vector IDs to reconstruct (size_t array)
/// @param num_ids The number of vector IDs to reconstruct
/// @param out_data Pointer to store the reconstructed vector data (float array with size
/// num_ids * data_dim)
/// @param data_dim The dimensionality of the vectors
/// @param out_err An optional error handle to capture errors
/// @return true on success, false on failure
SVS_API bool svs_index_reconstruct(
    svs_index_h index,
    const size_t* ids,
    size_t num_ids,
    float* out_data,
    size_t data_dim,
    svs_error_h out_err /*=NULL*/
);

/// @brief Consolidate a dynamic index to optimize storage and search performance
/// @param index The dynamic index handle
/// @param out_err An optional error handle to capture errors
/// @return true on success, false on failure
SVS_API bool
svs_index_dynamic_consolidate(svs_index_h index, svs_error_h out_err /*=NULL*/);

/// @brief Compact a dynamic index to remove deleted entries and optimize storage
/// @param index The dynamic index handle
/// @param batchsize The batch size for compaction (0 for default)
/// @param out_err An optional error handle to capture errors
/// @return true on success, false on failure
SVS_API bool svs_index_dynamic_compact(
    svs_index_h index, size_t batchsize /*=0*/, svs_error_h out_err /*=NULL*/
);

/// @brief Get number of threads used for search in the index's thread pool
/// @param index The index handle
/// @param out_num_threads Pointer to store the retrieved number of threads
/// @param out_err An optional error handle to capture errors
/// @return true on success, false on failure
/// @error On failure, if out_err is provided, it will contain:
/// - SVS_ERROR_INVALID_ARGUMENT if index or out_num_threads is NULL
/// - SVS_ERROR_RUNTIME for other runtime failures
SVS_API bool svs_index_get_num_threads(
    svs_index_h index, size_t* out_num_threads, svs_error_h out_err /*=NULL*/
);

/// @brief Set number of threads for search in the index's thread pool
/// @param index The index handle
/// @param num_threads The number of threads to set
/// @param out_err An optional error handle to capture errors
/// @return true on success, false on failure
/// @remarks This function is only supported for indices built with threadpool kinds
/// SVS_THREADPOOL_KIND_NATIVE or SVS_THREADPOOL_KIND_OMP (when built with OpenMP
/// support). Attempting to call this function on indices built with
/// SVS_THREADPOOL_KIND_CUSTOM or SVS_THREADPOOL_KIND_SINGLE_THREAD will fail and return
/// false.
/// @error On failure, if out_err is provided, it will contain:
/// - SVS_ERROR_INVALID_OPERATION if the index's threadpool kind is unresizable
/// - SVS_ERROR_INVALID_ARGUMENT if num_threads is invalid or zero
/// - SVS_ERROR_RUNTIME for other runtime failures
SVS_API bool svs_index_set_num_threads(
    svs_index_h index, size_t num_threads, svs_error_h out_err /*=NULL*/
);

/// @brief Get the search parameters the index currently uses by default: the search
/// window size, search buffer capacity and prefetch settings of a Vamana index, or the
/// batch sizes of a Flat index
/// @param index The index handle
/// @param out_err An optional error handle to capture errors
/// @return A new search parameters handle, to be freed with svs_search_params_free, or
/// NULL on failure
/// @remarks Unlike parameters from svs_search_params_create_vamana, the handle returned
/// for a Vamana index carries the index's prefetch settings; see
/// svs_search_params_get_prefetch_lookahead. Other search settings of the index are not
/// carried, so a search with the handle uses the searched index's own.
/// @error On failure, if out_err is provided, it will contain:
/// - SVS_ERROR_INVALID_ARGUMENT if index is NULL
/// - SVS_ERROR_RUNTIME for other runtime failures
SVS_API svs_search_params_h
svs_index_get_search_params(svs_index_h index, svs_error_h out_err /*=NULL*/);

/// @brief Get the total memory usage of the index in bytes
/// @param index The index handle
/// @param out_bytes Pointer to store the total memory usage in bytes
/// @param out_err An optional error handle to capture errors
/// @return true on success, false on failure
/// @remarks This returns the sum of graph_bytes + data_bytes + metadata_bytes
SVS_API bool svs_index_get_memory_usage(
    svs_index_h index, size_t* out_bytes, svs_error_h out_err /*=NULL*/
);

/// @brief Get the memory breakdown for the index
/// @param index The index handle
/// @param out_breakdown Pointer to store the memory breakdown structure
/// @param out_err An optional error handle to capture errors
/// @return true on success, false on failure
/// @remarks The breakdown reports allocated memory for graph, data, and metadata
/// components. Uses capacity-based accounting for datasets that support it, reflecting
/// the true memory footprint including over-allocation.
SVS_API bool svs_index_get_memory_breakdown(
    svs_index_h index, svs_memory_breakdown_t* out_breakdown, svs_error_h out_err /*=NULL*/
);

#ifdef __cplusplus
}
#endif
