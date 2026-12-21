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

/// @file
/// @brief Header-only C++ wrappers for the SVS C API.
///
/// Including this header is enough: it includes svs/c/svs_c.h, whose functions may be
/// mixed freely with the wrappers. Each wrapper names the C function it calls; that
/// function's documentation in svs_c.h is the contract, and only what the wrapper adds
/// is documented here.
///
/// Conventions:
/// - **Handles** (svs::c::index, svs::c::index_builder, ...) are cheap to copy and share
///   the underlying C handle, which is freed when the last copy goes away. A
///   default-constructed handle is empty; an empty handle passed for an optional argument
///   means NULL, and any other use of it throws.
/// - **Errors** are thrown as svs::c::error, which carries the C error code and message.
///   The two stops that leave valid partial results are not thrown by the searches that
///   write into a caller's svs::c::search_results: they are returned as
///   svs::c::search_status.
/// - **Vectors** are passed as a flat row-major `std::span<const float>`; the number of
///   vectors is the span size divided by the dimension of the builder or index.
/// - **Callbacks** (ID filter, cancel predicate, thread pool, allocator, log sink,
///   stream) are ordinary C++ objects bound by reference, never copied. A function that
///   only uses the object during the call also accepts a temporary; a function that
///   stores it takes an lvalue, which must outlive what it was given to.
/// - Thread-safety is that of the C API (see the handle typedefs in svs_c.h): copies of a
///   handle refer to one object and are not synchronized with each other.
///
/// The wrappers require exceptions to be enabled.

#include "svs/c/svs_c.h"

#include <concepts>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <istream>
#include <iterator>
#include <memory>
#include <new>
#include <ostream>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace svs::c {

/// @brief See svs_error_code.
enum class error_code : int {
    ok = SVS_OK,
    generic = SVS_ERROR_GENERIC,
    invalid_argument = SVS_ERROR_INVALID_ARGUMENT,
    out_of_memory = SVS_ERROR_OUT_OF_MEMORY,
    not_implemented = SVS_ERROR_NOT_IMPLEMENTED,
    unsupported_hw = SVS_ERROR_UNSUPPORTED_HW,
    runtime = SVS_ERROR_RUNTIME,
    invalid_operation = SVS_ERROR_INVALID_OPERATION,
    cancelled = SVS_ERROR_CANCELLED,
    filter_too_strict = SVS_ERROR_FILTER_TOO_STRICT,
    unknown = SVS_ERROR_UNKNOWN
};

/// @brief See svs_log_level.
enum class log_level : int {
    trace = SVS_LOG_LEVEL_TRACE,
    debug = SVS_LOG_LEVEL_DEBUG,
    info = SVS_LOG_LEVEL_INFO,
    warn = SVS_LOG_LEVEL_WARN,
    error = SVS_LOG_LEVEL_ERROR,
    critical = SVS_LOG_LEVEL_CRITICAL,
    off = SVS_LOG_LEVEL_OFF
};

/// @brief See svs_distance_metric.
enum class distance_metric : int {
    euclidean = SVS_DISTANCE_METRIC_EUCLIDEAN,
    cosine = SVS_DISTANCE_METRIC_COSINE,
    dot_product = SVS_DISTANCE_METRIC_DOT_PRODUCT
};

/// @brief See svs_algorithm_type.
enum class algorithm_type : int {
    vamana = SVS_ALGORITHM_TYPE_VAMANA,
    flat = SVS_ALGORITHM_TYPE_FLAT,
    ivf = SVS_ALGORITHM_TYPE_IVF
};

/// @brief See svs_data_type.
enum class data_type : int {
    none = SVS_DATA_TYPE_NONE,
    uint4 = SVS_DATA_TYPE_UINT4,
    uint8 = SVS_DATA_TYPE_UINT8,
    uint16 = SVS_DATA_TYPE_UINT16,
    uint32 = SVS_DATA_TYPE_UINT32,
    uint64 = SVS_DATA_TYPE_UINT64,
    int4 = SVS_DATA_TYPE_INT4,
    int8 = SVS_DATA_TYPE_INT8,
    int16 = SVS_DATA_TYPE_INT16,
    int32 = SVS_DATA_TYPE_INT32,
    int64 = SVS_DATA_TYPE_INT64,
    float16 = SVS_DATA_TYPE_FLOAT16,
    bfloat16 = SVS_DATA_TYPE_BFLOAT16,
    float32 = SVS_DATA_TYPE_FLOAT32,
    float64 = SVS_DATA_TYPE_FLOAT64
};

/// @brief See svs_storage_kind.
enum class storage_kind : int {
    simple = SVS_STORAGE_KIND_SIMPLE,
    leanvec = SVS_STORAGE_KIND_LEANVEC,
    lvq = SVS_STORAGE_KIND_LVQ,
    sq = SVS_STORAGE_KIND_SQ
};

/// @brief See svs_threadpool_kind. A custom pool is set with
/// index_builder::set_threadpool_custom(), so the custom kind has no enumerator.
enum class threadpool_kind : int {
    native = SVS_THREADPOOL_KIND_NATIVE,
    omp = SVS_THREADPOOL_KIND_OMP,
    single_thread = SVS_THREADPOOL_KIND_SINGLE_THREAD
};

/// @brief See svs_allocator_kind. A custom allocator is set with
/// index_builder::set_allocator_custom(), so the custom kind has no enumerator.
enum class allocator_kind : int {
    default_allocator = SVS_ALLOCATOR_KIND_DEFAULT,
    simple = SVS_ALLOCATOR_KIND_SIMPLE,
    huge_page = SVS_ALLOCATOR_KIND_HUGE_PAGE
};

/// @brief See svs_sync_kind.
enum class sync_kind : int {
    none = SVS_SYNC_KIND_NONE,
    global = SVS_SYNC_KIND_GLOBAL,
    fine_grain = SVS_SYNC_KIND_FINE_GRAIN
};

/// @brief How a search that writes into a caller's search_results ended.
enum class search_status {
    /// The search ran to the end.
    complete,
    /// Stopped by the cancel predicate (SVS_ERROR_CANCELLED); the results hold the
    /// neighbors found so far.
    cancelled,
    /// Stopped because the ID filter passed fewer IDs than its `filter_rate`
    /// (SVS_ERROR_FILTER_TOO_STRICT); the results hold the neighbors found so far.
    filter_too_strict
};

/// @name Conversions of the C++ enumerations to their C API counterparts.
/// @{
constexpr svs_error_code_t convert_to_c(error_code value) noexcept {
    return static_cast<svs_error_code_t>(value);
}
constexpr svs_log_level_t convert_to_c(log_level value) noexcept {
    return static_cast<svs_log_level_t>(value);
}
constexpr svs_distance_metric_t convert_to_c(distance_metric value) noexcept {
    return static_cast<svs_distance_metric_t>(value);
}
constexpr svs_algorithm_type_t convert_to_c(algorithm_type value) noexcept {
    return static_cast<svs_algorithm_type_t>(value);
}
constexpr svs_data_type_t convert_to_c(data_type value) noexcept {
    return static_cast<svs_data_type_t>(value);
}
constexpr svs_storage_kind_t convert_to_c(storage_kind value) noexcept {
    return static_cast<svs_storage_kind_t>(value);
}
constexpr svs_threadpool_kind_t convert_to_c(threadpool_kind value) noexcept {
    return static_cast<svs_threadpool_kind_t>(value);
}
constexpr svs_allocator_kind_t convert_to_c(allocator_kind value) noexcept {
    return static_cast<svs_allocator_kind_t>(value);
}
constexpr svs_sync_kind_t convert_to_c(sync_kind value) noexcept {
    return static_cast<svs_sync_kind_t>(value);
}
/// @}

/// @brief Version of the loaded library; see svs_get_version().
/// @remarks Compare with SVS_C_API_VERSION, the version of the headers compiled against.
inline std::uint32_t get_version() noexcept { return svs_get_version(); }

/// @brief See svs_get_version_string().
inline const char* get_version_string() noexcept { return svs_get_version_string(); }

/// @brief The exception thrown when a C API call fails.
class error : public std::runtime_error {
  public:
    error(error_code code, const std::string& message)
        : std::runtime_error{message}
        , code_{code} {}

    /// @brief The code the C API reported. Codes added by a newer library than these
    /// headers have no enumerator but keep their value.
    error_code code() const noexcept { return code_; }

  private:
    error_code code_;
};

/// @cond DETAIL
namespace detail {

class error_handle {
  public:
    error_handle() noexcept
        : handle_{svs_error_create()} {}
    ~error_handle() { svs_error_free(handle_); }
    error_handle(const error_handle&) = delete;
    error_handle& operator=(const error_handle&) = delete;

    svs_error_h get() const noexcept { return handle_; }

  private:
    svs_error_h handle_;
};

// One error handle per thread, so that a wrapped call does not allocate one each time.
// It is only read right after the call that failed, on the thread that made it.
inline svs_error_h thread_error() noexcept {
    thread_local const error_handle instance;
    return instance.get();
}

[[noreturn]] inline void throw_error(svs_error_h err) {
    // svs_error_create() returns NULL when out of memory; the call then reports nothing.
    if (err == nullptr) {
        throw error{error_code::unknown, "SVS C API call failed"};
    }
    throw error{
        static_cast<error_code>(svs_error_get_code(err)), svs_error_get_message(err)};
}

[[noreturn]] inline void throw_invalid_argument(const char* message) {
    throw error{error_code::invalid_argument, message};
}

// fn(args..., out_err) -> bool
template <typename Fn, typename... Args> void call(Fn fn, Args... args) {
    const svs_error_h err = thread_error();
    if (!fn(args..., err)) {
        throw_error(err);
    }
}

// fn(args..., &out, out_err) -> bool
template <typename Out, typename Fn, typename... Args> Out query(Fn fn, Args... args) {
    Out out{};
    const svs_error_h err = thread_error();
    if (!fn(args..., &out, err)) {
        throw_error(err);
    }
    return out;
}

// fn(args..., out_err) -> handle, NULL on failure
template <typename Fn, typename... Args> auto create(Fn fn, Args... args) {
    const svs_error_h err = thread_error();
    const auto handle = fn(args..., err);
    if (handle == nullptr) {
        throw_error(err);
    }
    return handle;
}

inline search_status search_outcome(bool ok, svs_error_h err) {
    if (ok) {
        return search_status::complete;
    }
    // Without an error handle a stop cannot be told from a failure: report a failure.
    switch (err == nullptr ? SVS_ERROR_UNKNOWN : svs_error_get_code(err)) {
        case SVS_ERROR_CANCELLED:
            return search_status::cancelled;
        case SVS_ERROR_FILTER_TOO_STRICT:
            return search_status::filter_too_strict;
        default:
            throw_error(err);
    }
}

inline size_t count_vectors(std::span<const float> data, size_t dimension) {
    if (dimension == 0 || data.size() % dimension != 0) {
        throw_invalid_argument("the number of values is not a multiple of the dimension");
    }
    return data.size() / dimension;
}

// A callback runs inside the C library, which no exception may cross. Where the
// callback has an `out_err`, its exception is reported there; where it has none, the
// trampoline is noexcept and the exception terminates the program.
inline void report_exception(svs_error_h out_err) noexcept {
    try {
        throw;
    } catch (const error& e) {
        svs_error_set(out_err, convert_to_c(e.code()), e.what());
    } catch (const std::bad_alloc& e) {
        svs_error_set(out_err, SVS_ERROR_OUT_OF_MEMORY, e.what());
    } catch (const std::exception& e) {
        svs_error_set(out_err, SVS_ERROR_RUNTIME, e.what());
    } catch (...) { svs_error_set(out_err, SVS_ERROR_UNKNOWN, "unknown exception"); }
}

template <typename T> void* erase(T& object) noexcept {
    return const_cast<void*>(static_cast<const void*>(std::addressof(object)));
}

} // namespace detail
/// @endcond

/// @brief The job a custom thread pool runs: call it once for every index in [0, n).
/// @see svs_threadpool_interface_ops::parallel_for
class parallel_task {
  public:
    parallel_task(void (*func)(void*, size_t), void* svs_param) noexcept
        : func_{func}
        , svs_param_{svs_param} {}

    void operator()(size_t i) const { func_(svs_param_, i); }

  private:
    void (*func_)(void*, size_t);
    void* svs_param_;
};

/// @name Requirements on the C++ objects that implement the C API interfaces.
/// @{

/// @brief An ID filter: `filter(id) -> bool`. See svs_id_filter_interface_ops.
/// @remarks May throw nothing: the C interface has no error channel for it.
template <typename F>
concept id_filter = std::is_object_v<F> && std::is_invocable_r_v<bool, F&, size_t>;

/// @brief An ID filter that also has `filter.filter_rate() -> float`, the lowest hit rate
/// at which a graph search is wanted.
template <typename F>
concept rated_id_filter = id_filter<F> && requires(F& filter) {
                                              {
                                                  filter.filter_rate()
                                                  } -> std::convertible_to<float>;
                                          };

/// @brief A search cancel predicate: `cancel() -> bool`. See svs_cancel_interface_ops.
/// @remarks May throw nothing: the C interface has no error channel for it.
template <typename F>
concept cancel_predicate = std::is_object_v<F> && std::is_invocable_r_v<bool, F&>;

/// @brief A log sink: `sink(log_level, const char* message)`. A sink taking
/// `std::string_view` qualifies. See svs_logging_interface_ops.
/// @remarks May throw nothing: the C interface has no error channel for it.
template <typename S>
concept log_sink = std::is_object_v<S> && std::invocable<S&, log_level, const char*>;

/// @brief A thread pool: `pool.size()` and `pool.parallel_for(task, n)`, which must call
/// `task(i)` once for every `i` in [0, n) and return when all calls are done. A pool
/// taking `std::function<void(size_t)>` qualifies. See svs_threadpool_interface_ops.
/// @remarks An exception thrown by `parallel_for` fails the SVS operation; `size` may
/// throw nothing.
template <typename P>
concept thread_pool =
    std::is_object_v<P> && requires(P& pool, const parallel_task& task, size_t n) {
                               { pool.size() } -> std::convertible_to<size_t>;
                               pool.parallel_for(task, n);
                           };

/// @brief An allocator: `alloc.allocate(size, alignment) -> void*` and
/// `alloc.deallocate(ptr, size, alignment)`. `std::pmr::memory_resource` qualifies.
/// See svs_allocator_interface_ops.
/// @remarks `allocate` reports failure by throwing or returning nullptr; `deallocate` may
/// throw nothing.
template <typename A>
concept allocator =
    std::is_object_v<A> && requires(A& alloc, void* ptr, size_t size, size_t alignment) {
                               {
                                   alloc.allocate(size, alignment)
                                   } -> std::convertible_to<void*>;
                               alloc.deallocate(ptr, size, alignment);
                           };

/// @brief A source of bytes: `reader.read(void* buf, size_t n) -> size_t` reads at most
/// @p n bytes and returns how many, 0 at the end. See svs_stream_interface_ops::read.
/// @remarks Reports failure by throwing.
template <typename R>
concept byte_reader = std::is_object_v<R> && requires(R& reader, void* buf, size_t n) {
                                                 {
                                                     reader.read(buf, n)
                                                     } -> std::convertible_to<size_t>;
                                             };

/// @brief A sink of bytes: `writer.write(const void* buf, size_t n)` writes exactly @p n
/// bytes. See svs_stream_interface_ops::write.
/// @remarks Reports failure, a partial write included, by throwing.
template <typename W>
concept byte_writer =
    std::is_object_v<W> && requires(W& writer, const void* buf, size_t n) {
                               { writer.write(buf, n) } -> std::same_as<void>;
                           };
/// @}

/// @cond DETAIL
namespace detail {

// The C callbacks of an object of type T. Only the members used are instantiated.
template <typename T> struct thunk {
    static T& object(void* self) noexcept { return *static_cast<T*>(self); }

    static void log(void* self, svs_log_level level, const char* message) noexcept {
        object(self)(static_cast<log_level>(level), message);
    }

    static bool is_member(void* self, size_t id) noexcept {
        return static_cast<bool>(object(self)(id));
    }

    static float filter_rate(void* self) noexcept { return object(self).filter_rate(); }

    static bool is_cancelled(void* self) noexcept {
        return static_cast<bool>(object(self)());
    }

    static size_t size(void* self) noexcept { return object(self).size(); }

    static bool parallel_for(
        void* self,
        void (*func)(void*, size_t),
        void* svs_param,
        size_t n,
        svs_error_h out_err
    ) noexcept {
        try {
            object(self).parallel_for(parallel_task{func, svs_param}, n);
            return true;
        } catch (...) {
            report_exception(out_err);
            return false;
        }
    }

    static void*
    allocate(void* self, size_t size, size_t alignment, svs_error_h out_err) noexcept {
        try {
            return object(self).allocate(size, alignment);
        } catch (...) {
            report_exception(out_err);
            return nullptr;
        }
    }

    static void deallocate(void* self, void* ptr, size_t size, size_t alignment) noexcept {
        object(self).deallocate(ptr, size, alignment);
    }

    static size_t read(void* self, void* buf, size_t n, svs_error_h out_err) noexcept {
        try {
            return object(self).read(buf, n);
        } catch (...) {
            report_exception(out_err);
            return 0;
        }
    }

    static bool write(void* self, const void* buf, size_t n, svs_error_h out_err) noexcept {
        try {
            object(self).write(buf, n);
            return true;
        } catch (...) {
            report_exception(out_err);
            return false;
        }
    }
};

// svs_c.h asks for the logging operations table, unlike the others, to stay valid for as
// long as the logger is in use, so it has static storage.
template <typename S>
inline const svs_logging_ops_t logging_ops = SVS_INIT_LOGGING_OPS(thunk<S>::log);

inline size_t istream_read(void* self, void* buf, size_t n, svs_error_h out_err) noexcept {
    try {
        auto& stream = *static_cast<std::istream*>(self);
        stream.read(static_cast<char*>(buf), static_cast<std::streamsize>(n));
        if (stream.bad()) {
            svs_error_set(out_err, SVS_ERROR_RUNTIME, "std::istream read failed");
            return 0;
        }
        return static_cast<size_t>(stream.gcount());
    } catch (...) {
        report_exception(out_err);
        return 0;
    }
}

inline bool
ostream_write(void* self, const void* buf, size_t n, svs_error_h out_err) noexcept {
    try {
        auto& stream = *static_cast<std::ostream*>(self);
        stream.write(static_cast<const char*>(buf), static_cast<std::streamsize>(n));
        if (!stream) {
            svs_error_set(out_err, SVS_ERROR_RUNTIME, "std::ostream write failed");
            return false;
        }
        return true;
    } catch (...) {
        report_exception(out_err);
        return false;
    }
}

// An operations table and the object it acts on. The table is held by value because the
// C interfaces point to a mutable one.
template <typename Ops, typename Interface> class interface_ref {
  public:
    interface_ref() = default;

    /// @brief Whether an object is bound; an unbound reference stands for NULL.
    explicit operator bool() const noexcept { return self_ != nullptr; }

    /// @brief The C interface, valid while this reference and the bound object live.
    Interface c_interface() noexcept { return SVS_MAKE_INTERFACE(self_, ops_); }

  protected:
    interface_ref(const Ops& ops, void* self) noexcept
        : ops_{ops}
        , self_{self} {}

  private:
    Ops ops_{};
    void* self_ = nullptr;
};

} // namespace detail
/// @endcond

/// @brief A non-owning reference to an ID filter, passed where the C API takes an
/// svs_id_filter_i. Converts from any id_filter object, a lambda included; `filter_rate`
/// is forwarded if the object is a rated_id_filter.
/// @remarks For an argument only: the bound object must live until the call returns.
class id_filter_ref : public detail::interface_ref<svs_id_filter_ops_t, svs_id_filter_t> {
  public:
    /// @brief No filter (NULL).
    id_filter_ref() = default;

    template <typename F>
        requires id_filter<std::remove_reference_t<F>>
    id_filter_ref(F&& filter) noexcept
        : interface_ref{make_ops<std::remove_reference_t<F>>(), detail::erase(filter)} {}

  private:
    template <typename F> static svs_id_filter_ops_t make_ops() noexcept {
        // Not SVS_INIT_ID_FILTER_OPS: its form without `filter_rate` omits the member,
        // which -Wextra reports as a missing initializer in C++.
        svs_id_filter_ops_t ops{};
        ops.version = SVS_C_API_VERSION;
        ops.struct_size = sizeof(ops);
        ops.is_member = &detail::thunk<F>::is_member;
        if constexpr (rated_id_filter<F>) {
            ops.filter_rate = &detail::thunk<F>::filter_rate;
        }
        return ops;
    }
};

/// @brief Adds a `filter_rate` to an ID predicate, making it a rated_id_filter:
/// `id_filter_with_rate{[&](size_t id) { return ...; }, 0.01f}`.
template <typename Predicate> struct id_filter_with_rate {
    Predicate is_member;
    float rate;

    bool operator()(size_t id) { return static_cast<bool>(is_member(id)); }
    bool operator()(size_t id) const
        requires std::invocable<const Predicate&, size_t>
    {
        return static_cast<bool>(is_member(id));
    }
    float filter_rate() const noexcept { return rate; }
};

template <typename Predicate>
id_filter_with_rate(Predicate, float) -> id_filter_with_rate<Predicate>;

/// @brief See svs_id_filter_hit_rate_sufficient().
inline bool
id_filter_hit_rate_sufficient(id_filter_ref filter, std::span<const size_t> ids) {
    if (!filter) {
        return true;
    }
    const svs_id_filter_t c_filter = filter.c_interface();
    return svs_id_filter_hit_rate_sufficient(&c_filter, ids.data(), ids.size());
}

/// @brief A non-owning reference to the source an index is loaded from: a `std::istream`
/// or any byte_reader.
/// @remarks For an argument only: the bound object must live until the call returns. A
/// load may read past the end of the index (see svs_index_load_stream()); a
/// `std::istream` read to its end is left with `eofbit` and `failbit` set.
class reader_ref : public detail::interface_ref<svs_stream_ops_t, svs_stream_t> {
  public:
    reader_ref(std::istream& stream) noexcept
        : interface_ref{
              svs_stream_ops_t SVS_INIT_STREAM_OPS(&detail::istream_read, nullptr),
              detail::erase(stream)} {}

    template <typename R>
        requires byte_reader<std::remove_reference_t<R>>
    reader_ref(R&& reader) noexcept
        : interface_ref{
              svs_stream_ops_t SVS_INIT_STREAM_OPS(
                  &detail::thunk<std::remove_reference_t<R>>::read, nullptr
              ),
              detail::erase(reader)} {}
};

/// @brief A non-owning reference to the destination an index is saved to: a
/// `std::ostream` or any byte_writer.
/// @remarks For an argument only: the bound object must live until the call returns.
class writer_ref : public detail::interface_ref<svs_stream_ops_t, svs_stream_t> {
  public:
    writer_ref(std::ostream& stream) noexcept
        : interface_ref{
              svs_stream_ops_t SVS_INIT_STREAM_OPS(nullptr, &detail::ostream_write),
              detail::erase(stream)} {}

    template <typename W>
        requires byte_writer<std::remove_reference_t<W>>
    writer_ref(W&& writer) noexcept
        : interface_ref{
              svs_stream_ops_t SVS_INIT_STREAM_OPS(
                  nullptr, &detail::thunk<std::remove_reference_t<W>>::write
              ),
              detail::erase(writer)} {}
};

/// @brief Provides the function that frees a C API handle of type @p T:
/// `static void destructor(T) noexcept`.
template <typename T> struct handle_traits;

/// @brief Base of the wrappers of C API handles.
///
/// Copies share the C handle, which is freed when the last of them is destroyed or
/// reset. A weak wrapper never frees the handle; it is for a handle owned elsewhere.
template <typename T, typename Traits = handle_traits<T>> class handle {
  public:
    /// @brief Constructs an empty wrapper.
    handle() = default;

    /// @brief Wraps the C handle @p h, taking ownership of it unless @p weak.
    explicit handle(T h, bool weak = false) { reset(h, weak); }

    /// @brief Replaces the wrapped C handle; see the constructor.
    void reset(T h, bool weak = false) {
        data_.reset(h, weak ? &no_destructor : &Traits::destructor);
    }

    /// @brief The wrapped C handle.
    /// @throws error with error_code::invalid_argument if the wrapper is empty, unless
    /// @p allow_empty, in which case NULL is returned.
    T get(bool allow_empty = false) const {
        const T h = data_.get();
        if (h == nullptr && !allow_empty) {
            detail::throw_invalid_argument("object is not initialized");
        }
        return h;
    }

    /// @brief The wrapped C handle, NULL if the wrapper is empty.
    explicit operator T() const noexcept { return data_.get(); }

    /// @brief Whether the wrapper is not empty.
    explicit operator bool() const noexcept { return data_.get() != nullptr; }

    /// @brief Whether both wrappers refer to the same C handle.
    friend bool operator==(const handle& a, const handle& b) noexcept {
        return a.data_.get() == b.data_.get();
    }

  private:
    static void no_destructor(T) noexcept {}

    std::shared_ptr<std::remove_pointer_t<T>> data_;
};

/// @cond DETAIL
template <> struct handle_traits<svs_logger_h> {
    static void destructor(svs_logger_h h) noexcept { svs_logger_free(h); }
};
template <> struct handle_traits<svs_algorithm_h> {
    static void destructor(svs_algorithm_h h) noexcept { svs_algorithm_free(h); }
};
template <> struct handle_traits<svs_search_params_h> {
    static void destructor(svs_search_params_h h) noexcept { svs_search_params_free(h); }
};
template <> struct handle_traits<svs_leanvec_training_data_h> {
    static void destructor(svs_leanvec_training_data_h h) noexcept {
        svs_leanvec_training_data_free(h);
    }
};
template <> struct handle_traits<svs_storage_h> {
    static void destructor(svs_storage_h h) noexcept { svs_storage_free(h); }
};
template <> struct handle_traits<svs_index_builder_h> {
    static void destructor(svs_index_builder_h h) noexcept { svs_index_builder_free(h); }
};
template <> struct handle_traits<svs_index_h> {
    static void destructor(svs_index_h h) noexcept { svs_index_free(h); }
};
/// @endcond

/// @brief Search results in CSR layout; owns an svs_search_results (see it for the
/// layout and the ownership of the buffers).
///
/// Passing one object to consecutive searches reuses its buffers. Rows and neighbors
/// can be iterated:
/// @code
/// for (auto row : results) {
///     for (auto [id, distance] : row) { ... }
/// }
/// @endcode
/// Rows, spans and iterators are views into the object: a search into it, a move from it
/// or its destruction invalidates them.
class search_results {
  public:
    /// @brief One neighbor of a query.
    struct neighbor {
        size_t id;
        float distance;
    };

    /// @brief The neighbors of one query, from the closest to the farthest.
    class row {
      public:
        class iterator {
          public:
            using iterator_category = std::input_iterator_tag;
            using value_type = neighbor;
            using difference_type = std::ptrdiff_t;
            using pointer = void;
            using reference = neighbor;

            iterator() = default;
            iterator(const size_t* id, const float* distance) noexcept
                : id_{id}
                , distance_{distance} {}

            neighbor operator*() const noexcept { return {*id_, *distance_}; }
            iterator& operator++() noexcept {
                ++id_;
                ++distance_;
                return *this;
            }
            iterator operator++(int) noexcept {
                auto copy = *this;
                ++*this;
                return copy;
            }
            friend bool operator==(const iterator& a, const iterator& b) noexcept {
                return a.id_ == b.id_;
            }

          private:
            const size_t* id_ = nullptr;
            const float* distance_ = nullptr;
        };

        row() = default;
        row(const size_t* ids, const float* distances, size_t size) noexcept
            : ids_{ids}
            , distances_{distances}
            , size_{size} {}

        size_t size() const noexcept { return size_; }
        bool empty() const noexcept { return size_ == 0; }
        std::span<const size_t> ids() const noexcept { return {ids_, size_}; }
        std::span<const float> distances() const noexcept { return {distances_, size_}; }
        neighbor operator[](size_t i) const noexcept { return {ids_[i], distances_[i]}; }
        iterator begin() const noexcept { return {ids_, distances_}; }
        iterator end() const noexcept { return {ids_ + size_, distances_ + size_}; }

      private:
        const size_t* ids_ = nullptr;
        const float* distances_ = nullptr;
        size_t size_ = 0;
    };

    class iterator {
      public:
        using iterator_category = std::input_iterator_tag;
        using value_type = row;
        using difference_type = std::ptrdiff_t;
        using pointer = void;
        using reference = row;

        iterator() = default;
        iterator(const search_results* results, size_t query) noexcept
            : results_{results}
            , query_{query} {}

        row operator*() const noexcept { return (*results_)[query_]; }
        iterator& operator++() noexcept {
            ++query_;
            return *this;
        }
        iterator operator++(int) noexcept {
            auto copy = *this;
            ++*this;
            return copy;
        }
        friend bool operator==(const iterator& a, const iterator& b) noexcept {
            return a.query_ == b.query_;
        }

      private:
        const search_results* results_ = nullptr;
        size_t query_ = 0;
    };

    /// @brief Results in buffers the library allocates and this object frees.
    search_results() = default;

    /// @brief Results in the caller's buffers; see
    /// SVS_INIT_SEARCH_RESULTS_WITH_BUFFERS(). @p ids and @p distances have one size.
    search_results(
        std::span<size_t> offsets, std::span<size_t> ids, std::span<float> distances
    ) {
        if (ids.size() != distances.size()) {
            detail::throw_invalid_argument("ids and distances differ in size");
        }
        impl_ = svs_search_results_t SVS_INIT_SEARCH_RESULTS_WITH_BUFFERS(
            offsets.data(), ids.data(), distances.data(), offsets.size(), ids.size()
        );
    }

    search_results(const search_results&) = delete;
    search_results& operator=(const search_results&) = delete;

    search_results(search_results&& other) noexcept
        : impl_{std::exchange(other.impl_, empty_results())} {}

    search_results& operator=(search_results&& other) noexcept {
        if (this != &other) {
            svs_search_results_free(&impl_);
            impl_ = std::exchange(other.impl_, empty_results());
        }
        return *this;
    }

    ~search_results() { svs_search_results_free(&impl_); }

    size_t num_queries() const noexcept { return impl_.num_queries; }
    size_t total_results() const noexcept { return impl_.total_results; }

    /// @brief The neighbors of query @p q; see svs_search_results_row().
    row operator[](size_t q) const noexcept {
        const size_t* ids = nullptr;
        const float* distances = nullptr;
        size_t count = 0;
        svs_search_results_row(&impl_, q, &ids, &distances, &count);
        return {ids, distances, count};
    }

    iterator begin() const noexcept { return {this, 0}; }
    iterator end() const noexcept { return {this, impl_.num_queries}; }

    /// @brief The row offsets, `num_queries() + 1` of them, empty before a search.
    std::span<const size_t> offsets() const noexcept {
        return {impl_.offsets, impl_.offsets == nullptr ? 0 : impl_.num_queries + 1};
    }
    /// @brief The neighbor IDs of all rows.
    std::span<const size_t> ids() const noexcept {
        return {impl_.indices, impl_.total_results};
    }
    /// @brief The neighbor distances of all rows.
    std::span<const float> distances() const noexcept {
        return {impl_.distances, impl_.total_results};
    }

    /// @brief The C structure, for C API functions that write the results.
    svs_search_results_t* get() noexcept { return &impl_; }
    const svs_search_results_t* get() const noexcept { return &impl_; }

  private:
    static svs_search_results_t empty_results() noexcept {
        return SVS_INIT_SEARCH_RESULTS();
    }

    svs_search_results_t impl_ = SVS_INIT_SEARCH_RESULTS();
};

/// @brief See svs_memory_breakdown.
struct memory_breakdown {
    size_t graph_bytes = 0;
    size_t data_bytes = 0;
    size_t metadata_bytes = 0;
};

/// @brief See svs_dynamic_index_params. The default object holds the C API defaults.
/// @remarks The wrappers call the `_ex` functions, which validate the block sizes rather
/// than round them as the legacy `blocksize_bytes` arguments do.
struct dynamic_index_params {
    size_t blocksize_bytes = 0;
    size_t blocksize_elements = 0;
    sync_kind sync = sync_kind::none;
};

/// @cond DETAIL
namespace detail {

inline memory_breakdown convert_from_c(const svs_memory_breakdown_t& breakdown) noexcept {
    return {breakdown.graph_bytes, breakdown.data_bytes, breakdown.metadata_bytes};
}

inline svs_dynamic_index_params_t to_c_params(const dynamic_index_params& params) noexcept {
    svs_dynamic_index_params_t result = SVS_INIT_DYNAMIC_INDEX_PARAMS();
    result.blocksize_bytes = params.blocksize_bytes;
    result.blocksize_elements = params.blocksize_elements;
    result.sync_kind = static_cast<std::uint32_t>(params.sync);
    return result;
}

} // namespace detail
/// @endcond

/// @brief A logger; wraps svs_logger_h.
class logger : public handle<svs_logger_h> {
  public:
    using handle::handle;
    logger() = default;

    /// @name Loggers with a built-in output; see svs_logger_create().
    /// @{
    static logger null() { return create(SVS_LOGGING_KIND_NONE, nullptr); }
    static logger to_stdout() { return create(SVS_LOGGING_KIND_STDOUT, nullptr); }
    static logger to_stderr() { return create(SVS_LOGGING_KIND_STDERR, nullptr); }
    static logger to_file(const std::filesystem::path& path, bool truncate) {
        return create(
            truncate ? SVS_LOGGING_KIND_FILE_TRUNCATE : SVS_LOGGING_KIND_FILE_APPEND,
            path.string().c_str()
        );
    }
    /// @}

    /// @brief A logger forwarding every message to @p sink; see
    /// svs_logger_create_custom().
    /// @remarks @p sink is not copied: it must outlive the logger, the indexes created
    /// with it and its use as the default logger.
    template <log_sink S> static logger custom(S& sink) {
        svs_logging_t c_logger =
            SVS_MAKE_INTERFACE(detail::erase(sink), detail::logging_ops<S>);
        return logger{detail::create(svs_logger_create_custom, &c_logger)};
    }

    /// @brief See svs_logger_set_level().
    void set_level(log_level level) {
        detail::call(svs_logger_set_level, get(), convert_to_c(level));
    }

    /// @brief See svs_logger_get_level().
    log_level get_level() const {
        return static_cast<log_level>(
            detail::query<svs_log_level_t>(svs_logger_get_level, get())
        );
    }

    /// @brief See svs_logger_set_pattern().
    void set_pattern(const std::string& pattern) {
        detail::call(svs_logger_set_pattern, get(), pattern.c_str());
    }

    /// @brief See svs_logger_get_pattern().
    std::string get_pattern() const {
        return detail::query<const char*>(svs_logger_get_pattern, get());
    }

  private:
    static logger create(svs_logging_kind_t kind, const char* path) {
        return logger{detail::create(svs_logger_create, kind, path)};
    }
};

/// @brief See svs_set_default_logger(). An empty @p default_logger restores the SVS
/// built-in default.
inline void set_default_logger(const logger& default_logger) {
    detail::call(svs_set_default_logger, default_logger.get(true));
}

/// @brief An algorithm configuration; wraps svs_algorithm_h.
class algorithm : public handle<svs_algorithm_h> {
  public:
    using handle::handle;
    algorithm() = default;

    /// @brief See svs_algorithm_get_type().
    algorithm_type get_type() const {
        return static_cast<algorithm_type>(
            detail::query<svs_algorithm_type_t>(svs_algorithm_get_type, get())
        );
    }
};

/// @brief A Vamana algorithm configuration.
class vamana_algorithm : public algorithm {
  public:
    vamana_algorithm() = default;

    /// @brief See svs_algorithm_create_vamana().
    vamana_algorithm(
        size_t graph_degree, size_t build_window_size, size_t search_window_size
    )
        : algorithm{detail::create(
              svs_algorithm_create_vamana,
              graph_degree,
              build_window_size,
              search_window_size
          )} {}

    explicit vamana_algorithm(svs_algorithm_h h, bool weak = false)
        : algorithm{h, weak} {}

    /// @brief Shares the handle of @p other. The type is not checked here: the accessors
    /// fail if @p other is not a Vamana configuration.
    explicit vamana_algorithm(const algorithm& other)
        : algorithm{other} {}

    /// @brief See svs_algorithm_vamana_get_alpha().
    float get_alpha() const {
        return detail::query<float>(svs_algorithm_vamana_get_alpha, get());
    }
    /// @brief See svs_algorithm_vamana_set_alpha().
    void set_alpha(float alpha) {
        detail::call(svs_algorithm_vamana_set_alpha, get(), alpha);
    }

    /// @brief See svs_algorithm_vamana_get_graph_degree().
    size_t get_graph_degree() const {
        return detail::query<size_t>(svs_algorithm_vamana_get_graph_degree, get());
    }
    /// @brief See svs_algorithm_vamana_set_graph_degree().
    void set_graph_degree(size_t graph_degree) {
        detail::call(svs_algorithm_vamana_set_graph_degree, get(), graph_degree);
    }

    /// @brief See svs_algorithm_vamana_get_build_window_size().
    size_t get_build_window_size() const {
        return detail::query<size_t>(svs_algorithm_vamana_get_build_window_size, get());
    }
    /// @brief See svs_algorithm_vamana_set_build_window_size().
    void set_build_window_size(size_t build_window_size) {
        detail::call(svs_algorithm_vamana_set_build_window_size, get(), build_window_size);
    }

    /// @brief See svs_algorithm_vamana_get_use_search_history().
    bool get_use_search_history() const {
        return detail::query<bool>(svs_algorithm_vamana_get_use_search_history, get());
    }
    /// @brief See svs_algorithm_vamana_set_use_search_history().
    void set_use_search_history(bool use_full_search_history) {
        detail::call(
            svs_algorithm_vamana_set_use_search_history, get(), use_full_search_history
        );
    }
};

/// @brief Search parameters; wraps svs_search_params_h.
class search_params : public handle<svs_search_params_h> {
  public:
    using handle::handle;
    search_params() = default;

    /// @brief See svs_search_params_set_cancel().
    /// @remarks @p cancel is not copied: it must stay valid for every search that uses
    /// these parameters until reset_cancel() or another set_cancel().
    template <cancel_predicate F> void set_cancel(F& cancel) {
        svs_cancel_ops_t ops = SVS_INIT_CANCEL_OPS(detail::thunk<F>::is_cancelled);
        svs_cancel_t c_cancel = SVS_MAKE_INTERFACE(detail::erase(cancel), ops);
        detail::call(svs_search_params_set_cancel, get(), &c_cancel);
    }

    /// @brief Removes the cancel predicate; see svs_search_params_set_cancel().
    void reset_cancel() {
        detail::call(svs_search_params_set_cancel, get(), svs_cancel_i{nullptr});
    }

    /// @brief See svs_search_params_get_prefetch_lookahead().
    size_t get_prefetch_lookahead() const {
        return detail::query<size_t>(svs_search_params_get_prefetch_lookahead, get());
    }
    /// @brief See svs_search_params_get_prefetch_step().
    size_t get_prefetch_step() const {
        return detail::query<size_t>(svs_search_params_get_prefetch_step, get());
    }
    /// @brief See svs_search_params_set_prefetch().
    void set_prefetch(size_t prefetch_lookahead, size_t prefetch_step) {
        detail::call(
            svs_search_params_set_prefetch, get(), prefetch_lookahead, prefetch_step
        );
    }
};

/// @brief Vamana search parameters.
class vamana_search_params : public search_params {
  public:
    vamana_search_params() = default;

    /// @brief See svs_search_params_create_vamana().
    explicit vamana_search_params(size_t search_window_size)
        : search_params{
              detail::create(svs_search_params_create_vamana, search_window_size)} {}

    explicit vamana_search_params(svs_search_params_h h, bool weak = false)
        : search_params{h, weak} {}

    /// @brief Shares the handle of @p other, such as the result of
    /// index::get_search_params(). The type is not checked here: the accessors fail if
    /// @p other is not Vamana search parameters.
    explicit vamana_search_params(const search_params& other)
        : search_params{other} {}

    /// @brief See svs_search_params_vamana_get_window_size().
    size_t get_window_size() const {
        return detail::query<size_t>(svs_search_params_vamana_get_window_size, get());
    }

    /// @brief See svs_search_params_vamana_get_buffer_capacity().
    size_t get_buffer_capacity() const {
        return detail::query<size_t>(svs_search_params_vamana_get_buffer_capacity, get());
    }
    /// @brief See svs_search_params_vamana_set_buffer_capacity().
    void set_buffer_capacity(size_t buffer_capacity) {
        detail::call(svs_search_params_vamana_set_buffer_capacity, get(), buffer_capacity);
    }
};

class index_builder;

/// @brief Trained LeanVec matrices; wraps svs_leanvec_training_data_h.
class leanvec_training_data : public handle<svs_leanvec_training_data_h> {
  public:
    using handle::handle;
    leanvec_training_data() = default;

    /// @brief See svs_leanvec_training_data_build(). @p data and @p queries hold vectors
    /// of the dimension of @p builder; empty @p queries train in-distribution.
    leanvec_training_data(
        const index_builder& builder,
        size_t leanvec_dims,
        std::span<const float> data,
        std::span<const float> queries = {}
    );
};

/// @brief A storage configuration; wraps svs_storage_h.
class storage : public handle<svs_storage_h> {
  public:
    using handle::handle;
    storage() = default;

    /// @brief See svs_storage_create_simple().
    static storage simple(data_type type) {
        return storage{detail::create(svs_storage_create_simple, convert_to_c(type))};
    }

    /// @brief See svs_storage_create_sq().
    static storage sq(data_type type) {
        return storage{detail::create(svs_storage_create_sq, convert_to_c(type))};
    }

    /// @brief See svs_storage_create_lvq().
    static storage lvq(data_type primary, data_type residual) {
        return storage{detail::create(
            svs_storage_create_lvq, convert_to_c(primary), convert_to_c(residual)
        )};
    }

    /// @brief See svs_storage_create_leanvec().
    static storage leanvec(size_t leanvec_dims, data_type primary, data_type secondary) {
        return storage{detail::create(
            svs_storage_create_leanvec,
            leanvec_dims,
            convert_to_c(primary),
            convert_to_c(secondary)
        )};
    }

    /// @brief See svs_storage_create_leanvec_trained().
    static storage leanvec(
        const leanvec_training_data& training_data, data_type primary, data_type secondary
    ) {
        return storage{detail::create(
            svs_storage_create_leanvec_trained,
            training_data.get(),
            convert_to_c(primary),
            convert_to_c(secondary)
        )};
    }

    /// @brief See svs_storage_get_kind().
    storage_kind get_kind() const {
        return static_cast<storage_kind>(
            detail::query<svs_storage_kind_t>(svs_storage_get_kind, get())
        );
    }
};

/// @brief A multi-stage task; wraps svs_task_h.
///
/// Unlike the handles, a task has one owner: complete() consumes it. A task destroyed
/// before it was completed is dropped, which does not roll back its finished stages (see
/// svs_task_drop()).
class task {
  public:
    task() = default;
    explicit task(svs_task_h h) noexcept
        : handle_{h} {}

    task(const task&) = delete;
    task& operator=(const task&) = delete;

    task(task&& other) noexcept
        : handle_{std::exchange(other.handle_, nullptr)} {}

    task& operator=(task&& other) noexcept {
        if (this != &other) {
            drop();
            handle_ = std::exchange(other.handle_, nullptr);
        }
        return *this;
    }

    ~task() { drop(); }

    /// @brief See svs_task_complete(). On success the task becomes empty; if a stage
    /// throws, the task stays at that stage and may be completed again.
    void complete() {
        if (handle_ == nullptr) {
            detail::throw_invalid_argument("object is not initialized");
        }
        detail::call(svs_task_complete, handle_);
        handle_ = nullptr;
    }

    /// @brief See svs_task_drop(). The task becomes empty.
    void drop() noexcept { svs_task_drop(std::exchange(handle_, nullptr)); }

    /// @brief Gives up ownership of the C handle and returns it.
    svs_task_h release() noexcept { return std::exchange(handle_, nullptr); }

    svs_task_h get() const noexcept { return handle_; }
    explicit operator bool() const noexcept { return handle_ != nullptr; }

  private:
    svs_task_h handle_ = nullptr;
};

/// @brief An index; wraps svs_index_h.
///
/// Created by an index_builder. The dimension of its vectors is read from the C handle
/// once, when the handle is wrapped, and sizes the spans the index is given.
class index : public handle<svs_index_h> {
  public:
    index() = default;

    /// @brief Wraps the C handle @p h; see handle::handle().
    explicit index(svs_index_h h, bool weak = false)
        : handle{h, weak}
        , dimension_{h == nullptr ? 0 : detail::query<size_t>(svs_index_get_dimension, h)} {
    }

    /// @brief See svs_index_get_dimension().
    size_t get_dimension() const noexcept { return dimension_; }

    /// @brief See svs_index_get_size().
    size_t get_size() const { return detail::query<size_t>(svs_index_get_size, get()); }

    /// @brief See svs_index_get_all_ids().
    std::vector<size_t> get_all_ids() const {
        const svs_index_h h = get();
        const svs_error_h err = detail::thread_error();
        std::vector<size_t> ids(get_size());
        size_t size = 0;
        // A FINE_GRAIN index can grow between the two calls: retry with the size the
        // failed call reported.
        while (!svs_index_get_all_ids(h, ids.data(), ids.size(), &size, err)) {
            if (size <= ids.size()) {
                detail::throw_error(err);
            }
            ids.resize(size);
        }
        ids.resize(size);
        return ids;
    }

    /// @brief See svs_index_search_topk().
    /// @param queries One or more query vectors.
    /// @param out Receives the results; its buffers are reused.
    /// @param params The search parameters; empty for the defaults of the index.
    /// @param filter The ID filter; empty for none.
    /// @returns Whether the search ran to the end or was stopped with partial results in
    /// @p out. Any other failure throws.
    search_status search_topk(
        std::span<const float> queries,
        size_t k,
        search_results& out,
        const search_params& params = {},
        id_filter_ref filter = {}
    ) const {
        const svs_error_h err = detail::thread_error();
        svs_id_filter_t c_filter = filter.c_interface();
        const bool ok = svs_index_search_topk(
            get(),
            queries.data(),
            detail::count_vectors(queries, dimension_),
            k,
            out.get(),
            params.get(true),
            filter ? &c_filter : nullptr,
            err
        );
        return detail::search_outcome(ok, err);
    }

    /// @brief As the overload writing into a search_results, but returns new results and
    /// throws if the search was stopped, discarding the partial results.
    search_results search_topk(
        std::span<const float> queries,
        size_t k,
        const search_params& params = {},
        id_filter_ref filter = {}
    ) const {
        search_results out;
        if (search_topk(queries, k, out, params, filter) != search_status::complete) {
            detail::throw_error(detail::thread_error());
        }
        return out;
    }

    /// @brief See svs_index_search_range(). The arguments and the result are those of
    /// search_topk().
    search_status search_range(
        std::span<const float> queries,
        float radius,
        search_results& out,
        size_t max_results = 0,
        const search_params& params = {},
        id_filter_ref filter = {}
    ) const {
        const svs_error_h err = detail::thread_error();
        svs_id_filter_t c_filter = filter.c_interface();
        const bool ok = svs_index_search_range(
            get(),
            queries.data(),
            detail::count_vectors(queries, dimension_),
            radius,
            max_results,
            out.get(),
            params.get(true),
            filter ? &c_filter : nullptr,
            err
        );
        return detail::search_outcome(ok, err);
    }

    /// @brief As the overload writing into a search_results, but returns new results and
    /// throws if the search was stopped, discarding the partial results.
    search_results search_range(
        std::span<const float> queries,
        float radius,
        size_t max_results = 0,
        const search_params& params = {},
        id_filter_ref filter = {}
    ) const {
        search_results out;
        if (search_range(queries, radius, out, max_results, params, filter) !=
            search_status::complete) {
            detail::throw_error(detail::thread_error());
        }
        return out;
    }

    /// @brief See svs_index_save().
    void save(const std::filesystem::path& directory) const {
        detail::call(svs_index_save, get(), directory.string().c_str());
    }

    /// @brief See svs_index_save_stream().
    void save_stream(writer_ref stream) const {
        svs_stream_t c_stream = stream.c_interface();
        detail::call(svs_index_save_stream, get(), &c_stream);
    }

    /// @brief See svs_index_get_distance(). @p query is one vector.
    float get_distance(size_t id, std::span<const float> query) const {
        if (query.size() != dimension_) {
            detail::throw_invalid_argument("the query is not one vector of the index");
        }
        return detail::query<float>(svs_index_get_distance, get(), id, query.data());
    }

    /// @brief See svs_index_reconstruct(). @p out holds `ids.size() * get_dimension()`
    /// values.
    void reconstruct(std::span<const size_t> ids, std::span<float> out) const {
        if (out.size() != ids.size() * dimension_) {
            detail::throw_invalid_argument("the output does not hold one vector per ID");
        }
        detail::call(
            svs_index_reconstruct, get(), ids.data(), ids.size(), out.data(), dimension_
        );
    }

    /// @brief See svs_index_reconstruct().
    std::vector<float> reconstruct(std::span<const size_t> ids) const {
        std::vector<float> out(ids.size() * dimension_);
        reconstruct(ids, out);
        return out;
    }

    /// @brief See svs_index_get_num_threads().
    size_t get_num_threads() const {
        return detail::query<size_t>(svs_index_get_num_threads, get());
    }
    /// @brief See svs_index_set_num_threads().
    void set_num_threads(size_t num_threads) {
        detail::call(svs_index_set_num_threads, get(), num_threads);
    }

    /// @brief See svs_index_get_search_params().
    search_params get_search_params() const {
        return search_params{detail::create(svs_index_get_search_params, get())};
    }

    /// @brief See svs_index_get_memory_usage().
    size_t get_memory_usage() const {
        return detail::query<size_t>(svs_index_get_memory_usage, get());
    }

    /// @brief See svs_index_get_memory_breakdown().
    memory_breakdown get_memory_breakdown() const {
        svs_memory_breakdown_t breakdown = SVS_INIT_MEMORY_BREAKDOWN();
        detail::call(svs_index_get_memory_breakdown, get(), &breakdown);
        return detail::convert_from_c(breakdown);
    }

  private:
    size_t dimension_ = 0;
};

/// @brief A dynamic index: an index that points can be added to and deleted from.
class dynamic_index : public index {
  public:
    using index::index;
    dynamic_index() = default;

    /// @brief See svs_index_dynamic_add_points(). @p ids has one ID per vector of
    /// @p points.
    /// @returns The number of vectors added.
    size_t add_points(std::span<const float> points, std::span<const size_t> ids) {
        const size_t num_vectors = detail::count_vectors(points, get_dimension());
        if (ids.size() != num_vectors) {
            detail::throw_invalid_argument("the number of IDs is not that of the vectors");
        }
        return detail::query<size_t>(
            svs_index_dynamic_add_points, get(), points.data(), ids.data(), num_vectors
        );
    }

    /// @brief See svs_index_dynamic_delete_points().
    /// @returns The number of vectors deleted.
    size_t delete_points(std::span<const size_t> ids) {
        return detail::query<size_t>(
            svs_index_dynamic_delete_points, get(), ids.data(), ids.size()
        );
    }

    /// @brief See svs_task_create_points_deletion().
    /// @param out_deleted_count If not null, receives the number of vectors deleted.
    /// @returns The task that finalizes the deletion.
    task create_points_deletion(
        std::span<const size_t> ids, size_t* out_deleted_count = nullptr
    ) {
        return task{detail::create(
            svs_task_create_points_deletion,
            get(),
            ids.data(),
            ids.size(),
            out_deleted_count
        )};
    }

    /// @brief See svs_index_dynamic_has_id().
    bool has_id(size_t id) const {
        return detail::query<bool>(svs_index_dynamic_has_id, get(), id);
    }

    /// @brief See svs_index_dynamic_get_sync_kind().
    sync_kind get_sync_kind() const {
        return static_cast<sync_kind>(
            detail::query<svs_sync_kind_t>(svs_index_dynamic_get_sync_kind, get())
        );
    }

    /// @brief See svs_index_dynamic_consolidate().
    void consolidate() { detail::call(svs_index_dynamic_consolidate, get()); }

    /// @brief See svs_index_dynamic_compact().
    void compact(size_t batchsize = 0) {
        detail::call(svs_index_dynamic_compact, get(), batchsize);
    }
};

/// @brief An index builder; wraps svs_index_builder_h.
///
/// The setters return the builder, so that they can be chained. The builder copies the
/// algorithm and the storage it is given; changing them afterwards does not affect it.
class index_builder : public handle<svs_index_builder_h> {
  public:
    index_builder() = default;

    /// @brief See svs_index_builder_create().
    index_builder(distance_metric metric, size_t dimension, const algorithm& algo)
        : handle{detail::create(
              svs_index_builder_create, convert_to_c(metric), dimension, algo.get()
          )}
        , dimension_{dimension} {}

    /// @brief Wraps the C handle @p h of a builder created with @p dimension.
    index_builder(svs_index_builder_h h, size_t dimension, bool weak = false)
        : handle{h, weak}
        , dimension_{dimension} {}

    /// @brief The dimension of the vectors of the indexes this builder creates.
    size_t get_dimension() const noexcept { return dimension_; }

    /// @brief See svs_index_builder_set_logger(). An empty @p log selects the global
    /// default logger.
    index_builder& set_logger(const logger& log) {
        detail::call(svs_index_builder_set_logger, get(), log.get(true));
        return *this;
    }

    /// @brief See svs_index_builder_set_storage().
    index_builder& set_storage(const storage& data_storage) {
        detail::call(svs_index_builder_set_storage, get(), data_storage.get());
        return *this;
    }

    /// @brief See svs_index_builder_set_threadpool().
    index_builder& set_threadpool(threadpool_kind kind, size_t num_threads) {
        detail::call(
            svs_index_builder_set_threadpool, get(), convert_to_c(kind), num_threads
        );
        return *this;
    }

    /// @brief See svs_index_builder_set_threadpool_custom().
    /// @remarks @p pool is not copied: it must outlive the builder and every index
    /// created with it.
    template <thread_pool P> index_builder& set_threadpool_custom(P& pool) {
        svs_threadpool_ops_t ops =
            SVS_INIT_THREADPOOL_OPS(detail::thunk<P>::size, detail::thunk<P>::parallel_for);
        svs_threadpool_t c_pool = SVS_MAKE_INTERFACE(detail::erase(pool), ops);
        detail::call(svs_index_builder_set_threadpool_custom, get(), &c_pool);
        return *this;
    }

    /// @brief See svs_index_builder_set_allocator().
    index_builder& set_allocator(allocator_kind kind) {
        detail::call(svs_index_builder_set_allocator, get(), convert_to_c(kind));
        return *this;
    }

    /// @brief See svs_index_builder_set_allocator_custom().
    /// @remarks @p alloc is not copied: it must outlive the builder and every index
    /// created with it.
    template <allocator A> index_builder& set_allocator_custom(A& alloc) {
        svs_allocator_ops_t ops = SVS_INIT_ALLOCATOR_OPS(
            detail::thunk<A>::allocate, detail::thunk<A>::deallocate
        );
        svs_allocator_t c_allocator = SVS_MAKE_INTERFACE(detail::erase(alloc), ops);
        detail::call(svs_index_builder_set_allocator_custom, get(), &c_allocator);
        return *this;
    }

    /// @brief See svs_index_builder_estimate_memory().
    memory_breakdown estimate_memory(size_t num_vectors) const {
        svs_memory_breakdown_t breakdown = SVS_INIT_MEMORY_BREAKDOWN();
        detail::call(svs_index_builder_estimate_memory, get(), num_vectors, &breakdown);
        return detail::convert_from_c(breakdown);
    }

    /// @brief See svs_index_builder_get_default_blocksize_bytes().
    size_t get_default_blocksize_bytes() const {
        return detail::query<size_t>(svs_index_builder_get_default_blocksize_bytes, get());
    }

    /// @brief See svs_index_builder_estimate_memory_dynamic_ex().
    memory_breakdown estimate_memory_dynamic(
        size_t num_vectors, const dynamic_index_params& params = {}
    ) const {
        const svs_dynamic_index_params_t c_params = detail::to_c_params(params);
        svs_memory_breakdown_t breakdown = SVS_INIT_MEMORY_BREAKDOWN();
        detail::call(
            svs_index_builder_estimate_memory_dynamic_ex,
            get(),
            num_vectors,
            &c_params,
            &breakdown
        );
        return detail::convert_from_c(breakdown);
    }

    /// @brief See svs_index_builder_estimate_search_memory().
    size_t estimate_search_memory(
        size_t num_queries,
        size_t num_neighbors,
        const search_params& params = {},
        id_filter_ref filter = {}
    ) const {
        svs_id_filter_t c_filter = filter.c_interface();
        return detail::query<size_t>(
            svs_index_builder_estimate_search_memory,
            get(),
            num_queries,
            num_neighbors,
            params.get(true),
            filter ? &c_filter : nullptr
        );
    }

    /// @brief See svs_index_builder_estimate_search_memory_dynamic_ex().
    size_t estimate_search_memory_dynamic(
        size_t num_queries,
        size_t num_neighbors,
        const search_params& params = {},
        id_filter_ref filter = {},
        const dynamic_index_params& dynamic_params = {}
    ) const {
        svs_id_filter_t c_filter = filter.c_interface();
        const svs_dynamic_index_params_t c_params = detail::to_c_params(dynamic_params);
        return detail::query<size_t>(
            svs_index_builder_estimate_search_memory_dynamic_ex,
            get(),
            num_queries,
            num_neighbors,
            params.get(true),
            filter ? &c_filter : nullptr,
            &c_params
        );
    }

    /// @brief See svs_index_build().
    index build(std::span<const float> data) const {
        const size_t num_vectors = detail::count_vectors(data, dimension_);
        return index{detail::create(svs_index_build, get(), data.data(), num_vectors)};
    }

    /// @brief See svs_index_build_dynamic_ex(). Empty @p ids number the vectors from 0.
    dynamic_index build_dynamic(
        std::span<const float> data,
        std::span<const size_t> ids = {},
        const dynamic_index_params& params = {}
    ) const {
        const size_t num_vectors = detail::count_vectors(data, dimension_);
        if (!ids.empty() && ids.size() != num_vectors) {
            detail::throw_invalid_argument("the number of IDs is not that of the vectors");
        }
        const svs_dynamic_index_params_t c_params = detail::to_c_params(params);
        return dynamic_index{detail::create(
            svs_index_build_dynamic_ex,
            get(),
            data.data(),
            ids.empty() ? nullptr : ids.data(),
            num_vectors,
            &c_params
        )};
    }

    /// @brief See svs_index_load().
    index load(const std::filesystem::path& directory) const {
        return index{detail::create(svs_index_load, get(), directory.string().c_str())};
    }

    /// @brief See svs_index_load_dynamic_ex().
    dynamic_index load_dynamic(
        const std::filesystem::path& directory, const dynamic_index_params& params = {}
    ) const {
        const svs_dynamic_index_params_t c_params = detail::to_c_params(params);
        return dynamic_index{detail::create(
            svs_index_load_dynamic_ex, get(), directory.string().c_str(), &c_params
        )};
    }

    /// @brief See svs_index_load_stream().
    index load_stream(reader_ref stream) const {
        svs_stream_t c_stream = stream.c_interface();
        return index{detail::create(svs_index_load_stream, get(), &c_stream)};
    }

    /// @brief See svs_index_load_stream_dynamic_ex().
    dynamic_index
    load_stream_dynamic(reader_ref stream, const dynamic_index_params& params = {}) const {
        svs_stream_t c_stream = stream.c_interface();
        const svs_dynamic_index_params_t c_params = detail::to_c_params(params);
        return dynamic_index{
            detail::create(svs_index_load_stream_dynamic_ex, get(), &c_stream, &c_params)};
    }

    /// @brief See svs_index_convert().
    index convert(const index& src_index) const {
        return index{detail::create(svs_index_convert, get(), src_index.get())};
    }

    /// @brief See svs_index_convert_dynamic_ex().
    dynamic_index convert_dynamic(
        const dynamic_index& src_index, const dynamic_index_params& params = {}
    ) const {
        const svs_dynamic_index_params_t c_params = detail::to_c_params(params);
        return dynamic_index{detail::create(
            svs_index_convert_dynamic_ex, get(), src_index.get(), &c_params
        )};
    }

  private:
    size_t dimension_ = 0;
};

inline leanvec_training_data::leanvec_training_data(
    const index_builder& builder,
    size_t leanvec_dims,
    std::span<const float> data,
    std::span<const float> queries
)
    : handle{detail::create(
          svs_leanvec_training_data_build,
          builder.get(),
          leanvec_dims,
          detail::count_vectors(data, builder.get_dimension()),
          data.data(),
          detail::count_vectors(queries, builder.get_dimension()),
          queries.empty() ? nullptr : queries.data()
      )} {}

} // namespace svs::c
