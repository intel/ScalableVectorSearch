/*
 * Copyright 2023 Intel Corporation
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

// svs
#include "svs/concepts/data.h"
#include "svs/core/allocator.h"
#include "svs/core/compact.h"
#include "svs/core/data/io.h"
#include "svs/core/io/memstream.h"

#include "svs/lib/array.h"
#include "svs/lib/boundscheck.h"
#include "svs/lib/datatype.h"
#include "svs/lib/memory.h"
#include "svs/lib/misc.h"
#include "svs/lib/prefetch.h"
#include "svs/lib/saveload.h"
#include "svs/lib/threads.h"
#include "svs/lib/uuid.h"

// stdlib
#include <optional>
#include <span>
#include <type_traits>

namespace svs {
namespace data {

// Forward declaration for Blocked allocator
template <typename Alloc> class Blocked;

template <size_t M, size_t N> bool check_dims(size_t m, size_t n) {
    if constexpr (M == Dynamic || N == Dynamic) {
        return m == n;
    } else {
        static_assert(N == M);
        return true;
    }
}

namespace detail {
inline bool is_likely_reload(const std::filesystem::path& path) {
    return std::filesystem::is_directory(path) || config_file_by_extension(path);
}
} // namespace detail

/////
///// Simple Data
/////

// Generic save routine meant to be shared by the SimpleData specializations and the
// BlockedData.
//
// Ensures the two stay in-sync for the common parts.
class GenericSerializer {
  public:
    static constexpr lib::Version save_version = lib::Version(0, 0, 0);
    static constexpr std::string_view serialization_schema = "uncompressed_data";

    static constexpr bool
    check_compatibility(std::string_view schema, lib::Version version) {
        return schema == serialization_schema && version == save_version;
    }

    template <data::ImmutableMemoryDataset Data>
    static lib::SaveTable metadata(const Data& data) {
        using T = typename Data::element_type;
        auto table = lib::SaveTable(
            serialization_schema,
            save_version,
            {
                {"name", "uncompressed"},
                {"dims", lib::save(data.dimensions())},
                {"num_vectors", lib::save(data.size())},
                {"eltype", lib::save(datatype_v<T>)},
            }
        );
        return table;
    }

    template <data::ImmutableMemoryDataset Data, class FileName_t>
    static lib::SaveTable
    metadata(const Data& data, const FileName_t& filename, const lib::UUID& uuid) {
        auto table = metadata(data);
        table.insert("binary_file", filename);
        table.insert("uuid", uuid.str());
        return table;
    }

    template <data::ImmutableMemoryDataset Data>
    static lib::SaveTable save(const Data& data, const lib::SaveContext& ctx) {
        // UUID used to identify the file.
        auto uuid = lib::UUID{};
        auto filename = ctx.generate_name("data");
        io::save(data, io::NativeFile(filename), uuid);
        return metadata(data, lib::save(filename.filename()), uuid);
    }

    template <data::ImmutableMemoryDataset Data>
    static void save(const Data& data, std::ostream& os) {
        io::save(data, os);
    }

    template <typename T, lib::LazyInvocable<size_t, size_t> F>
    static lib::lazy_result_t<F, size_t, size_t>
    load(const lib::LoadTable& table, const F& lazy) {
        auto datatype = lib::load_at<DataType>(table, "eltype");
        if (datatype != datatype_v<T>) {
            throw ANNEXCEPTION(
                "Trying to load an uncompressed dataset with element types {} to a dataset "
                "with element types {}.",
                name(datatype),
                name<datatype_v<T>>()
            );
        }

        // Now that this is out of the way, resolve the file and load the data.
        auto uuid = lib::load_at<lib::UUID>(table, "uuid");
        auto binaryfile = io::find_uuid(table.context().get_directory(), uuid);
        if (!binaryfile.has_value()) {
            throw ANNEXCEPTION("Could not open file with uuid {}!", uuid.str());
        }
        return io::load_dataset(binaryfile.value(), lazy);
    }

    template <typename T, lib::LazyInvocable<size_t, size_t> F>
    static lib::lazy_result_t<F, size_t, size_t>
    load(const lib::ContextFreeLoadTable& table, std::istream& is, const F& lazy) {
        auto datatype = lib::load_at<DataType>(table, "eltype");
        if (datatype != datatype_v<T>) {
            throw ANNEXCEPTION(
                "Trying to load an uncompressed dataset with element types {} to a dataset "
                "with element types {}.",
                name(datatype),
                name<datatype_v<T>>()
            );
        }

        size_t num_vectors = lib::load_at<size_t>(table, "num_vectors");
        size_t dims = lib::load_at<size_t>(table, "dims");

        return io::load_dataset(is, lazy, num_vectors, dims);
    }
};

struct Matcher {
    // Compatibility check is routed through the GenericSerializer.
    static bool check_load_compatibility(std::string_view schema, lib::Version version) {
        return GenericSerializer::check_compatibility(schema, version);
    }

    // Support direct loading for the common filetypes.
    static bool can_load_direct(
        const std::filesystem::path& path,
        svs::DataType SVS_UNUSED(type_hint) = svs::DataType::undef,
        size_t SVS_UNUSED(dims_hint) = Dynamic
    ) {
        return svs::io::special_by_file_extension(std::string_view(path.native()));
    }

    ///// try_load and friends
    static Matcher load_direct(
        const std::filesystem::path& path,
        svs::DataType type_hint = svs::DataType::undef,
        size_t dims_hint = Dynamic
    ) {
        if (type_hint == svs::DataType::undef) {
            throw ANNEXCEPTION("Cannot deduce the element type of raw file {}.", path);
        }

        size_t dims = io::deduce_dimensions(path);
        if (dims_hint != Dynamic && dims != dims_hint) {
            throw ANNEXCEPTION(
                "Dims hint {} does not match deduced dimensions of {}!", dims_hint, dims
            );
        }
        return Matcher{.eltype = type_hint, .dims = dims};
    }

    // Don't support deduction on the try-load path.
    // Deduction throws too many exceptions to handle correctly right now.
    static lib::TryLoadResult<Matcher> try_load_direct(
        const std::filesystem::path& SVS_UNUSED(path),
        svs::DataType SVS_UNUSED(type_hint) = svs::DataType::undef,
        size_t SVS_UNUSED(dims_hint) = Dynamic
    ) {
        return lib::Unexpected(lib::TryLoadFailureReason::Other);
    }

    ///// load and friends
    static Matcher load(
        const lib::ContextFreeLoadTable& table,
        svs::DataType type_hint = svs::DataType::undef,
        size_t dims_hint = Dynamic
    ) {
        auto matcher = Matcher{
            .eltype = SVS_LOAD_MEMBER_AT(table, eltype),
            .dims = SVS_LOAD_MEMBER_AT(table, dims)};

        // Perform a sanity check on the arguments.
        if (type_hint != DataType::undef && type_hint != matcher.eltype) {
            throw ANNEXCEPTION(
                "A dataset type hint of {} was given but the discovered type is {}!",
                type_hint,
                matcher.eltype
            );
        }

        if (dims_hint != Dynamic && dims_hint != matcher.dims) {
            throw ANNEXCEPTION(
                "Dataset dimensionality hint {} does not match discovered value {}!",
                dims_hint,
                matcher.dims
            );
        }
        return matcher;
    }

    /// @brief Try to load a ``Check`` from a ``table``.
    static lib::TryLoadResult<Matcher> try_load(const lib::ContextFreeLoadTable& table) {
        // Compatibility check performed implicitly by saving/loading infrastructure.
        return load(table);
    }

  public:
    /// The type of each element of each vector.
    DataType eltype;
    /// The number of dimensions in each vector.
    size_t dims;
};

// Forward Declaration
template <typename T, size_t Extent, typename Alloc> class SimpleData;

template <typename T, size_t Extent = Dynamic>
using SimpleDataView = SimpleData<T, Extent, View<T>>;

template <typename T, size_t Extent = Dynamic>
using ConstSimpleDataView = SimpleData<const T, Extent, View<const T>>;

/// The following properties hold:
/// * Vectors are stored contiguously in memory.
/// * All vectors have the same length.
template <typename T, size_t Extent = Dynamic, typename Alloc = lib::Allocator<T>>
class SimpleData {
    static_assert(std::is_trivial_v<T>, "SimpleData may only contain trivial types!");

  public:
    /// The static dimensionality of the underlying data.
    static constexpr size_t extent = Extent;

    /// The various instantiations of ``SimpleData`` are expected to have dense layouts.
    /// Therefore, they are directly memory map compatible from appropriate files.
    ///
    /// However, some specializations (such as the blocked dataset) are not necessarily
    /// memory map compatible.
    static constexpr bool is_memory_map_compatible = true;

    /// Return whether or not this is a non-owning view of the underlying data.
    static constexpr bool is_view = is_view_type_v<Alloc>;
    /// Return whether or not this class is allowed to mutate its backing data.
    static constexpr bool is_const = std::is_const_v<T>;

    using dim_type = std::tuple<size_t, dim_type_t<Extent>>;
    using array_type = DenseArray<T, dim_type, Alloc>;

    /// The allocator type used for this instance.
    using allocator_type = Alloc;
    /// The data type used to encode each dimension of the stored vectors.
    using element_type = T;
    /// The type used to return a mutable handle to stored vectors.
    using value_type = std::span<element_type, Extent>;
    /// The type used to return a constant handle to stored vectors.
    using const_value_type = std::span<const element_type, Extent>;

    /// Data wrapped in the library allocator.
    using lib_alloc_data_type = SimpleData<T, Extent, lib::Allocator<T>>;
    /// Data wrapped in the library blocked allocator for dynamic IVF.
    using lib_blocked_alloc_data_type = SimpleData<T, Dynamic, Blocked<lib::Allocator<T>>>;

    /// Return the underlying allocator.
    const allocator_type& get_allocator() const { return data_.get_allocator(); }

    /////
    ///// Constructors
    /////

    SimpleData() = default;

    explicit SimpleData(array_type data)
        : data_{std::move(data)}
        , size_{getsize<0>(data_)} {}

    explicit SimpleData(size_t n_elements, size_t n_dimensions, const Alloc& allocator)
        : data_{make_dims(n_elements, lib::forward_extent<Extent>(n_dimensions)), allocator}
        , size_{n_elements} {}

    explicit SimpleData(size_t n_elements, size_t n_dimensions)
        : SimpleData(n_elements, n_dimensions, Alloc()) {}

    // View compatibility layers.
    explicit SimpleData(T* ptr, size_t n_elements, size_t n_dimensions)
        requires(is_view)
        : SimpleData(n_elements, n_dimensions, View{ptr}) {}

    /// Construct a view over the array using a checked cast.
    explicit SimpleData(AnonymousArray<2> array)
        requires(is_view && is_const)
        : SimpleData(array.size(0), array.size(1), View{get<T>(array)}) {}

    ///// Conversions
    explicit operator AnonymousArray<2>() const {
        return AnonymousArray<2>(data(), size(), dimensions());
    }

    ///// Data Interface

    /// Return the number of entries in the dataset.
    size_t size() const { return size_; }
    /// Return the maximum number of entries this dataset can hold.
    size_t capacity() const { return getsize<0>(data_); }
    /// Return the number of dimensions for each entry in the dataset.
    size_t dimensions() const { return getsize<1>(data_); }

    /// Return the size in bytes of one vector: sizeof(element_type) * dimensions()
    size_t element_size() const { return sizeof(element_type) * dimensions(); }

    ///
    /// @brief Return a constant handle to vector stored as position ``i``.
    ///
    /// **Preconditions:**
    ///
    /// * ``0 <= i < size()``
    ///
    const_value_type get_datum(size_t i) const { return data_.slice(i); }

    ///
    /// @brief Return a mutable handle to vector stored as position ``i``.
    ///
    /// **NOTE**: Mutating the returned value directly may have unintended consequences.
    /// Perform with care.
    ///
    /// **Preconditions:**
    ///
    /// * ``0 <= i < size()``
    ///
    value_type get_datum(size_t i) { return data_.slice(i); }

    /// Prefetch the vector at position ``i`` into the L1 cache.
    void prefetch(size_t i) const { lib::prefetch(get_datum(i)); }

    ///
    /// @brief Overwrite the contents of the vector at position ``i``.
    ///
    /// @param i The index at which to store the new data.
    /// @param datum The new vector in R^n to store.
    ///
    /// If ``U`` is the same type as ``element_type``, then this operation is simply a
    /// memory copy. Otherwise, ``lib::narrow`` will be used to convert each element of
    /// ``datum`` which may error if the conversion is not exact.
    ///
    /// **Preconditions:**
    ///
    /// * ``datum.size() == dimensions()``
    /// * ``0 <= i < size()``
    ///
    template <typename U, size_t N> void set_datum(size_t i, std::span<U, N> datum) {
        if (!check_dims<Extent, N>(dimensions(), datum.size())) {
            throw ANNEXCEPTION(
                "Trying to assign vector of size {} to a dataset with dimensionality {}.",
                datum.size(),
                dimensions()
            );
        }

        // Store the results.
        // Unfortunately, GCC is not smart enough to emit a memmove when `T` and `U` are
        // the same by inlining and optimizing `lib::relaxed_narrow`.
        //
        // Use ``relaxed_narrow`` to allow `float` arguments to `Float16` datasets.
        if constexpr (std::is_same_v<T, std::remove_const_t<U>>) {
            std::copy(datum.begin(), datum.end(), get_datum(i).begin());
        } else {
            std::transform(
                datum.begin(),
                datum.end(),
                get_datum(i).begin(),
                [](const U& u) { return lib::relaxed_narrow<T>(u); }
            );
        }
    }

    template <typename U, typename A>
    void set_datum(size_t i, const std::vector<U, A>& datum) {
        set_datum(i, lib::as_span(datum));
    }

    const array_type& get_array() const { return data_; }

    /// Return the base pointer to the data.
    const T* data() const { return data_.data(); }
    /// Return the base pointer to the data.
    T* data() { return data_.data(); }

    // Return an iterator over each index in the dataset.
    threads::UnitRange<size_t> eachindex() const {
        return threads::UnitRange<size_t>{0, size()};
    }

    /// @brief Return a ConstSimpleDataView over this data.
    ConstSimpleDataView<T, Extent> cview() const {
        return ConstSimpleDataView<T, Extent>{size(), dimensions(), View{data()}};
    }

    /// @brief Return a ConstSimpleDataView over this data.
    ConstSimpleDataView<T, Extent> view() const {
        return ConstSimpleDataView<T, Extent>{size(), dimensions(), View{data()}};
    }

    /// @brief Return a SimpleDataView over this data.
    SimpleDataView<T, Extent> view() {
        return SimpleDataView<T, Extent>{size(), dimensions(), View{data()}};
    }

    const T& data_begin() const { return data_.first(); }
    const T& data_end() const { return data_.last(); }

    ///// IO
    lib::SaveTable save(const lib::SaveContext& ctx) const {
        return GenericSerializer::save(*this, ctx);
    }

    void save(std::ostream& os) const { return GenericSerializer::save(*this, os); }

    lib::SaveTable metadata() const { return GenericSerializer::metadata(*this); }

    static bool check_load_compatibility(std::string_view schema, lib::Version version) {
        return GenericSerializer::check_compatibility(schema, version);
    }

    ///
    /// @brief Reload a previously saved dataset.
    ///
    /// @param table The table containing saved hyper parameters.
    /// @param allocator Allocator instance to use upon reloading.
    ///
    /// This method is implicitly called when using
    /// @code{cpp}
    /// svs::lib::load_from_disk<svs::data::SimpleData<T, Extent>>("directory");
    /// @endcode
    ///
    static SimpleData load(const lib::LoadTable& table, const allocator_type& allocator) {
        return GenericSerializer::load<T>(
            table, lib::Lazy([&](size_t n_elements, size_t n_dimensions) {
                return SimpleData(n_elements, n_dimensions, allocator);
            })
        );
    }

    static SimpleData load(const lib::LoadTable& table)
        requires(!is_view)
    {
        return load(table, allocator_type{});
    }

    static SimpleData load(const lib::LoadTable& SVS_UNUSED(table))
        requires(is_view)
    {
        throw ANNEXCEPTION(
            "Trying to load a SimpleData view without an istream. This is not supported "
            "since views are compatible only with in-memory streams."
        );
    }

    static SimpleData load(
        const lib::ContextFreeLoadTable& table,
        std::istream& is,
        const allocator_type& allocator
    ) {
        return GenericSerializer::load<T>(
            table, is, lib::Lazy([&](size_t n_elements, size_t n_dimensions) {
                return SimpleData(n_elements, n_dimensions, allocator);
            })
        );
    }

    static SimpleData load(const lib::ContextFreeLoadTable& table, std::istream& is)
        requires(!is_view)
    {
        return load(table, is, allocator_type{});
    }

    static SimpleData load(const lib::ContextFreeLoadTable& table, std::istream& is)
        requires(is_view)
    {
        static_assert(
            std::is_same_v<allocator_type, io::MemoryStreamAllocator<T>>,
            "SimpleData views must use the MemoryStreamAllocator."
        );
        if (!io::is_memory_stream(is)) {
            throw ANNEXCEPTION(
                "Trying to load a SimpleData view from a non-memory stream istream. This "
                "is not supported since views are compatible only with in-memory streams."
            );
        }
        return load(table, is, allocator_type{is});
    }

    ///
    /// @brief Try to automatically load the dataset.
    ///
    /// @param path The filepath to a dataset on disk.
    /// @param allocator The allocator instance to use when constructing this class.
    ///
    /// The argument ``path`` can point to:
    /// * The directory previously used to save a dataset (or the config file of such a
    ///   directory).
    /// * A ".[f/b/i]vecs" file.
    ///
    static SimpleData
    load(const std::filesystem::path& path, const allocator_type& allocator = {})
        requires(!is_view)
    {
        if (detail::is_likely_reload(path)) {
            return lib::load_from_disk<SimpleData>(path, allocator);
        }
        // Try loading directly.
        return io::auto_load<T>(
            path, lib::Lazy([&](size_t n_elements, size_t n_dimensions) {
                return SimpleData(n_elements, n_dimensions, allocator);
            })
        );
    }

    ///
    /// @brief Resize the dataset to the new size.
    ///
    /// Causes a reallocation if ``new_size > capacity()``.
    /// Growing and shrinking are performed at the end the valid range.
    ///
    /// **NOTE**: Resizing that triggers a reallocation will invalidate *all* previously
    /// obtained pointers!.
    ///
    void resize(size_t new_size)
        requires(!is_view)
    {
        resize_impl(new_size, false);
    }

    ///
    /// @brief Requests the removal of unused capacity.
    ///
    /// It is a non-binding request to reduce ``capacity()`` to ``size()``.
    /// If relocation occurs, all iterators and previously obtained datums are invalidated.
    ///
    void shrink_to_fit()
        requires(!is_view)
    {
        resize_impl(size(), true);
    }

    template <std::integral I, threads::ThreadPool Pool>
        requires(!is_const)
    void compact(
        std::span<const I> new_to_old, Pool& threadpool, size_t batchsize = 1'000'000
    ) {
        // Allocate scratch space.
        batchsize = std::min(batchsize, size());
        auto buffer = data::SimpleData<T, Extent>(batchsize, dimensions());
        compact_data(*this, buffer, new_to_old, threadpool);
    }

    template <std::integral I>
        requires(!is_const)
    void compact(std::span<const I> new_to_old, size_t batchsize = 1'000'000) {
        auto pool = threads::SequentialThreadPool();
        compact(new_to_old, pool, batchsize);
    }

    template <std::integral I, threads::ThreadPool Pool>
        requires(!is_const)
    void compact(std::span<const std::pair<I, I>> old_to_new, Pool& threadpool) {
        compact_data(*this, old_to_new, threadpool);
    }

  private:
    void resize_impl(size_t new_size, bool force_reallocate) {
        bool forced = force_reallocate && (capacity() != size());
        if (forced || new_size > capacity()) {
            auto new_data = array_type{
                svs::make_dims(new_size, lib::forward_extent<Extent>(dimensions())),
                get_allocator()};

            // Copy our contents into the new array.
            // Since the backing array is dense, we can use `memcpy`.
            std::memcpy(new_data.data(), data(), sizeof(T) * size() * dimensions());

            // Swap out the internal buffer.
            data_ = std::move(new_data);
        }
        // Any change to the underlying buffer has been performed.
        // We are now safe to change size.
        size_ = new_size;
    }

    ///// Members
    array_type data_;
    size_t size_;
};

template <typename T1, size_t E1, typename A1, typename T2, size_t E2, typename A2>
bool operator==(const SimpleData<T1, E1, A1>& x, const SimpleData<T2, E2, A2>& y) {
    if ((x.size() != y.size()) || (x.dimensions() != y.dimensions())) {
        return false;
    }

    for (size_t i = 0, imax = x.size(); i < imax; ++i) {
        const auto& xdata = x.get_datum(i);
        const auto& ydata = y.get_datum(i);
        if (!std::equal(xdata.begin(), xdata.end(), ydata.begin())) {
            return false;
        }
    }
    return true;
}

/////
///// Specialization for Blocked.
/////

struct BlockingParameters {
  public:
    static constexpr lib::PowerOfTwo default_blocksize_bytes{30};

    friend bool operator==(const BlockingParameters&, const BlockingParameters&) = default;

  public:
    lib::PowerOfTwo blocksize_bytes = default_blocksize_bytes;
    std::optional<lib::PowerOfTwo> blocksize_elements = std::nullopt;
};

template <typename Alloc> class Blocked : public Alloc {
  public:
    using allocator_type = Alloc;
    using value_type = typename std::allocator_traits<allocator_type>::value_type;
    const allocator_type& get_allocator() const { return *this; }
    const BlockingParameters& parameters() const { return parameters_; }

    constexpr Blocked() = default;
    explicit Blocked(const allocator_type& alloc)
        : allocator_type{alloc} {}
    explicit Blocked(const BlockingParameters& parameters)
        : allocator_type{}
        , parameters_{parameters} {}
    explicit Blocked(const BlockingParameters& parameters, const allocator_type& alloc)
        : allocator_type{alloc}
        , parameters_{parameters} {}

    // Enable rebinding of allocators.
    template <typename U> friend class Blocked;
    template <typename U>
    Blocked(const Blocked<U>& other)
        : allocator_type{other.get_allocator()}
        , parameters_{other.parameters_} {}

  private:
    BlockingParameters parameters_{};
};

template <typename Alloc> inline constexpr bool is_blocked_v = false;
template <typename Alloc> inline constexpr bool is_blocked_v<Blocked<Alloc>> = true;

// Helper function to compute blocksize value.
// If blocking parameters have defined blocksize_elements, use it
// directly. Otherwise, compute blocksize based on blocksize_bytes.
template <typename Alloc>
inline lib::PowerOfTwo compute_blocksize(const Blocked<Alloc>& alloc, size_t dim) {
    if (dim == 0) {
        throw ANNEXCEPTION("A blocked dataset must have at least one dimension");
    }
    if (alloc.parameters().blocksize_elements.has_value()) {
        return alloc.parameters().blocksize_elements.value();
    } else {
        using T = typename std::allocator_traits<Alloc>::value_type;
        return lib::prevpow2(alloc.parameters().blocksize_bytes.value() / sizeof(T) / dim);
    }
}

} // namespace data

namespace lib::detail {
// Allow rebinding of allocators through the Blocked wrapper.
template <typename To, typename Alloc> struct AllocatorRebinder<To, data::Blocked<Alloc>> {
    using type = data::Blocked<rebind_allocator_t<To, Alloc>>;
};
} // namespace lib::detail

namespace data {
namespace detail {

template <typename Allocator> struct BlockedDataTraits;

template <typename Alloc> struct BlockedDataTraits<Blocked<Alloc>> {
    using inner_allocator_type = Alloc;
    template <typename A> using rebind_allocator = Blocked<A>;
    template <typename Array> using blocks_type = std::vector<Array>;

    static lib::PowerOfTwo blocksize(const Blocked<Alloc>& alloc, size_t dimensions) {
        return compute_blocksize(alloc, dimensions);
    }

    template <typename Array>
    static void reserve(blocks_type<Array>& blocks, size_t num_blocks) {
        blocks.reserve(num_blocks);
    }

    template <typename Array, typename Dims>
    static void append(blocks_type<Array>& blocks, Dims&& dims, const Alloc& alloc) {
        blocks.emplace_back(SVS_FWD(dims), alloc);
    }

    static size_t load_size(const size_t& size_) { return size_; }
    static void store_size(size_t& size_, size_t new_size) { size_ = new_size; }
};

} // namespace detail

///
/// @brief A specialization of ``SimpleData`` for large-scale dynamic datasets.
///
template <typename T, size_t Extent, typename Allocator>
    requires requires {
                 typename detail::BlockedDataTraits<Allocator>::inner_allocator_type;
             }
class SimpleData<T, Extent, Allocator> {
    using storage_traits = detail::BlockedDataTraits<Allocator>;

  public:
    ///// Static Members

    ///
    /// Default block size in bytes.
    ///
    static constexpr bool supports_saving = true;

    // Type Aliases
    using dim_type = std::tuple<size_t, dim_type_t<Extent>>;
    using allocator_type = Allocator;
    using inner_allocator_type = typename storage_traits::inner_allocator_type;
    using array_type = DenseArray<T, dim_type, inner_allocator_type>;

    /// Return the underlying allocator.
    const allocator_type& get_allocator() const { return allocator_; }

    // value types
    using element_type = T;
    using value_type = std::span<T, Extent>;
    using const_value_type = std::span<const T, Extent>;

    using lib_alloc_data_type = SimpleData<
        T,
        Extent,
        typename storage_traits::template rebind_allocator<lib::Allocator<T>>>;
    /// Already blocked, so lib_blocked_alloc_data_type is the same as lib_alloc_data_type.
    using lib_blocked_alloc_data_type = SimpleData<
        T,
        Dynamic,
        typename storage_traits::template rebind_allocator<lib::Allocator<T>>>;

    ///// Constructors
    SimpleData(size_t n_elements, size_t n_dimensions, const allocator_type& alloc)
        : blocksize_{storage_traits::blocksize(alloc, n_dimensions)}
        , blocks_{}
        , dimensions_{n_dimensions}
        , size_{n_elements}
        , allocator_{alloc} {
        size_t elements_per_block = blocksize_.value();
        size_t num_blocks = lib::div_round_up(n_elements, elements_per_block);
        storage_traits::reserve(blocks_, num_blocks);
        for (size_t i = 0; i < num_blocks; ++i) {
            add_block();
        }
    }

    SimpleData(size_t n_elements, size_t n_dimensions)
        : SimpleData{n_elements, n_dimensions, allocator_type()} {}

    ///
    /// Convert a linear index into an inner-outer index to access the blocked dataset.
    /// Returns a pair `p` where:
    /// - `p.first` is the block index.
    /// - `p.second` is the index within the block.
    ///
    std::pair<size_t, size_t> resolve(size_t i) const {
        return std::pair<size_t, size_t>{i / blocksize_, i % blocksize_};
    }

    ///
    /// Return the blocksize with reference to the stored data vectors.
    ///
    lib::PowerOfTwo blocksize() const { return blocksize_; }

    ///
    /// Return the blocksize with respect to bytes.
    ///
    lib::PowerOfTwo blocksize_bytes() const {
        return allocator_.parameters().blocksize_bytes;
    }

    ///
    /// Return the number of blocks in the dataset.
    ///
    size_t num_blocks() const { return blocks_.size(); }

    ///
    /// Return the maximum number of data vectors that can be stored before a new block is
    /// required.
    ///
    size_t capacity() const { return num_blocks() * blocksize(); }

    ///
    /// Return an iterator over each index in the dataset.
    ///
    threads::UnitRange<size_t> eachindex() const {
        return threads::UnitRange<size_t>{0, size()};
    }

    ///
    /// Add a new data block to the end of the current collection of blocks.
    ///
    void add_block() {
        storage_traits::append(
            blocks_,
            make_dims(blocksize().value(), lib::forward_extent<Extent>(dimensions())),
            allocator_.get_allocator()
        );
    }

    ///
    /// Remove a data block from the end of the block list.
    ///
    void drop_block() {
        if (!blocks_.empty()) {
            blocks_.pop_back();
        }
    }

    ///
    /// Resizing
    ///
    void resize(size_t new_size) {
        if (new_size > size()) {
            // Add blocks until there is sufficient capacity.
            while (new_size > capacity()) {
                add_block();
            }
            storage_traits::store_size(size_, new_size);
        } else if (new_size < size()) {
            // Reset size then drop blocks until the new size is within the last block.
            storage_traits::store_size(size_, new_size);
            while (capacity() - blocksize().value() > new_size) {
                drop_block();
            }
        }
    }

    void shrink_to_fit() {
        // We already shrink when down-sizing, so ``shink_to_fit`` becomes a no-op.
    }

    /////
    ///// Dataset API
    /////

    size_t size() const { return storage_traits::load_size(size_); }
    constexpr size_t dimensions() const {
        if constexpr (Extent != Dynamic) {
            return Extent;
        } else {
            return dimensions_;
        }
    }

    size_t element_size() const { return sizeof(element_type) * dimensions(); }

    const_value_type get_datum(size_t i) const {
        auto [block_id, data_id] = resolve(i);
        return getindex(blocks_, block_id).slice(data_id);
    }

    value_type get_datum(size_t i) {
        auto [block_id, data_id] = resolve(i);
        return getindex(blocks_, block_id).slice(data_id);
    }

    void prefetch(size_t i) const { lib::prefetch(get_datum(i)); }

    template <typename U, size_t OtherExtent>
    void set_datum(size_t i, std::span<U, OtherExtent> datum) {
        if constexpr (checkbounds_v) {
            if (datum.size() != dimensions()) {
                throw ANNEXCEPTION(
                    "Datum with dimensions {} is not equal to internal dimensions {}!",
                    datum.size(),
                    dimensions_
                );
            }
        }

        if constexpr (std::is_same_v<T, std::remove_const_t<U>>) {
            std::copy(datum.begin(), datum.end(), get_datum(i).begin());
        } else {
            std::transform(
                datum.begin(),
                datum.end(),
                get_datum(i).begin(),
                [](const U& u) { return lib::relaxed_narrow<T>(u); }
            );
        }
    }

    template <typename U, typename A> void set_datum(size_t i, const std::vector<U, A>& v) {
        set_datum(i, lib::as_span(v));
    }

    ///
    /// Construct an identical copy of the dataset.
    /// Not implemented as a copy constructor to avoid unintentional copies.
    ///
    SimpleData copy() const {
        SimpleData other{size(), dimensions(), allocator_};
        for (const auto& i : eachindex()) {
            other.set_datum(i, get_datum(i));
        }
        return other;
    }

    ///// Compaction
    template <std::integral I, threads::ThreadPool Pool>
    void
    compact(std::span<const I> new_to_old, Pool& threadpool, size_t batchsize = 1'000'000) {
        // Allocate scratch space.
        batchsize = std::min(batchsize, size());
        auto buffer = data::SimpleData<T, Extent>(batchsize, dimensions());
        compact_data(*this, buffer, new_to_old, threadpool);
    }

    template <std::integral I>
    void compact(std::span<const I> new_to_old, size_t batchsize = 1'000'000) {
        auto pool = threads::SequentialThreadPool();
        compact(new_to_old, pool, batchsize);
    }

    template <std::integral I, threads::ThreadPool Pool>
    void compact(std::span<const std::pair<I, I>> old_to_new, Pool& threadpool) {
        compact_data(*this, old_to_new, threadpool);
    }

    ///// Saving
    lib::SaveTable save(const lib::SaveContext& ctx) const {
        return GenericSerializer::save(*this, ctx);
    }

    void save(std::ostream& os) const { return GenericSerializer::save(*this, os); }

    lib::SaveTable metadata() const { return GenericSerializer::metadata(*this); }

    static bool check_load_compatibility(std::string_view schema, lib::Version version) {
        return GenericSerializer::check_compatibility(schema, version);
    }

    static SimpleData
    load(const lib::LoadTable& table, const allocator_type& allocator = {}) {
        return GenericSerializer::load<T>(
            table, lib::Lazy([&allocator](size_t n_elements, size_t n_dimensions) {
                return SimpleData(n_elements, n_dimensions, allocator);
            })
        );
    }

    static SimpleData load(
        const lib::ContextFreeLoadTable& table,
        std::istream& is,
        const allocator_type& allocator = {}
    ) {
        return GenericSerializer::load<T>(
            table, is, lib::Lazy([&allocator](size_t n_elements, size_t n_dimensions) {
                return SimpleData(n_elements, n_dimensions, allocator);
            })
        );
    }

    static SimpleData
    load(const std::filesystem::path& path, const allocator_type& allocator = {}) {
        if (detail::is_likely_reload(path)) {
            return lib::load_from_disk<SimpleData>(path, allocator);
        }
        // Try loading directly.
        return io::auto_load<T>(
            path, lib::Lazy([&allocator](size_t n_elements, size_t n_dimensions) {
                return SimpleData(n_elements, n_dimensions, allocator);
            })
        );
    }

  private:
    // The blocksize in terms of number of vectors.
    lib::PowerOfTwo blocksize_;
    typename storage_traits::template blocks_type<array_type> blocks_;
    size_t dimensions_;
    size_t size_;
    allocator_type allocator_;
};

template <typename T, size_t Extent = Dynamic, typename Alloc = lib::Allocator<T>>
using BlockedData = SimpleData<T, Extent, Blocked<Alloc>>;

} // namespace data

///
/// @brief Creates a `Blocked` object with an `AllocatorHandle` from a given allocator.
///
/// @tparam Alloc The type of the allocator, which must satisfy the `Allocator` concept.
/// @param alloc The allocator to be wrapped in an `AllocatorHandle` and managed by a
/// `Blocked` object.
/// @return A `Blocked` object that manages an `AllocatorHandle` wrapping the given
/// allocator.
///
/// @copydoc allocator_handle
///
/// @sa make_allocator_handle
///
template <detail::Allocator Alloc>
data::Blocked<AllocatorHandle<typename Alloc::value_type>>
make_blocked_allocator_handle(Alloc alloc) {
    return data::Blocked{make_allocator_handle(std::move(alloc))};
}

///
/// @brief Creates a `Blocked` object with an `AllocatorHandle` from a given allocator.
///
/// @tparam Alloc The type of the allocator, which must satisfy the `Allocator` concept.
//  @param parameters The blocking parameters used to configure the `Blocked` object.
/// @param alloc The allocator to be wrapped in an `AllocatorHandle and managed by a
/// `Blocked` object.
/// @return A `Blocked` object that manages an `AllocatorHandle` wrapping the given
/// allocator.
///
/// @copydoc allocator_handle
///
/// @sa make_allocator_handle
///
template <detail::Allocator Alloc>
data::Blocked<AllocatorHandle<typename Alloc::value_type>>
make_blocked_allocator_handle(const data::BlockingParameters& parameters, Alloc alloc) {
    return data::Blocked{parameters, make_allocator_handle(std::move(alloc))};
}

} // namespace svs
