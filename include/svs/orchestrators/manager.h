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

#include "svs/core/data/simple.h"
#include "svs/core/distance.h"
#include "svs/core/query_result.h"
#include "svs/lib/datatype.h"
#include "svs/lib/threads/threadpool.h"

#include "svs/index/index.h"

#include <concepts>
#include <memory>
#include <numeric>
#include <type_traits>

namespace svs::manager {

// Enable manager methods to take either a direct data type or a type list for accepted
// query types.
template <typename T>
concept QueryTypeDefinition = svs::HasDataType<T> || svs::lib::TypeList<T>;

namespace detail {

template <typename T> struct AsTypeList;
template <svs::lib::TypeList T> struct AsTypeList<T> {
    using type = T;
};
template <svs::HasDataType T> struct AsTypeList<T> {
    using type = lib::Types<T>;
};

/// Throws for a query type that a manager does not accept. A type of its own rather than a
/// lambda in `ManagerImpl::dispatch_queries`, so that all managers accepting the same query
/// types share one copy of it.
template <lib::TypeList QueryTypes> struct ThrowUnsupportedQueryType {
    [[noreturn]] SVS_NOINLINE void operator()(svs::DataType data_type) const {
        throw ANNEXCEPTION(
            "Unsupported datatype! Got: {}. Expected one of: {}.",
            data_type,
            fmt::join(QueryTypes::data_types(), ", ")
        );
    }
};

}; // namespace detail

/// @brief Convert a query-type definition to a `svs::lib::Types` type.
template <QueryTypeDefinition T> using as_typelist = typename detail::AsTypeList<T>::type;

///
/// Top level Manager
///

template <typename IFace> class ManagerInterface : public IFace {
  public:
    static_assert(
        std::is_abstract_v<IFace> || std::is_empty_v<IFace>,
        "Manager Interface must be templated with only pure abstract parameters!"
    );

    // Default constructor. Not much needed for pure-abstract classes.
    ManagerInterface() = default;

    // Interface specific search parameters.
    using search_parameters_type = typename IFace::search_parameters_type;

    // Search interface
    virtual search_parameters_type get_search_parameters() const = 0;
    virtual void set_search_parameters(const search_parameters_type&) = 0;

    // Cancel callback must be thread-safe and can be called multiple times
    // Vamana: a row with fewer than k valid neighbors (cancelled or not) is padded with the
    // invalid-neighbor marker (see VamanaIndex::search). Other index types: contents of
    // `results` are unspecified after a cancel.
    // Cancel is not templated as this is a pure virtual function
    virtual void search(
        svs::QueryResultView<size_t> results,
        AnonymousArray<2> data,
        const search_parameters_type& search_parameters,
        const lib::DefaultPredicate& cancel = lib::Returns(lib::Const<false>())
    ) = 0;

    // Data Interface
    virtual size_t size() const = 0;
    virtual size_t dimensions() const = 0;

    // Accepted Query Types
    virtual std::vector<svs::DataType> query_types() const = 0;

    // Threading interface
    virtual size_t get_num_threads() const = 0;
    virtual void set_threadpool(threads::ThreadPoolHandle threadpool) = 0;
    virtual threads::ThreadPoolHandle& get_threadpool_handle() = 0;

    // Delete the special member functions.
    ManagerInterface(const ManagerInterface&) = delete;
    ManagerInterface& operator=(const ManagerInterface&) = delete;
    ManagerInterface(ManagerInterface&&) = delete;
    ManagerInterface& operator=(ManagerInterface&&) = delete;

    virtual ~ManagerInterface() = default;
};

template <typename IFace> class IndexManager;

///
/// The base implementation for types meant to implement polymorphic Manager interface.
/// The goal of this type is to wrap a concrete implementation of type `T` with the
///
template <lib::TypeList QueryTypes, typename Impl, typename IFace>
class ManagerImpl : public ManagerInterface<IFace> {
  public:
    // Inherit the search parameters type from the interface.
    using search_parameters_type = typename IFace::search_parameters_type;

    explicit ManagerImpl(Impl implementation)
        : ManagerInterface<IFace>{}
        , implementation_{std::move(implementation)} {}

    ///
    /// Construct a `ManagerImpl` piecewise by calling it's implementation's constructor
    /// directly.
    ///
    template <typename... Args>
    explicit ManagerImpl(Args&&... args)
        : ManagerInterface<IFace>{}
        , implementation_{std::forward<Args>(args)...} {}

    /// Return the default search parameters for the index.
    search_parameters_type get_search_parameters() const override {
        return implementation_.get_search_parameters();
    }

    /// Set the default search parameters for the index.
    void set_search_parameters(const search_parameters_type& search_parameters) override {
        implementation_.set_search_parameters(search_parameters);
    }

    // Search Interface
    // At this level - simply dispatch over the supported query types.
    void search(
        QueryResultView<size_t> result,
        AnonymousArray<2> data,
        const search_parameters_type& search_parameters,
        const lib::DefaultPredicate& cancel = lib::Returns(lib::Const<false>())
    ) override {
        dispatch_queries(data, [&](const auto& view) {
            svs::index::search_batch_into_with(
                implementation_, result, view, search_parameters, cancel
            );
        });
    }

    // Data Interface
    size_t size() const override { return implementation_.size(); }
    size_t dimensions() const override { return implementation_.dimensions(); }

    // Accepted Query Types
    virtual std::vector<svs::DataType> query_types() const override {
        return svs::lib::make_vec<svs::DataType>(QueryTypes{}, std::identity{});
    };

    // Threading interface.
    size_t get_num_threads() const override { return implementation_.get_num_threads(); }

    void set_threadpool(threads::ThreadPoolHandle threadpool) override {
        implementation_.set_threadpool(std::move(threadpool));
    }

    threads::ThreadPoolHandle& get_threadpool_handle() override {
        return implementation_.get_threadpool_handle();
    }

  protected:
    Impl& impl() { return implementation_; }
    const Impl& impl() const { return implementation_; }

    // Invoke `f` with the query view of the matching supported type, otherwise throw.
    template <typename F>
    void dispatch_queries(const AnonymousArray<2>& data, F&& f) const {
        lib::match(
            QueryTypes{},
            data.type(),
            [&]<typename T>(lib::Type<T> SVS_UNUSED(type)) {
                const auto view = data::ConstSimpleDataView<T>(data);
                f(view);
            },
            detail::ThrowUnsupportedQueryType<QueryTypes>{}
        );
    }

  private:
    friend class IndexManager<IFace>;
    Impl implementation_;
};

/// @brief Base class for type erased index managers.
template <typename IFace> class IndexManager {
  public:
    /// Require the presence of the `search_parameters_type` alias in the instantiating
    /// interface.
    using search_parameters_type = typename IFace::search_parameters_type;

    template <typename Impl>
        requires std::is_base_of_v<ManagerInterface<IFace>, Impl>
    explicit IndexManager(std::unique_ptr<Impl> impl)
        : impl_{std::move(impl)} {}

    search_parameters_type get_search_parameters() const {
        return impl_->get_search_parameters();
    }

    void set_search_parameters(const search_parameters_type& search_parameters) {
        impl_->set_search_parameters(search_parameters);
    }

    template <typename QueryType>
    void search(
        QueryResultView<size_t> result,
        data::ConstSimpleDataView<QueryType> queries,
        const search_parameters_type& search_parameters,
        const lib::DefaultPredicate& cancel = lib::Returns(lib::Const<false>())
    ) {
        impl_->search(result, AnonymousArray<2>(queries), search_parameters, cancel);
    }

    // This is an API compatibility trick.
    // If called with just the queries and number of neighbors - bounce into the dispatch
    // pipeline which will end-up calling the appropriate search above.
    template <typename Queries>
    QueryResult<size_t> search(
        const Queries& queries,
        size_t num_neighbors,
        const lib::DefaultPredicate& cancel = lib::Returns(lib::Const<false>())
    ) {
        return svs::index::search_batch(*this, queries.cview(), num_neighbors, cancel);
    }

    ///// Data Interface

    /// @brief Return the number of elements in the indexed dataset.
    size_t size() const { return impl_->size(); }

    /// @brief Return the logical number of dimensions of each vector in the indexed
    /// dataset.
    size_t dimensions() const { return impl_->dimensions(); }

    /// @brief Return query-types that this index is specialized to work with.
    std::vector<svs::DataType> query_types() const { return impl_->query_types(); }

    ///// Threading Interface

    ///
    /// @brief Return the current number of worker threads used by this index for searches.
    ///
    size_t get_num_threads() const { return impl_->get_num_threads(); }

    void set_threadpool(threads::ThreadPoolHandle threadpool) {
        impl_->set_threadpool(std::move(threadpool));
    }

    ///
    /// @brief Destroy the original thread pool and set to the new one.
    ///
    /// @param threadpool An acceptable thread pool.
    ///
    /// @copydoc threadpool_requirements
    ///
    template <threads::ThreadPool Pool>
    void set_threadpool(Pool threadpool)
        requires(!std::is_same_v<threads::ThreadPoolHandle, Pool>)
    {
        set_threadpool(threads::ThreadPoolHandle(std::move(threadpool)));
    }

    ///
    /// @brief Return the current thread pool handle.
    ///
    threads::ThreadPoolHandle& get_threadpool_handle() {
        return impl_->get_threadpool_handle();
    }

    template <lib::TypeList QueryTypes, typename Impl> Impl* get_typed_impl() {
        auto typed_impl = dynamic_cast<ManagerImpl<QueryTypes, Impl, IFace>*>(impl_.get());
        return typed_impl != nullptr ? &typed_impl->impl() : nullptr;
    }

    template <lib::TypeList QueryTypes, typename Impl> const Impl* get_typed_impl() const {
        auto typed_impl =
            dynamic_cast<const ManagerImpl<QueryTypes, Impl, IFace>*>(impl_.get());
        return typed_impl != nullptr ? &typed_impl->impl() : nullptr;
    }

    // The implementation is `protected` instead of private because derived classes
    // should extent the interface provided by the base Manager.
    //
    // TODO: This could be exposed via a `get_impl()` accessor - but is that really
    // any different than just grabbing the interface pointer directly?
  protected:
    std::unique_ptr<ManagerInterface<IFace>> impl_;
};

} // namespace svs::manager
