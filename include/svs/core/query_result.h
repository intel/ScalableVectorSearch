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

#include "svs/core/io/vecs.h"
#include "svs/lib/array.h"
#include "svs/lib/neighbor.h"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <numeric>
#include <span>
#include <type_traits>
#include <vector>

namespace svs {

namespace detail {
template <std::integral I, typename Dims, typename Base>
void save_vecs(DenseArray<I, Dims, Base>& matrix, const std::string& filename) {
    auto writer = io::vecs::VecsWriter<uint32_t>{filename, getsize<1>(matrix)};
    for (size_t i = 0; i < getsize<0>(matrix); ++i) {
        writer << matrix.slice(i);
    }
}
} // namespace detail

///
/// @brief Struct containing result indices and distances for a query batch.
///
/// A struct holding the results of a Query, containing the indices of the nearest neighbors
/// and the distances.
///
/// The second type parameter is expected to be one of two arguments:
///
/// (1) `Matrix` - in this case `QueryResultImpl` owns its data. Alias: `QueryResult<Idx>`.
/// (2) `MatrixView` - in the case `QueryResultImpl` does not own its data. Alias:
///     `QueryResultView<Idx>`
///
template <typename Idx, template <typename> typename Array = Matrix> class QueryResultImpl {
  public:
    QueryResultImpl() = default;

    ///
    /// @brief Construct an uninitialized QueryResult of the given size.
    ///
    /// @param n_queries The number of queries to use.
    /// @param n_neighbors The number of neighbors to return for each query.
    ///
    /// Creates an uninitialized QueryResult with the capacity to hold the indices and
    /// distances for `n_neighbors` nearest neighbors for `n_queries` queries.
    ///
    QueryResultImpl(size_t n_queries, size_t n_neighbors)
        : distances_{make_dims(n_queries, n_neighbors)}
        , indices_{make_dims(n_queries, n_neighbors)} {}

    ///
    /// @brief Construct a QueryResultImpl from indices and distance directly.
    ///
    /// @param indices The indices array to use.
    /// @param distances The distances array to use.
    ///
    /// **Preconditions:**
    ///
    /// * `indices.ndims() == 2` (compiler time failure if not).
    /// * `distances.ndims() == 2` (compiler time failure if not).
    /// * `indices.dims() == distances.dims()`.
    ///
    /// The constructed QueryResultImpl will have the following properties.
    /// * `n_queries() == getsize<0>(indices) == getsize<0>(distances)`.
    /// * `n_neighbors() == getsize<1>(indices) == getsize<1>(distances)`.
    ///
    /// **Note**: This constructor provides a way using externally-supplied pointers for
    /// the contents of the QueryResultImpl by using array views.
    ///
    QueryResultImpl(Array<Idx> indices, Array<float> distances)
        : distances_{std::move(distances)}
        , indices_{std::move(indices)} {
        static_assert(indices.ndims() == 2, "Indices must be a 2-dimensional array!");
        static_assert(distances.ndims() == 2, "Indices must be a 2-dimensional array!");
    }

    /// Return the number of queries this instance has neighbors for.
    size_t n_queries() const { return getsize<0>(distances_); }
    /// Return the number of neighbors this instance can hold for each query.
    size_t n_neighbors() const { return getsize<1>(distances_); }

    /// Return the indices container directly.
    const Array<Idx>& indices() const { return indices_; }
    /// @copydoc indices() const
    Array<Idx>& indices() { return indices_; }

    /// Return the distances container directly.
    const Array<float>& distances() const { return distances_; }
    /// @copydoc distances() const
    Array<float>& distances() { return distances_; }

    ///
    /// @brief Return the ID for the requested position.
    ///
    /// @param query The query index to lookup. Must be in `[0, n_queries())`.
    /// @param neighbor The neighbor number to return. Must be in `[0, n_neighbors())`.
    ///
    const Idx& index(size_t query, size_t neighbor) const {
        return indices_.at(query, neighbor);
    }
    /// @copydoc QueryResultImpl::index(size_t,size_t) const
    Idx& index(size_t query, size_t neighbor) { return indices_.at(query, neighbor); }

    ///
    /// @brief Return the ID for the requested position.
    ///
    /// @param query The query index to lookup. Must be in `[0, n_queries())`.
    /// @param neighbor The neighbor number to return. Must be in `[0, n_neighbors())`.
    ///
    const float& distance(size_t query, size_t neighbor) const {
        return distances_.at(query, neighbor);
    }
    /// @copydoc distance(size_t,size_t) const
    float& distance(size_t query, size_t neighbor) {
        return distances_.at(query, neighbor);
    }

    template <NeighborLike Neighbor>
    void set(const Neighbor& neighbor, size_t query_index, size_t neighbor_index) {
        index(query_index, neighbor_index) = neighbor.id();
        distance(query_index, neighbor_index) = neighbor.distance();
    }

    ///
    /// @brief Return a non-owning view the underlying data structures.
    ///
    /// Often, especially when dealing with type-erased interfaces, it is useful to have a
    /// single concrete type as a parameter. The `view` mechanisms performs that for the
    /// QueryResult, taking any particular specialization (i.e., different allocators) and
    /// creating a non-owning view of the underlying arrays.
    ///
    QueryResultImpl<Idx, MatrixView> view() {
        return QueryResultImpl<Idx, MatrixView>(indices_.view(), distances_.view());
    }

    ///
    /// @brief Save the indices in `ivecs` form.
    ///
    /// @param filename The file path where the nearest neighbors will be saved.
    ///
    void save_vecs(const std::string& filename) { detail::save_vecs(indices_, filename); }

  private:
    Array<float> distances_;
    Array<Idx> indices_;
};

///
/// @brief Default type alias for general RAII style query results.
///
template <typename Idx> using QueryResult = QueryResultImpl<Idx, Matrix>;

///
/// @brief Default type alias for query results viewing a span of memory.
///
template <typename Idx> using QueryResultView = QueryResultImpl<Idx, MatrixView>;

template <typename Idx> class RangeQueryResult;

///
/// @brief The rows of consecutive queries of a ``RangeQueryResult``, as one thread of a
/// range search collects them.
///
/// A row is collected with ``emplace_back()`` and finished with ``end_row()``.
///
template <typename Idx> class RangeQueryRows {
  public:
    RangeQueryRows() = default;

    /// @brief Forget all rows. The next row collected is that of ``first_query``.
    void restart(size_t first_query) {
        first_query_ = first_query;
        ends_.clear();
        indices_.clear();
        distances_.clear();
    }

    /// @brief Append a neighbor to the row being collected.
    void emplace_back(Idx id, float distance) {
        indices_.push_back(id);
        distances_.push_back(distance);
    }

    /// @brief Remove the neighbors of the row being collected whose ID satisfies ``pred``.
    template <typename Pred> void erase_if(const Pred& pred) {
        size_t kept = ends_.empty() ? 0 : ends_.back();
        for (size_t i = kept, imax = indices_.size(); i < imax; ++i) {
            if (!pred(indices_[i])) {
                indices_[kept] = indices_[i];
                distances_[kept] = distances_[i];
                ++kept;
            }
        }
        indices_.resize(kept);
        distances_.resize(kept);
    }

    /// @brief Finish the row being collected and begin that of the next query.
    void end_row() { ends_.push_back(indices_.size()); }

    /// @brief Return the query of the first row.
    size_t first_query() const { return first_query_; }

    /// @brief Return the number of finished rows.
    size_t n_queries() const { return ends_.size(); }

  private:
    friend class RangeQueryResult<Idx>;

    size_t first_query_ = 0;
    // One past the last neighbor of each finished row.
    std::vector<size_t> ends_{};
    std::vector<Idx> indices_{};
    std::vector<float> distances_{};
};

///
/// @brief The results of a range search: a row of neighbors for each query, of any length.
///
/// The rows are stored one after another: row ``q`` holds the entries
/// ``[offsets()[q], offsets()[q + 1])`` of ``indices()`` and ``distances()``.
///
template <typename Idx> class RangeQueryResult {
  public:
    RangeQueryResult() = default;

    /// @brief Construct the result of ``n_queries`` queries without neighbors.
    explicit RangeQueryResult(size_t n_queries)
        : offsets_(n_queries + 1, 0) {}

    /// Return the number of queries this instance has neighbors for.
    size_t n_queries() const { return offsets_.size() - 1; }
    /// Return the number of neighbors of ``query``. Must be in `[0, n_queries())`.
    size_t n_neighbors(size_t query) const { return offsets_[query + 1] - offsets_[query]; }
    /// Return the number of neighbors of all queries together.
    size_t n_results() const { return indices_.size(); }

    /// Return the first entry of each row, followed by ``n_results()``.
    std::span<const size_t> offsets() const { return offsets_; }
    /// Return the IDs of all rows, one row after another.
    std::span<const Idx> indices() const { return indices_; }
    /// Return the distances of all rows, one row after another.
    std::span<const float> distances() const { return distances_; }

    /// Return the IDs of the neighbors of ``query``.
    std::span<const Idx> indices(size_t query) const {
        return indices().subspan(offsets_[query], n_neighbors(query));
    }
    /// Return the distances of the neighbors of ``query``.
    std::span<const float> distances(size_t query) const {
        return distances().subspan(offsets_[query], n_neighbors(query));
    }

    ///
    /// @brief Return the ID for the requested position.
    ///
    /// @param query The query index to lookup. Must be in `[0, n_queries())`.
    /// @param neighbor The neighbor number to return. Must be in
    ///     `[0, n_neighbors(query))`.
    ///
    Idx index(size_t query, size_t neighbor) const {
        return indices_[offsets_[query] + neighbor];
    }
    /// Return the distance for the requested position. See ``index``.
    float distance(size_t query, size_t neighbor) const {
        return distances_[offsets_[query] + neighbor];
    }

    ///
    /// @brief Replace the contents with the rows of ``blocks``.
    ///
    /// @param n_queries The number of queries. A query no block has a row for gets an
    ///     empty one.
    /// @param blocks Rows of distinct queries in `[0, n_queries)`. Their contents are
    ///     unspecified afterwards.
    ///
    void assign(size_t n_queries, std::span<RangeQueryRows<Idx>> blocks) {
        offsets_.assign(n_queries + 1, 0);
        for (const auto& block : blocks) {
            assert(block.first_query_ + block.n_queries() <= n_queries);
            size_t row_begin = 0;
            for (size_t i = 0, imax = block.n_queries(); i < imax; ++i) {
                offsets_[block.first_query_ + i + 1] = block.ends_[i] - row_begin;
                row_begin = block.ends_[i];
            }
        }
        std::partial_sum(offsets_.begin(), offsets_.end(), offsets_.begin());

        // A single block already holds the rows the way they are stored here.
        if (blocks.size() == 1 && blocks[0].indices_.size() == offsets_.back()) {
            indices_.swap(blocks[0].indices_);
            distances_.swap(blocks[0].distances_);
            return;
        }

        indices_.resize(offsets_.back());
        distances_.resize(offsets_.back());
        for (const auto& block : blocks) {
            if (block.ends_.empty()) {
                continue;
            }
            const auto at = static_cast<std::ptrdiff_t>(offsets_[block.first_query_]);
            const size_t count = block.ends_.back();
            std::copy_n(block.indices_.begin(), count, indices_.begin() + at);
            std::copy_n(block.distances_.begin(), count, distances_.begin() + at);
        }
    }

  private:
    std::vector<size_t> offsets_ = std::vector<size_t>(1, 0);
    std::vector<Idx> indices_{};
    std::vector<float> distances_{};
};

} // namespace svs
