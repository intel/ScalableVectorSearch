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

#include "allocator.hpp"

#ifdef SVS_RUNTIME_ENABLE_LVQ_LEANVEC
#include "data_builder/lvq.hpp"
#include "data_builder/simple.hpp"
#include "leanvec_training_data.hpp"
#include "storage.hpp"
#include "types_support.hpp"

#include <svs/concepts/data.h>
#include <svs/core/data/simple.h>
#include <svs/lib/datatype.h>
#include <svs/lib/dispatcher.h>
#include <svs/lib/memory.h>
#include <svs/lib/threads/threadpool.h>
#include <svs/lib/type_traits.h>

#ifdef SVS_LEANVEC_HEADER
#include SVS_LEANVEC_HEADER
#else // SVS_LEANVEC_HEADER not defined
#ifdef SVS_RUNTIME_ENABLE_IVF
#include <svs/extensions/ivf/leanvec.h>
#endif
#include <svs/extensions/vamana/leanvec.h>
#endif // SVS_LEANVEC_HEADER

#include <svs/concurrent/extensions/leanvec.h>

#include <cstddef>
#include <filesystem>
#include <optional>
#include <stdexcept>
#include <utility>

namespace svs {

namespace c_runtime {
// Maps a `LeanDataset` component to the `StorageLeanVec` data types that select it.
template <typename T> struct LeanVecComponent;

template <> struct LeanVecComponent<float> {
    static bool matches(svs_data_type_t data_type) {
        return data_type == SVS_DATA_TYPE_FLOAT32;
    }
};

template <size_t N> struct LeanVecComponent<leanvec::UsingLVQ<N>> {
    static_assert(N == 4 || N == 8, "LeanVec LVQ components are 4 or 8 bits");
    static constexpr size_t bits = N;
    static bool matches(svs_data_type_t data_type) {
        if constexpr (N == 4) {
            return data_type == SVS_DATA_TYPE_INT4 || data_type == SVS_DATA_TYPE_UINT4;
        } else {
            return data_type == SVS_DATA_TYPE_INT8 || data_type == SVS_DATA_TYPE_UINT8;
        }
    }
};
} // namespace c_runtime

template <
    leanvec::LeanCompatible T1,
    leanvec::LeanCompatible T2,
    typename Allocator = svs::lib::Allocator<std::byte>>
class LeanVecDataBuilder {
    size_t leanvec_dims_;
    // Pre-trained (e.g. out-of-distribution) matrices; empty for PCA reduction.
    std::optional<svs::leanvec::LeanVecMatrices<svs::Dynamic>> matrices_;

  public:
    LeanVecDataBuilder(size_t leanvec_dims)
        : leanvec_dims_(leanvec_dims)
        , matrices_(std::nullopt) {}

    LeanVecDataBuilder(svs::leanvec::LeanVecMatrices<svs::Dynamic> matrices)
        : leanvec_dims_(matrices.num_cols())
        , matrices_(std::move(matrices)) {}

    using data_type =
        svs::leanvec::LeanDataset<T1, T2, svs::Dynamic, svs::Dynamic, Allocator>;
    using allocator_type = Allocator;

  private:
    // LeanDataset uses primary-only LVQ (ResidualBits == 0).
    template <typename T>
        requires leanvec::detail::is_using_lvq_tag_v<T>
    static size_t estimate_component_size(
        size_t num_vectors, size_t dimension, const allocator_type& allocator
    ) {
        using lvq_data_builder =
            LVQDataBuilder<c_runtime::LeanVecComponent<T>::bits, 0, allocator_type>;
        return lvq_data_builder{}.estimate_size(num_vectors, dimension, allocator);
    }

    template <Arithmetic T>
    static size_t estimate_component_size(
        size_t num_vectors, size_t dimension, const allocator_type& allocator
    ) {
        using simple_allocator_type =
            leanvec::detail::select_rebind_allocator_t<T, allocator_type>;
        using simple_data_builder = SimpleDataBuilder<T, simple_allocator_type>;
        // Rebinding an empty `AllocatorHandle` dereferences null; only blocking is read.
        auto simple_allocator = [&]() {
            if constexpr (leanvec::is_resizeable<allocator_type>) {
                return simple_allocator_type{allocator.parameters()};
            } else {
                return simple_allocator_type{};
            }
        }();
        return simple_data_builder{}.estimate_size(
            num_vectors, dimension, simple_allocator
        );
    }

  public:
    template <svs::data::ImmutableMemoryDataset Dataset>
    data_type build(
        const Dataset& view,
        svs::threads::ThreadPoolHandle& pool,
        const allocator_type& allocator = {}
    ) {
        return data_type::reduce(
            view, matrices_, pool, 0, svs::lib::MaybeStatic{leanvec_dims_}, allocator
        );
    }

    data_type
    load(const std::filesystem::path& path, const allocator_type& allocator = {}) {
        return svs::lib::load_from_disk<data_type>(path, allocator);
    }

    size_t estimate_size(
        size_t num_vectors, size_t dimension, const allocator_type& allocator = {}
    ) const {
        const auto primary_size =
            estimate_component_size<T1>(num_vectors, leanvec_dims_, allocator);
        const auto secondary_size =
            estimate_component_size<T2>(num_vectors, dimension, allocator);

        // Note: the following sizes are not included in the current estimate as they are
        // not included in memory breakdown calculations in the current implementation. They
        // can be added if needed.

        // LeanVec matrices are 2 SimpleData matrices of float, each of size (dimension x
        // leanvec_dims)
        const size_t matrices_size = 0; // 2 * dimension * leanvec_dims_ * sizeof(float);

        // LeanVec means is the vector of double of size (dimension)
        const size_t means_size = 0; // dimension * sizeof(double);

        // is_pca_ flag is a boolean, so it takes 1 byte
        const size_t is_pca_size = 0; // sizeof(bool);

        const auto total_size =
            primary_size + secondary_size + matrices_size + means_size + is_pca_size;
        return total_size;
    }

    template <typename T, size_t N, typename Alloc>
    static auto make_dataset(const data::SimpleData<T, N, Alloc>& data) {
        return svs::c_runtime::decompressed_dataset(data, svs::data::GetDatumAccessor{});
    }

    template <quantization::lvq::IsLVQDataset Data>
    static auto make_dataset(const Data& data) {
        return svs::c_runtime::decompressed_dataset(
            data, svs::quantization::lvq::DecompressionAccessor(data)
        );
    }

    auto get_dataset(const data_type& data) const {
        return make_dataset(data.view_secondary_dataset());
    }
};

template <typename T1, typename T2, typename Alloc>
struct lib::
    DispatchConverter<const c_runtime::Storage*, LeanVecDataBuilder<T1, T2, Alloc>> {
    using From = const svs::c_runtime::Storage*;
    using To = LeanVecDataBuilder<T1, T2, Alloc>;

    static int64_t match(From from) {
        if (from->kind == SVS_STORAGE_KIND_LEANVEC) {
            auto leanvec = static_cast<const c_runtime::StorageLeanVec*>(from);
            if (c_runtime::LeanVecComponent<T1>::matches(leanvec->primary_type) &&
                c_runtime::LeanVecComponent<T2>::matches(leanvec->secondary_type)) {
                return svs::lib::perfect_match;
            }
        }
        return svs::lib::invalid_match;
    }

    static To convert(From from) {
        auto leanvec = static_cast<const c_runtime::StorageLeanVec*>(from);
        // `leanvec_dims` is taken from the training data at storage construction,
        // so it is authoritative in both cases.
        if (leanvec->training_data) {
            return To{leanvec->training_data->matrices()};
        }
        assert(leanvec->leanvec_dims > 0);
        return To{leanvec->leanvec_dims};
    }
};

template <c_runtime::BlockKind Kind, typename F> void for_leanvec_specializations(F&& f) {
    using byte_alloc =
        svs::c_runtime::MaybeBlockedAlloc<std::byte, Kind, AllocatorHandle<std::byte>>;
    using LVQ4 = svs::leanvec::UsingLVQ<4>;
    using LVQ8 = svs::leanvec::UsingLVQ<8>;
#define X(P, S, D) f.template operator()<LeanVecDataBuilder<P, S, byte_alloc>, D>();
#define XX(P, S) X(P, S, DistanceL2) X(P, S, DistanceIP) X(P, S, DistanceCosineSimilarity)
    // Pattern:
    // Primary, Secondary, Distance
    XX(LVQ4, LVQ4)
    XX(LVQ4, LVQ8)
    XX(LVQ8, LVQ8)
    XX(float, float)
#undef XX
#undef X
}

} // namespace svs

#else // SVS_RUNTIME_ENABLE_LVQ_LEANVEC not enabled
namespace svs {
// Define empty stubs for LeanVec-related functions when LVQ/LeanVec support is disabled
template <c_runtime::BlockKind Kind, typename F> void for_leanvec_specializations(F&&) {}
} // namespace svs

#endif // SVS_RUNTIME_ENABLE_LVQ_LEANVEC
