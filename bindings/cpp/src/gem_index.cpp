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

#include "svs/runtime/gem_index.h"

#include "gem_flat_index_impl.h"
#include "gem_index_impl.h"
#include "gem_token_precision.h"
#include "svs_runtime_utils.h"

#include <svs/core/distance/gem_pair_cache.h>
#include <svs/third-party/fmt.h>

#include <cassert>
#include <limits>
#include <memory>
#include <type_traits>

namespace svs {
namespace runtime {

namespace {
// Throws, so every caller must run inside runtime_error_wrapper.
template <typename F> void dispatch_token_precision(GemTokenPrecision precision, F&& f) {
    switch (precision) {
        case GemTokenPrecision::INT8:
            f(Int8TokenPrecision{});
            return;
        case GemTokenPrecision::BF16:
            f(Bf16TokenPrecision{});
            return;
    }
    throw StatusException{
        ErrorCode::INVALID_ARGUMENT,
        fmt::format(
            "unknown GemTokenPrecision value {}",
            static_cast<std::underlying_type_t<GemTokenPrecision>>(precision)
        )};
}

template <typename Impl> struct GemIndexManagerT : public GemIndex {
    std::unique_ptr<Impl> impl_;

    explicit GemIndexManagerT(std::unique_ptr<Impl> impl)
        : impl_{std::move(impl)} {
        assert(impl_ != nullptr);
    }

    GemIndexManagerT(const GemIndexManagerT&) = delete;
    GemIndexManagerT& operator=(const GemIndexManagerT&) = delete;
    GemIndexManagerT(GemIndexManagerT&&) = default;
    GemIndexManagerT& operator=(GemIndexManagerT&&) = default;
    ~GemIndexManagerT() override = default;

    Status search(
        size_t n_queries,
        const float* query_tokens,
        const size_t* query_offsets,
        size_t k,
        float* distances,
        size_t* labels,
        const GemSearchParameters* params,
        IDFilter* filter
    ) const noexcept override {
        return runtime_error_wrapper([&] {
            impl_->search(
                n_queries, query_tokens, query_offsets, k, distances, labels, params, filter
            );
        });
    }

    Status save(std::ostream& out) const noexcept override {
        return runtime_error_wrapper([&] { impl_->save(out); });
    }

    size_t size() const noexcept override { return impl_->size(); }
    size_t dimensions() const noexcept override { return impl_->dimensions(); }
    size_t num_centroids() const noexcept override { return impl_->num_centroids(); }
    size_t get_memory_usage() const noexcept override { return impl_->get_memory_usage(); }
    GemQemdAccount qemd_account() const noexcept override { return impl_->qemd_account(); }
};
} // namespace

GemIndex::~GemIndex() = default;

namespace {
// Runs `make_pool` and the precision dispatch inside `runtime_error_wrapper`, so a
// rejected pool (size 0) or precision returns an error instead of escaping a noexcept API.
template <gem_index_detail::GemTokenElement T, typename PoolFactory>
Status build_with_pool(
    GemIndex** index,
    size_t dim,
    size_t n_docs,
    const T* tokens,
    const size_t* offsets,
    PoolFactory&& make_pool,
    const GemBuildParameters& build_params,
    const GemSearchParameters& default_search
) noexcept {
    *index = nullptr;
    return runtime_error_wrapper([&] {
        dispatch_token_precision(build_params.token_precision, [&](auto precision_tag) {
            using Precision = decltype(precision_tag);
            auto pool = make_pool();
            auto impl = std::make_unique<GemIndexImpl<Precision>>(
                dim, n_docs, tokens, offsets, pool, build_params, default_search
            );
            *index = new GemIndexManagerT<GemIndexImpl<Precision>>{std::move(impl)};
        });
    });
}
} // namespace

namespace {
svs::threads::ThreadPoolHandle owned_build_pool(size_t num_threads) {
    size_t n = num_threads == 0 ? static_cast<size_t>(omp_get_max_threads()) : num_threads;
    return svs::threads::ThreadPoolHandle(svs::threads::DefaultThreadPool(n));
}

template <gem_index_detail::GemTokenElement T>
Status build_owned_pool(
    GemIndex** index,
    size_t dim,
    size_t n_docs,
    const T* tokens,
    const size_t* offsets,
    const GemBuildParameters& build_params,
    const GemSearchParameters& default_search
) noexcept {
    auto make_pool = [&] { return owned_build_pool(build_params.num_threads); };
    return build_with_pool(
        index, dim, n_docs, tokens, offsets, make_pool, build_params, default_search
    );
}

template <gem_index_detail::GemTokenElement T>
Status build_injected_pool(
    GemIndex** index,
    size_t dim,
    size_t n_docs,
    const T* tokens,
    const size_t* offsets,
    ThreadPoolInterface& pool,
    const GemBuildParameters& build_params,
    const GemSearchParameters& default_search
) noexcept {
    auto make_pool = [&] {
        return svs::threads::ThreadPoolHandle(InjectedThreadPool(pool));
    };
    return build_with_pool(
        index, dim, n_docs, tokens, offsets, make_pool, build_params, default_search
    );
}
} // namespace

Status GemIndex::build(
    GemIndex** index,
    size_t dim,
    size_t n_docs,
    const float* tokens,
    const size_t* offsets,
    const GemBuildParameters& build_params,
    const GemSearchParameters& default_search
) noexcept {
    return build_owned_pool(
        index, dim, n_docs, tokens, offsets, build_params, default_search
    );
}

Status GemIndex::build(
    GemIndex** index,
    size_t dim,
    size_t n_docs,
    const Float16* tokens,
    const size_t* offsets,
    const GemBuildParameters& build_params,
    const GemSearchParameters& default_search
) noexcept {
    return build_owned_pool(
        index, dim, n_docs, tokens, offsets, build_params, default_search
    );
}

Status GemIndex::build(
    GemIndex** index,
    size_t dim,
    size_t n_docs,
    const float* tokens,
    const size_t* offsets,
    ThreadPoolInterface& pool,
    const GemBuildParameters& build_params,
    const GemSearchParameters& default_search
) noexcept {
    return build_injected_pool(
        index, dim, n_docs, tokens, offsets, pool, build_params, default_search
    );
}

Status GemIndex::build(
    GemIndex** index,
    size_t dim,
    size_t n_docs,
    const Float16* tokens,
    const size_t* offsets,
    ThreadPoolInterface& pool,
    const GemBuildParameters& build_params,
    const GemSearchParameters& default_search
) noexcept {
    return build_injected_pool(
        index, dim, n_docs, tokens, offsets, pool, build_params, default_search
    );
}

namespace {
// Shared by both GemIndex::build(..., training_data, ...) overloads: validates
// training_data, then builds from its codebook on the pool `make_pool` produces.
template <gem_index_detail::GemTokenElement T, typename PoolFactory>
Status build_with_training_data(
    GemIndex** index,
    size_t dim,
    size_t n_docs,
    const T* tokens,
    const size_t* offsets,
    const GemTrainingData* training_data,
    PoolFactory&& make_pool,
    const GemBuildParameters& build_params,
    const GemSearchParameters& default_search
) noexcept {
    *index = nullptr;
    return runtime_error_wrapper([&] {
        if (training_data == nullptr) {
            throw StatusException{
                ErrorCode::INVALID_ARGUMENT, "training_data must not be null"};
        }
        if (training_data->dimensions() != dim) {
            throw StatusException{
                ErrorCode::INVALID_ARGUMENT,
                fmt::format(
                    "GemIndex::build: training_data has dimensions()={}, does not match "
                    "dim={}",
                    training_data->dimensions(),
                    dim
                )};
        }
        if (build_params.num_centroids != 0 &&
            build_params.num_centroids != training_data->num_centroids()) {
            throw StatusException{
                ErrorCode::INVALID_ARGUMENT,
                fmt::format(
                    "GemIndex::build: build_params.num_centroids={} does not match "
                    "training_data's num_centroids()={}",
                    build_params.num_centroids,
                    training_data->num_centroids()
                )};
        }

        const auto& codebook =
            static_cast<const GemTrainingDataManager*>(training_data)->impl_.codebook();
        dispatch_token_precision(build_params.token_precision, [&](auto precision_tag) {
            using Precision = decltype(precision_tag);
            auto pool = make_pool();
            auto impl = std::make_unique<GemIndexImpl<Precision>>(
                dim, n_docs, tokens, offsets, pool, codebook, build_params, default_search
            );
            *index = new GemIndexManagerT<GemIndexImpl<Precision>>{std::move(impl)};
        });
    });
}
} // namespace

Status GemIndex::build(
    GemIndex** index,
    size_t dim,
    size_t n_docs,
    const float* tokens,
    const size_t* offsets,
    const GemTrainingData* training_data,
    const GemBuildParameters& build_params,
    const GemSearchParameters& default_search
) noexcept {
    auto make_pool = [&] { return owned_build_pool(build_params.num_threads); };
    return build_with_training_data(
        index,
        dim,
        n_docs,
        tokens,
        offsets,
        training_data,
        make_pool,
        build_params,
        default_search
    );
}

Status GemIndex::build(
    GemIndex** index,
    size_t dim,
    size_t n_docs,
    const float* tokens,
    const size_t* offsets,
    const GemTrainingData* training_data,
    ThreadPoolInterface& pool,
    const GemBuildParameters& build_params,
    const GemSearchParameters& default_search
) noexcept {
    auto make_pool = [&] {
        return svs::threads::ThreadPoolHandle(InjectedThreadPool(pool));
    };
    return build_with_training_data(
        index,
        dim,
        n_docs,
        tokens,
        offsets,
        training_data,
        make_pool,
        build_params,
        default_search
    );
}

Status GemIndex::build(
    GemIndex** index,
    size_t dim,
    size_t n_docs,
    const Float16* tokens,
    const size_t* offsets,
    const GemTrainingData* training_data,
    const GemBuildParameters& build_params,
    const GemSearchParameters& default_search
) noexcept {
    auto make_pool = [&] { return owned_build_pool(build_params.num_threads); };
    return build_with_training_data(
        index,
        dim,
        n_docs,
        tokens,
        offsets,
        training_data,
        make_pool,
        build_params,
        default_search
    );
}

Status GemIndex::build(
    GemIndex** index,
    size_t dim,
    size_t n_docs,
    const Float16* tokens,
    const size_t* offsets,
    const GemTrainingData* training_data,
    ThreadPoolInterface& pool,
    const GemBuildParameters& build_params,
    const GemSearchParameters& default_search
) noexcept {
    auto make_pool = [&] {
        return svs::threads::ThreadPoolHandle(InjectedThreadPool(pool));
    };
    return build_with_training_data(
        index,
        dim,
        n_docs,
        tokens,
        offsets,
        training_data,
        make_pool,
        build_params,
        default_search
    );
}

Status GemIndex::destroy(GemIndex* index) noexcept {
    return runtime_error_wrapper([&] { delete index; });
}

Status GemIndex::load(GemIndex** index, std::istream& in) noexcept {
    *index = nullptr;
    return runtime_error_wrapper([&] {
        auto header = gem_index_detail::read_header(in);
        switch (header.has_tokens) {
            case Int8TokenPrecision::layout: {
                auto impl = GemIndexImpl<Int8TokenPrecision>::continue_load(header, in);
                *index =
                    new GemIndexManagerT<GemIndexImpl<Int8TokenPrecision>>{std::move(impl)};
                break;
            }
            // 0 (no tokens) and 1 (legacy fp16) also load into the bf16 store.
            case 0:
            case 1:
            case Bf16TokenPrecision::layout: {
                auto impl = GemIndexImpl<Bf16TokenPrecision>::continue_load(header, in);
                *index =
                    new GemIndexManagerT<GemIndexImpl<Bf16TokenPrecision>>{std::move(impl)};
                break;
            }
            default:
                throw_unknown_has_tokens(header.has_tokens);
        }
    });
}

GemTrainingData::~GemTrainingData() = default;

namespace {
template <gem_index_detail::GemTokenElement T, typename PoolFactory>
Status build_training_data_with_pool(
    GemTrainingData** training_data,
    size_t dim,
    size_t n_docs,
    const T* tokens,
    const size_t* offsets,
    PoolFactory&& make_pool,
    const GemTrainingParameters& params
) noexcept {
    *training_data = nullptr;
    return runtime_error_wrapper([&] {
        auto pool = make_pool();
        auto impl = GemTrainingDataImpl(dim, n_docs, tokens, offsets, params, pool);
        *training_data = new GemTrainingDataManager{std::move(impl)};
    });
}
} // namespace

Status GemTrainingData::build(
    GemTrainingData** training_data,
    size_t dim,
    size_t n_docs,
    const float* tokens,
    const size_t* offsets,
    const GemTrainingParameters& params
) noexcept {
    return build_training_data_with_pool(
        training_data,
        dim,
        n_docs,
        tokens,
        offsets,
        [&] { return owned_build_pool(params.num_threads); },
        params
    );
}

Status GemTrainingData::build(
    GemTrainingData** training_data,
    size_t dim,
    size_t n_docs,
    const float* tokens,
    const size_t* offsets,
    ThreadPoolInterface& pool,
    const GemTrainingParameters& params
) noexcept {
    return build_training_data_with_pool(
        training_data,
        dim,
        n_docs,
        tokens,
        offsets,
        [&] { return svs::threads::ThreadPoolHandle(InjectedThreadPool(pool)); },
        params
    );
}

Status GemTrainingData::build(
    GemTrainingData** training_data,
    size_t dim,
    size_t n_docs,
    const Float16* tokens,
    const size_t* offsets,
    const GemTrainingParameters& params
) noexcept {
    return build_training_data_with_pool(
        training_data,
        dim,
        n_docs,
        tokens,
        offsets,
        [&] { return owned_build_pool(params.num_threads); },
        params
    );
}

Status GemTrainingData::build(
    GemTrainingData** training_data,
    size_t dim,
    size_t n_docs,
    const Float16* tokens,
    const size_t* offsets,
    ThreadPoolInterface& pool,
    const GemTrainingParameters& params
) noexcept {
    return build_training_data_with_pool(
        training_data,
        dim,
        n_docs,
        tokens,
        offsets,
        [&] { return svs::threads::ThreadPoolHandle(InjectedThreadPool(pool)); },
        params
    );
}

Status GemTrainingData::destroy(GemTrainingData* training_data) noexcept {
    return runtime_error_wrapper([&] { delete training_data; });
}

Status GemTrainingData::load(GemTrainingData** training_data, std::istream& in) noexcept {
    *training_data = nullptr;
    return runtime_error_wrapper([&] {
        *training_data = new GemTrainingDataManager{GemTrainingDataImpl::load(in)};
    });
}

namespace {
template <typename Impl> struct GemFlatIndexManagerT : public GemFlatIndex {
    std::unique_ptr<Impl> impl_;

    explicit GemFlatIndexManagerT(std::unique_ptr<Impl> impl)
        : impl_{std::move(impl)} {
        assert(impl_ != nullptr);
    }

    GemFlatIndexManagerT(const GemFlatIndexManagerT&) = delete;
    GemFlatIndexManagerT& operator=(const GemFlatIndexManagerT&) = delete;
    GemFlatIndexManagerT(GemFlatIndexManagerT&&) = default;
    GemFlatIndexManagerT& operator=(GemFlatIndexManagerT&&) = default;
    ~GemFlatIndexManagerT() override = default;

    Status search(
        size_t n_queries,
        const float* query_tokens,
        const size_t* query_offsets,
        size_t k,
        float* distances,
        size_t* labels,
        IDFilter* filter
    ) const noexcept override {
        return runtime_error_wrapper([&] {
            impl_->search(
                n_queries, query_tokens, query_offsets, k, distances, labels, filter
            );
        });
    }

    Status save(std::ostream& out) const noexcept override {
        return runtime_error_wrapper([&] { impl_->save(out); });
    }

    size_t size() const noexcept override { return impl_->size(); }
    size_t dimensions() const noexcept override { return impl_->dimensions(); }
    size_t get_memory_usage() const noexcept override { return impl_->get_memory_usage(); }
};
} // namespace

GemFlatIndex::~GemFlatIndex() = default;

Status GemFlatIndex::build(
    GemFlatIndex** index,
    size_t dim,
    size_t n_docs,
    const float* tokens,
    const size_t* offsets
) noexcept {
    *index = nullptr;
    return runtime_error_wrapper([&] {
        auto impl = std::make_unique<GemFlatIndexImpl<Fp32TokenPrecision>>(
            dim, n_docs, tokens, offsets
        );
        *index =
            new GemFlatIndexManagerT<GemFlatIndexImpl<Fp32TokenPrecision>>{std::move(impl)};
    });
}

Status GemFlatIndex::build(
    GemFlatIndex** index,
    size_t dim,
    size_t n_docs,
    const float* tokens,
    const size_t* offsets,
    GemTokenPrecision token_precision
) noexcept {
    *index = nullptr;
    return runtime_error_wrapper([&] {
        dispatch_token_precision(token_precision, [&](auto precision_tag) {
            using Precision = decltype(precision_tag);
            auto impl =
                std::make_unique<GemFlatIndexImpl<Precision>>(dim, n_docs, tokens, offsets);
            *index = new GemFlatIndexManagerT<GemFlatIndexImpl<Precision>>{std::move(impl)};
        });
    });
}

Status GemFlatIndex::destroy(GemFlatIndex* index) noexcept {
    return runtime_error_wrapper([&] { delete index; });
}

Status GemFlatIndex::load(GemFlatIndex** index, std::istream& in) noexcept {
    *index = nullptr;
    return runtime_error_wrapper([&] {
        auto header = gem_flat_index_detail::read_header(in);
        switch (static_cast<GemFlatPrecisionTag>(header.precision)) {
            case GemFlatPrecisionTag::INT8: {
                auto impl = GemFlatIndexImpl<Int8TokenPrecision>::continue_load(header, in);
                *index = new GemFlatIndexManagerT<GemFlatIndexImpl<Int8TokenPrecision>>{
                    std::move(impl)};
                break;
            }
            case GemFlatPrecisionTag::BF16: {
                auto impl = GemFlatIndexImpl<Bf16TokenPrecision>::continue_load(header, in);
                *index = new GemFlatIndexManagerT<GemFlatIndexImpl<Bf16TokenPrecision>>{
                    std::move(impl)};
                break;
            }
            case GemFlatPrecisionTag::FP32: {
                auto impl = GemFlatIndexImpl<Fp32TokenPrecision>::continue_load(header, in);
                *index = new GemFlatIndexManagerT<GemFlatIndexImpl<Fp32TokenPrecision>>{
                    std::move(impl)};
                break;
            }
            default:
                throw StatusException{
                    ErrorCode::INVALID_ARGUMENT,
                    fmt::format(
                        "GemFlatIndex::load: unknown precision byte {}", header.precision
                    )};
        }
    });
}

} // namespace runtime
} // namespace svs

// Qualified so the definitions bind to the declarations in the inline version namespace.
double svs::runtime::gem_pair_cache_predicted_hit_rate(
    double slots_per_doc, size_t n_docs
) noexcept {
    return svs::distance::PairDistanceCache::predicted_hit_rate(slots_per_doc, n_docs);
}

double
svs::runtime::gem_pair_cache_gib_for_hit_rate(double hit_rate, size_t n_docs) noexcept {
    using svs::distance::PairDistanceCache;
    double slots_per_doc = PairDistanceCache::slots_per_doc_for_hit_rate(hit_rate, n_docs);
    if (slots_per_doc > static_cast<double>(PairDistanceCache::kPairsPerDoc)) {
        return std::numeric_limits<double>::infinity();
    }
    return slots_per_doc * static_cast<double>(n_docs) *
           static_cast<double>(PairDistanceCache::kBytesPerSlot) /
           static_cast<double>(size_t{1} << 30);
}
