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

// svs
#include "svs/core/data/simple.h"
#include "svs/core/distance.h"
#include "svs/core/kmeans_training.h"
#include "svs/lib/avx_detection.h"
#include "svs/lib/exception.h"
#include "svs/lib/memory.h"
#include "svs/lib/narrow.h"
#include "svs/lib/static.h"
#include "svs/lib/threads.h"
#include "svs/lib/version.h"

// stl
#include <algorithm>
#include <cstdint>
#include <limits>
#include <random>
#include <vector>

#if defined(__x86_64__)
#include <immintrin.h>
#endif

namespace svs {
namespace quantization {
namespace pq {

/// One byte per subspace: a centroid id in [0, num_centroids()).
using code_type = std::uint8_t;

/// Upper bound on centroids per subspace imposed by the one-byte code (Jegou et al. 2011).
inline constexpr size_t max_centroids_per_subspace = 256;

namespace detail {

// Sum of per-subspace table lookups: acc = sum_sp table[sp * num_centroids + codes[sp]].
// This is the hot loop for every PQ distance computation, so it has a dedicated AVX-512
// path below; keep this one as the always-correct reference.
inline float table_lookup_sum_scalar(
    const float* table, const code_type* codes, size_t num_subspaces, size_t num_centroids
) {
    float acc = 0.0F;
    for (size_t sp = 0; sp < num_subspaces; ++sp) {
        acc += table[sp * num_centroids + codes[sp]];
    }
    return acc;
}

#if defined(__x86_64__)
// Gathers 16 table entries per iteration: lane i reads table[(sp+i)*num_centroids +
// codes[sp+i]]. `target("avx512f")` compiles only this function at -mavx512f, so the
// translation unit including this header stays on the baseline ISA otherwise.
[[gnu::target("avx512f")]] inline float table_lookup_sum_avx512(
    const float* table, const code_type* codes, size_t num_subspaces, size_t num_centroids
) {
    const __m512i stride = _mm512_set1_epi32(static_cast<int>(num_centroids));
    const __m512i lane_iota =
        _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    __m512 acc = _mm512_setzero_ps();

    size_t sp = 0;
    for (; sp + 16 <= num_subspaces; sp += 16) {
        __m512i sp_idx =
            _mm512_add_epi32(_mm512_set1_epi32(static_cast<int>(sp)), lane_iota);
        __m128i raw_codes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(codes + sp));
        __m512i code_idx = _mm512_cvtepu8_epi32(raw_codes);
        __m512i flat_idx = _mm512_add_epi32(_mm512_mullo_epi32(sp_idx, stride), code_idx);
        __m512 vals = _mm512_i32gather_ps(flat_idx, table, 4);
        acc = _mm512_add_ps(acc, vals);
    }

    float sum = _mm512_reduce_add_ps(acc);
    for (; sp < num_subspaces; ++sp) {
        sum += table[sp * num_centroids + codes[sp]];
    }
    return sum;
}
#endif

inline float table_lookup_sum(
    const float* table, const code_type* codes, size_t num_subspaces, size_t num_centroids
) {
#if defined(__x86_64__)
    if (svs::detail::avx_runtime_flags.is_avx512f_supported()) {
        return table_lookup_sum_avx512(table, codes, num_subspaces, num_centroids);
    }
#endif
    return table_lookup_sum_scalar(table, codes, num_subspaces, num_centroids);
}

} // namespace detail

/// @brief Parameters controlling per-subspace k-means training.
struct PQTrainingParameters {
    /// Lloyd iterations per subspace.
    size_t num_iterations = 25;
    /// Minibatch size passed to the shared k-means trainer.
    size_t minibatch_size = 1 << 16;
    /// How many whole vectors to sample once, up front, for all subspaces.
    size_t max_training_vectors = 1 << 17;
    /// RNG seed; subspace `i` derives its own stream as `seed + 1 + i`.
    size_t seed = 0xc0ffee;
};

inline constexpr std::string_view pq_codebooks_serialization_schema = "pq_codebooks";
inline constexpr lib::Version pq_codebooks_save_version = lib::Version(0, 0, 0);

/// @brief Trained PQ codebooks: `num_subspaces` groups of up to 256 centroids, each
/// `subspace_width` dimensions wide. Row `subspace * num_centroids + code` of the
/// backing dataset is the centroid for `code` in `subspace`.
class Codebooks {
  public:
    Codebooks() = default;

    Codebooks(data::SimpleData<float> centroids, size_t num_subspaces, size_t num_centroids)
        : centroids_{std::move(centroids)}
        , num_subspaces_{num_subspaces}
        , num_centroids_{num_centroids} {
        if (num_subspaces_ * num_centroids_ != centroids_.size()) {
            throw ANNEXCEPTION(
                "Codebook row count {} does not match num_subspaces ({}) * num_centroids "
                "({})!",
                centroids_.size(),
                num_subspaces_,
                num_centroids_
            );
        }
    }

    size_t num_subspaces() const { return num_subspaces_; }
    size_t num_centroids() const { return num_centroids_; }
    size_t subspace_width() const { return centroids_.dimensions(); }
    size_t dimensions() const { return num_subspaces_ * subspace_width(); }

    std::span<const float> centroid(size_t subspace, code_type code) const {
        return centroids_.get_datum(subspace * num_centroids_ + code);
    }

    /// @brief Build the per-query lookup table used by the asymmetric distance: for each
    /// subspace and centroid, the partial L2 or inner-product contribution of that
    /// centroid against `query`. `table` is resized to `num_subspaces() * num_centroids()`.
    template <typename Distance, typename T>
    void build_table(
        const Distance& distance, std::span<const T> query, std::vector<float>& table
    ) const {
        size_t ns = num_subspaces_;
        size_t nc = num_centroids_;
        size_t w = subspace_width();
        table.resize(ns * nc);

        std::vector<float> qf(w);
        for (size_t sp = 0; sp < ns; ++sp) {
            auto src = query.subspan(sp * w, w);
            std::transform(src.begin(), src.end(), qf.begin(), [](T v) {
                return static_cast<float>(v);
            });
            for (size_t c = 0; c < nc; ++c) {
                table[sp * nc + c] = distance::compute(
                    distance, std::span<const float>(qf), centroid(sp, c)
                );
            }
        }
    }

    static constexpr lib::Version save_version = pq_codebooks_save_version;
    static constexpr std::string_view serialization_schema =
        pq_codebooks_serialization_schema;
    lib::SaveTable save(const lib::SaveContext& ctx) const {
        return lib::SaveTable(
            serialization_schema,
            save_version,
            {SVS_LIST_SAVE_(centroids, ctx),
             {"num_subspaces", lib::save(num_subspaces_)},
             {"num_centroids", lib::save(num_centroids_)}}
        );
    }

    template <typename... Args>
    static Codebooks load(const lib::LoadTable& table, Args&&... args) {
        return Codebooks{
            SVS_LOAD_MEMBER_AT_(table, centroids, std::forward<Args>(args)...),
            lib::load_at<size_t>(table, "num_subspaces"),
            lib::load_at<size_t>(table, "num_centroids")};
    }

    // Single-stream save/load: a Vamana/flat index type-erases over its data type, so
    // every data type must support `save(ostream&)`, not just the directory format above.
    lib::SaveTable metadata() const {
        return lib::SaveTable(
            serialization_schema,
            save_version,
            {{"centroids", lib::detail::exit_hook(centroids_.metadata())},
             {"num_subspaces", lib::save(num_subspaces_)},
             {"num_centroids", lib::save(num_centroids_)}}
        );
    }

    void save(std::ostream& os) const { centroids_.save(os); }

    template <typename... Args>
    static Codebooks
    load(const lib::ContextFreeLoadTable& table, std::istream& is, Args&&... args) {
        return Codebooks{
            SVS_LOAD_MEMBER_AT_(table, centroids, is, std::forward<Args>(args)...),
            lib::load_at<size_t>(table, "num_subspaces"),
            lib::load_at<size_t>(table, "num_centroids")};
    }

  private:
    data::SimpleData<float> centroids_;
    size_t num_subspaces_ = 0;
    size_t num_centroids_ = 0;
};

namespace detail {

// A random sample of whole vectors, reused to train every subspace so subspaces are
// trained against the same rows.
template <data::ImmutableMemoryDataset Dataset, threads::ThreadPool Pool>
data::SimpleData<float> sample_training_set(
    const Dataset& data, size_t num_training, std::mt19937& rng, Pool& threadpool
) {
    std::vector<size_t> ids(num_training);
    return svs::kmeans::make_training_set<float, Dataset, lib::Allocator<float>>(
        data, ids, num_training, rng, threadpool
    );
}

// Train one subspace's codebook: slice the shared sample down to its `width` columns,
// then run the shared Lloyd trainer (always L2, per Jegou et al. 2011: the per-subspace
// quantizer minimizes residual error, independent of the whole-vector metric).
inline void train_subspace(
    const data::SimpleData<float>& sample,
    size_t subspace,
    size_t width,
    size_t num_centroids,
    const PQTrainingParameters& params,
    data::SimpleData<float>& codebook_out
) {
    size_t num_training = sample.size();
    data::SimpleData<float> sub_train{num_training, width};
    for (size_t i = 0; i < num_training; ++i) {
        sub_train.set_datum(i, sample.get_datum(i).subspan(subspace * width, width));
    }

    std::mt19937 local_rng(params.seed + 1 + subspace);
    std::vector<size_t> cids(num_centroids);
    auto inner_pool = threads::as_threadpool(1);
    auto centroids = svs::kmeans::init_centroids<float>(
        sub_train, cids, num_centroids, local_rng, inner_pool
    );

    size_t minibatch = std::min(params.minibatch_size, num_training);
    auto matmul = data::SimpleData<float>{minibatch, num_centroids};
    auto distance = distance::DistanceL2{};
    auto timer = lib::Timer{};
    auto trained_params =
        svs::kmeans::KMeansTrainingParameters{params.num_iterations, minibatch};
    auto trained = svs::kmeans::kmeans_training(
        trained_params, sub_train, distance, centroids, matmul, local_rng, inner_pool, timer
    );

    for (size_t c = 0; c < num_centroids; ++c) {
        codebook_out.set_datum(subspace * num_centroids + c, trained.get_datum(c));
    }
}

} // namespace detail

/// @brief Train PQ codebooks on `data`: `dimensions() / subspace_width` subspaces, each
/// quantized to `num_centroids` centroids (clamped to the training sample size and to
/// `max_centroids_per_subspace`).
template <data::ImmutableMemoryDataset Dataset, threads::ThreadPool Pool>
Codebooks train_codebooks(
    const Dataset& data,
    size_t subspace_width,
    size_t num_centroids,
    Pool& threadpool,
    const PQTrainingParameters& params = {}
) {
    size_t dims = data.dimensions();
    if (subspace_width == 0 || dims % subspace_width != 0) {
        throw ANNEXCEPTION(
            "Dataset dimensionality {} is not a multiple of subspace width {}!",
            dims,
            subspace_width
        );
    }
    num_centroids = std::min(num_centroids, max_centroids_per_subspace);
    size_t num_subspaces = dims / subspace_width;
    size_t num_training = std::min({data.size(), params.max_training_vectors});
    num_centroids = std::min(num_centroids, num_training);
    if (num_centroids == 0) {
        throw ANNEXCEPTION("Cannot train PQ codebooks: no training vectors available!");
    }

    std::mt19937 rng(params.seed);
    auto sample = detail::sample_training_set(data, num_training, rng, threadpool);

    data::SimpleData<float> centroids{num_subspaces * num_centroids, subspace_width};
    threads::parallel_for(
        threadpool,
        threads::StaticPartition{num_subspaces},
        [&](const auto& indices, uint64_t /*tid*/) {
            for (auto sp : indices) {
                detail::train_subspace(
                    sample, sp, subspace_width, num_centroids, params, centroids
                );
            }
        }
    );

    return Codebooks{std::move(centroids), num_subspaces, num_centroids};
}

/// @brief Encode `data` against `codebooks`: for each vector and subspace, the id of the
/// nearest centroid (L2), matching the metric `train_codebooks` trains with.
template <data::ImmutableMemoryDataset Dataset, threads::ThreadPool Pool>
data::SimpleData<code_type>
encode(const Dataset& data, const Codebooks& codebooks, Pool& threadpool) {
    if (data.dimensions() != codebooks.dimensions()) {
        throw ANNEXCEPTION(
            "Dataset dimensionality {} does not match codebook dimensionality {}!",
            data.dimensions(),
            codebooks.dimensions()
        );
    }
    size_t ns = codebooks.num_subspaces();
    size_t w = codebooks.subspace_width();
    size_t nc = codebooks.num_centroids();
    data::SimpleData<code_type> codes{data.size(), ns};

    threads::parallel_for(
        threadpool,
        threads::StaticPartition{data.size()},
        [&](const auto& indices, uint64_t /*tid*/) {
            std::vector<code_type> buffer(ns);
            for (auto i : indices) {
                auto datum = data.get_datum(i);
                for (size_t sp = 0; sp < ns; ++sp) {
                    auto slice = datum.subspan(sp * w, w);
                    float best_dist = std::numeric_limits<float>::max();
                    code_type best = 0;
                    for (size_t c = 0; c < nc; ++c) {
                        float d = distance::compute(
                            distance::DistanceL2{}, slice, codebooks.centroid(sp, c)
                        );
                        if (d < best_dist) {
                            best_dist = d;
                            best = lib::narrow_cast<code_type>(c);
                        }
                    }
                    buffer[sp] = best;
                }
                codes.set_datum(i, buffer);
            }
        }
    );
    return codes;
}

/// @brief Asymmetric distance: builds a per-query lookup table in `fix_argument`, then
/// sums table entries over a code sequence in `compute`. `MetricDistance` is the plain
/// (uncompressed) distance whose per-subspace contribution the table stores.
template <typename MetricDistance> class AsymmetricDistance {
  public:
    using compare = distance::compare_t<MetricDistance>;
    static constexpr bool implicit_broadcast = false;
    static constexpr bool must_fix_argument = true;

    explicit AsymmetricDistance(const Codebooks& codebooks)
        : codebooks_{&codebooks} {}

    AsymmetricDistance shallow_copy() const { return AsymmetricDistance(*codebooks_); }

    template <typename T> void fix_argument(const std::span<T>& query) {
        codebooks_->build_table(MetricDistance{}, std::span<const T>(query), table_);
    }

    template <typename T>
    float compute(const T& codes) const
        requires(lib::is_spanlike_v<T>)
    {
        return detail::table_lookup_sum(
            table_.data(),
            codes.data(),
            codebooks_->num_subspaces(),
            codebooks_->num_centroids()
        );
    }

  private:
    const Codebooks* codebooks_;
    std::vector<float> table_;
};

using PQEuclidean = AsymmetricDistance<distance::DistanceL2>;
using PQInnerProduct = AsymmetricDistance<distance::DistanceIP>;

namespace detail {

template <typename T, typename ElementType> struct AsymmetricFor;
template <typename ElementType> struct AsymmetricFor<distance::DistanceL2, ElementType> {
    using type = PQEuclidean;
};
template <typename ElementType> struct AsymmetricFor<distance::DistanceIP, ElementType> {
    using type = PQInnerProduct;
};

template <typename T, typename = void> struct pq_data_trait : std::false_type {};
template <typename T>
struct pq_data_trait<T, std::void_t<decltype(T::uses_pq_data)>>
    : std::bool_constant<T::uses_pq_data> {};
template <typename T> inline constexpr bool pq_data_trait_v = pq_data_trait<T>::value;

} // namespace detail

template <typename Distance, typename ElementType>
using asymmetric_distance_t = typename detail::AsymmetricFor<Distance, ElementType>::type;

template <typename T>
concept IsPQData = detail::pq_data_trait_v<T>;

/// @brief A reference decoder: reconstructs the fp32 vector a code sequence stands for.
/// Used by Vamana's `reconstruct` extension point, exactly like `scalar::Decompressor`.
class Decoder {
  public:
    explicit Decoder(const Codebooks& codebooks)
        : codebooks_{&codebooks}
        , buffer_(codebooks.dimensions()) {}

    template <typename T> std::span<const float> operator()(const T& codes) {
        size_t w = codebooks_->subspace_width();
        for (size_t sp = 0; sp < codebooks_->num_subspaces(); ++sp) {
            auto centroid = codebooks_->centroid(sp, codes[sp]);
            std::copy(centroid.begin(), centroid.end(), buffer_.begin() + sp * w);
        }
        return lib::as_const_span(buffer_);
    }

  private:
    const Codebooks* codebooks_;
    std::vector<float> buffer_;
};

class DecodeAccessor {
  public:
    template <IsPQData Data>
    explicit DecodeAccessor(const Data& data)
        : decoder_{data.get_codebooks()} {}

    template <IsPQData Data> std::span<const float> operator()(const Data& data, size_t i) {
        return decoder_(data.get_datum(i));
    }

  private:
    Decoder decoder_;
};

inline constexpr std::string_view pq_dataset_serialization_schema = "pq_dataset";
inline constexpr lib::Version pq_dataset_save_version = lib::Version(0, 0, 0);

/// @brief A PQ-compressed dataset: one `code_type` per subspace, plus the shared
/// codebooks. Mirrors `scalar::SQDataset`'s shape (storage type, distance overloads,
/// save/load) so it plugs into the same Vamana and flat extension points.
template <size_t Extent = svs::Dynamic, typename Alloc = lib::Allocator<code_type>>
class PQDataset {
  public:
    constexpr static size_t extent = Extent;
    constexpr static bool uses_pq_data = true;

    using allocator_type = Alloc;
    using element_type = code_type;
    using data_type = data::SimpleData<code_type, Extent, allocator_type>;
    using const_value_type = typename data_type::const_value_type;
    using value_type = typename data_type::value_type;

    using lib_alloc_data_type = PQDataset<Extent, lib::Allocator<code_type>>;
    using lib_blocked_alloc_data_type =
        PQDataset<Extent, data::Blocked<lib::Allocator<code_type>>>;

    PQDataset(data_type codes, Codebooks codebooks)
        : codebooks_{std::move(codebooks)}
        , codes_{std::move(codes)} {}

    size_t size() const { return codes_.size(); }
    size_t dimensions() const { return codebooks_.dimensions(); }
    size_t element_size() const { return sizeof(element_type) * codes_.dimensions(); }

    const Codebooks& get_codebooks() const { return codebooks_; }

    const_value_type get_datum(size_t i) const { return codes_.get_datum(i); }
    value_type get_datum(size_t i) { return codes_.get_datum(i); }

    template <typename U, size_t N> void set_datum(size_t i, std::span<U, N> datum) {
        codes_.set_datum(i, datum);
    }

    std::vector<float> decompress_datum(size_t i) const {
        Decoder decode{codebooks_};
        auto decoded = decode(get_datum(i));
        return std::vector<float>(decoded.begin(), decoded.end());
    }

    DecodeAccessor decompressor() const { return DecodeAccessor{*this}; }

    template <data::ImmutableMemoryDataset Dataset, threads::ThreadPool Pool>
    static PQDataset compress(
        const Dataset& data,
        size_t subspace_width,
        size_t num_centroids,
        Pool& threadpool,
        const allocator_type& allocator = {},
        const PQTrainingParameters& params = {}
    ) {
        auto codebooks =
            train_codebooks(data, subspace_width, num_centroids, threadpool, params);
        auto codes_generic = pq::encode(data, codebooks, threadpool);
        data_type codes{codes_generic.size(), codes_generic.dimensions(), allocator};
        for (size_t i = 0, imax = codes_generic.size(); i < imax; ++i) {
            codes.set_datum(i, codes_generic.get_datum(i));
        }
        return PQDataset{std::move(codes), std::move(codebooks)};
    }

    static constexpr lib::Version save_version = pq_dataset_save_version;
    static constexpr std::string_view serialization_schema =
        pq_dataset_serialization_schema;
    lib::SaveTable save(const lib::SaveContext& ctx) const {
        return lib::SaveTable(
            serialization_schema,
            save_version,
            {SVS_LIST_SAVE_(codes, ctx), SVS_LIST_SAVE_(codebooks, ctx)}
        );
    }

    template <typename... Args>
    static PQDataset load(const lib::LoadTable& table, Args&&... args) {
        return PQDataset{
            SVS_LOAD_MEMBER_AT_(table, codes, std::forward<Args>(args)...),
            SVS_LOAD_MEMBER_AT_(table, codebooks)};
    }

    // Single-stream save/load (required by the type-erased Vamana/flat orchestrators,
    // which call `save(ostream&)` on their data member regardless of whether a given
    // test exercises that path): codes and codebooks' centroids are written back to back,
    // in the same order their metadata nests them in.
    lib::SaveTable metadata() const {
        return lib::SaveTable(
            serialization_schema,
            save_version,
            {{"codes", lib::detail::exit_hook(codes_.metadata())},
             {"codebooks", lib::detail::exit_hook(codebooks_.metadata())}}
        );
    }

    void save(std::ostream& os) const {
        codes_.save(os);
        codebooks_.save(os);
    }

    template <typename... Args>
    static PQDataset
    load(const lib::ContextFreeLoadTable& table, std::istream& is, Args&&... args) {
        return PQDataset{
            SVS_LOAD_MEMBER_AT_(table, codes, is, std::forward<Args>(args)...),
            SVS_LOAD_MEMBER_AT_(table, codebooks, is)};
    }

    void prefetch(size_t i) const { codes_.prefetch(i); }

  private:
    Codebooks codebooks_;
    data_type codes_;
};

/// @brief Adapts an `AsymmetricDistance` for node-to-node comparisons during Vamana
/// build, where both sides are PQ codes rather than a raw query: decodes the left-hand
/// code sequence back to float, then feeds it to the inner distance's own
/// `fix_argument`. Mirrors `scalar::DecompressionAdaptor`.
template <typename Distance> class DecodeAdaptor {
  public:
    using distance_type = Distance;
    using compare = distance::compare_t<distance_type>;
    static constexpr bool implicit_broadcast = false;
    static constexpr bool must_fix_argument = true;

    DecodeAdaptor(distance_type inner, const Codebooks& codebooks)
        : inner_{std::move(inner)}
        , codebooks_{&codebooks}
        , decoded_(codebooks.dimensions()) {}

    DecodeAdaptor shallow_copy() const { return DecodeAdaptor(inner_, *codebooks_); }

    template <typename Left> void fix_argument(Left left) {
        size_t w = codebooks_->subspace_width();
        for (size_t sp = 0, ns = codebooks_->num_subspaces(); sp < ns; ++sp) {
            auto c = codebooks_->centroid(sp, left[sp]);
            std::copy(
                c.begin(), c.end(), decoded_.begin() + lib::narrow_cast<ptrdiff_t>(sp * w)
            );
        }
        inner_.fix_argument(std::span<const float>(decoded_));
    }

    template <typename Right> float compute(const Right& right) const {
        return inner_.compute(right);
    }

  private:
    distance_type inner_;
    const Codebooks* codebooks_;
    std::vector<float> decoded_;
};

template <IsPQData Data, typename Distance>
DecodeAdaptor<AsymmetricDistance<Distance>>
adapt_for_self(const Data& data, const Distance& SVS_UNUSED(distance)) {
    return DecodeAdaptor<AsymmetricDistance<Distance>>(
        AsymmetricDistance<Distance>(data.get_codebooks()), data.get_codebooks()
    );
}

} // namespace pq
} // namespace quantization
} // namespace svs
