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
#include "dispatcher_flat.hpp"

#include "allocator.hpp"
#include "data_builder.hpp"
#include "storage.hpp"
#include "types_support.hpp"

#include <svs/core/data/simple.h>
#include <svs/core/distance.h>
#include <svs/lib/dispatcher.h>
#include <svs/lib/threads/threadpool.h>
#include <svs/orchestrators/exhaustive.h>

#include <filesystem>
#include <istream>
#include <memory>
#include <utility>

namespace svs::c_runtime {

namespace {

template <typename DataBuilder, typename Distance>
svs::Flat build_flat_index(
    svs::data::ConstSimpleDataView<float> src_data,
    DataBuilder builder,
    Distance distance,
    svs::threads::ThreadPoolHandle pool,
    const AllocatorBuilder& allocator_builder
) {
    using value_type = typename DataBuilder::allocator_type::value_type;
    auto data =
        builder.build(std::move(src_data), pool, allocator_builder.build<value_type>());
    return svs::Flat::assemble<float>(std::move(data), distance, std::move(pool));
}

template <typename DataLoader, typename Distance>
svs::Flat load_flat_index(
    const std::filesystem::path& directory,
    DataLoader loader,
    Distance distance,
    svs::threads::ThreadPoolHandle pool,
    const AllocatorBuilder& allocator_builder
) {
    using value_type = typename DataLoader::allocator_type::value_type;
    auto data = loader.load(directory / "data", allocator_builder.build<value_type>());
    return svs::Flat::assemble<float>(std::move(data), distance, std::move(pool));
}

template <typename DataLoader, typename Distance>
svs::Flat load_stream_flat_index(
    std::unique_ptr<std::istream> stream,
    DataLoader SVS_UNUSED(loader),
    Distance distance,
    svs::threads::ThreadPoolHandle pool,
    const AllocatorBuilder& allocator_builder
) {
    using value_type = typename DataLoader::allocator_type::value_type;
    using data_type = typename DataLoader::data_type;
    // svs_c.h lets the caller drop the stream once loading returns. That holds only while
    // assemble copies data out; a view allocator here would leave the index dangling.
    return svs::Flat::assemble<float, data_type>(
        *stream, distance, std::move(pool), allocator_builder.build<value_type>()
    );
}

using CreateIndexDispatcher = svs::lib::Dispatcher<
    svs::Flat,
    IndexSource,
    const Storage*,
    svs::DistanceType,
    svs::threads::ThreadPoolHandle,
    const AllocatorBuilder&>;

const CreateIndexDispatcher& create_flat_index_dispatcher() {
    static const CreateIndexDispatcher dispatcher = [] {
        CreateIndexDispatcher d{};
        auto build_closure = [&d]<typename DataBuilder, typename Distance>() {
            d.register_target(&build_flat_index<DataBuilder, Distance>);
        };
        auto load_closure = [&d]<typename DataLoader, typename Distance>() {
            d.register_target(&load_flat_index<DataLoader, Distance>);
        };
        auto load_stream_closure = [&d]<typename DataLoader, typename Distance>() {
            d.register_target(&load_stream_flat_index<DataLoader, Distance>);
        };

        // LeanVec is left out: AlgorithmFlat::create() rejects it.
        auto for_flat_specializations = [](auto& closure) {
            constexpr auto kind = BlockKind::None;
            for_simple_specializations<kind>(closure);
            for_lvq_specializations<kind>(closure);
            for_sq_specializations<kind>(closure);
        };
        for_flat_specializations(build_closure);
        for_flat_specializations(load_closure);
        for_flat_specializations(load_stream_closure);
        return d;
    }();
    return dispatcher;
}

} // namespace

svs::Flat dispatch_flat_index_create(
    IndexSource source,
    const Storage* storage,
    svs::DistanceType distance_type,
    svs::threads::ThreadPoolHandle pool,
    const AllocatorBuilder& allocator_builder
) {
    return create_flat_index_dispatcher().invoke(
        std::move(source), storage, distance_type, std::move(pool), allocator_builder
    );
}

} // namespace svs::c_runtime
