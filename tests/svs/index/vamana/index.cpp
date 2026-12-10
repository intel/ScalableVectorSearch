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

// Header under test
#include "svs/index/vamana/index.h"

// Logging
#include "spdlog/sinks/callback_sink.h"
#include "svs/core/logging.h"

// svs
#include "svs/extensions/vamana/scalar.h"
#include "svs/index/vamana/build_params.h"
#include "svs/lib/preprocessor.h"
#include "svs/lib/scopeguard.h"
#include "svs/orchestrators/vamana.h"
#include "svs/quantization/scalar/scalar.h"

// catch2
#include "catch2/catch_template_test_macros.hpp"
#include "catch2/catch_test_macros.hpp"
#include <catch2/catch_approx.hpp>

// tests
#include "tests/utils/filtered_search.h"
#include "tests/utils/generators.h"
#include "tests/utils/test_dataset.h"
#include "tests/utils/utils.h"
#include "tests/utils/vamana_reference.h"

// svsbenchmark
#include "svs-benchmark/benchmark.h"
// stl
#include <algorithm>
#include <functional>
#include <sstream>
#include <string_view>

namespace {

const std::string_view vamana_config_parameters_v0_0_0 = R"(
__schema__ = 'vamana_index_parameters'
__version__ = 'v0.0.0'
alpha = 1.2
construction_window_size = 200
default_search_window_size = 0
entry_point = 9426
max_candidates = 1000
max_out_degree = 128
name = 'vamana config parameters'
visited_set = false
)";

const std::string_view vamana_config_parameters_v0_0_1 = R"(
__schema__ = 'vamana_index_parameters'
__version__ = 'v0.0.1'
alpha = 1.2
construction_window_size = 200
default_search_window_size = 0
entry_point = 9426
max_candidates = 1000
max_out_degree = 128
name = 'vamana config parameters'
use_full_search_history = false
visited_set = false
)";

const std::string_view vamana_config_parameters_v0_0_2 = R"(
__schema__ = 'vamana_index_parameters'
__version__ = 'v0.0.2'
alpha = 1.2
construction_window_size = 200
default_search_window_size = 0
entry_point = 9426
max_candidates = 1000
max_out_degree = 128
name = 'vamana config parameters'
use_full_search_history = false
prune_to = 100
visited_set = false
)";

} // namespace

CATCH_TEST_CASE("Vamana Index Parameters", "[index][vamana]") {
    using VamanaIndexParameters = svs::index::vamana::VamanaIndexParameters;
    CATCH_SECTION("Loading v0.0.0") {
        auto table = toml::parse(vamana_config_parameters_v0_0_0);
        auto p = svs::lib::load<VamanaIndexParameters>(svs::lib::node_view(table));
        auto expected = VamanaIndexParameters(
            9426, {1.2f, 128, 200, 1000, 128, true}, {{0, 0}, false, 4, 1}
        );
        CATCH_REQUIRE(p == expected);
    }

    CATCH_SECTION("Loading v0.0.1") {
        auto table = toml::parse(vamana_config_parameters_v0_0_1);
        auto p = svs::lib::load<VamanaIndexParameters>(svs::lib::node_view(table));

        auto expected = VamanaIndexParameters(
            9426, {1.2f, 128, 200, 1000, 128, false}, {{0, 0}, false, 4, 1}
        );

        CATCH_REQUIRE(p == expected);
    }

    CATCH_SECTION("Loading v0.0.2") {
        auto table = toml::parse(vamana_config_parameters_v0_0_2);
        auto p = svs::lib::load<VamanaIndexParameters>(svs::lib::node_view(table));

        auto expected = VamanaIndexParameters(
            9426, {1.2f, 128, 200, 1000, 100, false}, {{0, 0}, false, 4, 1}
        );

        CATCH_REQUIRE(p == expected);
    }

    CATCH_SECTION("Current version") {
        auto p = VamanaIndexParameters{
            128, {12.4f, 478, 13, 4, 10, false}, {{10, 20}, true, 1, 1}};
        CATCH_REQUIRE(svs::lib::test_self_save_load_context_free(p));
    }
}

CATCH_TEST_CASE("Static VamanaIndex Per-Index Logging", "[logging]") {
    const size_t N = 128;
    using Eltype = float;

    // Vector to store captured log messages
    std::vector<std::string> captured_logs;
    std::vector<std::string> global_captured_logs;

    // Create a callback sink to capture log messages
    auto callback_sink = std::make_shared<spdlog::sinks::callback_sink_mt>(
        [&captured_logs](const spdlog::details::log_msg& msg) {
            captured_logs.emplace_back(msg.payload.data(), msg.payload.size());
        }
    );
    callback_sink->set_level(spdlog::level::trace); // Capture all log levels

    // Create a logger with the callback sink
    auto test_logger = std::make_shared<spdlog::logger>("test_logger", callback_sink);
    test_logger->set_level(spdlog::level::trace);

    auto global_callback_sink = std::make_shared<spdlog::sinks::callback_sink_mt>(
        [&global_captured_logs](const spdlog::details::log_msg& msg) {
            global_captured_logs.emplace_back(msg.payload.data(), msg.payload.size());
        }
    );
    global_callback_sink->set_level(spdlog::level::trace);

    auto original_logger = svs::logging::get();
    original_logger->sinks().push_back(global_callback_sink);
    // The sink captures a local vector: remove it before the vector goes out of scope.
    auto remove_sink = svs::lib::make_scope_guard([&]() noexcept {
        auto& sinks = original_logger->sinks();
        sinks.erase(
            std::remove(sinks.begin(), sinks.end(), global_callback_sink), sinks.end()
        );
    });

    // Create some minimal data
    auto data = svs::data::SimpleData<Eltype, N>::load(test_dataset::data_svs_file());
    auto graph = svs::graphs::SimpleGraph<uint32_t>(data.size(), 64);
    svs::distance::DistanceL2 distance_function;
    uint32_t entry_point = 0;
    auto threadpool = svs::threads::DefaultThreadPool(1);

    // Build the VamanaIndex with the test logger
    svs::index::vamana::VamanaBuildParameters buildParams(1.2, 64, 10, 20, 10, true);
    svs::index::vamana::VamanaIndex index(
        buildParams,
        std::move(graph),
        std::move(data),
        entry_point,
        distance_function,
        std::move(threadpool),
        test_logger
    );

    // Verify the internal log messages
    CATCH_REQUIRE(global_captured_logs.empty());
    CATCH_REQUIRE(captured_logs[0].find("Vamana Build Parameters:") != std::string::npos);
    CATCH_REQUIRE(captured_logs[1].find("Number of syncs:") != std::string::npos);
    CATCH_REQUIRE(captured_logs[2].find("Batch Size:") != std::string::npos);
}

CATCH_TEST_CASE("Vamana Index Memory Usage", "[vamana][index]") {
    const size_t N = 128;
    using Eltype = float;
    const size_t graph_max_degree = 64;
    auto data = svs::data::SimpleData<Eltype, N>::load(test_dataset::data_svs_file());

    auto graph = svs::graphs::SimpleGraph<uint32_t>(data.size(), graph_max_degree);
    svs::distance::DistanceL2 distance_function;
    uint32_t entry_point = 0;
    auto threadpool = svs::threads::DefaultThreadPool(1);

    // Compute the expected allocated bytes directly from each container's own
    // capacity()/element_size() before they are moved into the index, so the test pins
    // the exact value rather than a lower bound.
    const size_t expected_data_bytes = data.capacity() * data.element_size();
    const size_t expected_graph_bytes =
        graph.get_data().capacity() * graph.get_data().element_size();

    svs::index::vamana::VamanaBuildParameters buildParams(
        1.2, graph_max_degree, 10, 20, 10, true
    );
    svs::index::vamana::VamanaIndex index(
        buildParams,
        std::move(graph),
        std::move(data),
        entry_point,
        distance_function,
        std::move(threadpool)
    );

    const size_t expected_metadata_bytes = sizeof(uint32_t);
    const size_t expected_total_bytes =
        expected_data_bytes + expected_graph_bytes + expected_metadata_bytes;

    // Static get_memory_usage() should exactly match the capacity-based bytes implied by
    // the input graph, input data, and one entry-point id.
    const auto breakdown = index.get_memory_breakdown();
    CATCH_REQUIRE(breakdown.graph_bytes == expected_graph_bytes);
    CATCH_REQUIRE(breakdown.data_bytes == expected_data_bytes);
    CATCH_REQUIRE(breakdown.metadata_bytes == expected_metadata_bytes);
    CATCH_REQUIRE(breakdown.total() == expected_total_bytes);
    const size_t usage = index.get_memory_breakdown().total();
    CATCH_REQUIRE(usage == expected_total_bytes);
}

CATCH_TEST_CASE("Vamana Index Save and Load", "[vamana][index][saveload]") {
    const size_t N = 128;
    using Eltype = float;
    auto data = svs::data::SimpleData<Eltype, N>::load(test_dataset::data_svs_file());
    auto data_id_generator = svs_test::make_generator<size_t>(size_t{0}, data.size() - 1);

    auto graph = svs::graphs::SimpleGraph<uint32_t>(data.size(), 64);
    svs::distance::DistanceL2 distance_function;
    uint32_t entry_point = 0;
    auto threadpool = svs::threads::DefaultThreadPool(1);

    // Build the VamanaIndex with the test logger
    svs::index::vamana::VamanaBuildParameters buildParams(1.2, 64, 10, 20, 10, true);
    svs::index::vamana::VamanaIndex index(
        buildParams,
        std::move(graph),
        std::move(data),
        entry_point,
        distance_function,
        std::move(threadpool)
    );

    const size_t NUM_NEIGHBORS = 10;
    auto queries = test_dataset::queries();
    auto query_id_generator =
        svs_test::make_generator<size_t>(size_t{0}, queries.size() - 1);

    auto search_params = svs::index::vamana::VamanaSearchParameters{};
    search_params.buffer_config_ = svs::index::vamana::SearchBufferConfig{NUM_NEIGHBORS};

    auto results = svs::QueryResult<size_t>(queries.size(), NUM_NEIGHBORS);
    index.search(results.view(), queries.cview(), search_params);

    CATCH_SECTION("Load Vamana Index being serialized with intermediate files") {
        std::stringstream stream;
        {
            svs::lib::UniqueTempDirectory tempdir{"svs_vamana_save"};
            const auto config_dir = tempdir.get() / "config";
            const auto graph_dir = tempdir.get() / "graph";
            const auto data_dir = tempdir.get() / "data";
            std::filesystem::create_directories(config_dir);
            std::filesystem::create_directories(graph_dir);
            std::filesystem::create_directories(data_dir);
            index.save(config_dir, graph_dir, data_dir);
            svs::lib::DirectoryArchiver::pack(tempdir, stream);
        }
        {
            using Data_t = svs::data::SimpleData<Eltype, N>;

            auto loaded_index = svs::Vamana::assemble<Eltype, Data_t>(
                stream, distance_function, svs::threads::DefaultThreadPool(1)
            );

            CATCH_REQUIRE(loaded_index.size() == index.size());
            CATCH_REQUIRE(loaded_index.dimensions() == index.dimensions());

            auto loaded_results = svs::QueryResult<size_t>(queries.size(), NUM_NEIGHBORS);

            loaded_index.search(loaded_results.view(), queries.cview(), search_params);
            for (size_t q = 0; q < queries.size(); ++q) {
                for (size_t i = 0; i < NUM_NEIGHBORS; ++i) {
                    CATCH_REQUIRE(loaded_results.index(q, i) == results.index(q, i));
                    CATCH_REQUIRE(
                        loaded_results.distance(q, i) ==
                        Catch::Approx(results.distance(q, i)).epsilon(1e-5)
                    );
                }
            }
        }
    }

    CATCH_SECTION("Load Vamana Index being serialized natively to stream") {
        std::stringstream stream;
        index.save(stream);

        {
            using Data_t = svs::data::SimpleData<Eltype, N>;

            auto loaded_index = svs::Vamana::assemble<Eltype, Data_t>(
                stream, distance_function, svs::threads::DefaultThreadPool(1)
            );

            CATCH_REQUIRE(loaded_index.size() == index.size());
            CATCH_REQUIRE(loaded_index.dimensions() == index.dimensions());

            auto loaded_results = svs::QueryResult<size_t>(queries.size(), NUM_NEIGHBORS);

            loaded_index.search(loaded_results.view(), queries.cview(), search_params);
            for (size_t q = 0; q < queries.size(); ++q) {
                for (size_t i = 0; i < NUM_NEIGHBORS; ++i) {
                    CATCH_REQUIRE(loaded_results.index(q, i) == results.index(q, i));
                    CATCH_REQUIRE(
                        loaded_results.distance(q, i) ==
                        Catch::Approx(results.distance(q, i)).epsilon(1e-5)
                    );
                }
            }
        }
    }

    CATCH_SECTION("Load with pointing to in-memory stream buffer") {
        // We will load the Vamana index's data as a SimpleDataView directly from the
        // stream, without copying.
        using ViewData_t =
            svs::data::SimpleData<Eltype, N, svs::io::MemoryStreamAllocator<Eltype>>;
        using Graph_t =
            svs::graphs::SimpleGraph<uint32_t, svs::io::MemoryStreamAllocator<uint32_t>>;

        // Save the full index to a stringstream.
        auto ss = std::stringstream{};
        index.save(ss);

        // Load the Vamana index from the stream.
        ss.seekg(0);
        auto loaded_index = svs::Vamana::assemble<float, ViewData_t>(
            ss, distance_function, svs::threads::DefaultThreadPool(1)
        );

        CATCH_REQUIRE(loaded_index.size() == index.size());
        CATCH_REQUIRE(loaded_index.dimensions() == index.dimensions());

        auto loaded_results = svs::QueryResult<size_t>(queries.size(), NUM_NEIGHBORS);

        loaded_index.search(loaded_results.view(), queries.cview(), search_params);
        for (size_t q = 0; q < queries.size(); ++q) {
            for (size_t i = 0; i < NUM_NEIGHBORS; ++i) {
                CATCH_REQUIRE(loaded_results.index(q, i) == results.index(q, i));
                CATCH_REQUIRE(
                    loaded_results.distance(q, i) ==
                    Catch::Approx(results.distance(q, i)).epsilon(1e-5)
                );
            }
        }

        // We cannot extract the pointer to the FlatIndex's internal data directly.
        // To validate if the loaded Flat index is zero-copy,
        // we will load a separate SimpleDataView, modify the view's data and check if it
        // reflects in the loaded index's data. Load a SimpleDataView (zero-copy): its data_
        // must point into ss's buffer. We should follow the stream layout written by
        // Vamana::assemble:
        ss.seekg(0);
        // First: load deserializer.
        auto deserializer = svs::lib::detail::Deserializer::build(ss);
        CATCH_REQUIRE(deserializer.is_native());
        // Following svs::index::vamana::auto_assemble():
        // Second: load config parameters (not strictly necessary to validate the view
        // loading, but good to check that we can load the parameters as expected).
        auto config_parameters =
            svs::lib::load_from_stream<svs::index::vamana::VamanaIndexParameters>(ss);
        CATCH_REQUIRE(config_parameters.build_parameters == buildParams);
        // Third: load vectors data
        auto view = svs::lib::load_from_stream<ViewData_t>(ss);
        CATCH_REQUIRE(view.size() == index.size());
        CATCH_REQUIRE(view.dimensions() == index.dimensions());
        // Fourth: load graph (also not strictly necessary, but good to check that we can
        // load the graph as expected).
        auto graph = svs::lib::load_from_stream<Graph_t>(ss);
        CATCH_REQUIRE(graph.n_nodes() == index.size());

        // Check if view's data pointer points into the stringstream's internal buffer
        // (i.e., zero-copy).
        CATCH_REQUIRE(view.data() > svs::io::begin_ptr<float>(ss));
        CATCH_REQUIRE(view.data() < svs::io::end_ptr<float>(ss));
        // Now update the view's data and check if it reflects in the loaded index (since it
        // should be zero-copy). For that we will copy a vector from queries into the view's
        // data and check if the get_distance() result changes accordingly.

        // Randomly select a data point to modify.
        auto data_index = svs_test::generate(data_id_generator);
        // Randomly select a query to test against.
        auto query_index = svs_test::generate(query_id_generator);
        auto original_distance =
            loaded_index.get_distance(data_index, queries.get_datum(query_index));
        // Verify that original distance is correct before modification.
        CATCH_REQUIRE(
            original_distance == Catch::Approx(svs::distance::compute(
                                                   distance_function,
                                                   view.get_datum(data_index),
                                                   queries.get_datum(query_index)
                                               ))
                                     .epsilon(1e-5)
        );
        // Modify the view's data by copying a query vector into it.
        view.set_datum(data_index, queries.get_datum(query_index));
        // Now the distance from the modified data point to the query should be zero (or
        // very close to zero due to floating point precision), since we copied the query
        // vector into the data point.
        auto modified_distance =
            loaded_index.get_distance(data_index, queries.get_datum(query_index));
        CATCH_REQUIRE(modified_distance == Catch::Approx(0.0).epsilon(1e-5));
    }

    CATCH_SECTION("Load view with explicit stream-bound allocator") {
        using ViewData_t =
            svs::data::SimpleData<Eltype, N, svs::io::MemoryStreamAllocator<Eltype>>;

        // Save the full index to a stringstream.
        auto ss = std::stringstream{};
        index.save(ss);

        // Load the Vamana index from the stream, passing the allocator explicitly.
        ss.seekg(0);
        auto loaded_index = svs::Vamana::assemble<float, ViewData_t>(
            ss,
            distance_function,
            svs::threads::DefaultThreadPool(1),
            svs::io::MemoryStreamAllocator<Eltype>{ss}
        );

        CATCH_REQUIRE(loaded_index.size() == index.size());
        CATCH_REQUIRE(loaded_index.dimensions() == index.dimensions());
    }

    CATCH_SECTION("Load view from directory archive throws") {
        using ViewData_t =
            svs::data::SimpleData<Eltype, N, svs::io::MemoryStreamAllocator<Eltype>>;

        std::stringstream ss;
        {
            svs::lib::UniqueTempDirectory tempdir{"svs_vamana_save"};
            const auto config_dir = tempdir.get() / "config";
            const auto graph_dir = tempdir.get() / "graph";
            const auto data_dir = tempdir.get() / "data";
            std::filesystem::create_directories(config_dir);
            std::filesystem::create_directories(graph_dir);
            std::filesystem::create_directories(data_dir);
            index.save(config_dir, graph_dir, data_dir);
            svs::lib::DirectoryArchiver::pack(tempdir, ss);
        }

        // A directory archive cannot back a view-backed Data; assemble must throw.
        CATCH_REQUIRE_THROWS_AS(
            (svs::Vamana::assemble<float, ViewData_t>(
                ss, distance_function, svs::threads::DefaultThreadPool(1)
            )),
            svs::ANNException
        );
    }

    CATCH_SECTION("Load with SimpleDataView pointing to memory mapped file") {
        // We will load the Vamana index's data as a SimpleDataView directly from the
        // stream, without copying.
        using ViewData_t =
            svs::data::SimpleData<Eltype, N, svs::io::MemoryStreamAllocator<Eltype>>;
        using Graph_t =
            svs::graphs::SimpleGraph<uint32_t, svs::io::MemoryStreamAllocator<uint32_t>>;

        // Save the full index to a file
        svs::lib::UniqueTempDirectory tempdir{"svs_flat_save"};
        auto index_path = tempdir.get() / "index.bin";
        auto os = std::ofstream{index_path, std::ios::binary};
        index.save(os);
        os.close();

        auto index_is = svs::io::mmstream(index_path);

        // Load the Vamana index from the stream.
        auto loaded_index = svs::Vamana::assemble<float, ViewData_t>(
            index_is, distance_function, svs::threads::DefaultThreadPool(1)
        );

        CATCH_REQUIRE(loaded_index.size() == index.size());
        CATCH_REQUIRE(loaded_index.dimensions() == index.dimensions());

        auto loaded_results = svs::QueryResult<size_t>(queries.size(), NUM_NEIGHBORS);

        loaded_index.search(loaded_results.view(), queries.cview(), search_params);
        for (size_t q = 0; q < queries.size(); ++q) {
            for (size_t i = 0; i < NUM_NEIGHBORS; ++i) {
                CATCH_REQUIRE(loaded_results.index(q, i) == results.index(q, i));
                CATCH_REQUIRE(
                    loaded_results.distance(q, i) ==
                    Catch::Approx(results.distance(q, i)).epsilon(1e-5)
                );
            }
        }

        // We cannot extract the pointer to the FlatIndex's internal data directly.
        // To validate if the loaded Flat index is zero-copy,
        // we will load a separate SimpleDataView, modify the view's data and check if it
        // reflects in the loaded index's data. Load a SimpleDataView (zero-copy): its data_
        // must point into ss's buffer. We should follow the stream layout written by
        // Vamana::assemble:
        auto view_is = svs::io::mmstream(index_path);
        // First: load deserializer.
        auto deserializer = svs::lib::detail::Deserializer::build(view_is);
        CATCH_REQUIRE(deserializer.is_native());
        // Following svs::index::vamana::auto_assemble():
        // Second: load config parameters (not strictly necessary to validate the view
        // loading, but good to check that we can load the parameters as expected).
        auto config_parameters =
            svs::lib::load_from_stream<svs::index::vamana::VamanaIndexParameters>(view_is);
        CATCH_REQUIRE(config_parameters.build_parameters == buildParams);
        // Third: load vectors data
        auto view = svs::lib::load_from_stream<ViewData_t>(view_is);
        CATCH_REQUIRE(view.size() == index.size());
        CATCH_REQUIRE(view.dimensions() == index.dimensions());
        // Fourth: load graph (also not strictly necessary, but good to check that we can
        // load the graph as expected).
        auto graph = svs::lib::load_from_stream<Graph_t>(view_is);
        CATCH_REQUIRE(graph.n_nodes() == index.size());

        // Check if view's data pointer points into the stringstream's internal buffer
        // (i.e., zero-copy).
        CATCH_REQUIRE(view.data() > svs::io::begin_ptr<float>(view_is));
        CATCH_REQUIRE(view.data() < svs::io::end_ptr<float>(view_is));
        // Now update the view's data and check if it reflects in the loaded index (since it
        // should be zero-copy). For that we will copy a vector from queries into the view's
        // data and check if the get_distance() result changes accordingly.

        // Randomly select a data point to modify.
        auto data_index = svs_test::generate(data_id_generator);
        // Randomly select a query to test against.
        auto query_index = svs_test::generate(query_id_generator);
        auto original_distance =
            loaded_index.get_distance(data_index, queries.get_datum(query_index));
        // Verify that original distance is correct before modification.
        CATCH_REQUIRE(
            original_distance == Catch::Approx(svs::distance::compute(
                                                   distance_function,
                                                   view.get_datum(data_index),
                                                   queries.get_datum(query_index)
                                               ))
                                     .epsilon(1e-5)
        );
        // Modify the view's data by copying a query vector into it.
        view.set_datum(data_index, queries.get_datum(query_index));
        // Now the distance from the modified data point to the query should be zero (or
        // very close to zero due to floating point precision), since we copied the query
        // vector into the data point.
        auto modified_distance =
            loaded_index.get_distance(data_index, queries.get_datum(query_index));
        CATCH_REQUIRE(modified_distance == Catch::Approx(0.0).epsilon(1e-5));
    }
}

CATCH_TEST_CASE("Vamana Index Default Parameters", "[long][parameter][vamana]") {
    using Catch::Approx;
    std::filesystem::path data_path = test_dataset::data_svs_file();

    CATCH_SECTION("L2 Distance Defaults") {
        auto expected_result = test_dataset::vamana::expected_build_results(
            svs::L2, svsbenchmark::Uncompressed(svs::DataType::float32)
        );
        auto build_params = expected_result.build_parameters_.value();
        auto data_loader = svs::data::SimpleData<float>::load(data_path);
        svs::Vamana index = svs::Vamana::build<float>(build_params, data_loader, svs::L2);
        CATCH_REQUIRE(index.get_alpha() == Approx(svs::VAMANA_ALPHA_MINIMIZE_DEFAULT));
    }

    CATCH_SECTION("MIP Distance Defaults") {
        auto expected_result = test_dataset::vamana::expected_build_results(
            svs::MIP, svsbenchmark::Uncompressed(svs::DataType::float32)
        );
        auto build_params = expected_result.build_parameters_.value();
        auto data_loader = svs::data::SimpleData<float>::load(data_path);
        svs::Vamana index = svs::Vamana::build<float>(build_params, data_loader, svs::MIP);
        CATCH_REQUIRE(index.get_alpha() == Approx(svs::VAMANA_ALPHA_MAXIMIZE_DEFAULT));
    }

    CATCH_SECTION("Invalid Alpha for L2") {
        auto expected_result = test_dataset::vamana::expected_build_results(
            svs::L2, svsbenchmark::Uncompressed(svs::DataType::float32)
        );
        auto build_params = expected_result.build_parameters_.value();
        build_params.alpha = 0.8f;
        auto data_loader = svs::data::SimpleData<float>::load(data_path);
        CATCH_REQUIRE_THROWS_WITH(
            svs::Vamana::build<float>(build_params, data_loader, svs::L2),
            "For L2 distance, alpha must be >= 1.0"
        );
    }

    CATCH_SECTION("Invalid Alpha for MIP") {
        auto expected_result = test_dataset::vamana::expected_build_results(
            svs::MIP, svsbenchmark::Uncompressed(svs::DataType::float32)
        );
        auto build_params = expected_result.build_parameters_.value();
        build_params.alpha = 1.2f;
        auto data_loader = svs::data::SimpleData<float>::load(data_path);
        CATCH_REQUIRE_THROWS_WITH(
            svs::Vamana::build<float>(build_params, data_loader, svs::MIP),
            "For MIP/Cosine distance, alpha must be <= 1.0"
        );
    }

    CATCH_SECTION("Invalid prune_to > graph_max_degree") {
        auto expected_result = test_dataset::vamana::expected_build_results(
            svs::L2, svsbenchmark::Uncompressed(svs::DataType::float32)
        );
        auto build_params = expected_result.build_parameters_.value();
        build_params.prune_to = build_params.graph_max_degree + 10;
        auto data_loader = svs::data::SimpleData<float>::load(data_path);
        CATCH_REQUIRE_THROWS_WITH(
            svs::Vamana::build<float>(build_params, data_loader, svs::L2),
            "prune_to must be <= graph_max_degree"
        );
    }

    CATCH_SECTION("L2 Distance Empty Params") {
        svs::index::vamana::VamanaBuildParameters empty_params;
        auto data_loader = svs::data::SimpleData<float>::load(data_path);
        svs::Vamana index = svs::Vamana::build<float>(empty_params, data_loader, svs::L2);
        CATCH_REQUIRE(index.get_alpha() == Approx(svs::VAMANA_ALPHA_MINIMIZE_DEFAULT));
        CATCH_REQUIRE(index.get_graph_max_degree() == svs::VAMANA_GRAPH_MAX_DEGREE_DEFAULT);
        CATCH_REQUIRE(index.get_prune_to() == svs::VAMANA_GRAPH_MAX_DEGREE_DEFAULT - 4);
        CATCH_REQUIRE(
            index.get_construction_window_size() == svs::VAMANA_WINDOW_SIZE_DEFAULT
        );
        CATCH_REQUIRE(index.get_max_candidates() == 3 * svs::VAMANA_WINDOW_SIZE_DEFAULT);
        CATCH_REQUIRE(
            index.get_full_search_history() == svs::VAMANA_USE_FULL_SEARCH_HISTORY_DEFAULT
        );
    }
}

CATCH_TEST_CASE("Vamana Index Save and Load SQ", "[vamana][index][saveload][scalar]") {
    using namespace svs::quantization::scalar;

    const size_t N = 128;
    using Eltype = std::int8_t;
    using Data_t = SQDataset<Eltype>;
    using ViewData_t =
        SQDataset<Eltype, svs::Dynamic, svs::io::MemoryStreamAllocator<Eltype>>;
    using ViewGraph_t =
        svs::graphs::SimpleGraph<uint32_t, svs::io::MemoryStreamAllocator<uint32_t>>;

    auto data = Data_t::compress(
        svs::data::SimpleData<Eltype, N>::load(test_dataset::data_svs_file())
    );
    auto data_id_generator = svs_test::make_generator<size_t>(size_t{0}, data.size() - 1);

    svs::distance::DistanceL2 distance_function;
    auto threadpool = svs::threads::DefaultThreadPool(1);

    // Build the VamanaIndex with the test logger
    svs::index::vamana::VamanaBuildParameters buildParams(1.2, 64, 10, 20, 10, true);
    auto index = svs::Vamana::build<float>(
        buildParams, std::move(data), distance_function, std::move(threadpool)
    );

    const size_t NUM_NEIGHBORS = 10;
    auto queries = test_dataset::queries();
    auto query_id_generator =
        svs_test::make_generator<size_t>(size_t{0}, queries.size() - 1);

    auto search_params = svs::index::vamana::VamanaSearchParameters{};
    search_params.buffer_config_ = svs::index::vamana::SearchBufferConfig{NUM_NEIGHBORS};

    auto results = svs::QueryResult<size_t>(queries.size(), NUM_NEIGHBORS);
    index.search(results.view(), queries.cview(), search_params);

    CATCH_SECTION("Load with SQ pointing to in-memory stream buffer") {
        // We will load the Vamana index's data as a SQDataset 'view' directly from the
        // stream, without copying.
        // Save the full index to a stringstream.
        auto ss = std::stringstream{};
        index.save(ss);

        // Load the Vamana index from the stream.
        ss.seekg(0);
        auto loaded_index = svs::Vamana::assemble<float, ViewData_t>(
            ss, distance_function, svs::threads::DefaultThreadPool(1)
        );

        CATCH_REQUIRE(loaded_index.size() == index.size());
        CATCH_REQUIRE(loaded_index.dimensions() == index.dimensions());

        auto loaded_results = svs::QueryResult<size_t>(queries.size(), NUM_NEIGHBORS);

        loaded_index.search(loaded_results.view(), queries.cview(), search_params);
        for (size_t q = 0; q < queries.size(); ++q) {
            for (size_t i = 0; i < NUM_NEIGHBORS; ++i) {
                CATCH_REQUIRE(loaded_results.index(q, i) == results.index(q, i));
                CATCH_REQUIRE(
                    loaded_results.distance(q, i) ==
                    Catch::Approx(results.distance(q, i)).epsilon(1e-5)
                );
            }
        }

        // We cannot extract the pointer to the FlatIndex's internal data directly.
        // To validate if the loaded Flat index is zero-copy,
        // we will load a separate SimpleDataView, modify the view's data and check if it
        // reflects in the loaded index's data. Load a SimpleDataView (zero-copy): its data_
        // must point into ss's buffer. We should follow the stream layout written by
        // Vamana::assemble:
        ss.seekg(0);
        // First: load deserializer.
        auto deserializer = svs::lib::detail::Deserializer::build(ss);
        CATCH_REQUIRE(deserializer.is_native());
        // Following svs::index::vamana::auto_assemble():
        // Second: load config parameters (not strictly necessary to validate the view
        // loading, but good to check that we can load the parameters as expected).
        auto config_parameters =
            svs::lib::load_from_stream<svs::index::vamana::VamanaIndexParameters>(ss);
        CATCH_REQUIRE(config_parameters.build_parameters == buildParams);
        // Third: load vectors data
        auto view = svs::lib::load_from_stream<ViewData_t>(ss);
        CATCH_REQUIRE(view.size() == index.size());
        CATCH_REQUIRE(view.dimensions() == index.dimensions());
        // Fourth: load graph (also not strictly necessary, but good to check that we can
        // load the graph as expected).
        auto graph = svs::lib::load_from_stream<ViewGraph_t>(ss);
        CATCH_REQUIRE(graph.n_nodes() == index.size());

        // Check if view's data pointer points into the stringstream's internal buffer
        // (i.e., zero-copy).
        CATCH_REQUIRE(view.get_datum(0).data() > svs::io::begin_ptr<Eltype>(ss));
        CATCH_REQUIRE(view.get_datum(0).data() < svs::io::end_ptr<Eltype>(ss));
        // Now update the view's data and check if it reflects in the loaded index (since it
        // should be zero-copy). For that we will copy a vector from queries into the view's
        // data and check if the get_distance() result changes accordingly.

        // Randomly select a data point to modify.
        auto data_index = svs_test::generate(data_id_generator);
        // Randomly select a query to test against.
        auto query_index = svs_test::generate(query_id_generator);
        auto original_distance =
            loaded_index.get_distance(data_index, queries.get_datum(query_index));
        // Verify that original distance is correct before modification.
        CATCH_REQUIRE(
            original_distance ==
            Catch::Approx(
                svs::index::vamana::extensions::get_distance_ext(
                    view, distance_function, data_index, queries.get_datum(query_index)
                )
            )
                .epsilon(1e-5)
        );
        // Modify the view's data by copying a query vector into it.
        view.set_datum(data_index, queries.get_datum(query_index));
        // Now the distance from the modified data point to the query should be zero (or
        // very close to zero due to floating point precision), since we copied the query
        // vector into the data point.
        auto modified_distance =
            loaded_index.get_distance(data_index, queries.get_datum(query_index));
        CATCH_REQUIRE(modified_distance == Catch::Approx(0.0).epsilon(1e-5));
    }
}

CATCH_TEST_CASE("Vamana Index Bugcheck and Regression", "[vamana][index][regression]") {
    // This test case is intended to catch any unexpected behavior or crashes in the Vamana
    // index.
    using namespace svs;
    using namespace svs::index::vamana;

    // Regression: nodes built in the same batch must not become unreachable.
    //
    // The data is points evenly spaced on the line x == y, with the query at the
    // first point, so the expected neighbors are ids 0..k-1.
    //
    // The graph is built in batches. Nodes in one batch search a graph that doesn't
    // contain each other yet, so each one links only to the nearest node the search can
    // already reach (a "hub"), never to each other. The hub then receives a back-edge
    // from every node in the batch. If that exceeds `graph_max_degree`, the hub is
    // pruned, and on collinear data the pruning keeps only its one or two closest
    // neighbors on each side. The other batch nodes lose their only incoming edges.
    // Greedy search can never reach them afterwards, so the second build pass can't
    // reconnect them either. Search then stops at a local minimum and misses the true
    // nearest neighbors (e.g. returns 8, 19, 20, ... instead of 0, 1, 2, ...).
    //
    // Whether a given (graph_max_degree, index_size) fails depended on where batch
    // boundaries fell. Fixed by starting construction with small batches that double in
    // size, so early nodes can see each other.
    CATCH_SECTION("Same-batch nodes stay reachable after hub pruning") {
        auto build_and_search = [](size_t graph_max_degree, size_t index_size) -> bool {
            svs::DistanceL2 distance_function;
            float alpha = 1.2;
            size_t window_size = 128;
            size_t dim = 2;
            size_t num_threads = 4;
            size_t k = 12;

            VamanaBuildParameters build_params;
            build_params.alpha = alpha;
            build_params.graph_max_degree = graph_max_degree;
            build_params.window_size = window_size;

            auto data = svs::data::SimpleData<float>(index_size, dim);
            for (size_t i = 0; i < index_size; i++) {
                std::vector<float> datum(dim, static_cast<float>(i + 1));
                data.set_datum(i, datum);
            }

            auto index = svs::index::vamana::auto_build(
                build_params, data, distance_function, num_threads
            );

            std::vector<float> query(dim, 1.0f);
            svs::data::ConstSimpleDataView<float> query_view(query.data(), 1, dim);
            QueryResult<size_t> result{1, k};
            auto sp = index.get_search_parameters();
            index.search(result.view(), query_view, sp);

            CATCH_REQUIRE(result.n_queries() == 1);
            CATCH_REQUIRE(result.n_neighbors() == k);

            for (size_t i = 0; i < k; ++i) {
                if (result.index(0, i) != i) {
                    // Report test failure but continue running
                    CATCH_CHECK(result.index(0, i) == i);
                    return false;
                }
            }
            return true;
        };

        CATCH_CHECK(build_and_search(16, 512));
        CATCH_CHECK(build_and_search(16, 1024));
        CATCH_CHECK(build_and_search(32, 1024));
        CATCH_CHECK(build_and_search(32, 1536));
        CATCH_CHECK(build_and_search(64, 1536));
        CATCH_CHECK(build_and_search(64, 3072));
    }
}

CATCH_TEMPLATE_TEST_CASE(
    "Static VamanaIndex Range Search",
    "[vamana][index][range]",
    svs::distance::DistanceL2,
    svs::distance::DistanceIP
) {
    using Distance = TestType;
    using RangeResults = svs::RangeQueryResult<size_t>;
    const size_t num_threads = 2;

    // Enough queries for each search thread to get a batch of its own.
    auto reference = svs_test::FilteredSearchReference<Distance>(64);
    const auto& queries = reference.queries();
    const auto parameters = reference.range_build_parameters();
    auto search_parameters = svs::index::vamana::VamanaSearchParameters{};

    CATCH_SECTION("Index") {
        auto index = svs::index::vamana::auto_build(
            parameters, test_dataset::data_f32(), Distance(), num_threads
        );
        auto search = [&](float radius,
                          svs::index::vamana::SearchBufferConfig buffer_config,
                          size_t max_results,
                          const auto& cancel,
                          const auto& filter) {
            search_parameters.buffer_config_ = buffer_config;
            auto results = RangeResults{};
            const bool completed = index.range_search(
                results,
                queries.cview(),
                radius,
                max_results,
                search_parameters,
                cancel,
                filter
            );
            return std::make_pair(std::move(results), completed);
        };
        svs_test::check_range_search(reference, search);
    }

    CATCH_SECTION("Orchestrator") {
        auto index = svs::Vamana::build<float>(
            parameters, test_dataset::data_f32(), Distance(), num_threads
        );
        auto search = [&](float radius,
                          svs::index::vamana::SearchBufferConfig buffer_config,
                          size_t max_results,
                          const svs::lib::DefaultPredicate& cancel,
                          const std::function<bool(size_t)>& filter) {
            search_parameters.buffer_config_ = buffer_config;
            auto results = RangeResults{};
            const bool completed = index.range_search(
                results,
                queries.cview(),
                radius,
                max_results,
                search_parameters,
                cancel,
                filter
            );
            return std::make_pair(std::move(results), completed);
        };
        svs_test::check_range_search(reference, search);

        // Without a filter and a cancel predicate.
        search_parameters.buffer_config_ = svs::index::vamana::SearchBufferConfig{100};
        const size_t unlimited = svs::index::vamana::no_result_limit;
        const float radius = reference.radius_for(200);
        const auto unfiltered = svs::index::vamana::AcceptAll{};
        auto results = RangeResults{};
        CATCH_REQUIRE(index.range_search(
            results, queries.cview(), radius, unlimited, search_parameters
        ));
        CATCH_REQUIRE(
            reference.check_range(results, radius, unfiltered) > reference.min_range_recall
        );

        // The index was built for float queries only.
        auto bytes = svs::data::SimpleData<uint8_t>(queries.size(), queries.dimensions());
        CATCH_REQUIRE_THROWS_AS(
            index.range_search(
                results, bytes.cview(), radius, unlimited, search_parameters
            ),
            svs::ANNException
        );
    }
}

CATCH_TEMPLATE_TEST_CASE(
    "Static VamanaIndex Filtered Search",
    "[vamana][index][filtered]",
    svs::distance::DistanceL2,
    svs::distance::DistanceIP
) {
    using Distance = TestType;
    const size_t num_threads = 2;
    const size_t num_neighbors = 10;

    // Enough queries for each search thread to get a batch of its own.
    auto reference = svs_test::FilteredSearchReference<Distance>(64);
    const auto& queries = reference.queries();
    const auto parameters = reference.build_parameters();
    auto search_parameters = svs::index::vamana::VamanaSearchParameters{};
    search_parameters.buffer_config_ = svs::index::vamana::SearchBufferConfig{100};
    auto unfiltered = svs::QueryResult<size_t>(queries.size(), num_neighbors);

    CATCH_SECTION("Index") {
        auto index = svs::index::vamana::auto_build(
            parameters, test_dataset::data_f32(), Distance(), num_threads
        );
        auto search = [&](const auto& filter) {
            auto results = svs::QueryResult<size_t>(queries.size(), num_neighbors);
            index.search(
                results.view(),
                queries.cview(),
                search_parameters,
                svs::lib::ReturnsFalseType{},
                filter
            );
            return results;
        };
        index.search(unfiltered.view(), queries.cview(), search_parameters);
        svs_test::check_filtered_search(reference, search, unfiltered);

        auto cancelled_search = [&](const auto& cancel, const auto& filter) {
            auto results = svs::QueryResult<size_t>(queries.size(), num_neighbors);
            const bool completed = index.search(
                results.view(), queries.cview(), search_parameters, cancel, filter
            );
            return std::make_pair(std::move(results), completed);
        };
        svs_test::check_cancelled_search(reference, cancelled_search);
    }

    CATCH_SECTION("Orchestrator") {
        auto index = svs::Vamana::build<float>(
            parameters, test_dataset::data_f32(), Distance(), num_threads
        );
        auto search = [&](const std::function<bool(size_t)>& filter) {
            auto results = svs::QueryResult<size_t>(queries.size(), num_neighbors);
            index.filtered_search(
                results.view(),
                queries.cview(),
                search_parameters,
                svs::lib::ReturnsFalseType{},
                filter
            );
            return results;
        };
        index.search(unfiltered.view(), queries.cview(), search_parameters);
        svs_test::check_filtered_search(reference, search, unfiltered);

        auto cancelled_search = [&](const svs::lib::DefaultPredicate& cancel,
                                    const std::function<bool(size_t)>& filter) {
            auto results = svs::QueryResult<size_t>(queries.size(), num_neighbors);
            const bool completed = index.filtered_search(
                results.view(), queries.cview(), search_parameters, cancel, filter
            );
            return std::make_pair(std::move(results), completed);
        };
        svs_test::check_cancelled_search(reference, cancelled_search);

        // The index was built for float queries only.
        auto results = svs::QueryResult<size_t>(queries.size(), num_neighbors);
        auto bytes = svs::data::SimpleData<uint8_t>(queries.size(), queries.dimensions());
        CATCH_REQUIRE_THROWS_AS(
            index.filtered_search(
                results.view(),
                bytes.cview(),
                search_parameters,
                svs::lib::ReturnsFalseType{},
                [](size_t) { return true; }
            ),
            svs::ANNException
        );
    }
}
