# Copyright 2026 Intel Corporation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

set(TARGET_NAME svs_c_api_test)

# Dynamic index sync tests use threads and require linking with the Threads library
find_package(Threads REQUIRED)

# Check if Catch2 is available
find_package(Catch2 3 QUIET)

if(NOT Catch2_FOUND)
    message(STATUS "Catch2 not found, fetching from GitHub...")
    include(FetchContent)

    # Do wide printing for the console logger for Catch2
    set(CATCH_CONFIG_CONSOLE_WIDTH "100" CACHE STRING "" FORCE)
    set(CATCH_BUILD_TESTING OFF CACHE BOOL "" FORCE)
    set(CATCH_CONFIG_ENABLE_BENCHMARKING OFF CACHE BOOL "" FORCE)
    set(CATCH_CONFIG_FAST_COMPILE OFF CACHE BOOL "" FORCE)
    set(CATCH_CONFIG_PREFIX_ALL ON CACHE BOOL "" FORCE)

    set(PRESET_CMAKE_CXX_STANDARD ${CMAKE_CXX_STANDARD})
    if(DEFINED SVS_CXX_STANDARD)
        set(CMAKE_CXX_STANDARD ${SVS_CXX_STANDARD})
    endif()
    FetchContent_Declare(
        Catch2
        GIT_REPOSITORY https://github.com/catchorg/Catch2.git
        GIT_TAG v3.4.0
    )
    FetchContent_MakeAvailable(Catch2)
    set(CMAKE_CXX_STANDARD ${PRESET_CMAKE_CXX_STANDARD})
endif()

# Define test sources
set(C_API_TEST_SOURCES
    c_api_error.cpp
    c_api_algorithm.cpp
    c_api_storage.cpp
    c_api_search_params.cpp
    c_api_index_builder.cpp
    c_api_index.cpp
    c_api_search_results.cpp
    c_api_index_convert.cpp
    c_api_dynamic_index.cpp
    c_api_logging.cpp
    c_api_dynamic_index_sync.cpp
    c_api_stream.cpp
)

# Create test executable
add_executable(${TARGET_NAME} ${C_API_TEST_SOURCES})

# Global operator new replacement must stay isolated from the other C API tests.
add_executable(svs_c_api_add_exceptions c_api_add_exceptions.cpp)

# Link with C API library, Catch2, and Threads library
target_link_libraries(${TARGET_NAME} PRIVATE
    svs_c_api
    Catch2::Catch2WithMain
    Threads::Threads
)

# Tell the tests which storage backends this build is expected to provide, so
# LVQ/LeanVec assertions are real instead of accepting NOT_IMPLEMENTED.
if(SVS_RUNTIME_ENABLE_LVQ_LEANVEC)
    target_compile_definitions(${TARGET_NAME} PRIVATE SVS_TEST_EXPECT_LVQ_LEANVEC)
    target_compile_definitions(svs_c_api_add_exceptions PRIVATE SVS_TEST_EXPECT_LVQ_LEANVEC)
endif()

if(SVS_ENABLE_OMP)
    target_compile_definitions(${TARGET_NAME} PRIVATE SVS_TEST_EXPECT_OPENMP)
endif()

# Set C++ standard
target_compile_features(${TARGET_NAME} PRIVATE cxx_std_20)
set_target_properties(${TARGET_NAME} PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED ON
    CXX_EXTENSIONS OFF
)

# Add test to CTest
include(CTest)
enable_testing()

# Add Catch2 CMake module path
if(NOT Catch2_FOUND)
    # Catch2 was fetched, use its source directory
    list(APPEND CMAKE_MODULE_PATH ${catch2_SOURCE_DIR}/extras)
else()
    # Catch2 was found via find_package, use its module directory
    list(APPEND CMAKE_MODULE_PATH ${Catch2_DIR})
endif()

include(Catch)
catch_discover_tests(${TARGET_NAME} PROPERTIES LABELS "c_api")

target_link_libraries(svs_c_api_add_exceptions PRIVATE
    svs_c_api Catch2::Catch2WithMain Threads::Threads
)
catch_discover_tests(svs_c_api_add_exceptions PROPERTIES LABELS "c_api")

# Add a custom target to run tests
add_custom_target(run_c_api_test
    COMMAND ${TARGET_NAME}
    COMMAND svs_c_api_add_exceptions
    DEPENDS ${TARGET_NAME} svs_c_api_add_exceptions
    WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
    COMMENT "Running C API tests..."
)
