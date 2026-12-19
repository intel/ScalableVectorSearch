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

cmake_minimum_required(VERSION 3.21)
project(vamana_experiments LANGUAGES CXX)

set(SVS_SOURCE_DIR "" CACHE PATH "SVS checkout to exercise")
set(RELACY_SOURCE_DIR "" CACHE PATH "Optional Relacy checkout")
set(SVS_BUILD_TESTS OFF CACHE BOOL "")
set(SVS_BUILD_BENCHMARK OFF CACHE BOOL "")
set(SVS_BUILD_BINARIES OFF CACHE BOOL "")
set(SVS_BUILD_EXAMPLES OFF CACHE BOOL "")
set(SVS_EXPERIMENTAL_ENABLE_IVF OFF CACHE BOOL "")
add_subdirectory("${SVS_SOURCE_DIR}" svs EXCLUDE_FROM_ALL)
foreach(model histories reference geometry recovery cleanup-pools)
    add_executable(${model} ${model}.cpp)
    target_link_libraries(${model} PRIVATE svs::svs)
endforeach()
if(RELACY_SOURCE_DIR)
    foreach(model memory vector-publication)
        add_executable(${model} ${model}.cpp)
        target_compile_features(${model} PRIVATE cxx_std_17)
        target_include_directories(${model} PRIVATE "${RELACY_SOURCE_DIR}")
    endforeach()
endif()
