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

# Compiles probe.cpp against svs_devel with a non-default dispatch surface. No
# distance kernel is compiled, only the probe and the libraries svs_devel links.

cmake_minimum_required(VERSION 3.21)
project(svs_dispatch_surface_probe LANGUAGES CXX)

cmake_path(
    SET probe_surface_file NORMALIZE
    "${CMAKE_CURRENT_LIST_DIR}/../dispatch-surface/valid-reduced.cmake"
)
# Set before add_subdirectory so that this fixture, not the SVS default, seeds the
# cache; a -D still overrides it.
set(SVS_DISPATCH_SURFACE_FILE "${probe_surface_file}"
    CACHE FILEPATH "Declaration of the dispatch surface under test"
)

set(SVS_BUILD_TESTS OFF)
set(SVS_BUILD_BINARIES OFF)
set(SVS_BUILD_EXAMPLES OFF)
add_subdirectory("${CMAKE_CURRENT_LIST_DIR}/../../.." svs EXCLUDE_FROM_ALL)

add_library(dispatch_surface_probe OBJECT probe.cpp)
# svs_devel carries the include paths, including the generated header, without
# pulling in the svs_x86_objects archive that svs::svs would build.
target_link_libraries(dispatch_surface_probe PRIVATE svs_devel)
