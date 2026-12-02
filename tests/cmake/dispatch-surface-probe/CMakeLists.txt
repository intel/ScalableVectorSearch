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

# Compiles one translation unit against the include paths of the SVS interface
# target, with a non-default dispatch surface. The library itself is never built.
#
#   cmake -S tests/cmake/dispatch-surface-probe -B build-probe
#   cmake --build build-probe
#
# Pass -DSVS_DISPATCH_SURFACE_FILE=<repo>/cmake/dispatch-surface.cmake to see the
# probe fail against the default surface.

cmake_minimum_required(VERSION 3.21)
project(svs_dispatch_surface_probe LANGUAGES CXX)

# Set before add_subdirectory so that a -D on the command line still wins.
set(SVS_DISPATCH_SURFACE_FILE
    "${CMAKE_CURRENT_LIST_DIR}/../dispatch-surface/valid-reduced.cmake"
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
