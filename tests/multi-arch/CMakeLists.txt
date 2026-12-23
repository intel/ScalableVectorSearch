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

# Checks of the per-ISA objects that cmake/multi-arch.cmake builds from the dispatch surface.

# Compiled like a consumer of the headers; its undefined symbols name the dispatched kernels.
add_library(isa_kernel_refs OBJECT isa_kernel_refs.cpp)
target_link_libraries(
    isa_kernel_refs PRIVATE svs::svs svs_compile_options svs_x86_options_base
)

if(CMAKE_NM)
    set(svs_nm "${CMAKE_NM}")
else()
    find_program(svs_nm NAMES nm llvm-nm)
endif()

# Without optimization, generic inline helpers stay out of line in every per-ISA object.
if(NOT svs_nm)
    message(STATUS "nm not found; skipping the per-ISA weak-symbol test")
elseif(CMAKE_BUILD_TYPE MATCHES "^(Release|RelWithDebInfo|MinSizeRel)$")
    set(isa_objects)
    foreach(target IN LISTS SVS_X86_OBJECT_TARGETS)
        list(APPEND isa_objects "$<TARGET_OBJECTS:${target}>")
    endforeach()
    add_test(
        NAME isa_weak_symbols
        COMMAND
        "${CMAKE_COMMAND}"
        "-DSVS_NM=${svs_nm}"
        "-DSVS_KERNEL_REFS=$<TARGET_OBJECTS:isa_kernel_refs>"
        "-DSVS_ISA_OBJECTS=$<JOIN:${isa_objects},|>"
        -P "${CMAKE_CURRENT_LIST_DIR}/check-isa-weak-symbols.cmake"
    )
else()
    message(STATUS "Unoptimized build; skipping the per-ISA weak-symbol test")
endif()
