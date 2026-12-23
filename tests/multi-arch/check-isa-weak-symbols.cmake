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

#####
##### Fails if a per-ISA object defines a weak symbol that is not a dispatched kernel.
#####
#####   cmake -DSVS_NM=<nm> -DSVS_KERNEL_REFS=<isa_kernel_refs.cpp.o>
#####         -DSVS_ISA_OBJECTS=<obj>|<obj>... -P check-isa-weak-symbols.cmake
#####
##### The linker keeps one copy of each weak symbol, by link order, so a generic copy built
##### at an ISA's -march can serve CPUs without that ISA. The allowed names are the undefined
##### symbols of SVS_KERNEL_REFS, which references every kernel the dispatch surface declares.
#####

foreach(var IN ITEMS SVS_NM SVS_KERNEL_REFS SVS_ISA_OBJECTS)
    if(NOT DEFINED ${var} OR "${${var}}" STREQUAL "")
        message(FATAL_ERROR "${var} is not set")
    endif()
endforeach()
string(REPLACE "|" ";" isa_objects "${SVS_ISA_OBJECTS}")

# One "<name> <type> ..." line per symbol, in symbol-table order (-p) so that the plain and
# the demangled listing of one object line up.
function(svs_nm_lines object out)
    execute_process(
        COMMAND "${SVS_NM}" -P -p ${ARGN} "${object}"
        OUTPUT_VARIABLE text
        ERROR_VARIABLE err
        RESULT_VARIABLE rc
    )
    if(NOT rc EQUAL 0)
        message(FATAL_ERROR "${SVS_NM} failed on ${object}: ${err}")
    endif()
    # Square brackets would group list elements, and demangled names can contain them.
    string(REPLACE "[" "{lb}" text "${text}")
    string(REPLACE "]" "{rb}" text "${text}")
    string(REGEX REPLACE "\n$" "" text "${text}")
    string(REPLACE "\n" ";" lines "${text}")
    set(${out} "${lines}" PARENT_SCOPE)
endfunction()

svs_nm_lines("${SVS_KERNEL_REFS}" ref_lines --undefined-only)
set(allowed)
foreach(line IN LISTS ref_lines)
    string(REGEX REPLACE " .*" "" name "${line}")
    list(APPEND allowed "${name}")
endforeach()
list(LENGTH allowed n_allowed)
# An LTO object holds IR, not symbols, so nm would report nothing to compare against.
if(n_allowed EQUAL 0)
    message(FATAL_ERROR "${SVS_KERNEL_REFS} references no symbols; nothing to check against")
endif()

set(failed FALSE)
foreach(object IN LISTS isa_objects)
    svs_nm_lines("${object}" lines --defined-only)
    svs_nm_lines("${object}" demangled_lines --defined-only -C)
    set(n_weak 0)
    set(offending)
    set(index 0)
    foreach(line IN LISTS lines)
        if(line MATCHES "^([^ ]+) ([WVu])( |$)")
            set(name "${CMAKE_MATCH_1}")
            math(EXPR n_weak "${n_weak} + 1")
            list(FIND allowed "${name}" found)
            if(found EQUAL -1)
                list(GET demangled_lines ${index} demangled)
                string(REGEX REPLACE " [WVu]( [0-9a-fA-F]+)*$" "" demangled "${demangled}")
                string(REPLACE "{lb}" "[" demangled "${demangled}")
                string(REPLACE "{rb}" "]" demangled "${demangled}")
                list(APPEND offending "    ${name}\n        ${demangled}")
            endif()
        endif()
        math(EXPR index "${index} + 1")
    endforeach()
    list(LENGTH offending n_offending)
    if(n_offending EQUAL 0)
        message(STATUS "OK ${object}: ${n_weak} weak symbols, all dispatched kernels")
    else()
        set(failed TRUE)
        string(REPLACE ";" "\n" report "${offending}")
        message(
            "FAIL ${object}: ${n_offending} of ${n_weak} weak symbols are not dispatched "
            "kernels:\n${report}"
        )
    endif()
endforeach()

if(failed)
    message(FATAL_ERROR "per-ISA objects define generic weak symbols")
endif()
