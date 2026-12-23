#!/usr/bin/env bash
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

# Fails if a per-ISA object (avx2.cpp.o, avx512.cpp.o, ...) defines a weak symbol that is not
# a dispatched kernel. The linker keeps one copy of each weak symbol by link order, so a copy
# built at -march=<isa> can end up serving CPUs that lack that ISA.
#
# Usage: check_isa_weak_symbols.sh <build-dir | object.o>...
#
# Dispatched kernels are explicit instantiations whose demangled name carries an
# AVX_AVAILABILITY level as a template argument; every other weak symbol is generic code.

set -euo pipefail

if [[ $# -eq 0 ]]; then
    echo "usage: $0 <build-dir | object.o>..." >&2
    exit 2
fi

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
isa_dir="include/svs/multi-arch/x86"

objects=()
for arg in "$@"; do
    if [[ -d "${arg}" ]]; then
        while IFS= read -r obj; do
            objects+=("${obj}")
        done < <(find "${arg}" -path "*/${isa_dir}/*.cpp.o" | sort)
    elif [[ -f "${arg}" ]]; then
        objects+=("${arg}")
    else
        echo "error: ${arg} is neither a directory nor a file" >&2
        exit 2
    fi
done

if [[ ${#objects[@]} -eq 0 ]]; then
    echo "error: no per-ISA objects (*/${isa_dir}/*.cpp.o) found in: $*" >&2
    exit 2
fi

# Best-effort origin: known third-party and svs prefixes first, then a grep of the include tree.
origin_of() {
    local sym="$1" name
    name="${sym#vtable for }"
    name="${name#typeinfo name for }"
    name="${name#typeinfo for }"
    name="${name#guard variable for }"
    name="${name#non-virtual thunk to }"
    case "${name}" in
        toml::*) echo "toml++ (include/svs/third-party/toml.h)"; return ;;
        tsl::*) echo "robin_map (include/svs/third-party/robin_map.h)"; return ;;
        fmt::*) echo "fmt (include/svs/third-party/fmt.h)"; return ;;
        spdlog::*) echo "spdlog (svs/lib/logging)"; return ;;
        svs::detail::avx_runtime_flags*) echo "include/svs/lib/avx_detection.h"; return ;;
    esac
    # Last scope component before the argument list, template arguments stripped.
    local ident
    ident="$(sed -E 's/\(.*//; s/<[^<>]*>//g; s/<[^<>]*>//g; s/.*:://; s/[^A-Za-z0-9_].*//' <<<"${name}")"
    if [[ -n "${ident}" && ${#ident} -gt 3 ]]; then
        local hit
        hit="$(grep -rlw --include='*.h' -- "${ident}" "${repo_root}/include" 2>/dev/null | head -n 1 || true)"
        if [[ -n "${hit}" ]]; then
            echo "${hit#"${repo_root}/"} (guess)"
            return
        fi
    fi
    case "${name}" in
        std::*) echo "libstdc++ (instantiated from a svs header)" ;;
        *) echo "unknown" ;;
    esac
}

status=0
for obj in "${objects[@]}"; do
    remaining="$(nm -C --defined-only "${obj}" | awk '$2 ~ /^[WVu]$/' | sed -E 's/^[0-9a-f]+ . //' \
        | grep -v 'AVX_AVAILABILITY' | sort -u || true)"
    if [[ -z "${remaining}" ]]; then
        echo "OK   ${obj}: no generic weak symbols"
        continue
    fi
    status=1
    echo "FAIL ${obj}: $(wc -l <<<"${remaining}") generic weak symbols"
    declare -A groups=()
    while IFS= read -r sym; do
        groups["$(origin_of "${sym}")"]+="${sym}"$'\n'
    done <<<"${remaining}"
    for origin in "${!groups[@]}"; do
        echo "  from ${origin}:"
        sed 's/^/    /' <<<"${groups[${origin}]%$'\n'}"
    done
    unset groups
done

if [[ ${status} -ne 0 ]]; then
    echo "Generic code was compiled at an ISA level; keep the headers it comes from out of the" \
         "per-ISA translation units or give helpers internal linkage." >&2
fi
exit ${status}
