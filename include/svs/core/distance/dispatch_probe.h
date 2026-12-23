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

// Macros only, so the kernels can include this without pulling logging into the
// per-ISA objects. The check that calls the probe lives in dispatch_warning.h.
#include "svs/lib/preprocessor.h"

// Must not be inlined or constant-propagated into the caller: the answer has to come from
// the object holding the kernel's explicit instantiation (see dispatch_surface.h).
#if defined(__clang__)
#define SVS_DISPATCH_PROBE_ATTRIBUTES [[gnu::noinline]]
#else
#define SVS_DISPATCH_PROBE_ATTRIBUTES [[gnu::noinline, gnu::noipa]]
#endif

// Member of every kernel the AVX512 branch can call, instantiated along with `compute`.
// The optional argument is a requires-clause; it keeps the probe out of other ISA levels.
#define SVS_DISPATCH_ISA_PROBE(...)                                                \
    SVS_DISPATCH_PROBE_ATTRIBUTES static bool compiled_with_avx512() __VA_ARGS__ { \
        return SVS_AVX512_F != 0;                                                  \
    }
