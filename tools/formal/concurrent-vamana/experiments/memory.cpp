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

#include "relacy/relacy.hpp"
#include <iostream>

// One writer publishes a pair of adjacency words. The version never wraps here.
template <bool Fences> struct Snapshot : rl::test_suite<Snapshot<Fences>, 2> {
    rl::atomic<unsigned> version, left, right;
    void before() {
        version($).store(0, rl::mo_relaxed);
        left($).store(0, rl::mo_relaxed);
        right($).store(0, rl::mo_relaxed);
    }
    void thread(unsigned id) {
        if (id == 0) {
            auto v = version($).load(rl::mo_relaxed);
            version($).store(v + 1, rl::mo_relaxed);
            if (Fences)
                rl::atomic_thread_fence(rl::mo_release, $);
            left($).store(1, rl::mo_relaxed);
            right($).store(1, rl::mo_relaxed);
            version($).store(v + 2, rl::mo_release);
        } else {
            auto start = version($).load(rl::mo_acquire);
            if (start % 2)
                return;
            auto a = left($).load(rl::mo_relaxed);
            auto b = right($).load(rl::mo_relaxed);
            if (Fences)
                rl::atomic_thread_fence(rl::mo_acquire, $);
            if (start == version($).load(rl::mo_relaxed))
                RL_ASSERT(a == b && a == start / 2);
        }
    }
};
struct Publication : rl::test_suite<Publication, 2> {
    rl::atomic<bool> valid;
    rl::var<int> coordinate;
    void before() {
        valid($).store(false, rl::mo_relaxed);
        coordinate($) = 0;
    }
    void thread(unsigned id) {
        if (id == 0) {
            coordinate($) = 37;
            valid($).store(true, rl::mo_release);
        } else if (valid($).load(rl::mo_acquire)) {
            RL_ASSERT(coordinate($) == 37);
        }
    }
};
int main() {
    rl::test_params p;
    p.search_type = rl::sched_full;
    if (!rl::simulate<Publication>(p))
        return 1;
    if (!rl::simulate<Snapshot<true>>(p))
        return 2;
    // Control: the checker must reject the synthetic two-word protocol with fences removed.
    if (rl::simulate<Snapshot<false>>(p) ||
        p.test_result != rl::test_result_user_assert_failed)
        return 3;
}
