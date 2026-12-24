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

// One writer initializes a row once. The reader only reads after seeing Valid.
template <rl::memory_order Store, rl::memory_order Load>
struct PublishRow : rl::test_suite<PublishRow<Store, Load>, 2> {
    rl::atomic<bool> valid;
    rl::var<int> coordinate[3];

    void before() {
        valid($).store(false, rl::mo_relaxed);
        for (auto& x : coordinate)
            x($) = 0;
    }

    void thread(unsigned tid) {
        if (tid == 0) {
            for (int i = 0; i < 3; ++i)
                coordinate[i]($) = 10 + i;
            valid($).store(true, Store);
        } else if (valid($).load(Load)) {
            for (int i = 0; i < 3; ++i)
                RL_ASSERT(coordinate[i]($) == 10 + i);
        }
    }
};

int main() {
    rl::test_params p;
    p.search_type = rl::sched_full;
    if (!rl::simulate<PublishRow<rl::mo_release, rl::mo_acquire>>(p))
        return 1;
    if (rl::simulate<PublishRow<rl::mo_relaxed, rl::mo_acquire>>(p) ||
        p.test_result != rl::test_result_data_race)
        return 2;
    if (rl::simulate<PublishRow<rl::mo_release, rl::mo_relaxed>>(p) ||
        p.test_result != rl::test_result_data_race)
        return 3;
}
