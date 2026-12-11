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

"""Check sequential set semantics, respecting every non-overlap and final observation."""

import sys
from collections import defaultdict
from functools import lru_cache


def check(calls, final, size, ordered=True):
    n = len(calls)
    predecessors = [
        sum(1 << j for j, c in enumerate(calls) if ordered and c[3] < begin)
        for _, _, begin, _, _ in calls
    ]

    @lru_cache(None)
    def visit(done, live):
        if done == (1 << n) - 1:
            return live == final and size == 1 + live.bit_count()
        for i, (op, key, _, _, observed) in enumerate(calls):
            if done & (1 << i) or predecessors[i] & ~done:
                continue
            bit = 1 << key
            present = bool(live & bit)
            expected = (not present, present, present, 1 + live.bit_count())[op]
            updated = (live | bit, live & ~bit, live, live)[op]
            if observed == expected and visit(done | (1 << i), updated):
                return True
        return False

    return visit(0, 3)


# Live keys initially 0 and 1. A read of key 0 cannot succeed after its only delete.
control = [(1, 0, 0, 1, 1), (2, 0, 2, 3, 1)]
assert not check(control, 2, 2) and check(control, 2, 2, False)
assert check([(1, 0, 0, 3, 1), (2, 0, 1, 2, 1)], 2, 2)
histories = defaultdict(list)
for line in open(sys.argv[1]):
    h, *row = map(int, line.split())
    histories[h].append(row)
assert len(histories) == 1200
bad = overlaps = count = 0
for h, rows in histories.items():
    assert len(rows) == 9 and len({tuple(r[-2:]) for r in rows}) == 1
    calls = [r[:5] for r in rows]
    count += len(rows)
    assert sorted(k for r in calls for k in r[2:4]) == list(range(18))
    overlaps += any(a[2] < b[2] < a[3] for a in calls for b in calls)
    if not check(calls, *rows[0][-2:]):
        bad += 1
        if bad <= 3:
            print(
                "inconsistent history",
                h,
                sorted(calls, key=lambda r: r[2]),
                "final",
                rows[0][-2:],
            )
print(
    f"histories={len(histories)}, calls={count}, histories_with_overlap={overlaps}, inconsistent={bad}"
)

sys.exit(int(bad != 0))
