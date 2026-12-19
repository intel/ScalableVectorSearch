(set-info :source |
Copyright 2026 Intel Corporation

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
|)
(set-logic QF_LIA)
; One non-cancelled FlatIndex::search iteration on an append-only dataset.
; Model row offsets as mathematical integers; batch endpoint addition fits size_t.
(declare-const snapshot Int)
(declare-const live Int)
(declare-const start Int)
(declare-const batch Int)
(assert (and (<= 0 start) (<= start snapshot) (<= snapshot live) (> batch 0)))
(define-fun stop () Int (ite (< (+ start batch) snapshot) (+ start batch) snapshot))

; A stalled active iteration can repeat forever with no further appends.
(push)
(assert (< start live))
(assert (= stop start))
(check-sat)
(pop)

; The fixed guard strictly decreases the nonnegative remaining row count.
(assert (< start snapshot))
(assert (not (and (<= 0 (- snapshot stop)) (< (- snapshot stop) (- snapshot start)))))
(check-sat)
