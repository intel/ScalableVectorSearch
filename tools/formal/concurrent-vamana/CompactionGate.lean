/-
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
-/

namespace SVS.CompactionGate

inductive Phase where
  | open
  | draining
  | exclusive
  deriving DecidableEq

structure State where
  phase : Phase
  holders : Nat

/-- Shared holders count operations inside the storage lock. The compactor closes
the separate gate before waiting for the count to reach zero. -/
inductive Step : State → State → Prop where
  | admit (n : Nat) : Step ⟨.open, n⟩ ⟨.open, n + 1⟩
  | release (phase : Phase) (n : Nat) : Step ⟨phase, n + 1⟩ ⟨phase, n⟩
  | close (n : Nat) : Step ⟨.open, n⟩ ⟨.draining, n⟩
  | acquire : Step ⟨.draining, 0⟩ ⟨.exclusive, 0⟩
  | reopen : Step ⟨.exclusive, 0⟩ ⟨.open, 0⟩

inductive Reachable : State → Prop where
  | initial : Reachable ⟨.open, 0⟩
  | next : Reachable before → Step before after → Reachable after

def QuiescentWhenExclusive (state : State) : Prop :=
  state.phase = .exclusive → state.holders = 0

private theorem stepPreservesQuiescence (step : Step before after)
    (safe : QuiescentWhenExclusive before) : QuiescentWhenExclusive after := by
  cases step <;> simp_all [QuiescentWhenExclusive]

/-- Every reachable exclusive state has zero shared storage holders. -/
theorem exclusiveIsQuiescent (reachable : Reachable state) :
    QuiescentWhenExclusive state := by
  induction reachable with
  | initial => simp [QuiescentWhenExclusive]
  | next _ step safe => exact stepPreservesQuiescence step safe

/-- A closed gate permits existing holders to drain without admitting new holders. -/
theorem closedGateDoesNotAddHolders (step : Step before after)
    (closed : before.phase ≠ .open) : after.holders ≤ before.holders := by
  cases step <;> simp_all [Nat.le_succ]

/-- Packing can advance a slot generation only in the exclusive phase. A
shared holder pins every cached reference until it releases the gate. -/
inductive GenerationStep : State → Nat → State → Nat → Prop where
  | gate (step : Step before after) : GenerationStep before generation after generation
  | pack : GenerationStep ⟨.exclusive, 0⟩ generation ⟨.exclusive, 0⟩ (generation + 1)

theorem sharedHolderPreventsRebinding
    (step : GenerationStep before generation after nextGeneration)
    (pinned : 0 < before.holders) : nextGeneration = generation := by
  cases step with
  | gate => rfl
  | pack => exact (Nat.lt_irrefl 0 pinned).elim

end SVS.CompactionGate
