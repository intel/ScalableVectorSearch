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
namespace SVS.ConcurrentIndex

abbrev Id := Nat
abbrev Worker := Nat

/-- A reserved slot belongs to one add call. Once associated, its ID is
visible to the translator before its data is ready for graph construction. -/
inductive Slot where
  | empty
  | reserved (owner : Worker)
  | pending (owner : Worker) (id : Id) (ready : Bool)
  | live (id : Id)
  | deleted (id : Option Id)
  deriving DecidableEq

def Slot.mapping : Slot → Option Id
  | .pending _ id _ | .live id => some id
  | .deleted id => id
  | _ => none

abbrev Table := Nat → Slot

def put (t : Table) (s : Nat) (v : Slot) : Table :=
  fun i => if i = s then v else t i

def Unique (t : Table) : Prop :=
  ∀ i j e, (t i).mapping = some e → (t j).mapping = some e → i = j

def Fresh (t : Table) (s e : Nat) : Prop :=
  ∀ j, j ≠ s → (t j).mapping ≠ some e

private theorem putUnique {t : Table} {s : Nat} {v : Slot} (u : Unique t)
    (fresh : ∀ e, v.mapping = some e → Fresh t s e) : Unique (put t s v) := by
  intro i j e hi hj
  by_cases a : i = s <;> by_cases b : j = s <;> simp_all [put, Fresh]
  · exact u i j e hi hj

private theorem retained {t : Table} (u : Unique t) (h : (t s).mapping = some e) :
    Fresh t s e := by
  intro j ne hj
  exact ne (u j s e hj h)

/-- Only a stale tombstone may lose its ID when add_points installs a mapping. -/
def displace (t : Table) (e : Id) : Table := fun i =>
  if t i = .deleted (some e) then .deleted none else t i

private theorem displacedMapping {t : Table} (h : ((displace t e) i).mapping = some x) :
    (t i).mapping = some x := by
  unfold displace at h
  split at h <;> simp_all [Slot.mapping]

/-- origin maps each packed destination to its source. Packing can leave an
empty hole and can retain unlisted tombstones in the targeted overload. -/
def pack (t : Table) (origin : Nat → Option Nat) : Table := fun dst =>
  match origin dst with
  | none => .empty
  | some src => t src

structure Relocation (t : Table) (origin : Nat → Option Nat) : Prop where
  injective : ∀ a b s, origin a = some s → origin b = some s → a = b
  coversLive : ∀ s e, t s = .live e → ∃ d, origin d = some s
  quiescent : ∀ s, t s = .empty ∨ (∃ e, t s = .live e) ∨ (∃ e, t s = .deleted e)

private theorem packSource {t : Table} {origin : Nat → Option Nat}
    (h : (pack t origin i).mapping = some e) :
    ∃ s, origin i = some s ∧ (t s).mapping = some e := by
  cases hs : origin i with
  | none => simp [pack, hs, Slot.mapping] at h
  | some s => exact ⟨s, rfl, by simpa [pack, hs] using h⟩

theorem packPreservesLive {t : Table} (r : Relocation t origin) (e : Id) :
    (∃ d, pack t origin d = .live e) ↔ ∃ s, t s = .live e := by
  constructor
  · rintro ⟨d, hd⟩
    cases hs : origin d with
    | none => simp [pack, hs] at hd
    | some s => exact ⟨s, by simpa [pack, hs] using hd⟩
  · rintro ⟨s, hs⟩
    obtain ⟨d, hd⟩ := r.coversLive s e hs
    exact ⟨d, by simp [pack, hd, hs]⟩

/-- The logical table is empty beyond the physical end. Dropping an empty
tail leaves this representation unchanged. A move fills one empty hole. -/
def moveOrigin (src dst i : Nat) : Option Nat :=
  if i = dst then some src else if i = src then none else some i

def Quiescent (t : Table) : Prop :=
  ∀ s, t s = .empty ∨ (∃ e, t s = .live e) ∨ (∃ e, t s = .deleted e)

theorem moveRelocation (empty : t dst = .empty) (quiet : Quiescent t) :
    Relocation t (moveOrigin src dst) := by
  constructor
  · intro a b s ha hb
    unfold moveOrigin at ha hb
    split at ha <;> split at hb <;> try simp_all
    all_goals repeat' first | split at ha | split at hb
    all_goals simp_all
  · intro s e live
    by_cases hs : s = src
    · exact ⟨dst, by simp [moveOrigin, hs]⟩
    · have hd : s ≠ dst := by intro eq; subst s; simp_all
      exact ⟨s, by simp [moveOrigin, hs, hd]⟩
  · exact quiet

/-- Any finite sequence of compaction moves. The TLC model additionally
checks the selection and order of holes in the C++ packing loop. -/
inductive Packing : Table → Table → Prop where
  | done : Packing t t
  | move (empty : t dst = .empty) (quiet : Quiescent t) (lower : dst < src)
      (rest : Packing (pack t (moveOrigin src dst)) t') : Packing t t'

theorem packingPreservesLive (h : Packing t t') (e : Id) :
    (∃ s, t' s = .live e) ↔ ∃ s, t s = .live e := by
  induction h with
  | done => rfl
  | move empty quiet _ _ ih => exact ih.trans (packPreservesLive (moveRelocation empty quiet) e)

private theorem packingUnique (h : Packing t t') (u : Unique t) : Unique t' := by
  induction h with
  | done => exact u
  | move empty quiet _ _ ih =>
    apply ih
    intro i j e hi hj
    obtain ⟨a, ha, ea⟩ := packSource hi
    obtain ⟨b, hb, eb⟩ := packSource hj
    have eq := u a b e ea eb
    subst b
    exact (moveRelocation empty quiet).injective i j a ha hb

/-- One successful mutation of the logical slot table. Failed operations
stutter or roll their reserved slot back. An anchor may lose its mapping
during cleanup, but only exclusive compaction can drop its storage. -/
inductive Step : Table → Table → Prop where
  | reserve (h : t s = .empty) : Step t (put t s (.reserved w))
  | rollback (h : t s = .reserved w) : Step t (put t s .empty)
  | associate (h : t s = .reserved w)
      (allowed : ∀ j, (t j).mapping = some e → t j = .deleted (some e)) :
      Step t (put (displace t e) s (.pending w e false))
  | copy (h : t s = .pending w e false) : Step t (put t s (.pending w e true))
  | publish (h : t s = .pending w e true) : Step t (put t s (.live e))
  | softDelete (h : t s = .live e) : Step t (put t s (.deleted (some e)))
  | reclaim (h : t s = .deleted e) : Step t (put t s .empty)
  | cleanAnchor (h : t anchor = .deleted e) : Step t (put t anchor (.deleted none))
  | rename (h : t s = .live old) (fresh : ∀ j, (t j).mapping ≠ some e) :
      Step t (put t s (.live e))
  | compact (moves : Packing t t') : Step t t'

theorem stepPreservesUnique (h : Step t t') (u : Unique t) : Unique t' := by
  cases h with
  | reserve | rollback | reclaim | cleanAnchor =>
    apply putUnique u
    simp [Slot.mapping]
  | associate h allowed =>
    apply putUnique
    · intro i j x hi hj
      exact u i j x (displacedMapping hi) (displacedMapping hj)
    · intro x hx j _ hj
      simp [Slot.mapping] at hx
      subst x
      have stale := allowed j (displacedMapping hj)
      simp [displace, stale, Slot.mapping] at hj
  | copy h | publish h | softDelete h =>
    apply putUnique u
    intro x hx
    apply retained u
    simpa [h, Slot.mapping] using hx
  | rename _ fresh =>
    apply putUnique u
    intro x hx j _
    simp [Slot.mapping] at hx
    subst x
    exact fresh j
  | compact moves => exact packingUnique moves u

inductive Reachable : Table → Prop where
  | empty : Reachable (fun _ => .empty)
  | step : Reachable t → Step t t' → Reachable t'

theorem mappingsAreUnique (h : Reachable t) : Unique t := by
  induction h with
  | empty => simp [Unique, Slot.mapping]
  | step _ move ih => exact stepPreservesUnique move ih

inductive Gate where
  | open | draining | exclusive
  deriving DecidableEq

structure Index where
  slots : Table
  anchor : Option Nat
  adding : Worker → Option Nat
  deleting : Option Nat
  cleaning : Option Nat
  storage : Gate
  save : Gate
  reading : Bool
  cached : Option (Nat × Nat) -- internal slot and compaction epoch
  epoch : Nat
  result : Option Id

def initial : Index where
  slots := fun _ => .empty
  anchor := none
  adding := fun _ => none
  deleting := none
  cleaning := none
  storage := .open
  save := .open
  reading := false
  cached := none
  epoch := 0
  result := none

def admitsWriter (x : Index) := x.storage = .open ∧ x.save = .open
def writersDrained (x : Index) :=
  (∀ w, x.adding w = none) ∧ x.deleting = none ∧ x.cleaning = none
def setOwner (x : Index) (w : Worker) (slot : Option Nat) :=
  fun a => if a = w then slot else x.adding a

/-- Relation for the exclusive body. Target selection and tail-move order
are checked separately in TLC. It can clear listed tombstones and the old
routing tombstone before moving survivors. -/
inductive CompactBody : Table → Table → Prop where
  | pack (h : Packing t t') : CompactBody t t'
  | clean (deleted : t s = .deleted e) (rest : CompactBody (put t s .empty) t') :
      CompactBody t t'

private theorem compactUnique (body : CompactBody t t') (u : Unique t) : Unique t' := by
  induction body with
  | pack h => exact packingUnique h u
  | clean _ _ ih => exact ih (putUnique u (by simp [Slot.mapping]))

theorem compactPreservesLive (h : CompactBody t t') (id : Id) :
    (∃ s, t' s = .live id) ↔ ∃ s, t s = .live id := by
  induction h with
  | pack moves => exact packingPreservesLive moves id
  | @clean t s final old deleted rest ih =>
    rw [ih]
    constructor <;> rintro ⟨i, hi⟩ <;> refine ⟨i, ?_⟩ <;>
      by_cases eq : i = s <;> simp_all [put]

def AnchorAfter (x : Index) (table : Table) (anchor : Option Nat) : Prop :=
  (∀ s e, x.anchor = some s → x.slots s = .live e →
    ∃ d, anchor = some d ∧ table d = .live e) ∧
  match anchor with
  | none => ∀ s e, table s ≠ .live e
  | some d => ∃ e, table d = .live e

inductive Action : Index → Index → Prop where
  | reserve (admit : admitsWriter x) (idle : x.adding w = none) (free : x.slots s = .empty) :
      Action x { x with slots := put x.slots s (.reserved w), adding := setOwner x w (some s) }
  | associate (held : x.adding w = some s) (lock : x.deleting = none)
      (reserved : x.slots s = .reserved w)
      (allowed : ∀ j, (x.slots j).mapping = some e → x.slots j = .deleted (some e)) :
      Action x { x with slots := put (displace x.slots e) s (.pending w e false) }
  | rollback (held : x.adding w = some s) (reserved : x.slots s = .reserved w) :
      Action x { x with slots := put x.slots s .empty, adding := setOwner x w none }
  | copy (held : x.adding w = some s) (pending : x.slots s = .pending w e false) :
      Action x { x with slots := put x.slots s (.pending w e true) }
  | elect (held : x.adding w = some s) (empty : x.anchor = none) (ready : x.slots s = .pending w e true) :
      Action x { x with anchor := some s }
  | publish (held : x.adding w = some s) (anchor : x.anchor ≠ none) (ready : x.slots s = .pending w e true) :
      Action x { x with slots := put x.slots s (.live e), adding := setOwner x w none }
  | findDelete (admit : admitsWriter x) (idle : x.deleting = none)
      (found : x.slots s = .live e ∨ ∃ w b, x.slots s = .pending w e b) :
      Action x { x with deleting := some s }
  | softDelete (held : x.deleting = some s) (live : x.slots s = .live e) :
      Action x { x with slots := put x.slots s (.deleted (some e)), deleting := none }
  | selectDeleted (admit : admitsWriter x) (idle : x.cleaning = none)
      (deleted : x.slots s = .deleted e) : Action x { x with cleaning := some s }
  | reclaim (held : x.cleaning = some s) (lock : x.deleting = none)
      (deleted : x.slots s = .deleted e) (ordinary : x.anchor ≠ some s) :
      Action x { x with slots := put x.slots s .empty, cleaning := none }
  | cleanAnchor (held : x.cleaning = some s) (lock : x.deleting = none)
      (deleted : x.slots s = .deleted e) (anchor : x.anchor = some s) :
      Action x { x with slots := put x.slots s (.deleted none), cleaning := none }
  | rename (admit : admitsWriter x) (lock : x.deleting = none)
      (live : x.slots s = .live old) (fresh : ∀ j, (x.slots j).mapping ≠ some e) :
      Action x { x with slots := put x.slots s (.live e) }
  | beginRead (gate : x.storage = .open) (idle : x.reading = false) :
      Action x { x with
        reading := true
        cached := x.cached.bind fun p => if p.2 = x.epoch then some p else none }
  | candidate (held : x.reading = true) (live : x.slots s = .live e) :
      Action x { x with cached := some (s, x.epoch) }
  | pause (held : x.reading = true) : Action x { x with reading := false }
  | finish (held : x.reading = true) :
      Action x { x with
        reading := false
        cached := none
        result := x.cached.bind fun p => (x.slots p.1).mapping }
  | closeStorage (admit : admitsWriter x) : Action x { x with storage := .draining }
  | acquireStorage (closed : x.storage = .draining) (drained : writersDrained x)
      (idle : x.reading = false) : Action x { x with storage := .exclusive }
  | compact (held : x.storage = .exclusive) (body : CompactBody x.slots t)
      (anchor : AnchorAfter x t a) :
      Action x { x with slots := t, anchor := a, storage := .open, epoch := x.epoch + 1 }
  | closeSave (openGate : x.save = .open) : Action x { x with save := .draining }
  | acquireSave (closed : x.save = .draining) (storage : x.storage = .open)
      (drained : writersDrained x) : Action x { x with save := .exclusive }
  | finishSave (held : x.save = .exclusive) : Action x { x with save := .open }

inductive Execution : Index → Prop where
  | start : Execution initial
  | next : Execution x → Action x y → Execution y

theorem indexMappingsUnique (history : Execution x) : Unique x.slots := by
  induction history with
  | start => exact mappingsAreUnique .empty
  | next _ a u =>
    cases a with
    | reserve _ _ h => exact stepPreservesUnique (.reserve h) u
    | rollback _ h => exact stepPreservesUnique (.rollback h) u
    | associate _ _ h ok => exact stepPreservesUnique (.associate h ok) u
    | copy _ h => exact stepPreservesUnique (.copy h) u
    | publish _ _ h => exact stepPreservesUnique (.publish h) u
    | softDelete _ h => exact stepPreservesUnique (.softDelete h) u
    | reclaim => exact putUnique u (by simp [Slot.mapping])
    | cleanAnchor _ _ h _ => exact stepPreservesUnique (.cleanAnchor h) u
    | rename _ _ h fresh => exact stepPreservesUnique (.rename h fresh) u
    | compact _ body _ => exact compactUnique body u
    | _ => exact u

def GatesSafe (x : Index) : Prop :=
  (x.storage = .exclusive → writersDrained x ∧ x.reading = false) ∧
  (x.save = .exclusive → writersDrained x ∧ x.storage = .open)

theorem reachableGatesSafe (h : Execution x) : GatesSafe x := by
  induction h with
  | start => simp [GatesSafe, initial]
  | next _ a ih =>
    cases a <;> simp_all [GatesSafe, writersDrained, admitsWriter, setOwner]

theorem snapshotStable (h : Execution x) (a : Action x y) (saving : x.save = .exclusive) :
    y.slots = x.slots ∧ y.anchor = x.anchor ∧ y.epoch = x.epoch := by
  obtain ⟨drained, storage⟩ := (reachableGatesSafe h).2 saving
  cases a <;> simp_all [writersDrained, admitsWriter]

def CacheCurrent (x : Index) : Prop :=
  x.reading = true → ∀ s e, x.cached = some (s,e) → e = x.epoch

theorem activeCacheCurrent (h : Execution x) : CacheCurrent x := by
  induction h with
  | start => simp [CacheCurrent, initial]
  | next before a ih =>
    have gates := (reachableGatesSafe before).1
    cases a <;> try exact ih
    all_goals simp_all [CacheCurrent]
    case beginRead x _ _ =>
      cases hc : x.cached with
      | none => simp
      | some p =>
        rcases p with ⟨slot, epoch⟩
        by_cases eq : epoch = x.epoch <;> simp_all

abbrev Edges := Nat → Nat → Prop

/-- Consolidation discovers predecessors in the outgoing list and in R(dst).
A reverse list may retain stale source IDs or omit reciprocal edges. -/
def Discoverable (edges reverse : Edges) : Prop :=
  ∀ src dst, edges src dst → edges dst src ∨ reverse dst src

def Pruned (edges reverse : Edges) (target : Nat) : Edges := fun src dst =>
  edges src dst ∧ src ≠ target ∧ (dst ≠ target ∨ ¬(edges target src ∨ reverse target src))

theorem pruneRemovesIncoming (covered : Discoverable edges reverse) (src target : Nat) :
    ¬Pruned edges reverse target src target := by
  rintro ⟨edge, _, different | missed⟩
  · exact different rfl
  · exact missed (covered src target edge)

/-- Reference graph transformation for a relocation. GraphPacking.tla
checks the concurrent row-copy implementation against this specification. -/
def remapEdges (edges : Edges) (origin : Nat → Option Nat) : Edges := fun a b =>
  ∃ src dst, origin a = some src ∧ origin b = some dst ∧ edges src dst

def EdgesInStorage (edges : Edges) (slots : Table) : Prop :=
  ∀ a b, edges a b → slots a ≠ .empty ∧ slots b ≠ .empty

theorem remapPreservesStorage (ok : EdgesInStorage edges t) :
    EdgesInStorage (remapEdges edges origin) (pack t origin) := by
  rintro a b ⟨src, dst, ha, hb, edge⟩
  simpa [pack, ha, hb] using ok src dst edge

theorem remapAdjacency (ha : origin a = some src) (hb : origin b = some dst) :
    remapEdges edges origin a b ↔ edges src dst := by
  simp [remapEdges, ha, hb]

/-- A slot generation is a candidate repair for cached search candidates and
delete-response tickets. Compaction changes the epoch for the entire table. -/
structure Stamp where
  epoch : Nat
  incarnation : Nat
  deriving DecidableEq

structure Observation where
  stamp : Stamp
  vector : Nat
  deriving DecidableEq

inductive Change : Observation → Observation → Prop where
  | retain : Change x x
  | reuse : Change ⟨⟨e, n⟩, old⟩ ⟨⟨e, n+1⟩, fresh⟩
  | compact : Change ⟨⟨e, n⟩, old⟩ ⟨⟨e+1, m⟩, fresh⟩

inductive Changes : Observation → Observation → Prop where
  | refl : Changes x x
  | next : Changes x y → Change y z → Changes x z

private theorem observationOrder (h : Changes a b) :
    a = b ∨ a.stamp.epoch < b.stamp.epoch ∨
    (a.stamp.epoch = b.stamp.epoch ∧ a.stamp.incarnation < b.stamp.incarnation) := by
  induction h with
  | refl => exact Or.inl rfl
  | next _ step ih =>
    cases step with
    | retain => exact ih
    | reuse =>
      rcases ih with eq | lt | ⟨eq, lt⟩
      · subst_vars; simp
      · exact Or.inr (Or.inl lt)
      · exact Or.inr (Or.inr ⟨eq, Nat.lt.step lt⟩)
    | compact =>
      rcases ih with eq | lt | ⟨eq, _⟩
      · subst_vars; simp
      · exact Or.inr (Or.inl (Nat.lt.step lt))
      · exact Or.inr (Or.inl (eq ▸ Nat.lt_succ_self _))

theorem validatedVector (h : Changes old current) (accepted : old.stamp = current.stamp) :
    old.vector = current.vector := by
  rcases observationOrder h with eq | lt | ⟨_, lt⟩
  · exact congrArg Observation.vector eq
  · rw [accepted] at lt; exact False.elim ((Nat.lt_irrefl _) lt)
  · rw [accepted] at lt; exact False.elim ((Nat.lt_irrefl _) lt)

theorem epochAloneAllowsReuse :
    ∃ a b, Changes a b ∧ a.stamp.epoch = b.stamp.epoch ∧ a.vector ≠ b.vector :=
  ⟨⟨⟨0, 0⟩, 100⟩, ⟨⟨0, 1⟩, 200⟩, .next .refl .reuse, rfl, by decide⟩

/-- SeqLockCounter advances its byte by two per completed, serialized write.
The reader sampled a stable version and validates at a stable version. -/
theorem equalByteBelowWrap (start writes : Nat) (bound : writes < 128)
    (same : (start + 2 * writes) % 256 = start % 256) : writes = 0 := by
  omega

theorem byteWrap (start : Nat) : (start + 2 * 128) % 256 = start % 256 := by
  omega

end SVS.ConcurrentIndex
