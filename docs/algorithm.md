# How it works

Matching B onto A has two stages: preparation, done once per structure, and the
pairwise search.

## 1. Preparation

1. **Primitive cell** from pure translations, without a space-group search. The
   tolerance `symprec` defaults to half the site tolerance, `0.5 × stol × (V/N)^(1/3)`,
   so reducing a structure never merges atoms that matching would keep apart.
   Niggli-reduce, then take candidate translations from one site of the rarest
   species to the others. A candidate is screened at `2·symprec` (the anchor's own
   error shifts every image), refined to the mean displacement, and verified at
   `symprec` with a cell-list search for the *nearest* atom of the same element. A
   candidate is rejected unless it maps the sites one-to-one. Each verified translation is a group
   generator; the rest of the group comes from composing atom permutations, which
   needs no further searching. The primitive basis is the integer Hermite basis of
   `k·eᵢ` and `k·t` divided by `k`. Equivalent atoms are averaged; positions are
   **not** symmetrised. If anything is inconsistent, it falls back to a full
   [moyo](https://github.com/spglib/moyo) symmetry search.
2. **Niggli reduction** of the lattice; fractional coordinates are transformed and wrapped.
3. **Scaling** to a volume per atom of 1 (when `scale=True`).
4. **Sort sites by species.** The composition key, `(Z, count)` per species, is
   computed here and used for bucketing and instant rejection.

## 2. Lattice search

For each reduced vector of A, collect integer combinations `n` of B's vectors with
`|B·n|` within `ltol` of its length. The search box is bounded with B's reciprocal
vectors. Triples are kept when all three angles agree within `angle_tol` and
`|det M| = 1` (both cells are primitive with equal atom counts).

## 3. Site matching

For each candidate `M`, B's fractional coordinates are re-expressed as
`M⁻¹ f`. Distances use the **averaged metric** `(G_A + G_B)/2`, so the comparison
does not depend on how either structure is oriented in space.

Translations are anchored: one site of the least-populated species of A is placed
on each site of that species in B. For each translation:

1. **Feasibility screen.** For each species, build the min-image distance matrix.
   Reject the translation if any row or column has no entry within `2·stol`.
   The anchored translation is at most `stol` away from the optimum, so this never
   throws away a true match, and it rejects most bad translations before any
   assignment is solved.
2. **Assignment.** If every atom's nearest partner is distinct, that is already the
   optimal assignment. Otherwise solve a linear assignment (Hungarian) on squared
   distances.
3. **Refinement.** Move the translation to the mean displacement. If the largest
   displacement still exceeds `stol`, reassign once at the refined translation.
4. **Accept** if every site is within `stol`.

`fit` returns at the first accepted match. `get_rms_dist` checks all candidates
and keeps the lowest RMS.

Minimum-image distances come from rounding the fractional difference. This is
exact whenever the screening radius is at most half the smallest interplanar
spacing, which holds for almost all reduced cells. Otherwise the 26 neighbouring
images are scanned for pairs beyond the screen.

The lattice search compares cosines against precomputed bounds and checks the
integer determinant first, so the inner loop has no `acos` calls.

## 4. Batch

- `group`: composition buckets in parallel; within a bucket, greedy assignment to
  the first matching representative (`position_first`, so results are deterministic).
- `Index`: composition-keyed map of prepared structures; queries scan their bucket
  in parallel.
