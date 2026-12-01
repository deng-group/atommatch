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
4. **Cache** the successive minima (the reduced vector lengths) and all lattice vectors
   up to 1.6 × the longest one, sorted by length. The lattice search for every later
   pair then slices this list by length instead of enumerating vectors again.
5. **Sort sites by species.** The composition key, `(Z, count)` per species, is
   computed here and used for bucketing and instant rejection.
6. **Point group**, found the first time a comparison needs it and then kept. These
   are the integer matrices S that map the reduced lattice onto itself (lengths
   within 10⁻⁵, angles within 10⁻³°) and map the sites onto themselves up to a
   translation, within 10⁻⁴ × (V/N)^(1/3). They are found with the same lattice
   search as matching, applied to the structure against itself. Noisy structures have
   no symmetry at this tolerance, so for them this step costs one quick check and
   changes nothing.

## 2. Lattice search

Before any search, an exact pre-check: the matched B vectors are k independent
vectors no longer than (1 + `ltol`) · λₖ(A), so λₖ(B) ≤ (1 + `ltol`) · λₖ(A) for the
successive minima λ₁ ≤ λ₂ ≤ λ₃. Hadamard's inequality, V_B ≤ λ₁λ₂λ₃(B), adds a lower
bound: λₖ(B) ≥ V_B / ∏_{j≠k} (1 + `ltol`) λⱼ(A). Together these compare a handful
of cached numbers.

For each reduced vector of A, collect integer combinations `n` of B's vectors with
`|B·n|` within `ltol` of its length. The search box is bounded with B's reciprocal
vectors. Triples are kept when all three angles agree within `angle_tol` and
`|det M| = 1` (both cells are primitive with equal atom counts).

**Symmetry.** If A has point-group operations S, lattice M·S compares the same
pair as M, with A moved by one of its own symmetries. So only one lattice per orbit
{M·S} is searched. A cubic A has 48 equivalent lattices, which become one. To keep
results identical, the anchor (see below) is also tried on its symmetry images on
that lattice, which covers exactly the translations the skipped lattices would have
tried. The saving is largest for `get_rms_dist` and `get_rms_matrix` on symmetric
structures, which otherwise check every candidate.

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

All buffers are allocated once per comparison and reused across lattices and
translations.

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
- **Neighbour windows.** Within a bucket, items are also kept sorted by a scalar
  invariant that cannot differ much between matching structures. A query only
  considers stored items inside that window, and the result is the same as comparing
  with every item. For crystals (with `scale=True`) the invariant is ln λ₁. From the
  lattice bounds above, a match needs ln λ₁(A) − 2 ln(1 + `ltol`) − d(A) ≤ ln λ₁(B) ≤
  ln λ₁(A) + ln(1 + `ltol`), where d(A) = ln(λ₁λ₂λ₃/V) ≥ 0 is A's orthogonality
  defect. For molecules it is the radius of gyration, since |R_g(A) − R_g(B)| ≤ RMSD.
  With the default tolerances these windows are wide, so they mostly help sets with
  a broad spread of cell shapes or molecular sizes. When a window would cover most of
  a bucket, the bucket is scanned in parallel with a cheap window check instead.
- **Saving.** `Index.save` writes each prepared cell (reduced lattice, sorted
  fractional coordinates, species) or centred molecule, plus the matcher settings, in
  a small binary format. `Index.load` rebuilds the derived data (minima, lattice-vector
  cache, molecule bounds) from that, which is much faster than preparing again, and
  gives identical answers. Prepared handles can be pickled the same way.
