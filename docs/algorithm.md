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
4. **Cache** all lattice vectors up to 1.6 × the longest reduced vector, sorted by length. The lattice search for every later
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

For each reduced vector of A, collect integer combinations `n` of B's vectors with
`|B·n|` within `ltol` of its length. The search box is bounded with B's reciprocal
vectors. Triples are kept when all three angles agree within `angle_tol` and
`|det M| = 1` (both cells are primitive with equal atom counts).

**Supercells.** With `attempt_supercell=True`, cells whose compositions are `k` times
apart are compared too: B (the smaller) is searched as supercells, keeping triples
with `|det M| = k`. In site matching each B site then appears `k` times, once per
lattice vector of B inside the supercell, and the rest is unchanged.

**Symmetry.** If A has point-group operations S, lattice M·S compares the same
pair as M, with A moved by one of its own symmetries. So only one lattice per orbit
{M·S} is searched. A cubic A has 48 equivalent lattices, which become one. To keep
results identical, the anchor (see below) is also tried on its symmetry images on
that lattice, which covers exactly the translations the skipped lattices would have
tried. The saving is largest for `get_rms_dist` and `get_rms_matrix` on symmetric
structures, which otherwise check every candidate.

## 3. Site matching

For each candidate `M`, B's fractional coordinates are re-expressed as
`M⁻¹ f` (for a supercell, `M⁻¹ (f + n)` for each of the `k` lattice vectors `n` of B
inside it). Distances use the **averaged metric** `(G_A + G_B)/2`, so the comparison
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

## 4. Occupation of a reference

`get_occupation` matches a structure onto the sites of a reference when atoms may be
missing, extra or of another element, so the one-to-one assignment above does not
apply.

- **Supercells.** A structure strained by e holds k reference cells but has the volume
  of k (1 + e)³, so rounding the volume ratio gives the wrong k for large strained
  supercells (from about 3ek > ½). Instead, every k whose isotropic stretch
  (ratio / k)^(1/3) is within 1 + `ltol` either way is considered, and its supercells
  within the lattice tolerances get a misfit: the change of shape they need to take the
  structure's cell (largest principal stretch once their geometric mean is divided
  out), plus a quarter of the stretch. Volume counts less than shape because a
  reference with another lattice parameter stretches every supercell alike; it counts
  at all because, in a sheared cell, a supercell of another k can fit the shape better
  after a large stretch. All supercells within twice the least misfit are searched and
  the atoms decide between them: at the percent level, a lattice step spread over a
  large supercell changes its shape about as much as a relaxation strains it. The
  supercells are found with length tolerances growing from 1/32 of `ltol`; this is
  exact, as a supercell whose shape changes by e is found with tolerance t once
  e ≤ t/(1 + t). Strained or not, the usual case is one search with a tight tolerance.
- **Placements.** For crystals, the candidate lattices are the supercells above (one
  per class of lattices related by the reference's symmetry). A seed puts one atom of
  the structure exactly on an ideal site. For clusters, a seed puts three widely spaced,
  well-coordinated atoms on a triple of reference sites at the same distances, the first
  only on one site per symmetry orbit of the reference.
- **Assignment.** Each atom takes at most one site and each site at most one atom,
  minimising, in this order: atoms on no site, substitutions, empty sites that must be
  filled, empty sites, and the sum of squared distances (for one set of sites, the
  empty sites follow from the atoms on sites that may be empty). Weighted costs make one assignment problem
  order solutions this way; it is solved per group of atoms competing for sites (most
  atoms have one candidate). The translation (or rigid motion) is then refitted on the
  atoms on sites and the assignment repeated until it is stable.
- **Pruning.** A seed is screened first: atoms with no site within twice the tolerance,
  and atoms with no site allowing their element there. For the seed whose anchor is on
  its site in the best placement, these counts are lower bounds on that placement's
  interstitials and on its interstitials plus substitutions, so seeds are evaluated in
  order of these counts and the search stops once none can win. Screening starts with a
  small limit on off-site atoms, so wrong seeds fail after a few atoms, and raises it
  only while the best placement has more atoms off-site. The numbers of atoms and sites
  bound the counts too (atoms beyond the sites are off-site, sites beyond the atoms
  empty): supercell indices are searched fewest forced defects first, and one that
  cannot beat the best placement is skipped. Sites near a point are found through a
  grid of bins at least the screen radius wide.
- **Anchors.** A seed only finds the optimum if its anchor is on a site there, so up
  to four anchors are tried, until one gives a placement with every atom on a site (or,
  for clusters, whose well-coordinated anchors all sit on sites).

## 5. Batch

- `group`: greedy assignment of each structure to the first earlier representative it
  matches. Composition buckets run in parallel. Within a large bucket, structures are
  taken in rounds of 256: in parallel, each one scans the representatives from earlier
  rounds; those without a match are then grouped among themselves (again in parallel,
  each finding its first matching earlier structure, then resolved in order). The labels
  are exactly those of a sequential pass, and each parallel task is a whole scan, not a
  single comparison, which is often well under a microsecond. Small inputs (under 64
  structures) are grouped sequentially.
- `Index`: composition-keyed map of prepared structures; queries scan their bucket
  in parallel.
- **Saving.** `Index.save` writes each prepared cell (reduced lattice, sorted
  fractional coordinates, species) or centred molecule, plus the matcher settings, in
  a small binary format. `Index.load` rebuilds the derived data (lattice-vector
  cache, molecule bounds) from that, which is much faster than preparing again, and
  gives identical answers. Prepared handles can be pickled the same way.
