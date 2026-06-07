# Strategy A — Stage 1 (external verification): PASSED ✅

**Claim proven:** AtomWorks can feed the original LigandMPNN side-chain packer
(`ligandmpnn_sc_v_32_002_16.pt`) **with no retraining**, producing **bit-exact**
packed side-chain coordinates.

## What was built

- [adapter.py](adapter.py) — `atom_array_to_protein_dict()`: the ONLY new input-side
  code. Parses a structure with AtomWorks (`atomworks.io.parse`) and assembles the
  LigandMPNN `protein_dict`. Everything downstream (`data_utils.featurize`,
  `sc_utils.pack_side_chains`) is reused **verbatim** — they are pure tensor code and
  will be vendored as-is in Stage 3.
- [validate_stage1.py](validate_stage1.py) — the verification ladder below.

## Results (input: 1BC8, native sequence, seed 111, 3 steps, repack_everything=1)

| Rung | Check | Result |
|---|---|---|
| rung0 | replay vendored packer from oracle input → oracle output | **max\|d\|=0** |
| rung1 | adapter `protein_dict` vs prody `parse_PDB` (X, mask, S, R_idx, Y, Y_t, Y_m) | **all max\|d\|=0** (L 93=93, flat ligand atoms 406=406) |
| rung2 | `featurize(adapter)` vs oracle input (incl. per-residue Y[1,93,16,3]) | **all exact** |
| final | `pack_side_chains(featurize(adapter))` vs oracle output | **max\|d\|=0** |

The only non-zero diff is `chain_labels` integer values (max 2.0) — a **benign
relabeling**: 1BC8 is a single protein chain (adapter→0, prody→2), and the packer uses
`chain_labels` only via same-chain *equality* (positional-encoding). Verified the two
labelings induce an **identical partition**, so the packer is invariant — confirmed by
the bit-exact final coordinates.

## Why bit-exact was achievable (key facts established)

1. **`featurize()` does the hard work deterministically** — virtual CB, 16-nearest-ligand
   selection (`get_nearest_neighbours`), R_idx renumbering, batching. So the adapter only
   has to reproduce `parse_PDB`'s `protein_dict`; bit-exact there ⇒ bit-exact packing.
2. **Ligand element encoding matches for free.** LigandMPNN's `Y_t` =
   `element_dict` index, where `element_dict = zip(element_list, range(1,…))` over a
   periodic-ordered list ⇒ **= atomic number**. AtomWorks' `atomic_number` annotation is
   identical (H=1, C=6, …, Zn=30); H(1)/unknown(0) dropped the same way.
3. **Polymer/non-polymer split is compatible.** prody's `not protein and not water` and
   AtomWorks' `res_name ∉ standard-AA & ∉ water` select the **same 406 hetero atoms**
   (nucleotide + 2 Zn), in the same order ⇒ identical nearest-neighbor gather.
4. **Packer is bit-exact deterministic** under a fixed pre-pack seed (even on GPU) — so
   "matches" means literally `max|dX| = 0`, not a loose tolerance.

## Environment / run

```bash
PYTHONPATH=/home/hwjang/design/LigandMPNN:/home/hwjang/design/atomworks/src \
  python /home/hwjang/design/sc_bridge/validate_stage1.py
```
Adds deps already present: `prody`, `ml_collections`. AtomWorks parse emits harmless
warnings (CCD_MIRROR_PATH unset; chain A/B/C split into D/E/F for non-polymer) — none
affect the protein path.

## Hardening (2GFB, 4GYT) — ran the same ladder

| Input | Composition | Result |
|---|---|---|
| **4GYT** | 2 protein chains + Na⁺ ion + 122 waters | **fully bit-exact** (L 354=354, ligand 2=2, `chain_labels` exact 0, final max\|d\|=0) |
| **2GFB** | 16 protein chains + **insertion codes** (82/82A/82B/82C …), no ligand | **diverges in residue count**: adapter L=3424 vs prody 3464 (−40) |

**4GYT** confirms multi-chain, ion context, and water exclusion all reproduce exactly —
and here `chain_labels` matched prody numerically (2 chains → 0,1).

**2GFB divergence is an AtomWorks *parser* behavior, not a bridge bug.** AtomWorks
collapses author insertion-code residues by `res_id`, keeping only the last variant
(e.g. chain B pos 82 has MET/82, THR/82A, SER/82B, LEU/82C in the file → AtomWorks keeps
only `res_id=82, ins_code=C` = LEU, dropping 3). That's 5 dropped per affected chain ×
8 chains = 40. prody/LigandMPNN keep all insertion-code residues as distinct.

Proven by alignment: the adapter's 3424 residues are a **strict subset** of prody's 3464
(adapter-only = 0), and on the **3424 common residues `max|dX| = 0` and 0 sequence
mismatches**. So the divergence is *entirely* the 40 dropped insertion-code residues;
the adapter is faithful to whatever AtomWorks parses.

**Implication (not a blocker for the goal):** the Foundry MPNN *sequence-design* model
also parses via AtomWorks, so it sees the same 3424 residues — the packer and the design
model are **self-consistent within Foundry**. The mismatch only appears when comparing
Foundry-vs-original-LigandMPNN. For bit-exact cross-validation against the oracle, use
insertion-code-free structures (1BC8, 4GYT). If exact parity on antibodies is ever
required, renumber insertion codes to unique res_ids *before* AtomWorks parse (out of
scope here).

## Mode & edge-case coverage (hardening round 2)

Packer **output** (`X(packed)`) is **bit-exact (max\|d\|=0)** in every mode tested:

| Mode | Input | Final packed X |
|---|---|---|
| `repack_everything=1`, `ligand_ctx=1` | 1BC8, 4GYT | max\|d\|=0 |
| `ligand_ctx=0` | 1BC8 | max\|d\|=0 (Y_m correctly zeroed) |
| `repack_everything=0` + half-fixed (`chain_mask=alt`) | 1BC8, 4GYT | max\|d\|=0 |

The adapter now also emits `xyz_37` (full atom37, needed by the `repack=0` keep-true-chi
path). Two `xyz_37` *naming-convention* differences vs prody surfaced — both **provably
benign** (don't touch packing):

- **OXT**: prody's `parse_PDB` `atom_types` list omits the C-terminal OXT; AtomWorks
  includes it. **Fixed** — the adapter now skips OXT, so `xyz_37` is bit-exact on standard
  structures. (OXT is backbone-terminal, not in any chi.)
- **Arg NH1/NH2 swap** (4GYT, 7 Arg): AtomWorks and prody label the two guanidinium
  nitrogens oppositely (coords exactly swapped, ~2.15 Å apart). **Left as-is** — NH1/NH2
  are in no chi definition, and even in `repack=0` fixed residues are re-placed from chi
  (not copied), so the swap cannot affect output. Confirmed: 4GYT `repack=0` final is
  bit-exact despite the `xyz_37` swap.

### Modified residues (MSE) — parser-convention divergence, not an adapter bug

Controlled test (1 MET→MSE in 4GYT, `sc_bridge/test_mse.pdb`):
- **prody** counts MSE as a *protein* residue → L unchanged (354), `S=20` (X/UNK).
- **AtomWorks** classifies the MSE as `chain_type=NON_POLYMER` (`is_polymer=False`) → the
  adapter routes it to the ligand set (L=353, +8 atoms in Y).

So the adapter's `res_name ∈ 20-AA` protein test **agrees with AtomWorks' own
classification** and with Foundry's design (only the 20 AA + UNK are residue tokens;
everything else is atomized). It is **prody/original-LigandMPNN that is the outlier** here.
This is the same class of finding as insertion codes: an upstream parser-semantics
difference, self-consistent within Foundry, divergent only vs original.

**Key implication for Stage 2/3 (important):** the standalone re-parse adapter is a
*Stage-1 validation tool*. For the real port, the packer should be fed by **Foundry's own
tokenized output** (the `X`/`S` the Foundry MPNN already produces), not a fresh parse —
that automatically makes the packer's residue handling (modified residues, insertion
codes, MSE→MET conversion, atomization) identical to the design model's. Re-parsing was
only needed here to compare against the prody-based oracle.

## Caveats still open
- `convert_mse_to_met` left False to match prody; Foundry's default is True (MSE→MET).
  Resolve by feeding from Foundry tokenization (above), not by tuning the standalone adapter.
- Adapter assumes parse defaults (`add_missing_atoms=False`, `occupancy>0`).

## Next

- **Stage 2** — feed the adapter a **Foundry-designed** sequence + backbone (replace `S`),
  cross-check against original `run.py` on the same designed sequence + structural sanity.
- **Stage 3** — vendor `sc_utils` + the needed `data_utils` helpers + the openfold subset
  into Foundry; write packed atom14 back to an AtomWorks `AtomArray`/CIF; wire into the
  pipeline. (Numerically de-risked by this stage; remaining risk is IO/packaging only.)
