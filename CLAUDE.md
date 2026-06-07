# CLAUDE.md — project context for AI sessions

Context for Claude (or any agent) working in this repo. Read before editing `src/scpack/`.

## What this is

Side-chain packing for the **Foundry/AtomWorks** re-implementation of LigandMPNN, **reusing the
original packer checkpoint `ligandmpnn_sc_v_32_002_16.pt` with NO retraining**. Foundry MPNN
designs a sequence → this packer places the side chains → write back to an AtomWorks/biotite
`AtomArray`/CIF.

**End goal:** integrate into the Foundry MPNN *workflow* as an argument-gated step (like OG
LigandMPNN's `--pack_side_chains`), not a standalone script. See README "Goal & status" for the
open placement decisions (under `mpnn` / new Foundry section / standalone / build a new
AtomWorks-native model). Currently paused; runs as a post-step (`scpack.inference.design_and_pack`).

## Architecture (three layers)

1. **I/O adapters** (`io.py`, and the bridge/writeback in `models/ligandmpnn_sc/packer.py`):
   Foundry tokenized features ⇄ packer input; packed atom14 → AtomArray; ligand extraction; CIF.
2. **Featurization** (`_vendor/features.py`): `featurize` + `get_nearest_neighbours` (checkpoint-bound).
3. **Model core** (`_vendor/sc_utils.py` net + `model_utils.py` layers + `openfold/` geometry):
   the irreducible vendored kernel.

Pluggable: `base.SidechainPacker` (interface) + `registry.get_packer(name, ...)`. Add a future
model as `models/<name>/` implementing `SidechainPacker`; callers switch by name only.

## INVARIANTS — do not break these

- **Bit-exactness is the acceptance gate.** Any change to `src/scpack` must keep packed
  coordinates identical to the reference. Re-run `buildup/bridge/validate_stage3.py` and confirm
  `max|dX| = 0` (it checks the vendored stack, the modular/registry path, write-back, and CIF).
  The packer is deterministic given a fixed pre-pack seed (even on GPU).
- **Relocatability (why imports look the way they do):** inside `scpack`, imports are
  **relative** (`.base`, `...base`); Foundry deps are **absolute** (`from mpnn.inference_engines…`,
  resolved via PYTHONPATH). This lets the package work as standalone `scpack` OR symlinked into
  foundry as `mpnn.packing` with no edits. Keep this convention — do not add `..`-relative imports
  that reach outside the package.
- **Vendored geometry is irreducible (for the no-retrain model).** AtomWorks lacks the
  chi/rigid-group tables and torsion↔frame builders, so `openfold` (`Rigid`, `feats`,
  `residue_constants`, `data_transforms`) and the `sc_utils`/`model_utils` layers must stay
  verbatim. Replacing them requires retraining (that's option 4, a *new* model).
- **Preserve third-party licenses/headers** under `_vendor/` (OpenFold Apache-2.0 file headers;
  `LICENSE.LigandMPNN`, `openfold/LICENSE`). See `THIRD_PARTY_LICENSES.md`.

## Known gotchas

- **TRP atom14 ordering**: AtomWorks `AF2_ATOM14` orders TRP's `NE1/CE2/CE3` differently from
  OpenFold (slots 8–10). The packer outputs OpenFold atom14 order, so write-back uses the vendored
  `restype_name_to_atom14_names` (correct). Do NOT swap in `atom_array_from_encoding` without a
  per-residue permutation — it would mislabel TRP.
- **Parser parity (AtomWorks vs prody/original):** differs on insertion codes, MSE, Arg NH1/NH2
  naming, hetero selection. Self-consistent within Foundry; not bit-exact vs the original on such
  inputs. This is upstream parser semantics, not a packer bug.
- **Insertion-code structures (e.g. 2GFB):** the Foundry engine's parse (`add_missing_atoms`)
  raises on ambiguous insertion-code residues *before* packing. Engine/parser limitation; out of
  scope for the packer.
- **Ligand context** = "not protein, not water" (includes nucleotides). `~is_polymer` alone misses
  DNA/RNA — `io.ligand_atom_array_from_foundry` uses `chain_type != POLYPEPTIDE_L/WATER`.

## Setup & validate

```bash
cp env.sh.example env.sh   # edit FOUNDRY/ATOMWORKS/LIGANDMPNN/CKPT_DIR
source env.sh
pip install ml_collections
python buildup/bridge/validate_stage3.py     # must end with max|dX|=0 on all paths
```
Dependencies (foundry, atomworks, LigandMPNN) are cloned separately and added to PYTHONPATH —
this repo only contains `scpack` + the vendored kernel + dev provenance (`buildup/`).

## Where things are

- `src/scpack/` — the package (use this). `buildup/bridge/STAGE{1,2,3}_RESULTS.md` — the validation
  story and findings. `integration/` — how to expose as `mpnn.packing` in foundry.
- Note: a copy of this package may also live at `foundry/models/mpnn/src/mpnn/packing/` (the
  original development location). **This repo is the source of truth**; prefer symlinking foundry
  to `src/scpack` (`integration/link_into_foundry.sh`) to avoid divergence.
