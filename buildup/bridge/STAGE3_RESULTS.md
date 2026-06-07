# Stage 3 (full internalization into Foundry): PASSED ✅

Side-chain packing now lives **inside Foundry** as `mpnn.packing`, reusing the original
`ligandmpnn_sc_v_32_002_16.pt` checkpoint with **no retraining**, and reproduces the
LigandMPNN-path packing **bit-exactly**.

## Module: `foundry/models/mpnn/src/mpnn/packing/` (modularized + pruned)

```
packing/
  __init__.py              # public API: get_packer, available_packers, SidechainPacker, write_cif (+back-compat)
  base.py                  # SidechainPacker ABC (the pluggable interface)
  registry.py              # name -> packer class ; get_packer(...)
  io.py                    # model-agnostic write_cif (biotite/AtomWorks-native)
  models/
    ligandmpnn_sc/
      packer.py            # LigandMPNNSidechainPacker + low-level fns (bridge/featurize/pack/writeback)
      _vendor/             # isolated, verbatim packer stack:
        __init__.py        #   sys.path shim (import openfold/sc_utils/model_utils/features)
        sc_utils.py        #   Packer, pack_side_chains, make_torsion_features
        model_utils.py     #   message-passing layers ONLY  (1772 -> 198 lines)
        features.py        #   featurize + get_nearest_neighbours (no prody)
        openfold/          #   geometry subset  (31 -> 10 files, no biopython)
```

## API (modular)

```python
import mpnn.packing as P
packer = P.get_packer("ligandmpnn_sc", checkpoint_path=CKPT, device=dev)
# input_features = MPNN inference network_input["input_features"]; S_tokens = S_sampled
atom_array, out = packer.pack(input_features, S_tokens, seed=111)
P.write_cif(atom_array, "designed_packed.cif")
```
A future AtomWorks-native packer: add `models/<name>/` implementing `SidechainPacker`,
register it, and callers switch by changing the name string only.

## Validation ([validate_stage3.py](validate_stage3.py))

| Check | Result |
|---|---|
| **Vendoring fidelity**: `mpnn.packing` packed X vs LigandMPNN-path reference | **max\|dX\| = 0** |
| Write-back AtomArray | 784 atoms, 92 residues, 416 side-chain atoms |
| Coord round-trip (writeback vs packed) | exact match |
| CIF re-parse round-trip | 784 atoms, 92 res, designed seq MET-LYS-SER-… ✓ |
| **Modular path** `get_packer('ligandmpnn_sc').pack(...)` | AtomArray(784), packed max\|dX\|=0 (== low-level == reference) |

The vendored stack is byte-identical to LigandMPNN's (`sc_utils`, `model_utils` layers,
`openfold` copied verbatim; `features` extracted), so given identical inputs it is
bit-exact — the shim only changes *where* the modules are imported from.

## Refactor review (#1 modularize, #2 prune, #3 API replacement)

- **#2 pruning** (bit-exact preserved after each step):
  - `_vendor/openfold` **31 → 10** files. Kept the exact runtime import closure
    (`config`, `np/{__init__,residue_constants}`, `utils/{feats,rigid_utils,tensor_utils}`,
    `data/{__init__,data_transforms}`, `__init__`, `resources/__init__`). Deleted relax/,
    data/tools/, templates, parsers, mmcif, loss, etc.
  - Dropped **`np/protein.py`** + its dead import in `feats.py` ⇒ removed the **biopython**
    dependency (it was only pulled by `np/__init__`'s glob auto-import).
  - `_vendor/model_utils.py` **1772 → 198** lines (only the 5 message-passing layers +
    gather helpers the packer imports; dropped the unused ProteinMPNN/ProteinFeatures*).
- **#1 modularization**: `SidechainPacker` ABC + `registry` + `models/<name>/` layout; the
  ligandmpnn_sc specifics (atom14, MPNN alphabet, vendored geometry) are isolated in
  `models/ligandmpnn_sc/`. A future AtomWorks-native model drops in with no caller changes.
- **#3 API replacement** — applied only where a provided API is a clean efficiency win and
  does **not** require an integrity workaround:
  - **Applied**: CIF writing = biotite `pdbx` (`io.write_cif`); input parsing = AtomWorks
    (Stage 1); biopython/prody removed.
  - **Rejected (would hurt efficiency/integrity)**: write-back via AtomWorks
    `atom_array_from_encoding` — `AF2_ATOM14` atom order **differs from OpenFold for TRP**
    (slots 8–10 `CE2/CE3/NE1` vs `NE1/CE2/CE3`), so it would mislabel TRP without a per-type
    permutation map. Kept the vendored `restype_name_to_atom14_names` (correct + simple).
  - **Not replaceable (irreducible vendored kernel)**: the geometry stack — `Rigid`, `feats`
    (torsion→frame→atom14), the 5 `residue_constants` tables, `atom37_to_torsion_angles` —
    AtomWorks lacks chi/rigid-group tables and the torsion↔frame builders. Likewise the
    `featurize` feature layout and the message-passing layers are checkpoint-bound, so they
    stay verbatim (a future *retrained* model could instead reuse Foundry's layers).

## Dependencies / notes

- Needs `ml_collections` (vendored `openfold/config`) and `biotite` (via AtomWorks) — both
  in the venv. **No prody, no biopython, no openmm/hmmer.**
- Import shim (`_vendor/__init__.py` prepends its dir to `sys.path`) makes
  `openfold/sc_utils/model_utils/features` resolve to the vendored copies; Foundry has no
  other modules of those names, so no collision.

## Follow-ups (completed)

- ✅ **Ligand in output**: `io.ligand_atom_array_from_foundry()` extracts the packer's
  ligand context (`chain_type != POLYPEPTIDE_L,WATER` — includes nucleotides, which
  `~is_polymer` would miss) as an annotation-matched AtomArray; `pack(..., ligand_atom_array=)`
  concatenates it. 1BC8 → complex CIF 1190 atoms (784 protein + 406 DNA/Zn), re-parses.
- ✅ **Engine post-step**: `mpnn.packing.inference.design_and_pack(structure, design_ckpt,
  sc_ckpt, ...)` runs the `MPNNInferenceEngine` then packs each design (captures tokenized
  `network_input`+`S_sampled` by wrapping `model.forward`; no engine change). 1BC8 @seed111
  **reproduces the Stage-2 reference bit-exactly (max|dX|=0)** → packs are reproducible.
- ✅ **Re-validated on other structures**: 4GYT via the full engine→pack path — L=348,
  complex 2744 atoms, CA–CB 1.531±0.005 Å, CIF round-trips.
  ⚠️ **2GFB fails at the ENGINE PARSE** (`add_missing_atoms` → "Ambiguous residue
  annotations (chain_id,res_id,res_name)" from insertion codes), *before* packing — an
  upstream AtomWorks/engine parsing limitation, not a packer issue. (The packer itself was
  already validated bit-exact on 2GFB's residues via the Stage-1 adapter path.)

## Still open / optional

- **2GFB-class inputs**: engine parse chokes on insertion-code residues; needs an engine/
  parser fix (e.g. unique `chain_iid`/renumbering) — out of scope for the packer.
- **Residue numbering / chains**: output uses Foundry's `R_idx` and `chain_labels`→A,B,…;
  carry author numbering if exact provenance is needed.
- **Packaging**: add `ml_collections` to Foundry deps.
- **Parser parity**: AtomWorks vs prody differ on insertion codes / MSE / hetero selection —
  self-consistent within Foundry, divergent vs original on such inputs (per Stage 1/2).
```
