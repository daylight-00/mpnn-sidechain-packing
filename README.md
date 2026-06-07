# mpnn-sidechain-packing

Side-chain packing for the **Foundry/AtomWorks** re-implementation of LigandMPNN, by
**reusing the original LigandMPNN side-chain packer checkpoint
(`ligandmpnn_sc_v_32_002_16.pt`) with no retraining**. The packer is fed by Foundry's own
tokenized MPNN output and writes packed side chains back to an AtomWorks/biotite
`AtomArray`/CIF.

> **Status:** paused at a working, bit-exact-validated checkpoint. The packer is currently
> driven as a standalone post-step over Foundry MPNN inference (not yet an internal task of
> the MPNN model). Open decision: keep this as an independent project vs. coordinate with the
> Rosetta/IPD maintainers before upstreaming — the vendored OpenFold geometry subset makes a
> direct PR large, so it is deliberately **isolated** (see [`src/scpack/models/ligandmpnn_sc/_vendor/`](src/scpack/models/ligandmpnn_sc/_vendor/)) for easy review/replacement.

## What it does

`Foundry MPNN design → packer → packed AtomArray/CIF`. The hard geometry (torsion→frame→atom14)
is reused verbatim from LigandMPNN/OpenFold; only thin adapters (Foundry-tokenization → packer
input, packed atom14 → AtomArray) are new. Validated to reproduce the original LigandMPNN
packing **bit-exactly** (`max|ΔX| = 0`) given identical inputs.

## Layout

```
src/scpack/                     # the reusable package (standalone, relocatable)
  base.py                       #   SidechainPacker interface (pluggable)
  registry.py                   #   get_packer(name, ...) — future models drop in
  io.py                         #   write_cif + ligand extraction (biotite/AtomWorks-native)
  inference.py                  #   design_and_pack(...) — packing as an MPNN post-step
  models/ligandmpnn_sc/         #   the current implementation
    packer.py                   #     LigandMPNNSidechainPacker + low-level fns
    _vendor/                    #     verbatim third-party stack (see Licensing):
      sc_utils.py model_utils.py features.py   #   LigandMPNN (MIT)
      openfold/                 #     OpenFold geometry subset (Apache-2.0)
buildup/                        # development provenance (not needed to use scpack)
  oracle/   make_sc_oracle.py   #   reference-oracle generator (original LigandMPNN path)
  bridge/   validate_stage{1,2,3}.py, validate_followups.py, run_foundry_capture.py,
            adapter.py, STAGE{1,2,3}_RESULTS.md   #   the staged build-up + validation
integration/                    # how to expose scpack as `mpnn.packing` inside foundry
```

## Dependencies (cloned separately, added to `PYTHONPATH`)

This repo intentionally does **not** vendor Foundry / AtomWorks / LigandMPNN — clone them and
put them on the path (the way the project was developed):

```bash
cp env.sh.example env.sh && edit env.sh   # set FOUNDRY/ATOMWORKS/LIGANDMPNN/CKPT_DIR
source env.sh
pip install ml_collections                # the only extra runtime dep beyond foundry/atomworks/torch
```

`env.sh` sets:
```bash
export PYTHONPATH="$REPO/src:$FOUNDRY/src:$FOUNDRY/models/mpnn/src:$ATOMWORKS/src${LIGANDMPNN:+:$LIGANDMPNN}"
```
- `scpack` itself needs only `mpnn` (foundry) + `atomworks` on the path. `LIGANDMPNN` is needed
  only to (re)generate the reference oracle in `buildup/`.
- Checkpoints (`ligandmpnn_v_32_010_25.pt` design, `ligandmpnn_sc_v_32_002_16.pt` packer) are
  not in the repo — download from IPD and point paths at them.

## Usage

```python
import scpack
packer = scpack.get_packer("ligandmpnn_sc", checkpoint_path=SC_CKPT, device=dev)
# input_features = MPNN inference network_input["input_features"]; S_tokens = S_sampled
atom_array, out = packer.pack(input_features, S_tokens, seed=111,
                              ligand_atom_array=scpack.ligand_atom_array_from_foundry(aa))
scpack.write_cif(atom_array, "designed_packed.cif")
```

Or as a one-shot post-step over inference:
```python
from scpack.inference import design_and_pack
results = design_and_pack("input.pdb", design_checkpoint=DESIGN_CKPT,
                          sc_checkpoint=SC_CKPT, device=dev, out_dir="out", seed=111)
```

## Validation

See [`buildup/bridge/STAGE{1,2,3}_RESULTS.md`](buildup/bridge/). Summary:
- **Oracle / determinism** — packer is bit-exact deterministic under a fixed pre-pack seed.
- **Stage 1** — AtomWorks adapter → packer is bit-exact across multi-chain / ion / DNA-ligand /
  repack=0 / no-ligand-context.
- **Stage 2** — real Foundry MPNN design → packer end-to-end.
- **Stage 3** — internalized `scpack`; reproduces the LigandMPNN path bit-exactly; writes
  AtomArray/CIF; modular interface + registry.
- **Follow-ups** — ligand-complete CIF; `design_and_pack` reproduces the reference bit-exactly.

## Known limitations

- **Parser parity (AtomWorks vs prody/original):** AtomWorks differs on insertion codes, MSE
  classification, Arg NH1/NH2 naming, hetero selection. These are upstream parser-semantics
  differences — **self-consistent within Foundry** (design model + packer share the parse), but
  not bit-exact vs the original LigandMPNN on such inputs.
- **Insertion-code structures (e.g. 2GFB):** the Foundry engine's parse (`add_missing_atoms`)
  raises on ambiguous insertion-code residues *before* packing — an engine/parser limitation,
  not a packer one.
- **The OpenFold geometry kernel is irreducible here:** AtomWorks lacks the chi/rigid-group
  tables and the torsion↔frame builders, so the vendored OpenFold subset cannot currently be
  replaced by AtomWorks APIs without retraining/redesign.

## Licensing

- This repo's **own** code (`base.py`, `registry.py`, `io.py`, `inference.py`, the
  `LigandMPNNSidechainPacker` wrapper/adapters, and `buildup/`): **MIT** — see [`LICENSE`](LICENSE).
- **Vendored third-party** code under `src/scpack/models/ligandmpnn_sc/_vendor/`:
  - `openfold/` — **Apache-2.0**, © 2021 AlQuraishi Laboratory & DeepMind (per-file headers
    preserved; full text in `_vendor/openfold/LICENSE`).
  - `sc_utils.py`, `model_utils.py`, `features.py` — **MIT (LigandMPNN)**, © 2024 Justas Dauparas
    (`_vendor/LICENSE.LigandMPNN`).
- See [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md) for the full attribution.
- Foundry, AtomWorks, LigandMPNN are **external dependencies** (cloned separately) under their
  own licenses — not redistributed here.

## Integration into Foundry

To use as `mpnn.packing` inside a foundry checkout (e.g. for a PR), see
[`integration/README.md`](integration/README.md). Because the package uses relative imports
internally and absolute imports for foundry deps, it works unchanged whether imported as
`scpack` or symlinked/moved to `foundry/models/mpnn/src/mpnn/packing`.
