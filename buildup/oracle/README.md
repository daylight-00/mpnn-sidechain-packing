# Side-chain packing reference oracle (Strategy C)

Reference outputs from the **original** LigandMPNN side-chain packer, to validate
a future Foundry/AtomWorks port (Strategy A) by replay.

Checkpoint: `ligandmpnn_sc_v_32_002_16.pt` (no retraining).
Design model: `ligandmpnn_v_32_010_25.pt`. Input: `inputs/1BC8.pdb` (93 aa + nucleotide + 2 Zn).

## Artifacts

| Path | What |
|---|---|
| `oracle_1BC8.pt` | **Isolated, replayable** packer input→output (the real oracle) |
| `make_sc_oracle.py` | Script that produced it |
| `../outputs/sc_oracle_1BC8/packed/1BC8_packed_1_{1,2}.pdb` | End-to-end smoke test: full-atom packed PDBs (design→pack) |
| `../outputs/sc_oracle_1BC8/stats/1BC8.pt` | Sequence-design stats only (no packed coords) |

`oracle_1BC8.pt` layout:
- `input/`  — exact packer input: `X`[1,93,4,3] backbone, `S`[1,93] long (native seq),
  `Y`/`Y_t`/`Y_m`[1,93,16,*] ligand context, `mask`/`chain_mask`/`R_idx`.
- `output/` — `X`[93,14,3] packed atom14 coords, `X_m`[93,14], `b_factors`[93,14],
  von Mises mixture params `mean`/`concentration`/`mix_logits`[93,4,3], `sample`[93,4] (chi, rad), `log_prob`[93,4].
- `meta/`   — seed=111, steps=3, samples=16, repack_everything=1, ligand_context=1, determinism metrics.

## How it was produced

```bash
# end-to-end smoke test (proves the original pipeline runs in this env)
python run.py --model_type ligand_mpnn --seed 111 \
  --pdb_path ./inputs/1BC8.pdb --out_folder ./outputs/sc_oracle_1BC8 \
  --checkpoint_ligand_mpnn /home/hwjang/design/checkpoints/mpnn/ligandmpnn_v_32_010_25.pt \
  --checkpoint_path_sc     /home/hwjang/design/checkpoints/mpnn/ligandmpnn_sc_v_32_002_16.pt \
  --pack_side_chains 1 --number_of_packs_per_design 2 --pack_with_ligand_context 1 --save_stats 1

# isolated replayable oracle (the real validation target)
PYTHONPATH=$PWD python sc_oracle/make_sc_oracle.py --pdb inputs/1BC8.pdb \
  --sc_ckpt /home/hwjang/design/checkpoints/mpnn/ligandmpnn_sc_v_32_002_16.pt \
  --out sc_oracle/oracle_1BC8.pt
```

## Key findings

- **Bit-exact determinism.** Same seed set immediately before `pack_side_chains` →
  same-seed replay SC-RMSD = **0.000000 Å** (`max|dX| = 0`), even on GPU.
  ⇒ Strategy A can be validated against **exact coordinate match**, not a loose tolerance.
- **Stochastic across seeds.** Different seed → SC-RMSD ≈ **0.19 Å**; backbone always identical
  (the packer only places side-chain atoms; slots 0–3 = N/CA/C/O are passthrough).
- The isolated oracle uses the **native** sequence (no redesign) so it does not depend on
  the design step's RNG — the packer is the only stochastic component.
- `--number_of_packs_per_design 0` writes **no** packed PDB (the pack loop is `range(0)`);
  use a positive value.

## How Strategy A validates against this

1. Load `oracle_1BC8.pt["input"]` and feed those exact tensors to the ported packer.
2. `torch.manual_seed(111)` (+ `cuda.manual_seed_all`) immediately before packing; steps=3, samples=16, repack_everything=1.
3. Compare ported `X` vs `oracle["output"]["X"]` on `X_m` slots ≥4 (side-chain atoms).
   - Pass: SC-RMSD ≈ 0 / `max|dX|` ~1e-4 (any larger ⇒ a featurization, atom14-ordering, alphabet, or RNG-order mismatch).
   - Also cross-check the von Mises params (`mean`/`concentration`/`mix_logits`) at the first denoising step before sampling, to localise mismatches to featurization vs. the sampling loop.

## Environment notes

- venv `/home/hwjang/design/.venv`, torch 2.12.0+cu132, GPU available. Added deps: `prody`, `ml_collections`.
- `dm-tree` NOT needed (openfold `tensor_utils` doesn't use it; only `openfold.config` pulls `ml_collections`).
- The missing `openfold/resources/stereo_chemical_props.txt` is irrelevant — only `make_atom14_dists_bounds()` uses it, which the packer never calls.
- torch ≥2.9 warns on `openfold/utils/tensor_utils.py:92` (non-tuple multidim indexing). Harmless here; fix when porting.
