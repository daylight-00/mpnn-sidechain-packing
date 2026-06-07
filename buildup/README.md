# buildup/ — development provenance

The staged build-up and validation that produced `src/scpack`. **Not needed to use the
package** — kept as a record of how correctness was established (and how to regenerate the
reference oracle).

- `oracle/make_sc_oracle.py` — generates an isolated, replayable reference oracle from the
  **original** LigandMPNN packing path (needs `LIGANDMPNN` on `PYTHONPATH` + checkpoints).
- `bridge/` — the staged validation:
  - `run_foundry_capture.py` — run Foundry MPNN, capture tokenized features + designed seq.
  - `adapter.py` — AtomWorks `AtomArray` → packer `protein_dict` (Stage-1 standalone check).
  - `validate_stage{1,2,3}.py`, `validate_followups.py` — the bit-exact validation ladder.
  - `STAGE{1,2,3}_RESULTS.md` — written results / findings for each stage.
  - `test_mse.pdb` — synthetic MSE input used to characterize modified-residue handling.

These scripts contain **machine-specific absolute paths** (developed under `~/design/...`) and
import the reusable package as `scpack`. Adjust the paths for your machine (or treat them as a
read-only record). See the per-stage `STAGE*_RESULTS.md` for the actual numbers.
