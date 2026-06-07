# Third-party licenses

This repository's own code is MIT (see `LICENSE`). It **redistributes** the following
third-party code, vendored under `src/scpack/models/ligandmpnn_sc/_vendor/`:

## OpenFold (Apache License 2.0)

- Path: `src/scpack/models/ligandmpnn_sc/_vendor/openfold/`
- Copyright 2021 AlQuraishi Laboratory; Copyright 2021 DeepMind Technologies Limited.
- License: Apache License, Version 2.0 — full text at
  `src/scpack/models/ligandmpnn_sc/_vendor/openfold/LICENSE`. Per-file Apache headers are
  preserved.
- Scope: a **subset** of OpenFold used by the packer's geometry kernel
  (`np/residue_constants.py`, `utils/rigid_utils.py`, `utils/feats.py`, `utils/tensor_utils.py`,
  `data/data_transforms.py`, `config.py`, package `__init__`s). Obtained via the copy bundled
  in the LigandMPNN repository.
- Modification: `utils/feats.py` had one unused `from openfold.np import protein` import
  removed (to drop a transitive Biopython dependency). No functional change.

## LigandMPNN / ProteinMPNN (MIT License)

- Paths: `src/scpack/models/ligandmpnn_sc/_vendor/{sc_utils.py, model_utils.py, features.py}`
- Copyright (c) 2024 Justas Dauparas.
- License: MIT — full text at `src/scpack/models/ligandmpnn_sc/_vendor/LICENSE.LigandMPNN`.
- Scope / modification:
  - `sc_utils.py` — copied verbatim (the `Packer`, `pack_side_chains`, `make_torsion_features`).
  - `model_utils.py` — **slimmed** to only the message-passing layers the packer imports
    (`EncLayer`, `DecLayer`, `DecLayerJ`, `PositionalEncodings`, `PositionWiseFeedForward`,
    `gather_*`, `cat_neighbors_nodes`); the unused `ProteinMPNN`/`ProteinFeatures*` were dropped.
  - `features.py` — `featurize` + `get_nearest_neighbours` **extracted** from
    LigandMPNN's `data_utils.py` (to drop its prody dependency).

## External dependencies (NOT redistributed here)

Foundry, AtomWorks, and the full LigandMPNN repo are cloned separately and added to
`PYTHONPATH`; they retain their own licenses (e.g. `foundry/LICENSE.md`,
`atomworks/LICENSE.md`, `LigandMPNN/LICENSE`). Model checkpoints
(`ligandmpnn_*`) are distributed by IPD under their own terms and are not included here.
