"""Vendored LigandMPNN side-chain packer stack (no retraining).

Contents (copied verbatim from the LigandMPNN repo unless noted):
  - openfold/      : geometry subset (residue_constants, rigid_utils, feats,
                     data_transforms, config, tensor_utils, ...)
  - sc_utils.py    : Packer nn.Module, pack_side_chains, make_torsion_features
  - model_utils.py : shared message-passing layers the packer reuses
  - features.py    : featurize + get_nearest_neighbours, EXTRACTED from
                     data_utils.py (to drop its prody dependency)

`sc_utils`/`model_utils`/`openfold` use absolute imports (`from openfold...`,
`from model_utils import ...`). We make those resolve to THIS vendored copy by
putting this directory on sys.path. Foundry has no other `openfold`/`sc_utils`/
`model_utils` modules, so there is no collision. Importing `mpnn.packing._vendor`
activates the shim.
"""
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
